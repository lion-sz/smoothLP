from dataclasses import dataclass
from functools import cached_property, partial
from numbers import Real
from typing import Literal

import jax
import numpy as np
from jax import lax, Array
from jax import numpy as jnp
from jaxtyping import Float
from jax.numpy import newaxis as nax

from smoothlp._blocked import blocked_cholesky, block_solve, fill
from smoothlp.models import AbstractLocalProjection
from smoothlp.utils import bspline, demean, prepare_data, partial_out, comp_lrv


@dataclass
class SmoothLocalProjection(AbstractLocalProjection):
    """Run a smoothed local projection.

    With outcome lags, the first lag receives a penalized spline path alongside
    the shocks. Remaining lags are controls: partialled out by default, or
    fitted with penalized spline paths when ``partial_out=False``. Results
    contain only the original shocks. Set ``n_lags_outcome=0`` to add no lags.
    """

    fe: tuple[np.ndarray] | tuple

    p: int
    n_diff: int

    mask_any_prev_h: bool

    def __init__(
        self,
        endog: np.ndarray,
        shock: np.ndarray,
        exog: np.ndarray | None,
        H: int,
        n_lags_outcome: int = 1,
        target_poly_order: int = 2,
        fe: tuple[np.ndarray] | np.ndarray | None = None,
        mask: np.ndarray | None = None,
        mask_type: str = "both",
        mask_any_prev_h: bool = True,
    ):
        assert mask_type == "both", "Only mask_type='both' is supported"
        assert mask_any_prev_h, "Only mask_any_prev_h=True is supported"
        super().__init__(endog, shock, exog, H, n_lags_outcome, mask, mask_type)
        if fe is None:
            self.fe = tuple()
        else:
            if not isinstance(fe, (list, tuple)):
                self.fe = (fe,)
            else:
                self.fe = fe
        self.p = 3  # Only cubic splines implemented.
        self.n_diff = target_poly_order + 1  # Check how other packages handle this!

        self.mask_any_prev_h = mask_any_prev_h

        self._Xs = None
        self._Ys = None
        self._omit = None
        self._us = None

    @property
    def knots(self):
        """Compute the knots.

        Note, that I'm deviating from the paper here and agree with the R code.
        The left most knot is at H_min -3 not -2.
        Without this I'm running into this peculiarity that the splines do not
        always sum up to 1, which then messes with the penalty.
        """
        return np.arange(-3, self.H).astype(np.float64)

    @property
    def B(self):
        B = bspline(self.p, self.knots, np.arange(self.H + 1))
        return B

    def fit(
        self,
        lam: float | Literal["cv", "gcv"] = "gcv",
        lam_grid_lower: float = -3.0,
        lam_grid_upper: float = 3.0,
        lam_grid_size: int = 1_000,
        zero_penalty: float = 0.0,
        partial_out: bool = True,
    ):
        if isinstance(lam, Real):
            lam_selection = None
            lam = float(lam)
        elif lam in (None, "gcv", "cv"):
            # Keep None as the backwards-compatible spelling of GCV selection.
            lam_selection = "gcv" if lam is None else lam
            lam = None
        else:
            raise ValueError("lam must be a real number, None, 'gcv', or 'cv'")
        assert isinstance(zero_penalty, float) and zero_penalty >= 0, (
            f"Zero Penalty '{zero_penalty}' invalid"
        )

        if len(self.fe) > 0:
            res = demean(self.fe, [self.endog, self.shock, self.exog], mask=self.mask)
            self.endog, self.shock, self.exog = res

        params = {
            "H": self.H,
            "n_lags_outcome": self.n_lags_outcome,
            "n_diff": self.n_diff,
            "lam_selection": lam_selection,
            "lam": lam,
            "lam_grid_lower": lam_grid_lower,
            "lam_grid_upper": lam_grid_upper,
            "lam_grid_size": lam_grid_size,
            "zero_penalty": zero_penalty,
        }

        # Demeaning uses omission masks; stacked estimation uses inclusion weights.
        inclusion_mask = (
            None if self.mask is None else jnp.logical_not(self.mask).astype(float)
        )
        res = jax.block_until_ready(
            self._fit(
                self.B,
                self.endog,
                self.shock,
                self.exog,
                inclusion_mask,
                partial_out_exog=partial_out,
                **params,
            )
        )
        shock, Y, mask, u, theta_hat, irf_exog, vcov_nw, lam, tune_trace = (
            None if r is None else np.array(r) for r in res
        )

        return SmoothLocalProjectionResult(
            self,
            self.knots,
            lam,
            theta_hat,
            vcov_nw,
            tune_trace,
            irf_exog=irf_exog,
            _Xs=shock,
            _Ys=Y,
            _mask=mask,
            _us=u,
        )

    @staticmethod
    def _comp_XTX(shock, mask_s, B, n_bands, partial_out_exog):
        n = shock.shape[1]
        temp = B[0, :3].reshape((-1, 1)) @ B[0, :3].reshape((1, -1))

        def acc(carry, data):
            if partial_out_exog:
                mask_h, shock_h = data
            else:
                mask_h, shock_h = data, shock
            xxT = jnp.einsum("ti,tj,t->ij", shock_h, shock_h, mask_h)
            res = temp[:, 0][:, jnp.newaxis, jnp.newaxis] * xxT[jnp.newaxis, :, :]
            res = res.at[:2, :, :].add(carry[[0, 1], :, :])
            carryp = temp[[1, 1, 2], [1, 2, 2]].reshape((3, 1, 1)) * xxT
            carryp = carryp.at[0, :, :].add(carry[2, :, :])
            return carryp, res

        # Residualized shocks have shape (T, n, H+1). Scan horizons together
        # with their masks, so each iteration receives a (T, n) shock slice.
        # Joint estimation keeps one 2D shock array shared by all horizons.
        scan_data = jnp.swapaxes(mask_s, 0, 1)
        if partial_out_exog:
            scan_data = (scan_data, jnp.moveaxis(shock, -1, 0))
        final_carry, XTX_stacked = lax.scan(acc, jnp.zeros((3, n, n)), scan_data)
        XTX_stacked = jnp.concat(
            [
                XTX_stacked,
                jnp.concat([final_carry[[0, 1], :, :], jnp.zeros((1, n, n))]).reshape(
                    (1, 3, n, n)
                ),
                jnp.concat([final_carry[[2], :, :], jnp.zeros((2, n, n))]).reshape(
                    (1, 3, n, n)
                ),
            ]
        )
        # Higher difference orders widen the penalty, not the spline Gram.
        XTX_stacked = jnp.pad(XTX_stacked, ((0, 0), (0, n_bands - 3), (0, 0), (0, 0)))
        return XTX_stacked

    @staticmethod
    @partial(
        jax.jit,
        static_argnames=(
            "H",
            "n_lags_outcome",
            "n_diff",
            "partial_out_exog",
            "lam_selection",
            "lam_grid_size",
        ),
    )
    def _fit(
        B: Float[Array, "{H}+1 b"],
        endog: Float[Array, " T"],
        shock: Float[Array, "T s"],
        exog: Float[Array, "T k"],
        mask: Float[Array, " T"] | None,
        H: int,
        n_lags_outcome: int,
        n_diff: int,
        lam_selection: None | Literal["cv", "gcv"],
        lam: None | float,
        lam_grid_lower: float,
        lam_grid_upper: float,
        lam_grid_size: int,
        partial_out_exog: bool = False,
        zero_penalty: float = 0.0,
    ):
        """Fit with block solves, optionally partialling out controls first."""

        k = B.shape[1]
        n_shocks = shock.shape[1]
        _, Ys, shock, exog, mask_s = prepare_data(
            endog, shock, exog, mask, H, n_lags_outcome, "both"
        )
        # prepare_data promotes the first outcome lag to a fitted shock path.
        if exog is None:
            exog = jnp.empty((Ys.shape[0], 0), dtype=shock.dtype)
        N = jnp.sum(mask_s)

        if partial_out_exog:
            # Partial out the exogenous variables
            Ys_r, shock_r, _, Ys_params, shock_params = partial_out(
                Ys, shock, exog, mask_s, leverage=False
            )
        else:
            Ys_r = Ys
            shock_r = jnp.concat([shock, exog], axis=1)
        n = shock_r.shape[1]

        # Build the penalty matrix
        q = n * k
        D = np.eye(k)
        for i in range(n_diff):
            D = np.diff(D, axis=0)
        basis_penalty = D.T @ D
        # Coefficients are basis-major: (b1*x1, ..., b1*xn, b2*x1, ...).
        # Therefore every entry of the basis penalty is an n-by-n diagonal
        # block, preserving the block-banded structure in the basis dimension.
        # Slot i stores the block at (column + i, column). The Gram
        # matrix needs three bands; the penalty needs n_diff + 1.
        n_bands = max(3, n_diff + 1)
        Ps = jnp.zeros((k, n_bands, n, n))
        for i in range(min(n_diff + 1, k)):
            d = jnp.diag(basis_penalty, k=-i)
            Ps = Ps.at[: (k - i), i].set(d[:, nax, nax] * jnp.eye(n))

        # Apply the zero penalty.
        # I penalize beta_j(0)^2, for all j corresponding to shocks.
        # Since beta_j(0) = B(0) @ b_j, beta_j(0)^2 = b_j.T @ B(0)^T @ B(0) @ b_j.
        # B(0) has support on the first three cubic basis functions, so
        # the impact penalty fits within the existing three lower bands.
        b0 = B[0]
        shock_penalty = jnp.diag((jnp.arange(n) < n_shocks).astype(B.dtype))
        for i in range(min(3, k)):
            d = b0[i:] * b0[: k - i]  # The elements of B(0)^T B(0)
            Ps = Ps.at[: k - i, i].add(zero_penalty * d[:, nax, nax] * shock_penalty)

        XTX_stacked = SmoothLocalProjection._comp_XTX(
            shock_r, mask_s, B, n_bands, partial_out_exog
        )
        if partial_out_exog:
            XTy = jnp.einsum("tih,hk,th->ki", shock_r, B, mask_s * Ys_r)
        else:
            XTy = jnp.einsum("ti,hk,th->ki", shock_r, B, mask_s * Ys_r)
        XTy = XTy.reshape((q, 1))

        if lam_selection is not None:
            lam_grid = jnp.pow(
                10, jnp.linspace(lam_grid_lower, lam_grid_upper, lam_grid_size)
            )
            n_fitted = exog.shape[1] * (H + 1) if partial_out_exog else 0
            if lam_selection == "gcv":
                ypy = jnp.sum(jnp.square(Ys_r * mask_s))
                lam, tune_trace = SmoothLocalProjection._tune_lambda(
                    lam_grid,
                    XTX_stacked,
                    XTy,
                    ypy,
                    Ps,
                    N,
                    n_fitted,
                )
            elif lam_selection == "cv":
                lam, cv_mse = SmoothLocalProjection._tune_lambda_cv(
                    lam_grid,
                    B,
                    Ps,
                    Ys,
                    shock,
                    exog,
                    mask_s,
                    N,
                    n_bands,
                    partial_out_exog,
                )
                # Full-sample edf of the penalized paths only; partialled-out
                # controls are deliberately excluded (unlike GCV's n_fitted).
                dfit = SmoothLocalProjection._comp_dfit(lam_grid, XTX_stacked, Ps, N)
                # Columns: [cv mse, edf].
                tune_trace = jnp.stack([cv_mse, dfit], axis=1)
        else:
            tune_trace = None
        lam_scaled = lam * N

        # Here I need to tune lambda
        design = XTX_stacked + lam_scaled * Ps
        L = blocked_cholesky(design)
        theta = block_solve(L, XTy.reshape((k, n, 1)))
        theta = block_solve(L, theta, lower=False).reshape((q, 1))
        theta_s = theta.reshape((k, n))

        if partial_out_exog:
            ys_hat = jnp.einsum("tsh,hk,ks->th", shock_r, B, theta_s)
        else:
            ys_hat = jnp.einsum("ts,hk,ks->th", shock_r, B, theta_s)
        us = (Ys_r - ys_hat) * mask_s

        # Select shock-major spline blocks for the covariance matrix,
        # while retaining basis-major ordering internally.
        shock_indices = (
            jnp.arange(n_shocks)[:, jnp.newaxis] + n * jnp.arange(k)[jnp.newaxis, :]
        ).reshape(-1)
        selector = jnp.eye(q)[shock_indices]

        # Compute W = bread^-1 selector.T.
        bread_vcov = XTX_stacked + 0.1 * lam_scaled * Ps
        bread_L = blocked_cholesky(bread_vcov)
        W = block_solve(bread_L, selector.T.reshape((k, n, n_shocks * k)), lower=True)
        W = block_solve(bread_L, W, lower=False)
        if partial_out_exog:
            g = jnp.einsum("th,tsh,hk,ksl->tl", us, shock_r, B, W)
        else:
            g = jnp.einsum("tk,ts,ksl->tl", us @ B, shock_r, W)

        lrv = comp_lrv(g[:, :], H, max_lags=H)

        coef = theta_s[:, :n_shocks]

        if partial_out_exog:
            irf_exog = Ys_params.T - jnp.einsum("ksh,hs->hk", shock_params, B @ coef)
        else:
            irf_exog = B @ theta_s[:, n_shocks:]

        shocks_partial = shock if partial_out_exog else None
        return shocks_partial, Ys, mask_s, us, coef, irf_exog, lrv, lam, tune_trace

    @staticmethod
    def _tune_lambda(
        lam_grid,
        XTX_stacked,
        XTy,
        ypy,
        Ps,
        N: int,
        n_fitted: int,
    ):
        k, _, n, _ = Ps.shape
        q = k * n
        # Here I need to tune lambda
        reference_lam = 10.0
        sl = XTX_stacked + reference_lam * Ps

        L = blocked_cholesky(sl)
        res = jnp.eye(q).reshape((k, n, q))
        Linv = block_solve(L, res).reshape((q, q))

        RPR = Linv @ fill(Ps) @ Linv.T
        s, U = jnp.linalg.eigh(RPR)
        s = jnp.maximum(s, 0.0)  # P is positive semidefinite
        # b is UT (R-T CTy), I can compute the right part cheaply
        RinvT_CT_y = block_solve(L, XTy.reshape((k, n, 1))).reshape((q, 1))
        b = (U.T @ RinvT_CT_y).flatten()
        # Apa is a diagonal matrix
        ApA = jnp.ones_like(s) - reference_lam * s

        def eval_f(lam):
            d = 1 / (1 + (N * lam - reference_lam) * s)
            bd = b * d
            rss = ypy - 2 * jnp.dot(b, bd) + jnp.dot(bd * ApA, bd)
            dfit_penalized = jnp.sum(ApA * d)
            # The criteria count the partialled-out controls ...
            dfit = dfit_penalized + n_fitted
            gcv = rss / (1 - dfit / N) ** 2
            aic = jnp.log(rss) + 2 * dfit / N
            # ... but the returned edf excludes them, matching the CV trace.
            return jnp.array([rss, gcv, aic, dfit_penalized])

        values = jax.vmap(eval_f)(lam_grid)
        argmin_gcv = jnp.argmin(values[:, 1])
        min_gcv = lam_grid[argmin_gcv]
        lam = min_gcv
        jax.debug.print(
            "Picking lambda {lam}, position {pos}.", lam=lam, pos=argmin_gcv
        )
        return lam, values

    @staticmethod
    def _tune_lambda_cv(
        lam_grid,
        B,
        Ps,
        Ys,
        shock,
        exog,
        mask_s,
        N: int,
        n_bands: int,
        partial_out_exog: bool,
    ):
        n_folds = 5
        k, _, n, _ = Ps.shape
        n_splines = B.shape[1]
        Th = jnp.sum(mask_s, axis=0)

        index = (jnp.cumsum(mask_s, axis=0) - 1) / (Th[jnp.newaxis, :] / n_folds)
        index = jnp.floor(index)

        def fold(_, ind: float):
            """
            This function uses a slightly tuned version of the Demmler-Reisch orthogonalization.
            It makes sure that I'm computing the out of sample Rss by slightly adjusting which y
            is used in the regression.
            """
            # Set up the masks
            m_train = jnp.where(index == ind, 0.0, mask_s)
            m_test = jnp.where(index != ind, 0.0, mask_s)
            # Partial out the regressors
            if partial_out_exog:
                Ys_r, shock_r, _, _, _ = partial_out(
                    Ys,
                    shock,
                    exog,
                    m_train,
                    leverage=False,
                    unmasked=True,
                )
            else:
                Ys_r, shock_r = Ys, jnp.concat([shock, exog], axis=1)
            n_shocks = shock_r.shape[1]

            Ys_test = Ys_r * m_test
            # Set up the main matrix
            q = n_shocks * n_splines

            XTX = SmoothLocalProjection._comp_XTX(
                shock_r, m_train, B, n_bands, partial_out_exog
            )
            XTX_test = SmoothLocalProjection._comp_XTX(
                shock_r, m_test, B, n_bands, partial_out_exog
            )
            if partial_out_exog:
                XTy = jnp.einsum("tih,hk,th->ki", shock_r, B, m_train * Ys_r).flatten()
                XTy_test = jnp.einsum(
                    "tih,hk,th->ki", shock_r, B, m_test * Ys_r
                ).flatten()
            else:
                XTy = jnp.einsum("ti,hk,th->ki", shock_r, B, m_train * Ys_r).flatten()
                XTy_test = jnp.einsum(
                    "ti,hk,th->ki", shock_r, B, m_test * Ys_r
                ).flatten()

            ypy = jnp.sum(jnp.square(Ys_test))

            reference_lam = 10.0
            sl = XTX + reference_lam * Ps
            L = blocked_cholesky(sl)
            res = jnp.eye(q).reshape((k, n, q))
            Linv = block_solve(L, res).reshape((q, q))

            RPR = Linv @ fill(Ps) @ Linv.T
            s, U = jnp.linalg.eigh(RPR)
            s = jnp.maximum(s, 0.0)
            Z = Linv.T @ U
            b = Z.T @ XTy
            b_test = Z.T @ XTy_test

            At_T_At = Z.T @ fill(XTX_test) @ Z

            def eval_f(lam):
                d = 1 / (1 + (N * (n_folds - 1) / n_folds * lam - reference_lam) * s)
                bd = b * d
                rss = ypy - 2 * b_test.T @ bd + bd.T @ At_T_At @ bd
                return rss

            return None, jax.vmap(eval_f)(lam_grid) / jnp.sum(m_test)

        _, mse = lax.scan(fold, None, jnp.arange(n_folds))
        mse = jnp.mean(mse, axis=0)

        lam_min = lam_grid[jnp.argmin(mse)]

        return lam_min, mse

    @staticmethod
    def _comp_dfit(lam_grid, XTX_stacked, Ps, N):
        """Effective dof tr((XᵀX + NλP)⁻¹ XᵀX) of the penalized fit, per λ.

        With R = chol(XᵀX + rP) and RPR = R⁻ᵀ P R⁻¹ = U diag(s) Uᵀ, the trace
        is Σ (1 − r s_i) / (1 + (Nλ − r) s_i). Same as GCV, without n_fitted.
        """
        k, _, n, _ = Ps.shape
        q = k * n
        ref_lambda = 1.0

        L = blocked_cholesky(XTX_stacked + ref_lambda * Ps)
        res = jnp.eye(q).reshape((k, n, q))
        Linv = block_solve(L, res).reshape((q, q))
        RTR = Linv @ fill(Ps) @ Linv.T

        s = jnp.maximum(jnp.linalg.eigvalsh(RTR), 0.0)
        ApA = jnp.ones_like(s) - ref_lambda * s
        d = 1.0 / (1.0 + (N * lam_grid[:, None] - ref_lambda) * s[None, :])
        return jnp.sum(ApA[None, :] * d, axis=1)


@dataclass
class SmoothLocalProjectionResult:
    """SLP results with shock columns.

    Coefficients have shape (n_splines, n_shocks); IRFs and standard errors
    have shape (H + 1, n_shocks). Covariance uses shock-major spline blocks.
    """

    model: SmoothLocalProjection
    knots: np.ndarray

    lam: float
    coef: np.ndarray
    vcov_nw: np.ndarray
    tune_trace: np.ndarray | None

    _Xs: np.ndarray | None
    _Ys: np.ndarray | None
    _mask: np.ndarray | None
    _us: np.ndarray | None
    irf_exog: np.ndarray | None = None

    @property
    def H(self):
        return self.model.H

    @cached_property
    def B(self):
        return self.model.B

    @cached_property
    def irf(self):
        return self.B @ self.coef

    @cached_property
    def se(self):
        B = self.model.B
        n_splines = B.shape[1]
        n_shocks = self.model.shock.shape[1]
        lib = jnp if self._engine == "jax" else np
        ses = []
        for i in range(n_shocks):
            shock_slice = slice(i * n_splines, (i + 1) * n_splines)
            ses.append(
                lib.sqrt(
                    lib.diag(B @ self.vcov_nw[shock_slice, shock_slice] @ B.transpose())
                )
            )
        return np.stack(ses, axis=1)
