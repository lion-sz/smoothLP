from dataclasses import dataclass
from functools import partial

import jax
import numpy as np
from jax import numpy as jnp, Array
from jax.lax import linalg as lla
from jaxtyping import Float

from smoothlp.utils import comp_lrv, prepare_data
from smoothlp.models import AbstractLocalProjection, AbstractLocalProjectionResult


@dataclass(init=False)
class LocalProjection(AbstractLocalProjection):
    """Local Projection

    Run the standard local projection from Jorda 2006.

    This method follows the R package `lpirfs`
    and both coefficients and standard errors in the basic one outcome,
    one shock case are tested against it.

    A not on standard errors:

    `lpirfs` computes either non-robust `HC0` or Newey-West standard errors,
    this package deviates and provides `HC3` standard errors by default
    (though `HC0`-`HC3` and NW are implemented).

    When computing the Newey-West estimator, for horizon `h` I use `h+1` lags.
    In this I follow the `lpirfs` package.
    I however apply the small sample correction, following `statsmodels`
    instead of `lpirfs`.
    """

    def fit(self, vcov="HC3") -> "LocalProjectionResult":
        """Fit the local projection and return a :class:`LocalProjectionResult`

        All engines return only shock coefficients and their covariance block.

        Args:
            vcov (str): The variance-covariance estimator.
                Must be one of `non-robust`, `HC1`, `HC3` (default), or `HAC`.
        """
        assert vcov in ("non-robust", "HC1", "HC3", "HAC"), (
            f"vcov '{vcov}' not recognised."
        )

        inclusion_mask = None if self.mask is None else (~self.mask).astype(float)
        exog_irf, coef, vcov_vals = self._estimation(
            self.endog,
            self.shock,
            self.exog,
            self.H,
            self.n_lags_outcome,
            vcov,
            self.diff,
            inclusion_mask,
            self.mask_type,
        )

        return LocalProjectionResult(self, coef, exog_irf, vcov_vals, vcov)

    @staticmethod
    @partial(jax.jit, static_argnames=["H", "n_lags_outcome", "vcov_type", "mask_type"])
    def _estimation(
        Y: Float[Array, " T"],
        shock: Float[Array, "T s"],
        exog: Float[Array, "T k"],
        H: int,
        n_lags_outcome: int,
        vcov_type: str,
        diff: np.ndarray | None,
        mask: Float[Array, " T"] | None,
        mask_type: str = "both",
    ):
        assert Y.shape[0] == shock.shape[0], "Shapes do not line up"
        assert exog is None or Y.shape[0] == exog.shape[0], "Shapes do not line up"
        assert n_lags_outcome >= 0, "Outcome lags must be nonnegative."

        Y, Ys, shock, exog, mask_s = prepare_data(
            Y, shock, exog, mask, H, n_lags_outcome, mask_type
        )
        s = shock.shape[1]
        k = exog.shape[1] if exog is not None else 0

        if diff is not None:
            Ys = Ys - diff[n_lags_outcome:, None]

        if exog is not None:
            X = jnp.concat([shock, exog], axis=1)
        else:
            X = shock

        def inner(h: int, y: Float[Array, " T"], mask: Float[Array, " T"]):
            XTX = (X * mask[:, None]).T @ X
            L = lla.cholesky(XTX, symmetrize_input=False)
            XTy = X.T @ (mask * y)[:, None]
            beta = lla.triangular_solve(L, XTy, left_side=True, lower=True)
            beta = lla.triangular_solve(
                L, beta, left_side=True, lower=True, transpose_a=True
            )
            resid = (y - (X @ beta).flatten()) * mask

            R = np.eye(s, s + k)
            W = lla.triangular_solve(L, R.T, left_side=True, lower=True)
            WT = lla.triangular_solve(
                L, W, left_side=True, lower=True, transpose_a=True
            )
            G = X @ WT

            vcov = None
            Th = jnp.sum(mask)
            scale = Th / (Th - k - s)
            if vcov_type == "non-robust":
                sig_sqr = jnp.sum(jnp.square(resid), axis=0) / (Th - k - s)
                vcov = sig_sqr * (R @ WT).T
            elif vcov_type == "HC1":
                sigma_sqr = jnp.square(resid)
                vcov = scale * (G * (sigma_sqr * mask)[:, None]).T @ G
            elif vcov_type == "HC3":
                # Note that leverage h_i = x_i (X^TX)^-1 x_i^T =x_i (LL^T)^-1 x_i^T
                # Let z_i = L^-1 x_i, I can recover z_i with one triangular solve.
                # Then getting the dot product along axis 0.
                Z = lla.triangular_solve(L, X.T, left_side=True, lower=True)
                h = jnp.sum(jnp.square(Z), axis=0)
                u_star = jnp.square(resid / (1 - h))
                vcov = (G * (u_star * mask)[:, None]).T @ G
            elif vcov_type == "HAC":
                Xu = G * resid[:, None]
                vcov = scale * comp_lrv(Xu, h + 1, H + 1)

            return beta.flatten(), vcov

        h = jnp.arange(H + 1)
        beta, vcov = jax.vmap(inner, in_axes=(0, 1, 1), out_axes=(0, 0))(h, Ys, mask_s)
        coef = beta[:, :s]
        if n_lags_outcome >= 1:
            irf_y = beta[:, s]
        else:
            irf_y = None
        return irf_y, coef, vcov


@dataclass
class LocalProjectionResult(AbstractLocalProjectionResult):
    def __init__(
        self,
        model: AbstractLocalProjection,
        coef: np.ndarray,
        exog_irf: np.ndarray | None,
        vcov: np.ndarray | None,
        vcov_type: str | None,
    ):
        self.model = model
        self.coef = coef
        self.exog_irf = exog_irf
        self.vcov = vcov
        self.vcov_type = vcov_type
