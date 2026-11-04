import numpy as np
import jax
from jax import numpy as jnp, scipy as jsp, Array, lax
from jaxtyping import Float


def bspline(p, knots, x):
    """B-Splines defined through the interior knots on unit interval.

    This function returns k B-Splines, where k is the size of the knots array.
    Note, that the knots must be equally spaced.

    The return matrix has dimension i x k, where i is the size of x
    and k the number of splines.
    """
    np.testing.assert_allclose(np.diff(knots), 1.0)
    k = knots.shape[0]
    # Add boundaries
    if p > 0:
        knots = np.concat(
            (
                np.arange(knots[0] - p, knots[0]),
                knots,
                np.arange(knots[-1] + 1, knots[-1] + p + 2),
            )
        )

    # Reshape
    knots = knots.reshape(-1, 1)
    x = x.reshape(1, -1)

    # Compute the 0th order bspline
    temp = np.roll(knots, -1)
    temp[-1] = knots[-1] + 1.0
    b = ((x >= knots) & (x < temp)).astype(float)

    # Compute the higher order bsplines
    for i in range(1, p + 1):
        x1 = (x - knots) / (np.roll(knots, -i) - knots) * b
        x2 = (
            (np.roll(knots, -(i + 1)) - x)
            / (np.roll(knots, -(i + 1)) - np.roll(knots, -1))
            * np.roll(b, -1, axis=0)
        )
        b = x1 + x2

    return b[p : (p + k), :].T


def demean(
    fe: list[np.ndarray],
    data: list[np.ndarray],
    maxiter: int = 10,
    norm: float = 1e-6,
    mask: np.ndarray = None,
):
    """Iteratively demean the provided data

    If a mask was provided, ignore masked elements during the mean computation step.
    """
    # Prep the arrays to compute the mean.
    sort_arr, g_id, g_pos, g_count, inv_map = [], [], [], [], []
    for f in fe:
        t_sort_arr = np.argsort(f)
        t_g_id, t_g_pos, t_g_count = np.unique(
            f[t_sort_arr], return_index=True, return_counts=True
        )
        if mask is not None:
            t_g_count = np.add.reduceat((~mask)[t_sort_arr], t_g_pos)
        _, t_inv_map = np.unique(f, return_inverse=True)
        sort_arr.append(t_sort_arr)
        g_id.append(t_g_id)
        g_pos.append(t_g_pos)
        g_count.append(t_g_count)
        inv_map.append(t_inv_map)

    iter_norm = 1e6
    iter = 0
    while iter_norm >= norm and iter < maxiter:
        iter_norm = 0.0
        iter += 1
        for j in range(len(fe)):
            for k in range(len(data)):
                temp = data[k]
                if mask is None:
                    temp_comp_mean = temp
                else:
                    if len(temp.shape) == 1:
                        temp_comp_mean = np.where(mask, 0.0, temp)
                    else:
                        temp_comp_mean = np.where(mask.reshape((-1, 1)), 0.0, temp)
                if len(temp.shape) == 1:
                    mean = (
                        np.add.reduceat(temp_comp_mean[sort_arr[j]], g_pos[j])
                        / g_count[j]
                    )
                    temp = temp - mean[inv_map[j]]
                    iter_norm = max(iter_norm, np.abs(mean).max())
                else:
                    for d in range(temp.shape[1]):
                        mean = (
                            np.add.reduceat(temp_comp_mean[sort_arr[j], d], g_pos[j])
                            / g_count[j]
                        )
                        temp[:, d] = temp[:, d] - mean[inv_map[j]]
                        iter_norm = max(iter_norm, np.abs(mean).max())
                data[k] = temp
        if len(fe) == 1:
            break

    print(f"Exited demeaning after {iter} iterations with norm {iter_norm}.")
    return data


def comp_lrv(Xu: Float[Array, "T k"], lags: int, max_lags: int) -> Float[Array, "k k"]:
    weights = jnp.arange(1, max_lags + 1) / (lags + 1)
    weights = jnp.maximum(1 - weights, 0)

    def accumulate(carry, weight):
        shifted, weighted = carry

        # Advance one time step, zero-padding instead of wrapping.
        shifted = jnp.roll(shifted, -1, axis=0).at[-1, :].set(0.0)
        return (shifted, weighted + weight * shifted), None

    (_, weighted), _ = lax.scan(
        accumulate,
        (Xu, 0.5 * Xu),
        weights,
    )

    cross = jnp.einsum("ti, tj -> ij", Xu, weighted)
    lrv = cross + cross.T
    return lrv


def build_stacked(
    endog: Float[Array, " T"],
    mask: Float[Array, " T"],
    H: int,
    mask_type: str = "both",
) -> tuple[Float[Array, "T H+1"], Float[Array, "T H+1"]]:
    """JAX equivalent of build_stacked_np; mask uses 1=include, 0=omit."""

    T = len(endog)
    ys_ind = jnp.arange(T)[:, jnp.newaxis] + jnp.arange(H + 1)[jnp.newaxis, :]
    ys_ind = jnp.where(ys_ind >= T, ys_ind - T, ys_ind)
    Ys = endog[ys_ind]

    if mask_type == "x":
        ms = jnp.repeat(mask[:, jnp.newaxis], H + 1, axis=1)
    elif mask_type == "y":
        ms = jnp.ones((T, H + 1), dtype=mask.dtype)
    else:
        ms = mask[ys_ind]
    ms = ms.at[T - jnp.arange(1, H + 1), jnp.arange(1, H + 1)].set(0)
    mask_s = (jnp.cumsum(ms, axis=1) == jnp.arange(1, H + 2)[jnp.newaxis, :]).astype(
        mask.dtype
    )
    if mask_type == "y":
        mask_s = mask_s * mask[ys_ind]
    return Ys, mask_s


def prepare_data(
    endog: Float[Array, " T"],
    shock: Float[Array, "T s"],
    exog: Float[Array, "T k"] | None,
    mask: Float[Array, " T"] | None,
    H: int,
    n_lags_outcome: int,
    mask_type: str = "both",
):
    # Add the lags to the outcomes
    if n_lags_outcome >= 1:
        ind = (
            jnp.arange(len(endog))[:, None] - jnp.arange(1, n_lags_outcome + 1)[None, :]
        )
        lags = endog[ind]
        if exog is None:
            exog = lags
        else:
            exog = jnp.concat([lags, exog], axis=1)
    Y = endog[n_lags_outcome:]
    shock = shock[n_lags_outcome:, :]
    if exog is not None:
        exog = exog[n_lags_outcome:, :]
    if mask is not None:
        mask = mask[n_lags_outcome:]

    if mask is None:
        mask = jnp.ones(len(Y))

    # Build the stacked arrays
    Ys, mask_s = build_stacked(Y, mask, H, mask_type)
    return Y, Ys, shock, exog, mask_s


def partial_out(
    Ys: Float[Array, "T H+1"],
    shock: Float[Array, "T s"],
    exog: Float[Array, "T k"],
    mask_s: Float[Array, "T H+1"],
    leverage: bool,
    unmasked: bool = False,
):
    # Partial out the regressors
    XpX = jnp.einsum("ti,tj,th->ijh", exog, exog, mask_s)
    XpX_inv = jax.vmap(invert_jax, in_axes=-1, out_axes=-1)(XpX)
    if leverage:
        X_leverage = jnp.einsum("ti,ijh,tj->th", exog, XpX_inv, exog) * mask_s
    else:
        X_leverage = None

    Ys_params = jnp.einsum("jkh, qk, qh -> jh", XpX_inv, exog, mask_s * Ys)
    Ys_partial = exog @ Ys_params
    Ys_r = Ys - Ys_partial

    shock_params = jnp.einsum("jkh, qk, qh, qs -> jsh", XpX_inv, exog, mask_s, shock)
    shock_partial = jnp.einsum("tj, jsh -> tsh", exog, shock_params)
    shock_r = shock[..., jnp.newaxis] - shock_partial

    if not unmasked:
        Ys_r = Ys_r * mask_s
        shock_r = shock_r * mask_s[:, jnp.newaxis, :]

    return Ys_r, shock_r, X_leverage, Ys_params, shock_params


def invert_jax(X):
    U = jsp.linalg.cholesky(X)
    U_inv = jsp.linalg.solve_triangular(U, jnp.eye(X.shape[0]))
    return U_inv @ U_inv.T
