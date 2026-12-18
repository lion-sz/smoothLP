"""SLP estimation, GCV/CV, and equivalent public fitting paths.

The reference shares only the public spline basis with production. Joint
estimation is referenced by promoting controls to penalized shocks.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from smoothlp.slp import SmoothLocalProjection
from tests.slp_reference import (
    assert_estimate_matches,
    fit_reference,
    hac_meat,
    simulated_data,
    stacked_reference,
)


HORIZONS = [4]
SHOCK_COUNTS = [1, 3]
CONTROL_COUNTS = [0, 2]
POLYNOMIAL_ORDERS = [2, 3]
FIXED_LAMBDAS = [10.0]
GRID_SIZE = 11


@pytest.mark.parametrize("partial_out", [True, False])
@pytest.mark.parametrize("n_lags", [0, 2])
@pytest.mark.parametrize("lam", [10.0, "gcv", "cv"])
def test_impact_penalty_matches_dense_reference(partial_out, n_lags, lam):
    y, shocks, controls, _ = simulated_data(T=80, n_shocks=2, n_controls=2)
    model = SmoothLocalProjection(y, shocks, controls, H=4, n_lags_outcome=n_lags)
    weight = 2.0
    actual = model.fit(
        lam, zero_penalty=weight, partial_out=partial_out, lam_grid_size=GRID_SIZE
    )
    # All outcome lags are controls. Only the original shocks are anchored.
    offset = 0
    lagged = (
        np.column_stack(
            [y[n_lags - lag : len(y) - lag] for lag in range(1, n_lags + 1)]
        )
        if n_lags
        else np.empty((len(y), 0))
    )
    reference_shocks = shocks[n_lags:]
    reference_controls = np.column_stack((lagged, controls[n_lags:]))
    if not partial_out:
        reference_shocks = np.column_stack((reference_shocks, reference_controls))
        reference_controls = np.empty((len(reference_shocks), 0))
    design = stacked_reference(
        y[n_lags:], reference_shocks, reference_controls, model.B, model.n_diff
    )
    selector = np.zeros(reference_shocks.shape[1])
    selector[offset : offset + 2] = 1
    design.P += weight * np.kron(np.diag(selector), np.outer(model.B[0], model.B[0]))
    reference = fit_reference(design, float(actual.lam))
    k = model.B.shape[1]
    block = slice(offset * k, (offset + 2) * k)
    expected = SimpleNamespace(
        coef=reference.coef[:, offset : offset + 2],
        irf=reference.irf[:, offset : offset + 2],
        se=reference.se[:, offset : offset + 2],
        vcov_nw=reference.vcov_nw[block, block],
    )
    assert_estimate_matches(actual, expected)
    if lam == "gcv":
        grid = 10 ** np.linspace(-3, 3, GRID_SIZE)
        scores = []
        for value in grid:
            fit = fit_reference(design, value)
            coef = fit.coef.T.ravel()
            rss = np.sum((design.Y - design.X @ coef) ** 2)
            df = (
                np.trace(
                    np.linalg.solve(
                        design.gram + value * design.n * design.P, design.gram
                    )
                )
                + design.n_controls
            )
            scores.append(rss / (1 - df / design.n) ** 2)
        assert_allclose(actual.tune_trace[:, 1], scores, rtol=1e-6)
        assert_allclose(actual.lam, grid[np.argmin(scores)])


def test_strong_impact_penalty_anchors_response():
    y, shocks, controls, _ = simulated_data(n_shocks=1, n_controls=0)
    model = SmoothLocalProjection(y, shocks, controls, H=4, n_lags_outcome=0)
    ordinary = model.fit(10.0)
    anchored = model.fit(10.0, zero_penalty=1000.0)
    assert abs(anchored.irf[0, 0]) < 0.001 * abs(ordinary.irf[0, 0])


def _select_shocks(result, n_shocks):
    """Select original shocks, including all their cross-covariance blocks."""
    n_coef = result.coef.shape[0] * n_shocks
    return SimpleNamespace(
        coef=result.coef[:, :n_shocks],
        irf=result.irf[:, :n_shocks],
        se=result.se[:, :n_shocks],
        vcov_nw=result.vcov_nw[:n_coef, :n_coef],
    )


def _reference_inputs(shocks, controls, partial_out):
    if partial_out:
        return shocks, controls
    return np.column_stack((shocks, controls)), np.empty((len(shocks), 0))


@pytest.mark.parametrize("H", HORIZONS)
@pytest.mark.parametrize("n_shocks", SHOCK_COUNTS)
@pytest.mark.parametrize("n_controls", CONTROL_COUNTS)
@pytest.mark.parametrize("target_poly_order", POLYNOMIAL_ORDERS)
@pytest.mark.parametrize("masked", [False, True], ids=["complete", "gaps"])
@pytest.mark.parametrize("partial_out", [True, False], ids=["partial", "joint"])
@pytest.mark.parametrize("lam", FIXED_LAMBDAS)
def test_fixed_lambda_matches_reference(
    H, n_shocks, n_controls, target_poly_order, masked, partial_out, lam
):
    y, shocks, controls, mask = simulated_data(
        T=320 if H == 100 else 80,
        n_shocks=n_shocks,
        n_controls=n_controls,
        masked=masked,
    )
    # Exercise the public 1D single-shock input while the reference stays 2D.
    model = SmoothLocalProjection(
        y,
        shocks[:, 0] if n_shocks == 1 else shocks,
        controls,
        H=H,
        target_poly_order=target_poly_order,
        n_lags_outcome=0,
        mask=mask,
    )
    reference_shocks, reference_controls = _reference_inputs(
        shocks, controls, partial_out
    )
    design = stacked_reference(
        y, reference_shocks, reference_controls, model.B, model.n_diff, mask
    )
    reference = _select_shocks(fit_reference(design, lam), n_shocks)
    result = model.fit(lam, partial_out=partial_out)
    assert_estimate_matches(result, reference)
    assert_allclose(result.lam, lam, rtol=0, atol=0)
    assert result.tune_trace is None


def _full_design_gcv_reference(y, shocks, controls, B, n_diff, mask):
    """Dense fits with explicit, unpenalized horizon-specific controls.

    Compute every tuning statistic and derive the selected fit's covariance
    with nuisance coefficients retained. No production estimation helpers.
    """
    T, n_shocks = shocks.shape
    horizons, n_splines = B.shape
    included = np.ones(T, dtype=bool) if mask is None else ~mask
    rows, outcomes, dates = [], [], []
    for t in range(T):
        for h in range(min(horizons, T - t)):
            if not included[t : t + h + 1].all():
                continue
            rows.append(
                np.concatenate(
                    (
                        np.kron(shocks[t], B[h]),
                        np.kron(np.eye(horizons)[h], controls[t]),
                    )
                )
            )
            outcomes.append(y[t + h])
            dates.append(t)
    X, Y = np.array(rows), np.array(outcomes)
    n_spline_coef = n_splines * n_shocks
    # Positive penalties identify the overcomplete spline representation.
    assert np.linalg.matrix_rank(X[:, :n_spline_coef]) < n_spline_coef
    D = np.diff(np.eye(n_splines), n=n_diff, axis=0)
    P = np.zeros((X.shape[1], X.shape[1]))
    P[:n_spline_coef, :n_spline_coef] = np.kron(np.eye(n_shocks), D.T @ D)
    XX, XY = X.T @ X, X.T @ Y
    # Effective version of production's default grid 10**linspace(-3, 3, size).
    grid = len(Y) * 10 ** np.linspace(-3, 3, GRID_SIZE)
    trace, coefs = [], []
    for lam in grid:
        A = XX + lam * P
        coef = np.linalg.solve(A, XY)
        rss = np.sum((Y - X @ coef) ** 2)
        df = np.trace(np.linalg.solve(A, XX))
        trace.append(
            [rss, rss / (1 - df / len(Y)) ** 2, np.log(rss) + 2 * df / len(Y), df]
        )
        coefs.append(coef)
    trace = np.array(trace)
    selected = np.argmin(trace[:, 1])
    coef, lam = coefs[selected], grid[selected]
    scores = np.zeros((T, X.shape[1]))
    np.add.at(scores, dates, X * (Y - X @ coef)[:, None])
    bread = np.linalg.solve(XX + 0.1 * lam * P, np.eye(X.shape[1]))
    covariance = bread @ hac_meat(scores, horizons - 1) @ bread.T
    return SimpleNamespace(
        lam=lam / len(Y),  # effective grid penalty -> R units (production reports lam)
        tune_trace=trace,
        coef=coef[:n_spline_coef].reshape(n_shocks, n_splines).T,
        vcov_nw=covariance[:n_spline_coef, :n_spline_coef],
    )


@pytest.mark.parametrize("H", [4])
@pytest.mark.parametrize("n_shocks", [3])
@pytest.mark.parametrize("n_controls", [2])
@pytest.mark.parametrize("target_poly_order", [3])
@pytest.mark.parametrize("masked", [False, True], ids=["complete", "gaps"])
@pytest.mark.parametrize("partial_out", [True, False], ids=["partial", "joint"])
def test_gcv_matches_full_design(
    H, n_shocks, n_controls, target_poly_order, masked, partial_out
):
    y, shocks, controls, mask = simulated_data(
        T=80,
        n_shocks=n_shocks,
        n_controls=n_controls,
        seed=71,
        masked=masked,
    )
    model = SmoothLocalProjection(
        y,
        shocks,
        controls,
        H,
        target_poly_order=target_poly_order,
        n_lags_outcome=0,
        mask=mask,
    )
    result = model.fit("gcv", lam_grid_size=GRID_SIZE, partial_out=partial_out)
    reference_shocks, reference_controls = _reference_inputs(
        shocks, controls, partial_out
    )
    full = _full_design_gcv_reference(
        y, reference_shocks, reference_controls, model.B, model.n_diff, mask
    )
    assert result.tune_trace.shape == (GRID_SIZE, 4)
    assert np.isfinite(result.tune_trace).all()
    assert_allclose(result.tune_trace, full.tune_trace, rtol=1e-6, atol=1e-6)
    assert_allclose(result.lam, full.lam, rtol=1e-12)
    assert_allclose(result.coef, full.coef[:, :n_shocks], rtol=1e-6, atol=1e-7)
    reference = fit_reference(
        stacked_reference(
            y, reference_shocks, reference_controls, model.B, model.n_diff, mask
        ),
        full.lam,
    )
    assert_allclose(reference.vcov_nw, full.vcov_nw, rtol=1e-6, atol=1e-8)
    assert_estimate_matches(result, _select_shocks(reference, n_shocks))


@pytest.mark.parametrize("H", HORIZONS)
@pytest.mark.parametrize("n_shocks", SHOCK_COUNTS)
@pytest.mark.parametrize("n_controls", CONTROL_COUNTS)
@pytest.mark.parametrize("target_poly_order", POLYNOMIAL_ORDERS)
@pytest.mark.parametrize("masked", [False, True], ids=["complete", "gaps"])
@pytest.mark.parametrize("lam", [10, "gcv", "cv"])
def test_joint_matches_promoted_shocks(
    H, n_shocks, n_controls, target_poly_order, masked, lam
):
    y, shocks, controls, mask = simulated_data(
        T=320 if H == 100 else 80,
        n_shocks=n_shocks,
        n_controls=n_controls,
        masked=masked,
    )
    options = dict(
        H=H, target_poly_order=target_poly_order, mask=mask, n_lags_outcome=0
    )
    joint = SmoothLocalProjection(y, shocks, controls, **options).fit(
        lam,
        partial_out=False,
        lam_grid_size=GRID_SIZE,
    )
    promoted = SmoothLocalProjection(
        y,
        np.column_stack((shocks, controls)),
        np.empty((len(y), 0)),
        **options,
    ).fit(lam, partial_out=True, lam_grid_size=GRID_SIZE)
    assert_estimate_matches(joint, _select_shocks(promoted, n_shocks))
    assert_allclose(joint.lam, promoted.lam, rtol=1e-12, atol=0)
    # These fits have the same complete penalized design and residuals.
    for name in ("_mask", "_Ys", "_us"):
        actual, expected = (
            np.asarray(getattr(joint, name)),
            np.asarray(getattr(promoted, name)),
        )
        assert actual.shape == expected.shape, name
        assert_allclose(
            actual, expected, rtol=1e-6, atol=1e-8, equal_nan=False, err_msg=name
        )
    if lam in ("gcv", "cv"):
        expected_shape = (GRID_SIZE, 4) if lam == "gcv" else (GRID_SIZE, 2)
        assert joint.tune_trace.shape == promoted.tune_trace.shape == expected_shape
        assert np.isfinite(joint.tune_trace).all()
        assert np.isfinite(promoted.tune_trace).all()
        assert_allclose(joint.tune_trace, promoted.tune_trace, rtol=1e-6, atol=1e-6)
    else:
        assert joint.tune_trace is promoted.tune_trace is None


def _full_design_cv_reference(y, shocks, controls, B, n_diff, mask):
    """Five chronological folds per horizon, with dense training-only fits.

    Assign zero-based valid-observation ranks to five equal-width intervals.
    Every valid row is held out exactly once. Nuisance controls are explicit
    horizon-specific regressors, so their coefficients use only training rows.
    """
    T, n_shocks = shocks.shape
    horizons, n_splines = B.shape
    included = np.ones(T, dtype=bool) if mask is None else ~mask
    rows, outcomes, folds = [], [], []
    for h in range(horizons):
        times = [t for t in range(T - h) if included[t : t + h + 1].all()]
        assert len(times) >= 5
        for rank, t in enumerate(times):
            rows.append(
                np.concatenate(
                    (
                        np.kron(shocks[t], B[h]),
                        np.kron(np.eye(horizons)[h], controls[t]),
                    )
                )
            )
            outcomes.append(y[t + h])
            folds.append(rank * 5 // len(times))
    X, Y, folds = np.array(rows), np.array(outcomes), np.array(folds)
    assert np.all((folds >= 0) & (folds < 5))
    n_spline_coef = n_splines * n_shocks
    D = np.diff(np.eye(n_splines), n=n_diff, axis=0)
    P = np.zeros((X.shape[1], X.shape[1]))
    P[:n_spline_coef, :n_spline_coef] = np.kron(np.eye(n_shocks), D.T @ D)
    # Effective version of production's default grid 10**linspace(-3, 3, size).
    grid = len(Y) * 10 ** np.linspace(-3, 3, GRID_SIZE)
    fold_mse = []
    held_out_count = np.zeros(len(Y), dtype=int)
    for fold in range(5):
        test = folds == fold
        train = ~test
        assert test.any()
        held_out_count += test
        X_train, Y_train = X[train], Y[train]
        XX, XY = X_train.T @ X_train, X_train.T @ Y_train
        errors = []
        for lam in grid:
            coef = np.linalg.solve(XX + 0.8 * lam * P, XY)
            errors.append(np.mean((Y[test] - X[test] @ coef) ** 2))
        fold_mse.append(errors)
    assert np.all(held_out_count == 1)
    # Match the estimator's convention: equal weight per fold, not per row.
    mse = np.mean(fold_mse, axis=0)
    # Full-sample edf, excluding the unpenalized nuisance controls.
    XX = X.T @ X
    n_controls = X.shape[1] - n_spline_coef
    edf = [np.trace(np.linalg.solve(XX + lam * P, XX)) - n_controls for lam in grid]
    trace = np.column_stack((mse, edf))
    # Convert the effective grid penalty to R units (production reports lam).
    return SimpleNamespace(lam=grid[np.argmin(mse)] / len(Y), tune_trace=trace)


@pytest.mark.parametrize("H", [4])
@pytest.mark.parametrize("n_shocks", [3])
@pytest.mark.parametrize("n_controls", [2])
@pytest.mark.parametrize("target_poly_order", [3])
@pytest.mark.parametrize("masked", [False, True], ids=["complete", "gaps"])
@pytest.mark.parametrize("partial_out", [True, False], ids=["partial", "joint"])
def test_cv_matches_full_design(
    H, n_shocks, n_controls, target_poly_order, masked, partial_out
):
    y, shocks, controls, mask = simulated_data(
        T=80,
        n_shocks=n_shocks,
        n_controls=n_controls,
        seed=217,
        masked=masked,
    )
    model = SmoothLocalProjection(
        y,
        shocks,
        controls,
        H,
        target_poly_order=target_poly_order,
        n_lags_outcome=0,
        mask=mask,
    )
    result = model.fit("cv", lam_grid_size=GRID_SIZE, partial_out=partial_out)
    reference_shocks, reference_controls = _reference_inputs(
        shocks, controls, partial_out
    )
    full = _full_design_cv_reference(
        y,
        reference_shocks,
        reference_controls,
        model.B,
        model.n_diff,
        mask,
    )
    assert result.tune_trace.shape == (GRID_SIZE, 2)
    assert np.isfinite(result.tune_trace).all()
    assert_allclose(result.tune_trace, full.tune_trace, rtol=1e-6, atol=1e-6)
    assert_allclose(result.lam, full.lam, rtol=1e-12)
    reference = fit_reference(
        stacked_reference(
            y,
            reference_shocks,
            reference_controls,
            model.B,
            model.n_diff,
            mask,
        ),
        full.lam,
    )
    assert_estimate_matches(result, _select_shocks(reference, n_shocks))


@pytest.mark.parametrize("n_lags", [0, 1, 3])
@pytest.mark.parametrize("partial_out", [True, False])
@pytest.mark.parametrize("lam", [10.0])
@pytest.mark.parametrize("masked", [False])
def test_prepared_outcome_lags(n_lags, partial_out, lam, masked):
    y, shocks, _, mask = simulated_data(T=80, n_shocks=2, n_controls=0, masked=masked)
    model = SmoothLocalProjection(
        y, shocks, None, H=4, n_lags_outcome=n_lags, mask=mask
    )
    actual = model.fit(lam, partial_out=partial_out, lam_grid_size=GRID_SIZE)

    # Build the same design explicitly, with all outcome lags as controls.
    lags = (
        np.column_stack(
            [y[n_lags - lag : len(y) - lag] for lag in range(1, n_lags + 1)]
        )
        if n_lags
        else np.empty((len(y), 0))
    )
    reference_shocks = shocks[n_lags:]
    controls = lags
    if not partial_out:
        reference_shocks = np.column_stack((reference_shocks, controls))
        controls = np.empty((len(reference_shocks), 0))
    reference_model = SmoothLocalProjection(
        y[n_lags:],
        reference_shocks,
        controls,
        H=4,
        n_lags_outcome=0,
        mask=None if mask is None else mask[n_lags:],
    )
    expected = reference_model.fit(lam, partial_out=True, lam_grid_size=GRID_SIZE)
    offset = 0
    n_splines = model.B.shape[1]
    block = slice(offset * n_splines, (offset + 2) * n_splines)
    selected = SimpleNamespace(
        coef=expected.coef[:, offset : offset + 2],
        irf=expected.irf[:, offset : offset + 2],
        se=expected.se[:, offset : offset + 2],
        vcov_nw=expected.vcov_nw[block, block],
    )
    assert_estimate_matches(actual, selected)
    assert_allclose(actual.lam, expected.lam)
    if isinstance(lam, str):
        assert_allclose(actual.tune_trace, expected.tune_trace, rtol=1e-6, atol=1e-6)


def test_recovers_exogenous_irfs_with_minimal_noise():
    rng = np.random.default_rng(321)
    H = 5
    T = 2400
    shocks = np.zeros((T, 1))
    controls = np.zeros((T, 2))
    # Isolated impulses avoid future innovations obscuring the known paths.
    for t in range(10, T - H, 20):
        shocks[t] = rng.normal()
        controls[t] = rng.normal(size=2)
    # Correlation makes the partialling-out correction consequential.
    shocks[:, 0] += controls @ np.array([0.6, -0.4])
    shock_irf = np.full(H + 1, 0.2)
    exog_irf = np.column_stack(
        (
            np.exp(-np.arange(H + 1) / 2),
            -0.5 + 0.08 * np.arange(H + 1),
        )
    )
    y = np.convolve(shocks[:, 0], shock_irf)[:T]
    for j in range(2):
        y += np.convolve(controls[:, j], exog_irf[:, j])[:T]
    y += rng.normal(scale=1e-5, size=T)

    result = SmoothLocalProjection(y, shocks, controls, H=H, n_lags_outcome=0).fit(
        lam=10.0
    )
    assert_allclose(result.irf, shock_irf[:, None], atol=1e-4, rtol=0)
    assert_allclose(result.irf_exog, exog_irf, atol=1e-4, rtol=0)
