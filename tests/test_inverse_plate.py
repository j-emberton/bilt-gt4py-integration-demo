"""Validate inversion, noisy estimation and prediction on independent data."""

import numpy as np
import pytest

from inverse_plate import PREDICTION_STEPS, estimate, held_out, observations, predict
from steel_plate_example import DX_M, DY_M, STEEL_DIFFUSIVITY_M2_PER_S, TIME_STEP_S


@pytest.mark.parametrize("alpha", [7e-6, 1.5e-5])
def test_recovers_unknown_material_from_independent_update(alpha: float) -> None:
    before = np.random.default_rng(7).uniform(20, 60, size=(5, 9))
    lap = sum(
        (np.roll(before, 1, axis=i) - 2 * before + np.roll(before, -1, axis=i)) / h**2
        for i, h in enumerate((DY_M, DX_M))
    )
    exact = before + TIME_STEP_S * alpha * lap
    fitted = estimate(before, exact)
    np.testing.assert_allclose(fitted.pointwise, alpha, rtol=1e-9)
    assert fitted.shared == pytest.approx(alpha, rel=1e-10)


def test_flat_cells_have_no_local_estimate() -> None:
    before = np.full((7, 9), 20.0)
    with pytest.raises(ValueError, match="unidentifiable"):
        estimate(before, before)
    before[0, 0] += 1.0
    fitted = estimate(before, predict(before, STEEL_DIFFUSIVITY_M2_PER_S))
    assert np.isnan(fitted.pointwise[3, 3])
    assert fitted.shared == pytest.approx(STEEL_DIFFUSIVITY_M2_PER_S)


def test_noisy_estimate_predicts_held_out_plate() -> None:
    before, exact, noisy = observations()
    clean = estimate(before, exact)
    fitted = estimate(before, noisy)
    assert clean.shared == pytest.approx(STEEL_DIFFUSIVITY_M2_PER_S, rel=1e-10)
    assert fitted.shared == pytest.approx(STEEL_DIFFUSIVITY_M2_PER_S, rel=0.005)
    start, target = held_out()
    predicted = predict(start, fitted.shared, steps=PREDICTION_STEPS)
    centre = tuple(n // 2 for n in before.shape)
    single = predict(start, fitted.pointwise[centre], steps=PREDICTION_STEPS)
    rmse_limit_c = 0.002
    assert np.sqrt(np.mean((predicted - target) ** 2)) < rmse_limit_c
    assert np.linalg.norm(predicted - target) < np.linalg.norm(single - target)


def test_rejects_bad_observations() -> None:
    with pytest.raises(ValueError, match="matching"):
        estimate(np.zeros((3, 4)), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="finite"):
        estimate(np.zeros((3, 4)), np.full((3, 4), np.nan))
