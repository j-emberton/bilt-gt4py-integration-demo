"""Recover one material diffusivity from two temperature images using the forward HeatPlate equations."""

from dataclasses import dataclass

import numpy as np
from bilt import QuantityTensor, evaluation_batch, tensor
from bilt.units import absolute_celsius, kelvin, meter, second

from gt4py_adapter import x, y
from steel_plate_example import (
    AMBIENT_TEMPERATURE_C,
    DX_M,
    DY_M,
    GRID_POINTS,
    STEEL_DIFFUSIVITY_M2_PER_S,
    TIME_STEP_S,
    HeatPlate,
    initial_temperature,
    plate_at,
    plate_implementation,
)

FIELD_RANK = 2
NOISE_C = 0.01
PREDICTION_STEPS = 40


@dataclass(frozen=True)
class Estimate:
    """Pointwise and least-squares diffusivities in m²/s."""

    pointwise: np.ndarray
    shared: float


def estimate(before: np.ndarray, observed: np.ndarray) -> Estimate:
    """Fit one Euler step from equally spaced (y, x) readings in °C, treating the initial field as exact."""
    if before.ndim != FIELD_RANK or before.shape != observed.shape or not before.size:
        msg = "Expected matching nonempty two-dimensional temperature images."
        raise ValueError(msg)
    if not np.isfinite(before).all() or not np.isfinite(observed).all():
        msg = "Temperature images must contain only finite readings."
        raise ValueError(msg)

    # Supply the next temperature instead of diffusivity. Bilt plans the inverse route.
    plate = HeatPlate(
        temperature=tensor(before, over=(y, x), unit=absolute_celsius),
        next_temperature=tensor(observed, over=(y, x), unit=absolute_celsius),
        ambient_temperature=AMBIENT_TEMPERATURE_C * absolute_celsius,
        dx=DX_M * meter,
        dy=DY_M * meter,
        time_step=TIME_STEP_S * second,
    )
    with plate_implementation:
        lap = plate.laplacian.convert_to(kelvin / meter**2).values
        rate = plate.temperature_rate.convert_to(kelvin / second).values
        if not np.any(lap):
            msg = "Diffusivity is unidentifiable from a uniform temperature field."
            raise ValueError(msg)
        # Flat cells give 0/0 or noise/0. They contribute zero weight to the shared fit.
        with np.errstate(divide="ignore", invalid="ignore"):
            local = plate.thermal_diffusivity
        if not isinstance(local, QuantityTensor):
            msg = "Expected a diffusivity field from the pointwise inverse."
            raise TypeError(msg)
        values = local.convert_to(meter**2 / second).values
    shared = float(np.sum(lap * rate) / np.sum(lap**2))
    return Estimate(np.where(lap == 0, np.nan, values), shared)


def predict(before: np.ndarray, diffusivity: float, *, steps: int = 1) -> np.ndarray:
    """Run the same forward model with the specified diffusivity in m²/s."""
    temperature = before
    with evaluation_batch(), plate_implementation:
        for _ in range(steps):
            plate = plate_at(temperature, diffusivity=diffusivity)
            temperature = plate.next_temperature.convert_to(absolute_celsius).values
    return temperature


def observations() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the initial field, exact next field and one reproducible noisy observation."""
    before = initial_temperature()
    exact = predict(before, STEEL_DIFFUSIVITY_M2_PER_S)
    return before, exact, exact + np.random.default_rng(42).normal(0, NOISE_C, exact.shape)


def held_out() -> tuple[np.ndarray, np.ndarray]:
    """Generate a different two-spot experiment with an independent periodic NumPy stencil."""
    row, col = np.indices((GRID_POINTS, GRID_POINTS))
    before = (
        AMBIENT_TEMPERATURE_C
        + 35 * np.exp(-((row - 24) ** 2 + (col - 30) ** 2) / 60)
        + 18 * np.exp(-((row - 54) ** 2 + (col - 50) ** 2) / 120)
    )
    reference = before.copy()
    for _ in range(PREDICTION_STEPS):
        lap = sum(
            (np.roll(reference, 1, axis=i) - 2 * reference + np.roll(reference, -1, axis=i)) / spacing**2
            for i, spacing in enumerate((DY_M, DX_M))
        )
        reference += TIME_STEP_S * STEEL_DIFFUSIVITY_M2_PER_S * lap
    return before, reference


def main() -> None:
    """Compare local inversion and whole-plate calibration, then predict unseen data."""
    before, exact, noisy = observations()
    clean = estimate(before, exact)
    fitted = estimate(before, noisy)
    centre = GRID_POINTS // 2
    np.testing.assert_allclose(clean.shared, STEEL_DIFFUSIVITY_M2_PER_S, rtol=1e-10)
    print("Diffusivity (m²/s)    Centre cell    Whole field")  # noqa: T201
    for label, result in (("Exact", clean), ("Noisy", fitted)):
        print(f"{label:<21} {result.pointwise[centre, centre]:.7e}  {result.shared:.7e}")  # noqa: T201
    start, target = held_out()
    for label, value in (("Centre cell", fitted.pointwise[centre, centre]), ("Whole field", fitted.shared)):
        prediction = predict(start, value, steps=PREDICTION_STEPS)
        rmse = np.sqrt(np.mean((prediction - target) ** 2))
        print(f"{label} held-out RMSE after {PREDICTION_STEPS} steps: {rmse:.6f} °C")  # noqa: T201


if __name__ == "__main__":
    main()
