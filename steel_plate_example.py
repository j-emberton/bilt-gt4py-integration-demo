"""Compute the initial heat diffusion from a warm spot in a thin steel plate."""

from typing import Annotated

import numpy as np
from bilt import Implementation, Interface, Quantity, QuantityTensor, equation, evaluation_batch, field, system, tensor
from bilt.units import absolute_celsius, meter, second
from bilt.units.dimensions import ABSOLUTE, LENGTH, TEMPERATURE, TIME

from diffusion_demo import Laplacian2D, Length, TemperatureDifference, TemperatureLaplacian
from diffusion_demo import implementation as laplacian_implementation
from diffusion_preview import face_laplacian
from gt4py_adapter import x, y
from plate_preview import mode_trajectory, recover_numbers

AbsoluteTemperature = Annotated[Quantity, TEMPERATURE, ABSOLUTE]
AbsoluteTemperatureField = Annotated[QuantityTensor, TEMPERATURE, ABSOLUTE]
ThermalDiffusivity = Annotated[Quantity, LENGTH**2 / TIME]
Duration = Annotated[Quantity, TIME]
TemperatureRate = Annotated[QuantityTensor, TEMPERATURE / TIME]

GRID_POINTS = 81
DX_M = 0.006
DY_M = 0.008
AMBIENT_TEMPERATURE_C = 20.0
HOT_SPOT_RISE_C = 60.0
HOT_SPOT_WIDTH_M = 0.05
STEEL_DIFFUSIVITY_M2_PER_S = 1.2e-5
TIME_STEP_S = 0.5


@system
class HeatPlate(metaclass=Interface):
    """One explicit step of two-dimensional heat conduction."""

    temperature: AbsoluteTemperatureField = field()
    ambient_temperature: AbsoluteTemperature = field()
    temperature_difference: TemperatureDifference = field()
    dx: Length = field()
    dy: Length = field()
    thermal_diffusivity: ThermalDiffusivity = field()
    time_step: Duration = field()
    laplacian: TemperatureLaplacian = field()
    temperature_rate: TemperatureRate = field()
    next_temperature: AbsoluteTemperatureField = field()


@equation
def ambient_difference(
    temperature_difference: TemperatureDifference,
    temperature: AbsoluteTemperatureField,
    ambient_temperature: AbsoluteTemperature,
) -> bool:
    """Express the field as a temperature change relative to ambient."""
    return temperature_difference == temperature - ambient_temperature


@equation
def connect_temperature(temperature_difference: TemperatureDifference, stencil: Laplacian2D) -> bool:
    """Connect the relative temperature field to the Laplacian subsystem."""
    return temperature_difference == stencil.temperature


@equation
def connect_dx(dx: Length, stencil: Laplacian2D) -> bool:
    """Connect x-spacing to the numerical diffusion component."""
    return dx == stencil.dx


@equation
def connect_dy(dy: Length, stencil: Laplacian2D) -> bool:
    """Connect y-spacing to the numerical diffusion component."""
    return dy == stencil.dy


@equation
def connect_laplacian(laplacian: TemperatureLaplacian, stencil: Laplacian2D) -> bool:
    """Expose the child subsystem's Laplacian on the parent boundary."""
    return laplacian == stencil.laplacian


@equation
def heat_equation(
    temperature_rate: TemperatureRate,
    thermal_diffusivity: ThermalDiffusivity,
    laplacian: TemperatureLaplacian,
) -> bool:
    """Relate the Laplacian to the temperature-change rate."""
    return temperature_rate == laplacian * thermal_diffusivity


@equation
def explicit_euler(
    next_temperature: AbsoluteTemperatureField,
    temperature: AbsoluteTemperatureField,
    temperature_rate: TemperatureRate,
    time_step: Duration,
) -> bool:
    """Advance the temperature by one explicit time step."""
    return next_temperature == temperature + temperature_rate * time_step


plate_implementation = Implementation(
    HeatPlate,
    [ambient_difference, connect_temperature, connect_dx, connect_dy, connect_laplacian, heat_equation, explicit_euler],
    internal_implementations={"stencil": laplacian_implementation},
)


def initial_temperature() -> np.ndarray:
    """Make a smooth warm spot on a two-dimensional plate, in degrees Celsius."""
    x_positions = (np.arange(GRID_POINTS) - GRID_POINTS // 2) * DX_M
    y_positions = (np.arange(GRID_POINTS) - GRID_POINTS // 2) * DY_M
    x_grid, y_grid = np.meshgrid(x_positions, y_positions, indexing="xy")

    distance_squared = x_grid**2 + y_grid**2
    return AMBIENT_TEMPERATURE_C + HOT_SPOT_RISE_C * np.exp(-distance_squared / (2.0 * HOT_SPOT_WIDTH_M**2))


def plate_at(temperature: np.ndarray, *, diffusivity: float = STEEL_DIFFUSIVITY_M2_PER_S) -> HeatPlate:
    """Build one step with the steel plate's material, spacing and timestep."""
    return HeatPlate(
        temperature=tensor(temperature, over=(y, x), unit=absolute_celsius),
        ambient_temperature=AMBIENT_TEMPERATURE_C * absolute_celsius,
        dx=DX_M * meter,
        dy=DY_M * meter,
        thermal_diffusivity=diffusivity * meter**2 / second,
        time_step=TIME_STEP_S * second,
    )


def calculate_plate() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the initial field, its heating/cooling rate and one Euler step."""
    temperature = initial_temperature()
    plate = plate_at(temperature)
    with plate_implementation:
        temperature_rate = plate.temperature_rate
        next_temperature = plate.next_temperature

    return temperature, temperature_rate.values, next_temperature.convert_to(absolute_celsius).values


def advance(temperature: np.ndarray) -> np.ndarray:
    """Advance the field by one Bilt/GT4Py step in the active plate implementation."""
    return plate_at(temperature).next_temperature.convert_to(absolute_celsius).values


def check_plate_response() -> tuple[float, float, float]:
    """Recover the stencil weights, then predict the decay of a different input."""
    ny, nx = 9, 11
    pulse = np.full((ny, nx), AMBIENT_TEMPERATURE_C)
    pulse[0, 0] += 1.0
    mode = np.cos(2 * np.pi * np.arange(nx) / nx) * np.cos(2 * np.pi * np.arange(ny)[:, None] / ny)
    steps = np.arange(9, dtype=float)
    with evaluation_batch(), plate_implementation:
        first = advance(pulse)
        second_step = advance(first)
        samples = [AMBIENT_TEMPERATURE_C + mode]
        for _ in steps[1:]:
            samples.append(advance(samples[-1]))

    rx, ry = recover_numbers(first[0, 0] - AMBIENT_TEMPERATURE_C, second_step[1, 1] - AMBIENT_TEMPERATURE_C)
    np.testing.assert_allclose([rx, ry], STEEL_DIFFUSIVITY_M2_PER_S * TIME_STEP_S / np.square([DX_M, DY_M]))
    # The product of the cosines is an eigenvector of the periodic five-point operator.
    decay = 4 * (rx * np.sin(np.pi / nx) ** 2 + ry * np.sin(np.pi / ny) ** 2)
    euler = (1 - decay) ** steps
    continuous = mode_trajectory(decay, steps)
    np.testing.assert_allclose(continuous, np.exp(-decay * steps), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(samples) - AMBIENT_TEMPERATURE_C, euler[:, None, None] * mode, atol=1e-10)
    return rx, ry, float(continuous[-1] - euler[-1])


def main() -> None:
    """Show how quickly the centre of the warm spot starts cooling."""
    temperature, rate, after_one_step = calculate_plate()
    reference = face_laplacian(temperature - AMBIENT_TEMPERATURE_C, dx=DX_M, dy=DY_M)
    np.testing.assert_allclose(rate, STEEL_DIFFUSIVITY_M2_PER_S * reference, atol=1e-11, rtol=1e-10)
    rx, ry, gap = check_plate_response()
    print(f"Recovered diffusion numbers: x={rx:.6f}, y={ry:.6f}")  # noqa: T201
    print(f"Mode amplitude difference after eight steps (ODE minus Euler): {gap:.6f}")  # noqa: T201
    centre = GRID_POINTS // 2
    centre_point = (centre, centre)

    print(f"Steel plate: {GRID_POINTS} x {GRID_POINTS} cells")  # noqa: T201
    print(f"Centre initially: {temperature[centre_point]:.2f} °C")  # noqa: T201
    print(f"Initial cooling rate: {rate[centre_point]:.3f} °C/s")  # noqa: T201
    print(f"Centre after {TIME_STEP_S:g} s: {after_one_step[centre_point]:.2f} °C")  # noqa: T201


if __name__ == "__main__":
    main()
