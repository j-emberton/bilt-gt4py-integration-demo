"""Recover directional diffusion numbers and integrate a single discrete Fourier mode."""

from bilt import (
    Implementation,
    Interface,
    Tensor,
    at,
    axis,
    equation,
    field,
    grad,
    preview,
    solve_options,
    system,
    tensor,
)
lazy import numpy as np


@system
class PulseResponse(metaclass=Interface):
    """Dimensionless response of a unit impulse after one and two Euler updates."""

    rx: float = field()
    ry: float = field()
    centre: float = field()
    diagonal: float = field()


@equation
def retained(centre: float, rx: float, ry: float) -> bool:
    """The first step sends a fraction to each of four neighbours."""
    return centre == 1.0 - 2.0 * (rx + ry)


@equation
def crossed(diagonal: float, rx: float, ry: float) -> bool:
    """Two paths reach the north-east diagonal in two steps."""
    return diagonal == 2.0 * rx * ry


def recover_numbers(centre: float, diagonal: float) -> tuple[float, float]:
    """Recover the two directional diffusion numbers for the finer x spacing."""
    with (
        preview("nonlinear_solving"),
        Implementation(PulseResponse, [retained, crossed]),
        solve_options(initial_guesses={"rx": 0.2, "ry": 0.08}),
    ):
        pulse = PulseResponse(centre=centre, diagonal=diagonal)
        # These observations identify an unordered pair. The finer x grid fixes the assignment.
        return max(pulse.rx, pulse.ry), min(pulse.rx, pulse.ry)


@system
class CoolingMode(metaclass=Interface):
    """Normalised amplitude on the discrete grid, with time measured in Euler steps."""

    steps: Tensor = field()
    amplitude: Tensor = field()
    decay: float = field()


with preview("ode_solves", "symbolic_differentiation"):

    @equation
    def decay_law(amplitude: float, steps: float, decay: float) -> bool:
        """Integrate the spatial eigenmode continuously in time."""
        return -decay * amplitude == grad(amplitude, wrt=steps)

    @equation
    def unit_amplitude(amplitude: float, steps: float) -> bool:
        """Start with a unit temperature perturbation."""
        return 1.0 == at(amplitude, wrt=steps, where=0)


def mode_trajectory(decay: float, steps: np.ndarray) -> np.ndarray:
    """Sample the continuous-time reference at the requested step numbers."""
    with Implementation(CoolingMode, [decay_law, unit_amplitude]):
        return CoolingMode(steps=tensor(steps, over=axis("sample")), decay=decay).amplitude.values
