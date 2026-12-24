"""Isolate the private Bilt API required by array-only transforms."""

from typing import TYPE_CHECKING

from bilt.core._evaluation_context import current_evaluation

if TYPE_CHECKING:
    from bilt import Axis


def evaluation_axes() -> tuple[Axis, ...]:
    """Return the axis order Bilt used when lowering tensor inputs to arrays."""
    return current_evaluation().canonical_order.axes
