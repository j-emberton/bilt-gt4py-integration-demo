"""An independent Bilt face balance for checking the periodic GT4Py stencil."""

from typing import Annotated, cast
lazy from collections.abc import Callable

from bilt import (
    Implementation,
    Interface,
    Quantity,
    QuantityTensor,
    axis,
    coordinate_axis,
    domain,
    equation,
    field,
    grad,
    preview,
    system,
    tensor,
)
from bilt.units import kelvin, meter
from bilt.units.dimensions import LENGTH, TEMPERATURE
from bilt.verification import verify_properties
from bilt.verification.properties import Conservation, Monotonicity
lazy import numpy as np

CELL = axis("cell")
FACE = axis("face")
CellValue = Annotated[QuantityTensor, TEMPERATURE, domain(CELL)]
CellLaplacian = Annotated[QuantityTensor, TEMPERATURE / LENGTH**2, domain(CELL)]
Jump = Annotated[QuantityTensor, TEMPERATURE, domain(FACE)]
Weight = Annotated[QuantityTensor, LENGTH**-2, domain(FACE)]
Transfer = Annotated[QuantityTensor, TEMPERATURE / LENGTH**2, domain(FACE)]
LocalJump = Annotated[Quantity, TEMPERATURE, domain(FACE)]
LocalWeight = Annotated[Quantity, LENGTH**-2, domain(FACE)]
LocalTransfer = Annotated[Quantity, TEMPERATURE / LENGTH**2, domain(FACE)]


@system
class FaceBalance(metaclass=Interface):
    """One oriented face per positive coordinate direction per cell."""

    temperature: CellValue = field()
    jump: Jump = field()
    weight: Weight = field()
    transfer: Transfer = field()
    incoming: Transfer = field()
    outgoing: Transfer = field()
    laplacian: CellLaplacian = field()


@equation
def face_law(transfer: LocalTransfer, weight: LocalWeight, jump: LocalJump) -> bool:
    """Differentiate a quadratic dissipation potential at fixed inverse spacing squared."""
    return transfer == grad(0.5 * weight * jump**2, wrt=jump, independent=(weight, jump), preview=True)


def face_laplacian(values: np.ndarray, *, dx: float, dy: float) -> np.ndarray:
    """Compute the periodic Laplacian of a (y, x) temperature difference field in K/m²."""
    ny, nx = values.shape
    cells = range(values.size)
    # Bind wraparound explicitly. Each cell owns its east and north faces.
    start = tensor([*cells, *cells], over=FACE)
    end = tensor([i - i % nx + (i + 1) % nx for i in cells] + [(i + nx) % values.size for i in cells], over=FACE)
    with preview("coordinate_connectivity"):

        @equation
        def difference(temperature: CellValue, jump: Jump) -> bool:
            """Measure the temperature drop across each face."""
            return jump == temperature.sel(CELL, start) - temperature.sel(CELL, end)

        @equation
        def assemble(incoming: Transfer, outgoing: Transfer, laplacian: CellLaplacian) -> bool:
            """Accumulate inflow minus outflow at each cell."""
            return laplacian == incoming.sum(FACE, group_by=end, into=CELL) + outgoing.sum(
                FACE, group_by=start, into=CELL
            )

        make_balance = cast("Callable[..., FaceBalance]", FaceBalance)
        model = make_balance(
            axes=(coordinate_axis(CELL, cells), coordinate_axis(FACE, range(2 * ny * nx))),
            temperature=tensor(values.ravel(), over=CELL, unit=kelvin),
            weight=tensor([dx**-2] * values.size + [dy**-2] * values.size, over=FACE, unit=meter**-2),
        )
        with Implementation(FaceBalance, [difference, face_law, source, destination, assemble]):
            return model.laplacian.convert_to(kelvin / meter**2).values.reshape(values.shape)


@system
class SingleFace(metaclass=Interface):
    """Scalar counterpart of a face and its two signed contributions."""

    jump: Annotated[Quantity, TEMPERATURE] = field()
    weight: Annotated[Quantity, LENGTH**-2] = field()
    transfer: Annotated[Quantity, TEMPERATURE / LENGTH**2] = field()
    outgoing: Annotated[Quantity, TEMPERATURE / LENGTH**2] = field()
    incoming: Annotated[Quantity, TEMPERATURE / LENGTH**2] = field()


@equation
def source(outgoing: LocalTransfer, transfer: LocalTransfer) -> bool:
    """Subtract the transfer from the source."""
    return outgoing == -transfer


@equation
def destination(incoming: LocalTransfer, transfer: LocalTransfer) -> bool:
    """Add the transfer to the destination."""
    return incoming == transfer


def verify_face() -> bool:
    """Check the actual local law and the scalar sign convention, independently of grid size."""
    return verify_properties(
        Implementation(SingleFace, [face_law, source, destination]),
        (Monotonicity("transfer", "jump", ("weight",)), Conservation((("incoming", 1), ("outgoing", 1)))),
        independent=frozenset({"jump", "weight"}),
        assumptions={"weight": "nonnegative"},
        preview=True,
    ).all_proven
