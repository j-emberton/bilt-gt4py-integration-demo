"""Cross-check the experimental Bilt models against independent numerical results."""

import numpy as np
import pytest
from bilt import tensor
from bilt.units import kelvin, meter

from diffusion_demo import Laplacian2D, implementation
from diffusion_preview import face_laplacian, verify_face
from gt4py_adapter import x, y
from plate_preview import mode_trajectory, recover_numbers
from steel_plate_example import check_plate_response


@pytest.mark.parametrize("shape", [(3, 8), (7, 5), (2, 4)])
def test_periodic_faces(shape: tuple[int, int]) -> None:
    values = np.random.default_rng(42).normal(size=shape)
    dx, dy = 0.7, 1.3
    balance = face_laplacian(values, dx=dx, dy=dy)
    with implementation:
        grid = Laplacian2D(temperature=tensor(values, over=(y, x), unit=kelvin), dx=dx * meter, dy=dy * meter)
        np.testing.assert_allclose(balance, grid.laplacian.values, atol=1e-12)
    assert balance.sum() == pytest.approx(0.0, abs=1e-12)


def test_face_properties() -> None:
    assert verify_face()


def test_inverse_response_uses_observations() -> None:
    rx, ry = 0.15, 0.04
    assert recover_numbers(1 - 2 * (rx + ry), 2 * rx * ry) == pytest.approx((rx, ry))


def test_mode_at_irregular_times() -> None:
    times = np.array([0.0, 0.2, 1.5, 5.0])
    np.testing.assert_allclose(mode_trajectory(0.3, times), np.exp(-0.3 * times), rtol=1e-7)


def test_plate_response() -> None:
    rx, ry, gap = check_plate_response()
    assert (rx, ry) == pytest.approx((1 / 6, 3 / 32))
    assert gap > 0
