# Bilt + GT4Py integration demo

A small proof of concept combining [Bilt](https://github.com/bilt-framework/bilt) with [GT4Py Next](https://github.com/GridTools/gt4py): **Bilt resolves dimensionally checked model relationships; GT4Py executes a numerical stencil.** No changes to Bilt's compiler or a new backend are required.

## Examples

Use Python 3.15 and a Rust toolchain to build the locked Bilt 0.6.0rc1 revision. Run the examples with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run python diffusion_demo.py
uv run python steel_plate_example.py
uv run python inverse_plate.py
```

**1. Five-point Laplacian.** [`diffusion_demo.py`](diffusion_demo.py) computes a periodic Laplacian of a single-cell impulse, using unequal grid spacings (`dx=2 m`, `dy=1 m`), a temperature perturbation measured in kelvin, and reversed tensor axes. The expected central value is −2.5, with contributions of +0.25 along x and +1 along y. This provides a simple, exactly checkable numerical result.

![Impulse and its discrete Laplacian](docs/impulse-laplacian.svg)

**2. Heat conduction in a steel plate.** [`steel_plate_example.py`](steel_plate_example.py) starts with a localised 80 °C hot spot on a 20 °C plate (81 × 81 cells; `dx=6 mm`, `dy=8 mm`). With a representative steel thermal diffusivity of `1.2 × 10⁻⁵ m²/s`, it evaluates the initial temperature-change rate from the heat equation:

```text
dT/dt = α ∇²T
```

The `HeatPlate` system declares absolute temperature, ambient temperature, length, thermal diffusivity, timestep, temperature rate and updated temperature as dimensioned Bilt ports. A Bilt equation subtracts the ambient reading to produce a relative temperature field (K); its Laplacian has units K/m². Its equations define **dT/dt = α ∇²T** and the **0.5 s forward-Euler step**; GT4Py evaluates the spatial Laplacian. The animation below is generated from **320 successive evaluations of the Bilt–GT4Py model**, from 0 to 160 s, recording a frame every 20 s. Python orchestrates the time loop and renders the output; it does not calculate the heat-equation updates.

![Bilt–GT4Py heat diffusion in a steel plate, showing a central hot spot cooling and spreading over 160 seconds](docs/steel-plate.gif)

The colour scale stays fixed at 20–80 °C. This is a simplified two-dimensional conduction problem with periodic boundaries, no external heat sources and no heat loss. Regenerate the Bilt–GT4Py animation with `uv run python -m scripts.generate_steel_plate_gif` or verify it with `--check`.

**3. Infer the plate's diffusivity.** [`inverse_plate.py`](inverse_plate.py) uses the same `HeatPlate` implementation in both directions. In the forward run we supply `thermal_diffusivity` and ask for `next_temperature`. For inversion we supply the second image and ask for `thermal_diffusivity`. Bilt uses the Euler equation to recover the rate and the GT4Py stencil to compute the Laplacian of the known initial field.

![Calibration on one hot spot and forward prediction on two new hot spots](docs/inverse-plate.svg)

The initial image is exact. The second image is one 0.5 s step later, with independent Gaussian noise of standard deviation 0.01 °C added in the noisy trial (seed 42). The known diffusivity is 1.2 × 10⁻⁵ m²/s.

| Estimate | Exact images (m²/s) | Noisy second image (m²/s) | Held-out RMSE using noisy fit |
| --- | ---: | ---: | ---: |
| Centre cell | 1.200000 × 10⁻⁵ | 1.126985 × 10⁻⁵ | 0.044719 °C |
| Shared across the plate | 1.200000 × 10⁻⁵ | 1.202103 × 10⁻⁵ | 0.001273 °C |

Bilt solves for a value at each cell. Where the Laplacian is nearly zero, even small measurement errors produce extreme estimates. Zero-curvature cells are marked `NaN`. A uniform initial image cannot identify diffusivity.

For homogeneous steel we fit a single coefficient. NumPy computes `sum(L * rate) / sum(L²)` from Bilt's fields, where `L` is the Laplacian. This minimises squared rate errors and gives flat cells zero weight. The estimate assumes a known timestep, grid and initial field. Noise in the initial image would also affect the stencil.

To test prediction, we start again with two hot spots and run the forward model for 40 steps (20 s) without refitting. The target comes from an independent NumPy implementation of the same discretisation with the known diffusivity. This is a synthetic recovery test. The reported errors describe one noise realisation.

## What the Bilt previews check

Both commands above run the following experiments with the locked revision of Bilt. The `ode` and `nonlinear` extras supply SciPy.

### Rebuild the stencil from faces

[`diffusion_preview.py`](diffusion_preview.py) gives every cell two outgoing faces, one along each positive axis. Explicit endpoint lists include the periodic wrap. Bilt gathers the two temperatures at each face, differentiates the quadratic potential `weight * jump² / 2` with respect to the temperature drop, then sums the signed contributions back into cells. The weight is the inverse squared spacing along that face's direction.

The scalar verifier reuses the same face equations to prove monotonic transfer for nonnegative weights and cancellation of the two endpoint contributions. Grid assembly and the GT4Py kernel are checked numerically. The impulse example compares every cell, and the plate compares all 6,561 initial rates.

### Infer the stencil and predict cooling

[`plate_preview.py`](plate_preview.py) uses a unit pulse on a small periodic plate with the same spacing, diffusivity and timestep. Define the diffusion numbers as `rx = α Δt / Δx²` and `ry = α Δt / Δy²`. Two observations from the GT4Py-backed plate determine them.

- After one step the centre retains `1 - 2 (rx + ry)`.
- After two steps the diagonal receives `2 rx ry` because two paths reach it.

Bilt solves these coupled nonlinear equations. The observations are symmetric, so the known finer x spacing assigns the larger root to x. Expect approximately 0.166667 and 0.093750.

For a separate cosine pattern, the recovered numbers predict a decay coefficient `d = 4 (rx sin²(π/nx) + ry sin²(π/ny))`. Bilt integrates the scalar mode equation `dA/ds = -d A` with `A(0) = 1`, where time is measured in steps. The example checks the ODE against exponential decay and the full GT4Py field against the Euler factor `(1 - d)^s`. After eight steps the ODE amplitude is about 0.018111 higher. This difference measures time discretisation error for one spatial mode.

## Why this structure?

- **`CartesianGrid2D` subsystem:** Bilt represents grid spacing (length) and derives `1/dx²` and `1/dy²` (inverse area) via ordinary transforms. Those coefficients are physical/discretisation relationships that can be reused independently of GT4Py.
- **`Laplacian2D` subsystem:** Bilt connects the field and grid spacing to the Cartesian grid and computes the requested Laplacian.
- **`HeatPlate` system:** Exposes absolute and relative temperature, `laplacian`, `thermal_diffusivity`, `time_step`, `temperature_rate` and `next_temperature` as dimensioned ports. The heat equation and Euler update are ordinary Bilt equations, not post-processing.
- **GT4Py field operator:** `five_point_laplacian` expresses the stencil using named GT4Py dimensions and shifts, leaving numerical execution to GT4Py.
- **Adapter:** [`gt4py_adapter.py`](gt4py_adapter.py) maps Bilt's named tensor axes onto GT4Py fields, adds a temporary one-cell periodic halo, evaluates the operator and restores the original axis order. Halo storage is an execution detail, not model state.

**Connecting systems through ports.** The parent `HeatPlate` exposes its own `temperature_difference`, `dx`, `dy` and `laplacian` ports. Small connection equations equate them with the corresponding ports on the nested `Laplacian2D` interface. The parameter `stencil: Laplacian2D` in these *connection* equations is a reference to that child interface, not a runtime object passed to a numerical routine. The parent also defines `temperature_difference = temperature - ambient_temperature`, so the stencil acts on temperature differences rather than absolute Celsius readings. The physical relationships use only the parent boundary:

```text
temperature_rate = thermal_diffusivity * laplacian
next_temperature = temperature + time_step * temperature_rate
```

This keeps the heat equation independent of the subsystem that computes the spatial operator. Bilt can analyse the combined relationships and select a calculation route.

## Lessons learned

1. **Map canonical domains to external indexing.** Bilt's canonical tensor-axis order is not necessarily GT4Py's `(I, J)` order. An adapter must map named dimensions to the external kernel's indexing and restore the result order. This demo reads the order from **Bilt's private evaluation context**; the private import is isolated in `_bilt_axis_order.py` until transforms can access axis order publicly. Only that file is excluded from `bilt check`. The reversed-axis tests exercise it in both orders.
2. **Make repeated time stepping efficient.** Python currently orchestrates 320 Bilt model evaluations, each computing an Euler step with a GT4Py Laplacian. This demonstrates correctness, but repeatedly crosses the Bilt–GT4Py boundary and creates tensors, halo arrays and output buffers. The loop uses `evaluation_batch()` to share planning and compilation work. Halo and output buffers are still allocated per step.

This remains a two-dimensional CPU proof of concept, not a general GT4Py backend or a built-in Bilt time integrator.

## Validation

Tests compare the GT4Py-computed field against an **independent NumPy finite-difference implementation** over the full grid, including reversed axes, periodic boundaries, uniform and seeded random fields, and the steel-plate initial rate. Tests also check conversion from centimetres/millimetres to metres and the output's physical units. GitHub Actions runs pytest, `bilt check`, Ruff, Pyrefly, ty and prek on macOS and Ubuntu. The system ports use Bilt's `QuantityTensor` annotations for unit-bearing array values, while parameters that accept scalars or tensors use `Quantity`.

```sh
uv run pytest -q
uv run bilt check .
uv run ruff check .
uv run ruff format --check .
uv run pyrefly check
uv run ty check
uv run prek run --all-files
```

Dependencies use Bilt `main` and the [Python 3.15 GT4Py fork](https://github.com/j-emberton/gt4py), recorded in `uv.lock`. Run `uv lock --upgrade-package bilt` to refresh the Bilt revision.
