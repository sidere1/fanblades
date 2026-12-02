# fanblades

A Blade Element Momentum (BEM) based tool for the inverse aerodynamic design
of ceiling-fan blades.

This project provides an initial aerodynamic design for replacing the flat
blades of an existing ceiling fan with blades whose **chord** and **geometric
pitch** vary along the radial direction. Given a rotor operating point and an
airfoil database, it computes the blade geometry required to operate at each
airfoil's prescribed optimal angle of attack, subject to the available
mechanical shaft power.

The current model is a preliminary engineering tool. It does **not** yet
account for three-dimensional, structural, acoustic, or installation effects —
these should be investigated with CFD and, where necessary, experiments. A
detailed description of the theory, equations, and limitations is provided in
[`report/report.md`](report/report.md).

## Features

- Inverse BEM blade design: chord and geometric pitch distributions vs. radius.
- Axial induced velocity with tangential induction (swirl) solved by a robust
  bracketed root-finding procedure.
- Prandtl root and tip loss factors.
- Airfoil database interpolated in `log10(Re)`, with no extrapolation outside
  the covered Reynolds range.
- Optimizes the largest induced velocity whose shaft power stays within the
  estimated mechanical power limit.
- Console summary plus plots of the planform, chord, angles, Reynolds
  distribution, and representative hub/tip sections.

## Project structure

```
fanblades/
├── src/fanblades/
│   ├── __init__.py                    # package metadata
│   ├── main.py                        # command-line entry point
│   ├── processing/
│   │   └── bem_fan.py                 # BEM core: Fan, PolarDatabase, optimizers
│   └── visu/
│       └── visu.py                    # console report and plotting
├── data/
│   └── polar_naca.csv                 # airfoil database (input)
├── report/
│   └── report.md                      # theory and notes
├── tests/                             # test suite (in progress)
├── pyproject.toml
└── README.md
```

## Installation

Project dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv init            # initialize a fresh environment if needed
uv sync            # install the dependencies
```

To enable an interactive Python environment (e.g. Spyder):

```bash
uv add --dev spyder-kernels
```

## Usage

From the repository root, run the design pipeline with:

```bash
uv run python -m fanblades.main
```

or, after the project is installed:

```bash
uv run fanblades
```

The run reads the airfoil database, sizes the blade for the rotor's operating
conditions under the power constraint, prints a results summary, and shows the
design plots.

## Input data format

The airfoil database is a CSV file with **one row per Reynolds number**. The
required columns are:

| Column         | Description                                              |
|----------------|----------------------------------------------------------|
| `Re`           | Reynolds number                                          |
| `alpha_optim`  | Optimal angle of attack (deg)                            |
| `cl`           | Lift coefficient at the optimal operating point          |
| `cd`           | Drag coefficient at the optimal operating point          |

Values are interpolated linearly in `log10(Re)`. Extrapolation beyond the
database range is **not** permitted; a calculation is only valid while the
local Reynolds number stays inside the covered range.

The default input file is `data/polar_naca.csv`.

## Configuration

The main rotor and model parameters are defined in the `Fan` dataclass in
`src/fanblades/processing/bem_fan.py`:

| Parameter                | Default | Description                                    |
|--------------------------|--------:|------------------------------------------------|
| `diameter`               | 1.0668  | Rotor diameter (m)                            |
| `hub_radius`             | 0.100   | Hub radius (m)                                |
| `blades`                 | 5       | Number of blades                              |
| `rpm`                    | 150.0   | Rotational speed (rev/min)                    |
| `motor_electrical_power` | 30.0    | Advertised electrical power (W)               |
| `drive_efficiency`       | 0.75    | Motor/drive efficiency (est. shaft-power limit) |

> The electrical power is converted to a mechanical shaft limit via
> `drive_efficiency`. The advertised electrical value must be verified (the fan
> includes an LED rated at 18 W which must not count toward aerodynamic power).

## Status and limitations

The tool is a **preliminary aerodynamic design** aid. Key limitations, detailed
in [`report/report.md`](report/report.md):

- Uniform axial induced velocity is assumed across the rotor disk, which is not
  realistic close to the hub.
- The built-in `data/polar_naca.csv` is synthetic test data, not a validated
  airfoil database.
- Three-dimensional flow, structural, acoustic, and installation effects are
  out of scope for now.

## Development & checks

Linting is handled by [ruff](https://docs.astral.sh/ruff/) and testing by
[pytest](https://docs.pytest.org/). Both are declared in the `dev` dependency
group.

Run the checks before pushing:

```bash
uv run ruff check src tests
uv run pytest
uv run pytest --cov=fanblades.processing.bem_fan --cov-report=term-missing  # coverage (local only)
```

Coverage is **optional and local only**: measuring it requires the explicit
`--cov` flags above and it is **not** run or gated in CI. When enabled, it
covers just the core BEM module (`fanblades.processing.bem_fan`) and prints the
percentage plus missing lines to the terminal.

### Pre-commit

A [pre-commit](https://pre-commit.com/) configuration enforces fast static
checks (ruff check + format) on every commit. `pytest` is intentionally **not**
a pre-commit hook — it is slower and is run in CI on push.

Install the hook once:

```bash
uv run pre-commit install
```

Run it manually at any time:

```bash
uv run pre-commit run --all-files
```

If a hook makes changes, `git commit` is blocked so you can review and re-stage
them. A formatting hook that auto-edits files then aborts the commit; re-stage
and commit again.

### CI

[GitHub Actions](.github/workflows/ci.yml) runs `ruff check` and `pytest` on
every push to `main` and on pull requests.

## License

See [LICENSE](LICENSE).
