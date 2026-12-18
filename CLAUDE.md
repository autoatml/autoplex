# CLAUDE.md

Guidance for Claude Code when contributing to **autoplex**.

**Authoritative human-facing guidelines:** `CONTRIBUTING.md` and `docs/dev/dev_install.md`. Follow these documents when instructions conflict, and flag material ambiguities to the user.

## 1. Project Overview

autoplex is an atomate2-based package for automating:

- DFT training-data generation, using strategies such as random structure search (RSS), molecular dynamics (MD), phonon displacements, and randomly distorted structures.
- Machine-learned interatomic potential (MLIP) fitting across several backends.
- Benchmarking of MLIPs against DFT, currently for phonon band structures.

The project follows atomate2's architecture and coding conventions.

**Core principle:** Scientific correctness, reproducibility, and backward compatibility take precedence over implementation convenience. A passing test suite alone does not establish scientific correctness.

Prefer existing autoplex patterns and dependency functionality over introducing new abstractions.

## 2. Repository Architecture

| Path | Contents |
|---|---|
| `src/autoplex/auto/` | End-to-end workflows (`CompleteDFTvsMLBenchmarkWorkflow`, `RssMaker`) |
| `src/autoplex/data/` | Training-data generation (`common`, `phonons`, `rss`, `md`, `nmr`) |
| `src/autoplex/fitting/common/` | `MLIPFitMaker`, `machine_learning_fit`, backend fitting functions, regularization |
| `src/autoplex/fitting/mlip_hypers/` | Pydantic hyperparameter defaults for individual MLIPs |
| `src/autoplex/benchmark/` | MLIP versus DFT benchmarking |
| `src/autoplex/misc/` | CASTEP/FHI-aims interfaces and test helpers |
| `src/autoplex/settings.py`, `src/autoplex/_basemodel.py` | `AutoplexSettings`, `RssConfig`, `AutoplexBaseModel` |
| `tests/` | Tests mirroring source structure; reference data in `tests/test_data/` |
| `tutorials/` | Notebooks executed in CI using `nbmake` |

### Jobflow Conventions

Modules generally separate responsibilities into:

- `jobs.py`: Functions decorated with `@job`.
- `flows.py`: Maker dataclasses constructing jobflow `Flow` objects.
- `utils.py`: Supporting functions without jobflow orchestration.

Makers are typically `@dataclass` subclasses of `jobflow.Maker`, named `<Something>Maker`, with a `name` field and a `make(...)` method.

Follow existing module conventions for public exports, including `__all__` where applicable.

Before introducing new jobs, Makers, or utilities, inspect analogous implementations.

### MLIP Backends

Supported MLIP types include:

- GAP
- MACE
- NEQUIP
- M3GNET
- P-ACE
- NEP
- J-ACE

`machine_learning_fit` in `fitting/common/jobs.py` selects the fitting backend.

Backend implementations reside in `fitting/common/utils.py`, with default hyperparameters in `fitting/mlip_hypers/`.

When introducing a new MLIP backend, inspect existing integrations and update the relevant:

1. Backend implementation and dispatch logic.
2. Hyperparameter model and defaults.
3. Optional dependencies and installation extras in `pyproject.toml`.
4. Backend-specific tests and test-selection files.
5. CI matrix configuration.
6. Documentation and examples, where applicable.

Backends do not share a single CI convention. Check the workflows in `.github/workflows/` before adding files:

- **matgl (M3GNET), MACE, NEP, NEQUIP:** `strict-<name>` extra and `tests/test_data/test-<name>.txt` test list, run by the `dep-group` matrix in `python-package.yml`.
- **P-ACE:** no extra or list file; `pacemaker-test.yml` selects tests with `-k 'PACE'`.
- **GAP, J-ACE:** no extra or list file; covered by the full-suite `strict-base` run in `python-base.yml`.

Do not create `test-<name>.txt` files or `strict-<name>` extras for backends that do not use them unless CI is updated accordingly.

## 3. Before Modifying Code

Follow this process for nontrivial changes:

1. **Understand the request.** Identify the intended behavior and constraints.
2. **Inspect existing code.** Read relevant implementations, callers, configuration models, and tests.
3. **Check dependencies.** Look for equivalent functionality in autoplex, atomate2, pymatgen, ASE, phonopy, and jobflow.
4. **Assess impact.** Identify affected workflows, public APIs, serialized outputs, and scientific assumptions.
5. **Choose the smallest reasonable change.** Reuse existing patterns and avoid unnecessary abstractions.
6. **Implement and validate.** Add or update relevant tests and run appropriate checks.
7. **Review the diff.** Check for unintended changes, compatibility issues, and generated artifacts.

For changes involving multiple modules, public interfaces, or scientific behavior, briefly explain the intended approach before implementation.

Do not ask the user questions that can be resolved by inspecting the repository. Ask when requirements are genuinely ambiguous or when alternative designs have materially different consequences.

Keep changes scoped to the request. Do not introduce unrelated features, CLI arguments, configuration options, or output formats.

## 4. Core Implementation Contracts

### Shared Configuration and Hyperparameters

`MLIP_HYPERS`, defined in `src/autoplex/__init__.py`, is a shared singleton used as the default hyperparameters argument.

**Treat shared default configuration objects as immutable.**

Before applying fitting overrides, create an independent copy:

```python
hyperparameters = hyperparameters.model_copy(deep=True)
```

Then apply:

```python
hyperparameters.update_parameters(fit_kwargs)
```

Never mutate `MLIP_HYPERS` or its nested configuration objects in place.

In-place mutation can leak settings into subsequent fits or tests.

When changing hyperparameter handling, verify that:

- User overrides are applied correctly.
- Unspecified parameters retain their defaults.
- Nested configuration objects are not unintentionally shared.
- Repeated fits with different overrides remain independent.
- Invalid parameter values are handled appropriately.

### User Overrides

User overrides are passed through `fit_kwargs` or `kwargs` and merged into Pydantic models using `AutoplexBaseModel.update_parameters`.

`RssMaker.make` follows the same principle using a copy of `RssConfig`.

RSS configurations may also be loaded from YAML files in `configs/`.

Preserve existing override precedence and configuration semantics unless explicitly requested otherwise.

### Optional Dependencies

Optional MLIP packages, including `matgl`, `mace`, `calorine`, and `pyace`, are imported using guarded imports and availability flags such as `has_<mlip>`.

`import autoplex` must not require optional MLIP packages.

When an optional backend is requested but unavailable:

- Raise an informative error.
- Identify the missing dependency and relevant installation option.
- Do not silently substitute another backend.
- Do not make unrelated workflows depend on that backend.

### Dynamic Workflows

Dynamic jobflow workflows use `Response(replace=...)` or `Response(detour=...)` returned from `@job` functions.

Job outputs must be serializable using supported representations such as pymatgen objects, dictionaries, and string paths.

Preserve jobflow's output-reference and dependency semantics.

When changing dynamic workflows, inspect downstream consumers and verify that replacement or detour behavior remains correct.

### Runtime Settings

Runtime settings are provided through `~/.autoplex.yaml` or `AUTOPLEX_*` environment variables, following atomate2 conventions.

Do not bypass established settings mechanisms or introduce conflicting configuration sources without justification.

## 5. Scientific Correctness and Reproducibility

Scientific correctness is a primary requirement for changes affecting DFT calculations, training-data generation, MLIP fitting, or benchmarking.

### Physical Quantities and Conventions

Preserve established conventions for:

- Energy units and total versus per-atom energies.
- Force units, signs, and atomic ordering.
- Stress units, signs, tensor ordering, and Voigt conventions.
- Lattice vectors, coordinate systems, and periodic boundary conditions.
- Atomic species, structures, and configuration metadata.

When converting between ASE, pymatgen, and external calculation formats, verify that physical quantities and structure information remain consistent.

Do not silently introduce unit conversions or change established conventions.

### Training-Data Integrity

When modifying data generation, filtering, splitting, or preprocessing:

- Preserve structure-to-energy/force/stress correspondence.
- Maintain consistent atomic ordering.
- Prevent unintended overlap between training, validation, and test datasets.
- Preserve relevant metadata and configuration identifiers.
- Do not silently discard structures or calculation results.
- Verify that filtering and selection criteria are applied as intended.

Where applicable, test transformations using small reference structures with known expected results.

### MLIP Fitting

When changing fitting implementations:

- Preserve user-specified hyperparameters and random seeds.
- Verify that parameters reach the intended backend.
- Preserve established training and validation behavior.
- Avoid introducing uncontrolled randomness.
- Do not silently change default fitting parameters.
- Preserve expected model artifacts and output metadata.

Do not assume that all MLIP backends use identical parameter names, units, or fitting conventions.

### Benchmarking

When modifying MLIP-versus-DFT comparisons:

- Ensure that compared quantities use consistent units and definitions.
- Verify that structures and atomic ordering correspond.
- Preserve established error metrics and normalization conventions.
- Avoid introducing data leakage between fitting and evaluation.
- Do not silently change benchmark reference datasets.

### Numerical Reproducibility

Prefer deterministic behavior where supported.

Use appropriate numerical tolerances when comparing floating-point results.

Distinguish between:

- Expected numerical variation.
- Backend-dependent numerical differences.
- Changes in scientific results caused by implementation changes.

Do not claim bitwise reproducibility for nondeterministic GPU training or other inherently nondeterministic calculations.

If a change may alter previously reported scientific results, explicitly identify that possibility in the completion summary.

## 6. Backward Compatibility

Preserve existing public interfaces and workflow behavior unless the task explicitly requires a breaking change.

Pay particular attention to:

- Public function and method signatures.
- Maker initialization fields.
- Pydantic configuration models.
- YAML configuration compatibility.
- Jobflow outputs and references.
- Serialized workflow data.
- MLIP backend selection and defaults.

Before changing a job's output structure, inspect downstream consumers.

Before renaming configuration fields, inspect existing configuration files and callers.

Avoid changing default behavior unintentionally.

When breaking changes are necessary, update affected callers, tests, and documentation, and clearly report the compatibility impact.

## 7. Coding Conventions

### General Principles

- Follow existing autoplex and atomate2 patterns.
- Prefer simple, readable implementations.
- Avoid duplicating functionality already provided by autoplex or its dependencies.
- Keep changes focused and avoid unrelated refactoring.
- Extract helper functions when they improve readability, testability, reuse, or isolation of scientific transformations.
- Do not hardcode settings, thresholds, or physical parameters that should be configurable.
- Expose appropriate values through function arguments, Maker fields, or Pydantic models with sensible defaults.
- Preserve adapted external code's required license headers; see `tests/conftest.py` for an example.

### Style

- Use `snake_case` for functions and variables.
- Use `PascalCase` for classes.
- Follow the project's 120-character line-length convention.
- Use type hints for public functions, classes, and methods.
- Use NumPy-style docstrings for public APIs.
- Follow Ruff and Black formatting through pre-commit.

Avoid adding dependencies unless necessary.

### Documentation

Update documentation when changing public behavior, interfaces, or user-facing functionality.

For public API documentation changes, especially mathematical expressions, parameter descriptions, and cross-references, run the Sphinx documentation build where feasible.

Verify that new API entries render correctly.

For minor internal docstring changes, use proportionate validation.

If documentation cannot be built, report that limitation.

## 8. Error Handling

Scientific workflows must fail clearly when required inputs or calculations are invalid.

- Validate inputs at appropriate boundaries.
- Provide actionable errors for missing dependencies and executables.
- Preserve informative exception messages and execution context.
- Do not silently ignore failed calculations.
- Do not treat incomplete calculation outputs as successful results.
- Avoid broad exception handlers that hide underlying failures.
- Do not silently replace missing scientific values with arbitrary defaults.

Handle recoverable errors only when recovery behavior is intentional and scientifically justified.

## 9. Testing Requirements

Add or update tests for behavioral changes.

Documentation-only or formatting-only changes generally do not require new tests.

Prefer tests that validate meaningful behavior over tests that merely confirm successful execution.

### Test Organization

Mirror source paths where practical:

`src/autoplex/data/rss/jobs.py` → `tests/data/rss/test_jobs.py`

Use existing fixtures and reference data.

### Workflow Testing

Do not run real DFT calculations in unit tests.

Use fixtures from `tests/conftest.py`, including:

- `mock_vasp(ref_paths, fake_run_vasp_kwargs)`
- `mock_castep`
- `test_dir`
- `clean_dir`
- `memory_jobstore`

VASP reference directories follow:

`tests/test_data/vasp/<name>/{inputs,outputs}`

Run jobflow workflows using:

```python
jobflow.run_locally(..., ensure_success=True)
```

Use `pytest.approx` for appropriate floating-point comparisons.

### Scientific Validation

For changes affecting scientific behavior, test relevant properties such as:

- Numerical values and units.
- Array shapes and atomic ordering.
- Structure and metadata preservation.
- Hyperparameter propagation.
- Dataset selection and separation.
- Expected output artifacts.
- Error metrics and normalization.
- Failure conditions and invalid inputs.

Use deterministic regression tests and small reference datasets where practical.

Do not require expensive end-to-end calculations when a focused test can validate the behavior.

### MLIP-Specific Tests

Guard tests requiring optional dependencies with appropriate `@pytest.mark.skipif` conditions.

For matgl, MACE, NEP, and NEQUIP tests, add the test node IDs to `tests/test_data/test-<mlip>.txt`. Otherwise, the MLIP-specific CI jobs will not run them. GAP and J-ACE tests run in the base suite and need no list entry (see §2).

P-ACE tests are selected using `-k PACE`; preserve the corresponding naming convention unless CI selection is updated.

### Reference Data

- Keep new reference data small.
- Reuse existing reference data where possible.
- Do not move or rename existing model or reference files under `tests/test_data/` without updating all consumers.
- Do not regenerate reference results merely to make failing tests pass.
- Investigate unexpected numerical changes before accepting updated reference values.

### Tutorials

Notebooks in `tutorials/` are executed in CI.

Update affected notebooks when changing APIs they use.

## 10. Development Commands

### Install Development Dependencies

```bash
pip install -e ".[strict-base,tests,docs]"
```

Install additional MLIP extras or external dependencies as required.

### Set Up Pre-Commit

```bash
pre-commit install
```

### Run Checks on Modified Files

```bash
pre-commit run --files <changed-files>
```

### Run Targeted Tests First

```bash
OMP_NUM_THREADS=1 pytest tests/path/test_file.py::test_name
```

### Run Coverage Checks When Appropriate

```bash
OMP_NUM_THREADS=1 pytest --cov=autoplex --cov-report term-missing
```

### Build Documentation

```bash
sphinx-build -W docs _build
```

### Environment Constraints

- **Always set `OMP_NUM_THREADS=1` for pytest runs** because tests may otherwise hang.
- The project configuration runs pytest with `-x` by default.
- Python 3.10 may require additional phonopy installation steps; see `docs/dev/dev_install.md`.
- External binaries such as `buildcell`, `lammps`, `julia`, `nep`, CASTEP, and FHI-aims are not installed automatically by pip.
- Do not assume these executables are available.
- If a test requires unavailable dependencies, report the limitation rather than claiming the test passed.

## 11. Docker Usage

**Ask the user before pulling or running Docker images or starting the devcontainer.**

CI images and `.devcontainer` configurations provide external binaries required by some tests.

CI images follow:

`ghcr.io/autoatml/autoplex/autoplex-python-3.X`

Without explicit permission:

- Work in the existing environment.
- Run tests that can execute locally.
- Report tests blocked by missing dependencies.

After approval, reproduce the relevant CI configuration using the actual Python-version image and tag.

Example:

```bash
docker run --rm \
  -v "$PWD":/workspace \
  -w /workspace \
  ghcr.io/autoatml/autoplex/autoplex-python-3.X:<tag> \
  bash -c "
    git config --global --add safe.directory /workspace &&
    python -m uv pip install '.[strict-mace,tests,aims]' &&
    OMP_NUM_THREADS=1 NEQUIP_NUM_TASKS=1 \
    pytest @tests/test_data/test-mace.txt -vv
  "
```

Replace the image version and tag with the appropriate existing CI image.

Verify the command against the current CI workflow before execution.

## 12. Protected Files and Generated Artifacts

Do not modify the following unless explicitly required by the task:

- `tests/test_data/.pytest-split-durations` (bot-managed).
- `docs/reference/*.rst` (autosummary-generated).
- `CHANGELOG.md` (generated from PR labels).
- Pinned dependency versions in `pyproject.toml`.

Do not commit artifacts produced by local calculations or tests, including:

- Plots.
- `*.extxyz` files.
- Generated MLIP models.
- Job execution directories.
- Temporary calculation outputs.

Review the final diff for unintended modifications.

## 13. Git and Pull Requests

Branch from `main` and target:

`autoatml/autoplex:main`

Before opening a PR:

- Review the diff.
- Run relevant tests.
- Run pre-commit checks.
- Update documentation where necessary.
- Verify that no generated artifacts are included.

In the PR description, report:

- The purpose of the change.
- Important implementation decisions.
- Tests executed and their results.
- Optional MLIP dependencies and external binaries available during testing.
- Any compatibility or scientific reproducibility implications.

Do not create branches, commits, or pull requests unless requested by the user.

## 14. Completion Reporting

After completing a coding task, provide a concise summary containing:

1. **Changes:** What was modified and why.
2. **Validation:** Tests and checks actually executed, including results.
3. **Limitations:** Tests or checks that could not run and the reasons.
4. **Compatibility:** Any changes to public APIs, defaults, or workflow behavior.
5. **Scientific impact:** Any potential effects on physical quantities, fitting results, benchmarking, or reproducibility.

For small changes, combine these into a short response rather than using a lengthy template.

Never claim that tests, documentation builds, or scientific validation succeeded unless they were actually performed.

Do not conceal unresolved failures or uncertainties.

**Final principle:** Prefer minimal, well-tested, scientifically consistent changes that preserve established autoplex behavior. When uncertain, inspect existing implementations and tests before introducing new behavior.
