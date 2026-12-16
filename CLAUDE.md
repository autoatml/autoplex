# CLAUDE.md

Guidance for Claude Code when contributing to **autoplex**. Authoritative human-facing rules: [CONTRIBUTING.md](CONTRIBUTING.md), [docs/dev/dev_install.md](docs/dev/dev_install.md).

autoplex is a [jobflow](https://github.com/materialsproject/jobflow)/[atomate2](https://github.com/materialsproject/atomate2)-based package that automates DFT training-data generation, fitting machine-learned interatomic potentials (MLIPs), and benchmarking them (phonons, random structure search). It follows atomate2's style and architecture. If you're unsure how to structure new code, ask the user.

## Layout

| Path | Contents |
|------|----------|
| `src/autoplex/auto/` | End-to-end workflows (`CompleteDFTvsMLBenchmarkWorkflow`, `RssMaker`) |
| `src/autoplex/data/` | Training-data generation (`common`, `phonons`, `rss`, `md`, `nmr`) |
| `src/autoplex/fitting/common/` | `MLIPFitMaker`, `machine_learning_fit`, backend fit functions, regularization |
| `src/autoplex/fitting/mlip_hypers/` | Pydantic hyperparameter defaults per MLIP |
| `src/autoplex/benchmark/` | ML vs DFT comparison |
| `src/autoplex/misc/` | CASTEP / FHI-aims interfaces, mock helpers for tests |
| `src/autoplex/settings.py`, `_basemodel.py` | `AutoplexSettings`, `RssConfig`, `AutoplexBaseModel` |
| `tests/` | Mirrors `src/autoplex/`; reference data in `tests/test_data/` |
| `tutorials/` | Notebooks, executed in CI via nbmake |

Each submodule splits into `jobs.py` (`@job` functions), `flows.py` (`Maker` dataclasses building `Flow`s) and `utils.py` (plain helpers). Makers are `@dataclass` subclasses of `jobflow.Maker` named `<Something>Maker`, with a `name` field and a `make(...)` method. Export public names via `__all__`.

MLIPs (`mlip_type`): `GAP`, `J-ACE`, `P-ACE`, `NEP`, `NEQUIP`, `M3GNET`, `MACE`. `machine_learning_fit` in `fitting/common/jobs.py` picks the backend. Backends live in `fitting/common/utils.py` and defaults in `fitting/mlip_hypers/`. A new MLIP also needs a `strict-<name>` extra in `pyproject.toml`, a `tests/test_data/test-<name>.txt` list and a CI matrix entry.

## Core contracts

- **`MLIP_HYPERS` is a shared singleton** (defined in `src/autoplex/__init__.py`) and is the default `hyperparameters` argument. Always use `hyperparameters.model_copy(deep=True)` before `.update_parameters(fit_kwargs)`. Mutating it in place leaks changes into later fits and tests.
- **User overrides** arrive via `**fit_kwargs` / `**kwargs` and are merged into pydantic models by `AutoplexBaseModel.update_parameters`. `RssMaker.make` does the same on a copy of `RssConfig`, which can also be loaded from YAML (see `configs/`).
- **Optional MLIP packages** (matgl, mace, calorine, pyace, …) are imported inside `try/except ImportError` blocks that set `has_<mlip>` flags. `import autoplex` must never require them.
- **Dynamic workflows** return `Response(replace=...)` or `Response(detour=...)` from a `@job`. Job outputs must be serializable (pymatgen objects, dicts, paths as `str`).
- **Runtime settings** come from `~/.autoplex.yaml` or `AUTOPLEX_*` environment variables, as in atomate2.

## Coding rules

- **Keep it simple and scoped to the request.** No unrequested features (CLI args, extra options, new output formats). Don't fragment logic into many small helpers; add one only when it's reused or clearly aids readability.
- **Don't duplicate existing code.** Check autoplex and its dependencies (atomate2, pymatgen, ASE, phonopy, jobflow) first, and import, subclass or wrap what's there. If something close exists but doesn't fit, tell the user. Adapted external code keeps its license header (format: top of `tests/conftest.py`).
- **Don't hardcode** settings, thresholds or physical parameters. Expose them as arguments, Maker fields or pydantic model fields with sensible defaults.
- **Tests are mandatory** for new code, with high coverage.
- **numpy-style docstrings** and **type hints** on all public functions, classes and methods. After adding or changing docstrings, build the docs (`sphinx-build -W docs _build`) and check that the new entries render correctly in the API reference: sections, parameter lists, math and cross-references. If you couldn't build the docs, tell the user so they can check the rendering themselves.
- `snake_case` names; `PascalCase` classes. Line length 120. Ruff + black via pre-commit.

## Commands

```bash
pip install -e ".[strict-base,tests,docs]"    # add strict-mace/-matgl/-nep/-nequip, pacemaker, aims as needed
pre-commit install
pre-commit run --files <changed files>

OMP_NUM_THREADS=1 pytest tests/path/test_file.py::test_name    # prefer targeted runs; full suite is slow
OMP_NUM_THREADS=1 pytest --cov=autoplex --cov-report term-missing

sphinx-build -W docs _build                   # warnings are errors
```
- Always set `OMP_NUM_THREADS=1`, because tests can hang without it. Pytest runs with `-x` by default.
- Python 3.10 needs extra phonopy install steps (see dev_install.md). Non-Python binaries (`buildcell`, `lammps`, `julia`, `nep`, CASTEP, FHI-aims) are not installed by pip.

**Docker: ask the user first.** The CI images (`ghcr.io/autoatml/autoplex/autoplex-python-3.X`) and the `.devcontainer` include all binaries. Don't pull or run them, or start the devcontainer, without the user's explicit permission. Without it, work locally and report which tests couldn't run. Once approved, reproduce a CI job with:
```bash
docker run --rm -v "$PWD":/workspace -w /workspace ghcr.io/autoatml/autoplex/autoplex-python-3.X:<tag> bash -c "
  git config --global --add safe.directory /workspace &&
  python -m uv pip install '.[strict-mace,tests,aims]' &&
  OMP_NUM_THREADS=1 NEQUIP_NUM_TASKS=1 pytest @tests/test_data/test-mace.txt -vv"
```

## Writing tests

- Mirror source paths: `src/autoplex/data/rss/jobs.py` → `tests/data/rss/test_jobs.py`.
- Never run real DFT. Use the `tests/conftest.py` fixtures: `mock_vasp(ref_paths, fake_run_vasp_kwargs)` (reference dirs `tests/test_data/vasp/<name>/{inputs,outputs}`), `mock_castep`, `test_dir`, `clean_dir`, `memory_jobstore`.
- Run flows with `jobflow.run_locally(..., ensure_success=True)`; compare floats with `pytest.approx`.
- Clean up files written into `tests/test_data/`. Keep new reference data small and reuse existing data. Don't move or rename the model and reference files under `tests/test_data/`; tests load them by path.
- **MLIP-specific tests:** guard them with `@pytest.mark.skipif` and add their node IDs to `tests/test_data/test-<mlip>.txt`, or the MLIP CI jobs won't run them. P-ACE tests are selected with `-k PACE`, so put `PACE` in their names.
- Notebooks in `tutorials/` run in CI, so update them if you change an API they use.

## Don'ts

- Don't edit `tests/test_data/.pytest-split-durations` (bot-managed), `docs/reference/*.rst` (autosummary output) or `CHANGELOG.md` (generated from PR labels).
- Don't change pinned versions in `pyproject.toml` unless that's the task.
- Don't commit artifacts from local runs (plots, `*.extxyz`, model files, job folders).

## Git / PRs

Branch off `main` and open PRs against `autoatml/autoplex:main`. Pre-commit must pass. In the PR description, list the tests you ran locally and the optional MLIP extras or binaries you had installed.
