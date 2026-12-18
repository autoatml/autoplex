import os
from collections import Counter
from importlib.util import find_spec
from pathlib import Path

import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import read, write
from atomate2.forcefields.jobs import ForceFieldStaticMaker
from atomate2.forcefields.md import ForceFieldMDMaker
from atomate2.vasp.jobs.core import StaticMaker
from atomate2.vasp.powerups import update_user_incar_settings
from atomate2.vasp.sets.core import StaticSetGenerator
from jobflow import Flow, job, run_locally
from pymatgen.io.ase import AseAtomsAdaptor

from autoplex.auto.unified.flows import IterativeMaker
from autoplex.data.md.flows import fitted_mlip_md_supported
from autoplex.settings import IterativeFitConfig, RssConfig

has_mace = find_spec("mace") is not None
has_pace = find_spec("pyace") is not None
# MD on a fitted MLIP: atomate2 >= 0.1, i.e. not on Python 3.10
needs_fitted_mlip_md = pytest.mark.skipif(
    not fitted_mlip_md_supported(), reason="MD on a fitted MLIP needs atomate2 >= 0.1"
)

os.environ["OMP_NUM_THREADS"] = "1"


# ---- helpers ---------------------------------------------------------------------------

def _si_small_mocks(jobprefix: str = "") -> tuple[dict, dict]:
    """Mocked VASP runs of the rss_si_config.yaml tests: reference run and input checks per job."""
    names = [f"static_bulk_{i}" for i in range(20)] + ["static_isolated_0"]
    ref_paths = {f"{jobprefix}{name}": f"rss_Si_small/{name}" for name in names}
    checks = {"incar_settings": ["NSW", "ISMEAR"], "check_inputs": ["incar", "potcar"]}
    return ref_paths, dict.fromkeys(ref_paths, checks)


def _run(flow_job, store) -> dict:
    """Run a workflow locally, as the RssMaker tests do, and return its output."""
    run_locally(
        Flow(jobs=[flow_job], output=flow_job.output),
        create_folders=True,
        ensure_success=True,
        store=store,
    )
    return flow_job.output.resolve(store)


def _assert_finished(output: dict, labelled: list[int]):
    """
    Assert that the last round fitted an MLIP, and that round i labelled ``labelled[i]``
    structures (isolated atoms included), with no round after the last of them.
    """
    assert Path(output["mlip_path"]).exists()
    assert output["current_iter"] == len(labelled) - 1
    # labelled_files: the DFT data collected in every round, in order
    assert [len(read(f, index=":")) for f in output["labelled_files"]] == labelled


# ---- the workflow on rss_si_config.yaml ---------------------------------------------------

def test_iterative_workflow(test_dir, mock_vasp, memory_jobstore, clean_dir):
    rss_config = RssConfig.from_file(test_dir / "rss/rss_si_config.yaml")

    rss_job = IterativeMaker(name="rss", config=rss_config).make()
    rss_job = update_user_incar_settings(rss_job, {"NPAR": 8})
    mock_vasp(*_si_small_mocks())

    output = _run(rss_job, memory_jobstore)
    assert rss_job.name == "rss"
    # round 0: 20 cells and the isolated atom; then 1 structure per round, 2 rounds
    _assert_finished(output, labelled=[20 + 1, 1, 1])


def test_iterative_workflow_custom_makers(test_dir, mock_vasp, memory_jobstore, clean_dir):
    rss_config = RssConfig.from_file(test_dir / "rss/rss_si_config.yaml")
    # test the default VASP makers instead
    rss_config.update_parameters({"custom_incar": None, "custom_potcar": None})

    rss_job = IterativeMaker(name="rss", config=rss_config).make()
    rss_job = update_user_incar_settings(rss_job, {"NPAR": 8})
    mock_vasp(*_si_small_mocks())

    output = _run(rss_job, memory_jobstore)
    assert rss_job.name == "rss"
    _assert_finished(output, labelled=[20 + 1, 1, 1])


@pytest.mark.skipif(not has_mace, reason="MACE is not installed")
def test_iterative_workflow_ml_potentials(test_dir, memory_jobstore, clean_dir):
    # the config of the RssMaker test: rss_si_config.yaml with 40 initial structures
    # (its custom_incar differs too, but a force field takes no INCAR)
    rss_config = RssConfig.from_file(test_dir / "rss/rss_si_config.yaml")
    rss_config.update_parameters({"num_of_initial_selected_structs": [40]})

    mace_mp = ForceFieldStaticMaker(force_field_name="MACE-MP-0b3")
    rss_job = IterativeMaker(
        name="rss",
        config=rss_config,
        static_energy_maker=mace_mp,
        static_energy_maker_isolated_atoms=mace_mp,
    ).make()

    output = _run(rss_job, memory_jobstore)
    assert rss_job.name == "rss"
    _assert_finished(output, labelled=[40 + 1, 1, 1])


def test_iterative_workflow_jobprefix(test_dir, mock_vasp, memory_jobstore, clean_dir):
    jobprefix = "testprefix_"
    rss_config = RssConfig.from_file(test_dir / "rss/rss_si_config.yaml")

    # RssMaker takes the prefix in make(), IterativeMaker in its config; the mocked
    # VASP runs only exist under the prefixed job names
    rss_job = IterativeMaker(
        name="rss", config=rss_config, config_kwargs={"jobprefix": jobprefix}
    ).make()
    rss_job = update_user_incar_settings(rss_job, {"NPAR": 8})
    mock_vasp(*_si_small_mocks(jobprefix))

    output = _run(rss_job, memory_jobstore)
    assert rss_job.name == "rss"
    _assert_finished(output, labelled=[20 + 1, 1, 1])


def test_iterativemaker_custom_config_file(test_dir):
    config_model = RssConfig.from_file(test_dir / "rss" / "rss_config.yaml")

    # every setting lands in the group the workflow reads it from
    config = IterativeMaker(config=config_model).config

    assert config.generation.rss.tag == "test"
    assert config.generation.rss.generated_struct_numbers == [9000, 1000]
    assert config.generation.rss.num_processes_buildcell == 64
    assert config.fitting.num_processes_fit == 64
    assert config.generation.rss.device_for_rss == "cuda"
    assert config.dft.isolatedatom_box == [10, 10, 10]
    assert config.dft.dimer_box == [10, 10, 10]
    assert config.selection.first_round == 80 + 20


def test_iterativemaker_device_in_mlip_hypers():
    # MLIPFitMaker takes the device once, from device_for_fitting: a "device" among the
    # MACE hypers may repeat it, but not contradict it
    mace = {"mlip_type": "MACE", "device_for_fitting": "cpu"}

    IterativeMaker(config_kwargs={**mace, "mlip_hypers": {"MACE": {"device": "cpu"}}})
    with pytest.raises(ValueError, match="device_for_fitting"):
        IterativeMaker(config_kwargs={**mace, "mlip_hypers": {"MACE": {"device": "cuda"}}})


# ---- the mock workflow tests: conftest's mock_rss (round 0) and mock_do_rss_iterations
# ---- (round 1) as one IterativeMaker run

# the mocked VASP runs: the 18 bulk cells and the isolated atom
MOCK_REF_PATHS = {
    **{f"static_bulk_{i}": f"rss/Si_bulk_{i + 1}/" for i in range(18)},
    "static_isolated_0": "rss/Si_isolated_1/",
}
MOCK_VASP_KWARGS = {
    name: (
        {"check_inputs": ["incar", "potcar"]}
        if name.startswith("static_bulk")
        else {"incar_settings": {"ISPIN": 2, "KSPACINGS": 2.0}}
    )
    for name in MOCK_REF_PATHS
}

# the settings of mock_rss and mock_do_rss_iterations, by section as in auto_config.yaml
MOCK_SETTINGS = {
    # 20 cells per round (fake_buildcell), relaxed with the MLIP from round 1 on
    "generation": {
        "rss": {
            "tag": "Si",
            "generated_struct_numbers": [20],
            "scalar_pressure_method": "exp",
            "scalar_exp_pressure": 100,
            "scalar_pressure_exponential_width": 0.2,
            "scalar_pressure_low": 0,
            "scalar_pressure_high": 50,
            "max_steps": 100,
            "force_tol": 0.6,
            "stress_tol": 0.6,
            "hookean_repul": False,
            "num_processes_rss": 4,
            "device_for_rss": "cpu",
            "num_groups": 1,
        }
    },
    # round 0: CUR, 18 of the 20 cells; round 1: bcur1s at kt 0.5 (mock_rss hands on
    # kt 0.6, which mock_do_rss_iterations lowers by 0.1)
    "selection": {
        "method": "bcur1s",
        "first_round": 18,
        "per_round": 12,
        "random_seed": 42,
        "initial_kt": 0.5,
        "bcur_params": {
            "soap_paras": {
                "l_max": 3,
                "n_max": 3,
                "atom_sigma": 0.5,
                "cutoff": 4.0,
                "cutoff_transition_width": 1.0,
                "zeta": 4.0,
                "average": True,
                "species": True,
            },
            "frac_of_bcur": 0.8,
            "bolt_max_num": 3000,
        },
    },
    # the INCAR is that of _mock_static_maker
    "dft": {
        "include_isolated_atom": True,
        "e0_spin": True,
        "include_dimer": False,
        "custom_incar": None,
    },
    "dataset": {
        "dft_ref_file": "vasp_ref.extxyz",
        "test_ratio": 0.1,
        "regularization": True,
        "distillation": True,
        # that of mock_do_rss_iterations: mock_rss's 0.7 keeps 9 of the 12 structures
        # of round 1, too few for the test split
        "force_max": 200,
    },
    "fitting": {"mlip_type": "GAP", "num_processes_fit": 4},
    # round 0 and one more round, whatever the test error
    "loop": {"stop_criterion": 1e-14, "max_iteration_number": 1},
}


def _mock_static_maker() -> StaticMaker:
    """
    Return the static maker of mock_rss: its custom_incar on conftest's default maker.

    A maker of its own, as IterativeMaker's custom_incar cannot remove settings (None).
    """
    incar = {
        "ADDGRID": None,
        "ENCUT": 200,
        "EDIFF": 1e-04,
        "ISMEAR": 0,
        "SIGMA": 0.05,
        "PREC": "Normal",
        "ISYM": None,
        "KSPACING": 0.3,
        "NPAR": 8,
        "LWAVE": "False",
        "LCHARG": "False",
        "ENAUG": None,
        "GGA": None,
        "ISPIN": None,
        "LAECHG": None,
        "LELF": None,
        "LORBIT": None,
        "LVTOT": None,
        "NSW": None,
        "SYMPREC": None,
        "NELM": 50,
        "LMAXMIX": None,
        "LASPH": None,
        "AMIN": None,
    }
    return StaticMaker(
        input_set_generator=StaticSetGenerator(user_incar_settings=incar),
        run_vasp_kwargs={"handlers": ()},
    )


def _mock_maker(**overrides) -> IterativeMaker:
    """IterativeMaker with MOCK_SETTINGS and ``overrides`` (any setting, by name or by section)."""
    return IterativeMaker(
        config=IterativeFitConfig().with_overrides(MOCK_SETTINGS),
        config_kwargs=overrides,
        static_energy_maker=_mock_static_maker(),
    )


@pytest.fixture
def fake_buildcell(monkeypatch, test_dir):
    """
    Replace buildcell by the cells of data/rss.extxyz (the first ``struct_number``, of 20).

    These are the cells mock_rss samples from, and buildcell need not be installed.
    """
    from autoplex.data.rss.jobs import RandomizedStructure

    # bare cells, as buildcell writes them: no energies, forces or config types
    cells = [
        Atoms(atoms.numbers, atoms.positions, cell=atoms.cell, pbc=True)
        for atoms in read(test_dir / "data/rss.extxyz", index=":")
    ]

    @job
    def make(self):
        write(self.output_file_name, cells[: self.struct_number], format="extxyz")
        return str(Path.cwd() / self.output_file_name)

    monkeypatch.setattr(RandomizedStructure, "make", make)


def test_mock_workflow_for_GAP(mock_vasp, fake_buildcell, memory_jobstore, clean_dir):
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    output = _run(_mock_maker().make(), memory_jobstore)

    # round 0: 18 cells and the isolated atom; round 1: 12 of the relaxed structures
    _assert_finished(output, labelled=[18 + 1, 12])


@pytest.mark.skipif(not has_pace, reason="Pacemaker is not installed")
def test_mock_workflow_for_PACE(mock_vasp, fake_buildcell, memory_jobstore, clean_dir):
    """The cycle fit -> RSS -> selection -> refit with Pacemaker (P-ACE)."""
    pace_hypers = {
        "cutoff": 5.0,  # must match rcut below
        "fit": {
            "optimizer": "BFGS",
            "maxiter": 10,
            "repulsion": "auto",
            "trainable_parameters": "ALL",
            "loss": {
                "kappa": 0.75,
                "L1_coeffs": 1.0e-08,
                "L2_coeffs": 1.0e-08,
                "w0_rad": 1.0e-08,
                "w1_coeffs": 0,
                "w1_rad": 1.0e-08,
                "w2_coeffs": 0,
                "w2_rad": 1.0e-08,
            },
        },
        "potential": {
            "elements": ["Si"],
            "deltaSplineBins": 0.001,
            "embeddings": {
                "ALL": {
                    "npot": "FinnisSinclairShiftedScaled",
                    "fs_parameters": [1, 1, 7.5577, 0.101],
                    "ndensity": 2,
                    "rho_core_cut": 3000,
                    "drho_core_cut": 500,
                }
            },
            "bonds": {
                "ALL": {
                    "radbase": "SBessel",
                    "radparameters": [3.3135],
                    "rcut": 5.0,  # slightly reduced rcut for the small cells
                    "dcut": 0.0189,
                    "NameofCutoffFunction": "cos",
                }
            },
            "functions": {  # low order for stability
                "ALL": {"nradmax_by_orders": [15, 3], "lmax_by_orders": [0, 2]},
                "number_of_functions_per_element": 100,
            },
        },
        "backend": {
            "evaluator": "tensorpot",
            "batch_size_training": 5,
            "batch_size_evaluation": 5,
            "display_step": 1,
        },
    }
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    maker = _mock_maker(
        mlip_type="P-ACE", distillation=False, mlip_hypers={"P-ACE": pace_hypers}
    )
    output = _run(maker.make(), memory_jobstore)

    _assert_finished(output, labelled=[18 + 1, 12])


@pytest.mark.skipif(not has_mace, reason="MACE is not installed")
def test_mock_workflow_for_mace(mock_vasp, fake_buildcell, memory_jobstore, clean_dir):
    mace_hypers = {
        "hidden_irreps": "32x0e + 32x1o",
        "r_max": 3.0,
        "batch_size": 5,
        "max_num_epochs": 10,
        "start_swa": 5,
        "ema_decay": 0.99,
        "correlation": 3,
        "loss": "huber",
        "default_dtype": "float32",
        "device": "cpu",
    }
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    # the fit runs on device_for_fitting; the "device" of the hypers only repeats it
    maker = _mock_maker(
        mlip_type="MACE", device_for_fitting="cpu", mlip_hypers={"MACE": mace_hypers}
    )
    output = _run(maker.make(), memory_jobstore)

    _assert_finished(output, labelled=[18 + 1, 12])


def test_mock_workflow_multi_node(mock_vasp, fake_buildcell, memory_jobstore, clean_dir):
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    # the relaxations of round 1 in 2 groups (jobs)
    output = _run(_mock_maker(num_groups=2).make(), memory_jobstore)

    _assert_finished(output, labelled=[18 + 1, 12])


# ---- MD (generation.md): the mock workflow with MD alone, and with RSS and MD together,
# ---- on a small GAP or MACE: every round refits the MLIP

# the example configuration of the repository
AUTO_CONFIG = Path(__file__).parents[3] / "configs" / "auto_config.yaml"
# the MD starts from the conventional diamond cell (8 atoms) while nothing is labelled
SI = AseAtomsAdaptor.get_structure(bulk("Si", "diamond", a=5.43, cubic=True))
# atomate2's MD job, one per MD run
MD_JOB = ForceFieldMDMaker().name
# the force field atomate2 records for an MD on a fitted MLIP: autoplex's loader
FITTED_MLIP = "load_mlip_calculator"

# Fast settings on top of those of the RSS mock tests (MOCK_SETTINGS): every round
# refits the MLIP, so a small GAP (the default SOAP takes ~30 s per fit); and per round
# the fewest structures the stratified test split takes (11, not 18 and 12)
FAST = {
    "mlip_hypers": {"GAP": {"soap": {"l_max": 3, "n_max": 4, "n_sparse": 50}}},
    "first_round": 11,
    "per_round": 11,
}

# a small MACE, fast to fit: that of test_mock_workflow_for_mace, with 3 epochs (not 10)
MACE_HYPERS = {
    "hidden_irreps": "32x0e + 32x1o",
    "r_max": 3.0,
    "batch_size": 5,
    "max_num_epochs": 3,
    "start_swa": 2,
    "ema_decay": 0.99,
    "correlation": 3,
    "loss": "huber",
    "default_dtype": "float32",
}


def _gap(test_dir) -> dict:
    """The small Si GAP of the test data, as the force field of an MD."""
    return {
        "force_field_name": "MLFF.GAP",
        "calculator_kwargs": {"param_filename": str(test_dir / "fitting/GAP/gap_file.xml")},
    }


def _md_settings(force_field: dict = None, n_steps: int = 10, **settings) -> dict:
    """
    MD settings: ``n_steps`` of NVT at 1000 K (n_steps + 1 frames) on ``force_field``.

    ``force_field`` holds atomate2 keywords; without it, the MD has no force field of
    its own and runs on the fitted MLIP.
    """
    return {
        "force_field_md": {
            "force_field_name": None,
            **(force_field or {}),
            "ensemble": "nvt",
            "dynamics": "langevin",
            "temperature": 1000,
            "n_steps": n_steps,
            "time_step": 1.0,
        },
        **settings,
    }


def _fast_maker(generation: dict, **overrides) -> IterativeMaker:
    """``_mock_maker`` with FAST settings and ``generation``."""
    return _mock_maker(generation=generation, **{**FAST, **overrides})


def _md_maker(md: dict, **overrides) -> IterativeMaker:
    """``_fast_maker`` with MD (``md``) instead of RSS."""
    return _fast_maker({"rss": None, "md": md}, **overrides)


def _config_types(output: dict) -> list[Counter]:
    """How many structures of each config type every round labelled."""
    return [Counter(atoms.info["config_type"] for atoms in read(path, index=":")) for path in output["labelled_files"]]


def _md_runs(store) -> list[int]:
    """How many MD runs (trajectories) every round with MD had, round by round."""
    docs = store.query({"name": "collect_md_trajs"}, properties=["output"], sort={"completed_at": 1})
    return [len(doc["output"]) for doc in docs]


def _md_force_fields(store) -> list[str]:
    """The force field of every MD run, in the order the runs finished."""
    docs = store.query({"name": MD_JOB}, properties=["output.forcefield_name"], sort={"completed_at": 1})
    return [doc["output"]["forcefield_name"] for doc in docs]


def _start_types(output: dict) -> list[str]:
    """The config type of every structure an MD started from (the input structure aside)."""
    labelled = [atoms for path in output["labelled_files"] for atoms in read(path, index=":")]
    return [labelled[i].info["config_type"] for i in output["md_start_indices"]]


# ---- MD settings -----------------------------------------------------------------------

def test_iterativemaker_md_config_file():
    # the MD settings of the example configuration land in generation.md
    config = IterativeMaker(config=AUTO_CONFIG).config
    md = config.generation.md

    assert config.methods == ["rss", "md"]
    assert md.force_field_md["force_field_name"] == "MLFF.MACE_MPA_0"
    assert md.temperature_list == [3000, 1500, 300]
    assert md.volume_custom_scale_factors == [0.95, 1.0, 1.05]
    assert md.supercell_matrix == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert (md.num_starting_structures, md.switch_to_mlip_at) == (1, 3)

    # MD settings by name, or by section as in the file; the others stay
    overrides = {"switch_to_mlip_at": 1, "generation": {"md": {"temperature_list": [500]}}}
    md = IterativeMaker(config=AUTO_CONFIG, config_kwargs=overrides).config.generation.md
    assert (md.switch_to_mlip_at, md.temperature_list) == (1, [500])
    assert md.supercell_matrix == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]


def test_md_alone_needs_a_force_field_or_a_fitted_mlip():
    # without a force field of its own, the MD runs on the fitted MLIP, which round 0 lacks
    md_alone = {"generation": {"rss": None, "md": _md_settings()}}
    with pytest.raises(ValueError, match="no fitted MLIP yet"):
        IterativeMaker(config_kwargs=md_alone)

    # a resumed run has one
    resumed = IterativeMaker(config_kwargs={**md_alone, "train_from_scratch": False})
    assert resumed.config.methods == ["md"]


# ---- MD alone: the mock workflow of the RSS tests, with MD instead of RSS --------------

def test_md_workflow(test_dir, mock_vasp, memory_jobstore, clean_dir):
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    # 3 rounds, the MD on the GAP of the test data; from round 1 on, 2 MD runs per round
    # (as num_groups for RSS, several MD jobs per round)
    md = _md_settings(_gap(test_dir), num_starting_structures=2)
    output = _run(_md_maker(md, max_iteration_number=2).make(SI), memory_jobstore)

    # round 0: the 11 frames of its MD and the isolated atom; then 11 frames per round
    _assert_finished(output, labelled=[11 + 1, 11, 11])
    assert _config_types(output) == [Counter(md=11, IsolatedAtom=1), Counter(md=11), Counter(md=11)]

    # round 0 starts from the input structure, every later round from 2 labelled structures
    assert _md_runs(memory_jobstore) == [1, 2, 2]
    # always on the force field of the settings (switch_to_mlip_at: None)
    assert set(_md_force_fields(memory_jobstore)) == {"MLFF.GAP"}

    # the starts: bulk structures labelled before their round, none twice
    starts = output["md_start_indices"]
    assert len(set(starts)) == len(starts) == 4
    assert _start_types(output) == ["md"] * 4
    assert max(starts[:2]) < 11 + 1  # round 1: from those of round 0
    assert max(starts[2:]) < 11 + 1 + 11  # round 2: from those of rounds 0 and 1


@pytest.mark.skipif(not has_mace, reason="MACE is not installed")
def test_md_workflow_on_a_foundation_model(mock_vasp, memory_jobstore, clean_dir):
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    # the default kind of MD: on a foundation model, which needs no model file (round 0)
    md = _md_settings({"force_field_name": "MLFF.MACE_MP_0B3"})
    output = _run(_md_maker(md, max_iteration_number=0).make(SI), memory_jobstore)

    _assert_finished(output, labelled=[11 + 1])
    assert _md_force_fields(memory_jobstore) == ["MLFF.MACE_MP_0B3"]


@pytest.mark.skipif(not has_mace, reason="MACE is not installed")
@needs_fitted_mlip_md
def test_mock_md_workflow_for_mace(test_dir, mock_vasp, memory_jobstore, clean_dir):
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    # round 0 on the GAP of the test data, round 1 on the MACE fitted in round 0. 21
    # frames, as the Boltzmann selection of round 1 takes 11 of them, but never all
    md = _md_settings(_gap(test_dir), n_steps=20, switch_to_mlip_at=1)
    maker = _md_maker(md, mlip_type="MACE", device_for_fitting="cpu", mlip_hypers={"MACE": MACE_HYPERS})

    output = _run(maker.make(SI), memory_jobstore)

    _assert_finished(output, labelled=[11 + 1, 11])
    assert _md_force_fields(memory_jobstore) == ["MLFF.GAP", FITTED_MLIP]


# ---- RSS and MD together ---------------------------------------------------------------

@needs_fitted_mlip_md
def test_mixed_rss_md_workflow(test_dir, mock_vasp, fake_buildcell, memory_jobstore, clean_dir):
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    # as configs/auto_config.yaml, small: 6 RSS cells and MDs of 6 frames per round, on
    # the GAP of the test data in round 0 and on the fitted GAP from round 1 on. Round 0
    # keeps every candidate, so it labels those of both methods; it has one MD start (the
    # input), round 1 three. Their 18 frames make sure that bcur1s (round(0.8 * N) of N)
    # finds the 11 of round 1, as the tiny fitted GAP leaves few RSS relaxations
    md = _md_settings(_gap(test_dir), n_steps=5, switch_to_mlip_at=1, num_starting_structures=3)
    generation = {"rss": {"generated_struct_numbers": [6], "max_steps": 20}, "md": md}
    output = _run(_fast_maker(generation, first_round=None).make(SI), memory_jobstore)

    _assert_finished(output, labelled=[6 + 6 + 1, 11])
    # each method labelled by its own config type: RSS by the round's (round 1 at
    # kt 0.5: traj_early), MD as md
    round_0, round_1 = _config_types(output)
    assert round_0 == Counter(initial=6, md=6, IsolatedAtom=1)
    assert set(round_1) <= {"traj_early", "md"}

    # round 1's MDs from structures of round 0, on the GAP fitted in round 0
    assert _md_runs(memory_jobstore) == [1, 3]
    assert _md_force_fields(memory_jobstore) == ["MLFF.GAP"] + 3 * [FITTED_MLIP]
    assert len(set(output["md_start_indices"])) == 3
    assert max(output["md_start_indices"]) < 6 + 6 + 1


@needs_fitted_mlip_md
def test_mixed_rss_md_workflow_md_without_force_field(mock_vasp, fake_buildcell, memory_jobstore, clean_dir):
    mock_vasp(MOCK_REF_PATHS, MOCK_VASP_KWARGS)

    # an MD without a force field of its own (e.g. no foundation model) waits for the
    # first fitted MLIP: round 0 runs RSS alone (11 cells, all kept). The 16 MD frames of
    # round 1 alone make the 11 it selects (see above)
    generation = {
        "rss": {"generated_struct_numbers": [11], "max_steps": 20},
        "md": _md_settings(n_steps=15),
    }
    output = _run(_fast_maker(generation, first_round=None).make(SI), memory_jobstore)

    _assert_finished(output, labelled=[11 + 1, 11])
    round_0, round_1 = _config_types(output)
    assert round_0 == Counter(initial=11, IsolatedAtom=1)
    assert set(round_1) <= {"traj_early", "md"}

    # one MD, in round 1, on the GAP fitted in round 0, from an RSS structure of round 0
    assert _md_runs(memory_jobstore) == [1]
    assert _md_force_fields(memory_jobstore) == [FITTED_MLIP]
    assert _start_types(output) == ["initial"]
