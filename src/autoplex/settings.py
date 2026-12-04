"""Settings for autoplex."""

from __future__ import annotations

import difflib
import logging
import warnings
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

from monty.serialization import loadfn
from pydantic import Field, create_model, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from autoplex._basemodel import AutoplexBaseModel
from autoplex.fitting.mlip_hypers import MLIPHypers

if TYPE_CHECKING:
    from typing_extensions import Self

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

__all__ = [
    "AutoplexSettings",
    "GenerationConfig",
    "IterativeFitConfig",
    "MDConfig",
    "MLIPHypers",
    "Method",
    "RssConfig",
]

_DEFAULT_CONFIG_FILE_PATH = "~/.autoplex.yaml"
_ENV_PREFIX = "autoplex_"


class AutoplexSettings(BaseSettings):
    """Model describing the autoplex-related commands.

    The following code has been taken and modified from
    https://github.com/materialsproject/atomate2/blob/main/src/atomate2/settings.py
    The code has been released under BSD 3-Clause License
    and the following copyright applies:
    atomate2 Copyright (c) 2015, The Regents of the University of
    California, through Lawrence Berkeley National Laboratory (subject
    to receipt of any required approvals from the U.S. Dept. of Energy).
    All rights reserved.
    """

    CONFIG_FILE: str = Field(
        _DEFAULT_CONFIG_FILE_PATH, description="File to load alternative defaults from."
    )
    CASTEP_CMD: str = Field(default="castep", description="command to run castep.")
    CASTEP_KEYWORDS: Path = Field(
        default=Path(__file__).parent / "misc" / "castep" / "castep_keywords.json"
    )

    model_config = SettingsConfigDict(env_prefix=_ENV_PREFIX)

    @model_validator(mode="before")
    @classmethod
    def load_default_settings(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Load settings from file or environment variables.

        Loads settings from a root file if available and uses that as defaults in
        place of built-in defaults.

        This allows setting of the config file path through environment variables.
        """
        config_file_path = values.get(key := "CONFIG_FILE", _DEFAULT_CONFIG_FILE_PATH)
        env_var_name = f"{_ENV_PREFIX.upper()}{key}"
        config_file_path = Path(config_file_path).expanduser()

        new_values = {}
        if config_file_path.exists():
            if config_file_path.stat().st_size == 0:
                warnings.warn(
                    f"Using {env_var_name} at {config_file_path} but it's empty",
                    stacklevel=2,
                )
            else:
                try:
                    new_values.update(loadfn(config_file_path))
                except ValueError:
                    raise SyntaxError(
                        f"{env_var_name} at {config_file_path} is unparsable"
                    ) from None
        # warn if config path is not the default but file doesn't exist
        elif config_file_path != Path(_DEFAULT_CONFIG_FILE_PATH).expanduser():
            warnings.warn(
                f"{env_var_name} at {config_file_path} does not exist", stacklevel=2
            )

        return new_values | values


# RSS Configuration


class ResumeFromPreviousState(AutoplexBaseModel):
    """
    A model describing the state information.

    Useful to resume a previously interrupted or saved RSS workflow.
    When 'train_from_scratch' is set to False, this parameter is mandatory
    for the workflow to pick up from a saved state.
    """

    test_error: float | None = Field(
        default=None,
        description="The test error from the last completed training step.",
    )
    pre_database_dir: str | None = Field(
        default=None,
        description="Path to the directory containing the pre-existing database for resuming",
    )
    mlip_path: str | None = Field(
        default=None, description="Path to the file of a previous MLIP model."
    )
    isolated_atom_energies: dict | None = Field(
        default=None,
        description="A dictionary with isolated atom energy values mapped to atomic numbers",
    )


class SoapParas(AutoplexBaseModel):
    """A model describing the SOAP parameters."""

    l_max: int = Field(default=12, description="Maximum degree of spherical harmonics")
    n_max: int = Field(
        default=12, description="Maximum number of radial basis functions"
    )
    atom_sigma: float = Field(default=0.0875, description="idth of Gaussian smearing")
    cutoff: float = Field(default=10.5, description="Radial cutoff distance")
    cutoff_transition_width: float = Field(
        default=1.0, description="Width of the transition region for the cutoff"
    )
    zeta: float = Field(default=4.0, description="Exponent for dot-product SOAP kernel")
    average: bool = Field(
        default=True, description="Whether to average the SOAP vectors"
    )
    species: bool = Field(
        default=True, description="Whether to consider species information"
    )


class BcurParams(AutoplexBaseModel):
    """A model describing the parameters for the BCUR method."""

    soap_paras: SoapParas = Field(default_factory=SoapParas)
    frac_of_bcur: float = Field(
        default=0.8, description="Fraction of Boltzmann CUR selections"
    )
    bolt_max_num: int = Field(
        default=3000, description="Maximum number of Boltzmann selections"
    )


class BuildcellOptions(AutoplexBaseModel):
    """A model describing the parameters for buildcell."""

    ABFIX: bool = Field(default=False, description="Whether to fix the lattice vectors")
    NFORM: str | None = Field(default=None, description="The number of formula units")
    SYMMOPS: str | None = Field(
        default=None,
        description="	Build structures having a specified "
        "number of symmetry operations. For crystals, "
        "the allowed values are (1,2,3,4,6,8,12,16,24,48). "
        "For clusters (indicated with #CLUSTER), the allowed "
        "values are (1,2,3,5,4,6,7,8,9,10,11,12,24). "
        "Ranges are allowed (e.g., #SYMMOPS=1-4).",
    )
    SYSTEM: (
        None
        | Literal["Rhom", "Tric", "Mono", "Cubi", "Hexa", "Orth", "Tetra"]
        | set[Literal["Rhom", "Tric", "Mono", "Cubi", "Hexa", "Orth", "Tetra"]]
    ) = Field(default=None, description="Enforce a crystal system")
    SLACK: float | None = Field(default=None, description="The slack factor")
    OCTET: bool = Field(
        default=False,
        description="Check number of valence electrons is a multiple of eight",
    )
    OVERLAP: float | None = Field(default=None, description="The overlap factor")
    MINSEP: str | None = Field(default=None, description="The minimum separation")


class CustomIncar(AutoplexBaseModel):
    """A model describing the INCAR parameters."""

    ISMEAR: int = 0
    SIGMA: float = 0.05
    PREC: str = "Accurate"
    ADDGRID: str = ".TRUE."
    EDIFF: float = 1e-07
    NELM: int = 250
    LWAVE: str = ".FALSE."
    LCHARG: str = ".FALSE."
    ALGO: str = "Normal"
    AMIX: float | None = None
    LREAL: str = ".FALSE."
    ISYM: int = 0
    ENCUT: float = 520.0
    KSPACING: float = 0.2
    GGA: str | None = None
    KPAR: int = 8
    NCORE: int = 16
    LSCALAPACK: str = ".FALSE."
    LPLANE: str = ".FALSE."


class RssConfig(AutoplexBaseModel):
    """A model describing the complete RSS configuration."""

    jobprefix: str | None = Field(
        default="",
        description="Name of the calculation used in the jobmanager as prefix.",
    )
    tag: str | None = Field(
        default=None,
        description="Tag of systems. It can also be used for setting up elements "
        "and stoichiometry. For example, the tag of 'SiO2' will be recognized "
        "as a 1:2 ratio of Si to O and passed into the parameters of buildcell. "
        "However, note that this will be overwritten if the stoichiometric ratio "
        "of elements is defined in the 'cell_seed_paths' or 'buildcell_options'",
    )
    train_from_scratch: bool = Field(
        default=True,
        description="If True, it starts the workflow from scratch "
        "If False, it resumes from a previous state.",
    )
    resume_from_previous_state: ResumeFromPreviousState = Field(
        default_factory=ResumeFromPreviousState
    )
    generated_struct_numbers: list[int, int] = Field(
        default_factory=lambda: [10000],
        description="Expected number of generated "
        "randomized unit cells by buildcell.",
    )
    builder: str | None = Field(
        default="buildcell",
        description="Builder to be used for generating random structures. "
        "Currently only accepts 'buildcell' or 'custom'. Defaults to buildcell",
    )
    custom_builder_cmd: str | None = Field(
        default=None,
        description="Command to be called when using 'custom' option for builder. "
        "Must be either an absolute path to executable, or accessible via $PATH",
    )
    custom_builder_args: str | dict[str, str] | None = Field(
        default=None, description="Arguments to be passed to the custom builder command"
    )
    pass_index_to_builder: bool = Field(
        default=False,
        description="Whether the process index should be included in the final argument "
        "string for the custom builder command (the index will always be appended as the "
        "last argument)",
    )
    cell_seed_paths: list[str] | None = Field(
        default=None, description="Custom buildcell control files."
    )
    buildcell_options: list[BuildcellOptions] | None = Field(
        default=None, description="Customized parameters for buildcell."
    )
    fragment_file: str | None = Field(default=None, description="")
    fragment_numbers: list[int] | None = Field(
        default=None,
        description="Numbers of each fragment to be included in the random structures. "
        "Defaults to 1 for all specified.",
    )
    num_processes_buildcell: int = Field(
        default=128, description="Number of processes for buildcell."
    )
    num_of_initial_selected_structs: list[int, int] = Field(
        default_factory=lambda: [100],
        description="Number of structures to be sampled directly "
        "from the buildcell-generated randomized cells.",
    )
    num_of_rss_selected_structs: int = Field(
        default=100,
        description="Number of structures to be selected from each RSS iteration.",
    )
    initial_selection_enabled: bool = Field(
        default=True,
        description="If true, sample structures from initially generated "
        "randomized cells using CUR.",
    )
    rss_selection_method: Literal["bcur1s", "bcur2i"] | None = Field(
        default="bcur2i",
        description="Method for selecting samples from the RSS trajectories: "
        "Boltzmann flat histogram in enthalpy first, then CUR. Options are as follows",
    )
    bcur_params: BcurParams = Field(
        default_factory=BcurParams, description="Parameters for the BCUR method."
    )
    random_seed: int | None = Field(
        default=None, description="A seed to ensure reproducibility of CUR selection."
    )
    include_isolated_atom: bool = Field(
        default=True,
        description="Perform single-point calculations for isolated atoms.",
    )
    isolatedatom_box: list[float, float, float] = Field(
        default_factory=lambda: [20.0, 20.0, 20.0],
        description="List of the lattice constants for an "
        "isolated atom configuration.",
    )
    e0_spin: bool = Field(
        default=False,
        description="Include spin polarization in isolated atom and dimer calculations",
    )
    include_dimer: bool = Field(
        default=True,
        description="Perform single-point calculations for dimers only once",
    )
    dimer_box: list[float, float, float] = Field(
        default_factory=lambda: [20.0, 20.0, 20.0],
        description="The lattice constants of a dimer box.",
    )
    dimer_range: list[float, float] = Field(
        default_factory=lambda: [1.0, 5.0],
        description="The range of the dimer distance.",
    )
    dimer_num: int = Field(
        default=21,
        description="Number of different distances to consider for dimer calculations.",
    )
    custom_incar: CustomIncar | None = Field(
        default_factory=CustomIncar,
        description="Custom VASP input parameters. "
        "If provided, will update the default parameters",
    )
    custom_potcar: str | None = Field(
        default=None,
        description="POTCAR settings to update. Keys are element symbols, "
        "values are the desired POTCAR labels.",
    )
    dft_ref_file: str = Field(
        default="dft_ref.extxyz", description="Reference file for VASP data"
    )
    config_types: list[str] = Field(
        default_factory=lambda: ["initial", "traj_early", "traj"],
        description="Configuration types for the VASP calculations",
    )
    rss_group: list[str] | str = Field(
        default_factory=lambda: ["traj"],
        description="Group of configurations for the RSS calculations",
    )
    test_ratio: float = Field(
        default=0.1,
        description="The proportion of the test set after splitting the data",
    )
    disable_testing: bool = Field(
        default=False,
        description="Whether to disable running the model on test set for the run.",
    )
    regularization: bool = Field(
        default=True,
        description="Whether to apply regularization. This only works for GAP to date.",
    )
    retain_existing_sigma: bool = Field(
        default=False,
        description="Whether to retain the existing sigma values for specific configuration types."
        "If True, existing sigma values for specific configurations will remain unchanged",
    )
    scheme: Literal["linear-hull", "volume-stoichiometry"] | None = Field(
        default="linear-hull", description="Method to use for regularization"
    )
    reg_minmax: list[list[float]] = Field(
        default_factory=lambda: [
            [0.1, 1],
            [0.001, 0.1],
            [0.0316, 0.316],
            [0.0632, 0.632],
        ],
        description="List of tuples of (min, max) values for energy, force, "
        "virial sigmas for regularization",
    )
    distillation: bool = Field(
        default=False, description="Whether to apply data distillation"
    )
    force_max: float | None = Field(
        default=None, description="Maximum force value to exclude structures"
    )
    force_label: str | None = Field(
        default=None, description="The label of force values to use for distillation"
    )
    pre_database_dir: str | None = Field(
        default=None, description="Directory where the previous database was saved."
    )
    mlip_type: Literal["GAP", "J-ACE", "P-ACE", "NEQUIP", "M3GNET", "MACE"] = Field(
        default="GAP", description="MLIP to be fitted"
    )
    ref_energy_name: str = Field(
        default="REF_energy", description="Reference energy name."
    )
    ref_force_name: str = Field(
        default="REF_forces", description="Reference force name."
    )
    ref_virial_name: str = Field(
        default="REF_virial", description="Reference virial name."
    )
    auto_delta: bool = Field(
        default=True,
        description="Whether to automatically calculate the delta value for GAP terms.",
    )
    num_processes_fit: int = Field(
        default=32, description="Number of processes used for fitting"
    )
    device_for_fitting: Literal["cpu", "cuda"] = Field(
        default="cpu", description="Device to be used for model fitting"
    )
    scalar_pressure_method: Literal["exp", "uniform"] = Field(
        default="uniform", description="Method for adding external pressures."
    )
    scalar_exp_pressure: int = Field(
        default=1, description="Scalar exponential pressure"
    )
    scalar_pressure_exponential_width: float = Field(
        default=0.2, description="Width for scalar pressure exponential"
    )
    scalar_pressure_low: int = Field(
        default=0, description="Lower limit for scalar pressure"
    )
    scalar_pressure_high: int = Field(
        default=25, description="Upper limit for scalar pressure"
    )
    max_steps: int = Field(
        default=300, description="Maximum number of steps for the GAP optimization"
    )
    force_tol: float = Field(
        default=0.01, description="Force residual tolerance for relaxation"
    )
    stress_tol: float = Field(
        default=0.01, description="Stress residual tolerance for relaxation."
    )
    stop_criterion: float = Field(
        default=0.01, description="Convergence criterion for stopping RSS iterations."
    )
    max_iteration_number: int = Field(
        default=25, description="Maximum number of RSS iterations to perform."
    )
    num_groups: int = Field(
        default=6,
        description="Number of structure groups, used for assigning tasks across multiple nodes."
        "For example, if there are 10,000 trajectories to relax and 'num_groups=10',"
        "the trajectories will be divided into 10 groups and 10 independent jobs will be created,"
        "with each job handling 1,000 trajectories.",
    )
    initial_kt: float = Field(
        default=0.3, description="Initial temperature (in eV) for Boltzmann sampling."
    )
    current_iter_index: int = Field(
        default=1, description="Current iteration index for the RSS."
    )
    hookean_repul: bool = Field(
        default=False, description="Whether to apply Hookean repulsion"
    )
    hookean_paras: dict | None = Field(
        default=None,
        description="Parameters for the Hookean repulsion as a "
        "dictionary of tuples.",
    )
    keep_symmetry: bool = Field(
        default=False, description="Whether to preserve symmetry during relaxations."
    )
    remove_traj_files: bool = Field(
        default=False,
        description="Bool indicating whether to remove the RSS trajectory files.",
    )
    num_processes_rss: int = Field(
        default=128, description="Number of processes used for running RSS."
    )
    device_for_rss: Literal["cpu", "cuda"] = Field(
        default="cpu", description="Device to be used for RSS calculations."
    )
    mlip_hypers: MLIPHypers = Field(
        default_factory=MLIPHypers, description="MLIP hyperparameters"
    )

    def __post_init__(self):  # noqa: D105
        if self.jobprefix is None:
            self.jobprefix = ""
        elif self.jobprefix[-1] != "_":
            self.jobprefix = f"{self.jobprefix}_"

    @classmethod
    def from_file(cls, filename: str):
        """Create RSS configuration object from a file."""
        config_params = loadfn(filename)

        # check if config file has the required keys when train_from_scratch is False
        train_from_scratch = config_params.get("train_from_scratch")
        resume_from_previous_state = config_params.get("resume_from_previous_state")

        if not train_from_scratch:
            for key, value in resume_from_previous_state.items():
                if value is None:
                    raise ValueError(
                        f"Value for {key} in `resume_from_previous_state` cannot be None when "
                        f"`train_from_scratch` is set to False"
                    )

        # check if mlip arg is in the config file
        # Needed for backward compatibility with older config files of RSS workflow
        mlip_type = config_params["mlip_type"].replace("-", "_")
        mlip_hypers = MLIPHypers().__getattribute__(mlip_type)

        if "mlip_hypers" not in config_params:
            config_params["mlip_hypers"] = {config_params["mlip_type"]: {}}

        old_config_keys = []
        for arg in config_params:
            mlip_type = config_params["mlip_type"].replace("-", "_")
            if arg in mlip_hypers.model_fields:
                config_params["mlip_hypers"][mlip_type].update(
                    {arg: config_params[arg]}
                )
                old_config_keys.append(arg)

        for key in old_config_keys:
            del config_params[key]

        return cls(**config_params)


# Iterative fit configuration: data generation, labelling and fitting, round by round

# Generation methods; each has a ``_<method>`` builder in StructureGenerationMaker.
Method = Literal["rss", "md"]


def _rss_group(name: str, doc: str, keys: list[str]) -> type[AutoplexBaseModel]:
    """
    Make a group of RssConfig settings, e.g. those of the DFT labelling.

    The fields keep the names, types, defaults and descriptions they have in RssConfig,
    so a group reads like the matching part of an rss_config.yaml.
    """
    fields: dict[str, Any] = {
        key: (RssConfig.model_fields[key].annotation, copy(RssConfig.model_fields[key]))
        for key in keys
    }
    return create_model(
        name, __base__=AutoplexBaseModel, __doc__=doc, __module__=__name__, **fields
    )


DFTConfig = _rss_group(
    "DFTConfig",
    "DFT labelling of the selected structures; isolated atoms and dimers in round 0 only. "
    "RSS structures get config_types (initial in round 0, then the second type while kt > 0.1, "
    "then the last), the structures of other methods their name (e.g. md). The GAP "
    "regularization fits md loosely, all others by their distance to the convex hull.",
    [
        "config_types",
        "include_isolated_atom",
        "isolatedatom_box",
        "e0_spin",
        "include_dimer",
        "dimer_box",
        "dimer_range",
        "dimer_num",
        "custom_incar",
        "custom_potcar",
    ],
)
DatasetConfig = _rss_group(
    "DatasetConfig",
    "Collection of the labelled data into the training and test sets.",
    [
        "dft_ref_file",
        "test_ratio",
        "disable_testing",
        "regularization",
        "retain_existing_sigma",
        "scheme",
        "reg_minmax",
        "distillation",
        "force_max",
        "force_label",
        "pre_database_dir",
    ],
)
FittingConfig = _rss_group(
    "FittingConfig",
    "The MLIP fitted in every round.",
    [
        "mlip_type",
        "mlip_hypers",
        "ref_energy_name",
        "ref_force_name",
        "ref_virial_name",
        "auto_delta",
        "num_processes_fit",
        "device_for_fitting",
    ],
)
LoopConfig = _rss_group(
    "LoopConfig",
    "When the rounds stop, and where an earlier run resumes.",
    [
        "stop_criterion",
        "max_iteration_number",
        "train_from_scratch",
        "resume_from_previous_state",
        "current_iter_index",
    ],
)


class MDConfig(AutoplexBaseModel):
    """
    MD settings: atomate2's ForceFieldMDMaker, run by autoplex's ScaledMDMaker.

    Every round, the MD starts from the ``num_starting_structures`` structures of the
    dataset so far that are closest to its convex hull (that of the GAP regularization,
    ``dataset.scheme``; lowest energy per atom among
    equally close ones) and that no MD has run on yet; from the input structure while
    there is no dataset.

    Without a force field of its own (``force_field_md`` with ``force_field_name``
    null or left out), e.g. without a foundation model, the MD always runs on the MLIP
    fitted in the round before, so it starts in round 1 (round 0, which has none, needs
    another method, e.g. RSS), or in the first round of a resumed run.
    """

    force_field_md: dict[str, Any] = Field(
        default_factory=lambda: {
            "force_field_name": "MLFF.MACE_MPA_0",
            "ensemble": "nvt",
        },
        description="Keyword arguments for atomate2's ForceFieldMDMaker: "
        "force field, ensemble, time step, ... force_field_name null (or left out): no "
        "force field of its own, so the MD runs on the fitted MLIP, from round 1 on.",
    )
    temperature_list: list[float] = Field(
        default_factory=list,
        description="Stage temperatures of a quench or anneal profile; "
        "empty: the temperature of force_field_md.",
    )
    eqm_step_list: list[int] | None = Field(
        default=None, description="MD steps to hold each stage temperature."
    )
    rate_list: list[float] | None = Field(
        default=None, description="MD steps per kelvin for each ramp between stages."
    )
    ramp_step_list: list[int] | None = Field(
        default=None, description="MD steps for each ramp between stages."
    )
    volume_custom_scale_factors: list[float] | None = Field(
        default=None, description="Volume scale factors; one MD per factor."
    )
    supercell_matrix: list[list[int]] | None = Field(
        default=None,
        description="Supercell matrix ScaledMDMaker applies to the starting structures, "
        "except to MD frames, which already are supercells.",
    )
    num_starting_structures: int = Field(
        default=1,
        ge=1,
        description="Number of structures the MD starts from per round: those of the "
        "dataset so far closest to its convex hull that no MD ran on yet. Each runs "
        "once per volume scale factor. Round 0 without a dataset: the input structure only.",
    )
    switch_to_mlip_at: int | None = Field(
        default=None,
        description="Round from which on the MD runs on the MLIP fitted in the round "
        "before, instead of the force field of force_field_md; None: never. An MD "
        "without a force field of its own always runs on the fitted MLIP.",
    )

    @property
    def has_own_force_field(self) -> bool:
        """Whether the MD has a force field of its own; without one, it needs a fitted MLIP."""
        return self.force_field_md.get("force_field_name") is not None


class SelectionConfig(AutoplexBaseModel):
    """How many and which candidates of a round are selected for labelling."""

    method: Literal["cur", "random", "uniform", "bcur1s", "bcur2i"] = Field(
        default="cur",
        description="Selection algorithm (see sample_data). bcur1s and bcur2i weight the "
        "candidates by their MLIP enthalpy (Boltzmann), so they apply from round 1 on; "
        "round 0 uses cur instead.",
    )
    first_round: int | None = Field(
        default=100,
        description="Structures selected in round 0, from the candidates of all methods "
        "together; None keeps every candidate.",
    )
    per_round: int = Field(
        default=100,
        description="Structures selected in every later round, from the candidates of all "
        "methods together.",
    )
    random_seed: int | None = Field(
        default=None, description="Seed for a reproducible selection."
    )
    initial_kt: float = Field(
        default=0.3,
        description="Boltzmann temperature kt (eV) of the first round with an MLIP (round 1, "
        "or after resuming from a state without kt); as in RssMaker, it drops by 0.1 per round, "
        "down to 0.1. While kt > 0.1, rounds are labelled as the second config type "
        "(e.g. traj_early), then as the last one.",
    )
    bcur_params: BcurParams = Field(
        default_factory=BcurParams,
        description="Parameters of the (Boltzmann) CUR selection.",
    )


def _unknown_setting(name: str, known: list[str], where: str) -> str:
    """Return the error message for an unknown setting, with the closest known names."""
    close = difflib.get_close_matches(name, known, n=3)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    return f"Unknown setting {name!r} in {where}.{hint}"


class _SectionedConfig(AutoplexBaseModel):
    """
    Settings in sections, as in auto_config.yaml; any of them can be overridden.

    ``_SECTIONS`` gives the sections by their path, e.g. "generation.md", in the order
    in which a setting given by its name alone is looked up.
    """

    _SECTIONS: ClassVar[dict[str, type[AutoplexBaseModel]]] = {}

    def with_overrides(self, overrides: dict[str, Any]) -> Self:
        """
        Return a copy with ``overrides``, each given by its section or by its name alone.

        A section takes a dict of its settings, e.g. ``{"md": {"temperature_list":
        [300]}}``, which also adds the section, or a whole new section, e.g. None to
        remove it. A name alone goes to the first section that has it. Unknown names
        raise a ValueError, and the values are validated as in the file. A dict for a
        nested setting (e.g. ``custom_incar``) replaces it as a whole: what it leaves out
        gets its default, as with RssMaker.

        Parameters
        ----------
        overrides : dict[str, Any]
            Settings by name or by section.

        Returns
        -------
        Self
            A new config; this one is left unchanged.
        """
        config = self.model_copy(deep=True)
        groups = {
            path.split(".")[0] for path in self._SECTIONS if "." in path
        }  # e.g. generation
        for name, value in overrides.items():
            if name in self._SECTIONS:
                config._override_section(name, value)
            elif name in groups and isinstance(
                value, dict
            ):  # e.g. {"generation": {"md": {...}}}
                for section, settings in value.items():
                    config._override_section(f"{name}.{section}", settings)
            elif (
                name in type(self).model_fields
            ):  # outside the sections, e.g. jobprefix
                setattr(config, name, value)
            else:
                config._override_setting(name, value)
        return config

    def _override_setting(self, name: str, value: Any) -> None:
        """Set a setting given by its name alone, in the first section that has it."""
        path = next(
            (p for p, model in self._SECTIONS.items() if name in model.model_fields),
            None,
        )
        if path is None:
            known = [
                *type(self).model_fields,
                *(k for m in self._SECTIONS.values() for k in m.model_fields),
            ]
            raise ValueError(_unknown_setting(name, known, type(self).__name__))
        section = self._section(path)
        if section is None:
            raise ValueError(
                f"{name} is a setting of {path}, which this config does not have; "
                "add that section first, as in auto_config.yaml."
            )
        section.update_parameters({name: value})  # validated on assignment

    def _section(self, path: str) -> AutoplexBaseModel | None:
        """Return the section at ``path``, e.g. "generation.md" (None if there is none)."""
        section = self
        for name in path.split("."):
            section = getattr(section, name)
        return section

    def _override_section(self, path: str, settings: Any) -> None:
        """Update section ``path`` with a dict of settings, or replace it (e.g. by None or a file)."""
        if path not in self._SECTIONS:
            raise ValueError(
                f"Unknown section {path}; the sections are {list(self._SECTIONS)}."
            )
        if isinstance(settings, dict):  # every name must belong to the section
            model = self._SECTIONS[path]
            known = [
                *model.model_fields,
                *(["from_file"] if model is RssConfig else []),
            ]
            if unknown := [key for key in settings if key not in known]:
                raise ValueError(_unknown_setting(unknown[0], known, path))
        section = self._section(path)
        if (
            isinstance(settings, dict)
            and "from_file" not in settings
            and section is not None
        ):
            section.update_parameters(settings)
        else:  # a new or replaced section, validated as in the file
            parent, _, name = path.rpartition(".")
            setattr(self._section(parent) if parent else self, name, settings)


class GenerationConfig(_SectionedConfig):
    """
    How the candidates are generated: every method with settings here runs.

    The generation section of auto_config.yaml, which ``StructureGenerationMaker`` takes.
    """

    _SECTIONS: ClassVar[dict[str, type[AutoplexBaseModel]]] = {
        "rss": RssConfig,
        "md": MDConfig,
    }

    rss: RssConfig | None = Field(
        default=None,
        description="RSS settings: an RssConfig, inline or as the path of an "
        "rss_config.yaml (with overrides: {from_file: path, key: value, ...}). Only its "
        "buildcell and relaxation settings are used; the rest comes from the other groups. "
        "Its rss_group is not used: RSS structures are fitted by their distance to the "
        "convex hull in every round, as RssMaker's default (traj).",
    )
    md: MDConfig | None = Field(default=None, description="MD settings.")

    @property
    def methods(self) -> list[str]:
        """The generation methods: those with settings here."""
        return [
            method for method in get_args(Method) if getattr(self, method) is not None
        ]

    @field_validator("rss", mode="before")
    @classmethod
    def load_rss_file(cls, rss: Any) -> Any:
        """Load an rss_config.yaml given by its path, with the overrides next to it."""
        if isinstance(rss, str | Path):
            rss = {"from_file": rss}
        if isinstance(rss, dict) and "from_file" in rss:
            overrides = {key: value for key, value in rss.items() if key != "from_file"}
            rss = RssConfig.from_file(rss["from_file"])
            rss.update_parameters(overrides)
        return rss


class IterativeFitConfig(_SectionedConfig):
    """
    A model describing the iterative fit: data generation, labelling and fitting, round by round.

    Configures ``IterativeMaker``, grouped by the steps of a round. Most settings keep
    their names and defaults from RssConfig; an RssConfig converts into this model with
    ``from_rss_config``.
    """

    jobprefix: str = Field(
        default="",
        description="Name of the calculation used in the jobmanager as prefix.",
    )
    generation: GenerationConfig = Field(
        default_factory=lambda: GenerationConfig(rss=RssConfig()),
        description="Generation methods and their settings; RSS only by default.",
    )
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    dft: DFTConfig = Field(default_factory=DFTConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    fitting: FittingConfig = Field(default_factory=FittingConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)

    # A setting given by its name alone goes to the first section that has it:
    # generation.rss comes last, as the workflow takes the names RssConfig shares with
    # other sections (e.g. include_dimer) from those.
    _SECTIONS: ClassVar[dict[str, type[AutoplexBaseModel]]] = {
        "selection": SelectionConfig,
        "dft": DFTConfig,
        "dataset": DatasetConfig,
        "fitting": FittingConfig,
        "loop": LoopConfig,
        "generation.md": MDConfig,
        "generation.rss": RssConfig,
    }

    @property
    def methods(self) -> list[str]:
        """The generation methods: those with settings under ``generation``."""
        return self.generation.methods

    @model_validator(mode="after")
    def check_methods(self) -> IterativeFitConfig:
        """Check that a generation method is set up, and that round 0 has one that can run."""
        if not self.methods:
            raise ValueError(
                f"generation needs the settings of at least one method: {get_args(Method)}."
            )
        if (
            self.loop.train_from_scratch
            and self.methods == ["md"]
            and not self.generation.md.has_own_force_field
        ):
            raise ValueError(
                "Round 0 has no fitted MLIP yet, so an MD without a force field of its own "
                "(generation.md.force_field_md.force_field_name: null) cannot run in it: add rss "
                "(the MD then starts in round 1), give the MD a force field, or resume from a fitted MLIP."
            )
        return self

    @classmethod
    def from_file(cls, filename: str | Path) -> IterativeFitConfig:
        """
        Load the configuration from a YAML or JSON file.

        A path given for ``generation.rss`` is taken relative to ``filename``.
        """
        params = loadfn(filename)
        rss = (params.get("generation") or {}).get("rss")
        here = Path(filename).parent
        if isinstance(rss, str):
            params["generation"]["rss"] = str(here / rss)
        elif isinstance(rss, dict) and "from_file" in rss:
            rss["from_file"] = str(here / rss["from_file"])
        return cls(**params)

    @classmethod
    def from_rss_config(cls, rss: RssConfig) -> IterativeFitConfig:
        """Convert an RssConfig: RSS only, every group filled from ``rss``."""

        def settings(group: type[AutoplexBaseModel]) -> dict[str, Any]:
            copied = rss.model_copy(deep=True)  # the groups share no objects
            return {key: getattr(copied, key) for key in group.model_fields}

        return cls(
            jobprefix=rss.jobprefix or "",
            generation=GenerationConfig(rss=rss.model_copy(deep=True)),
            selection=SelectionConfig(
                first_round=(
                    sum(rss.num_of_initial_selected_structs)
                    if rss.initial_selection_enabled
                    else None
                ),
                per_round=rss.num_of_rss_selected_structs,
                random_seed=rss.random_seed,
                method=rss.rss_selection_method or "cur",
                initial_kt=rss.initial_kt,
                bcur_params=rss.bcur_params.model_copy(deep=True),
            ),
            dft=DFTConfig(**settings(DFTConfig)),
            dataset=DatasetConfig(**settings(DatasetConfig)),
            fitting=FittingConfig(**settings(FittingConfig)),
            loop=LoopConfig(**settings(LoopConfig)),
        )

    def ignored_rss_settings(self) -> list[str]:
        """
        List the settings that ``generation.rss`` sets but the workflow does not take from it.

        Only settings set explicitly (e.g. in its file) count: those that differ from
        their group, and an rss_group with initial, which would fit RSS structures loosely
        (the workflow fits them as rss_group traj).
        """
        rss = self.generation.rss
        if rss is None:
            return []
        replaced = [
            key
            for group in (self.dft, self.dataset, self.fitting, self.loop)
            for key in type(group).model_fields
            if key in rss.model_fields_set and getattr(rss, key) != getattr(group, key)
        ]
        rss_groups = (
            [rss.rss_group] if isinstance(rss.rss_group, str) else rss.rss_group
        )
        return replaced + (["rss_group"] if "initial" in rss_groups else [])

    def with_overrides(self, overrides: dict[str, Any]) -> IterativeFitConfig:
        """
        Return a copy with ``overrides``: any setting that auto_config.yaml can hold.

        A setting is given by its section, as in the file (e.g. ``{"selection":
        {"per_round": 50}}``, or ``{"generation": {"md": {...}}}``, which also adds a
        method, or removes it with None), or by its name alone (e.g.
        ``{"per_round": 50}``). A name alone goes to the section the workflow reads it
        from: names that RssConfig shares with another section (e.g. ``include_dimer``,
        ``random_seed``) to that section, RSS-only names (e.g. ``max_steps``) to
        ``generation.rss``. Unknown names raise a ValueError, and the values are
        validated as in the file. A dict for a nested setting (e.g. ``custom_incar`` or
        ``bcur_params``) replaces it as a whole: what it leaves out gets its default,
        as with RssMaker.

        Parameters
        ----------
        overrides : dict[str, Any]
            Settings by name or by section.

        Returns
        -------
        IterativeFitConfig
            A new config; this one is left unchanged.
        """
        return super().with_overrides(overrides).check_methods()


SETTINGS = AutoplexSettings()
