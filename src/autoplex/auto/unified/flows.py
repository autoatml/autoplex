"""Iterative flow for automatic data generation and MLIP fitting."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jobflow import Flow, Maker, Response, job

from autoplex.auto.rss.jobs import _DEFAULT_STATIC_ENERGY_MAKER
from autoplex.data.common.flows import DFTStaticLabelling
from autoplex.data.common.jobs import collect_dft_data, preprocess_data
from autoplex.data.md.flows import fitted_mlip_md_supported
from autoplex.data.unified.flows import StructureGenerationMaker
from autoplex.data.unified.jobs import (
    assign_config_types,
    md_starting_structures,
    read_isolated_atom_energies,
    sample_candidates,
)
from autoplex.fitting.common.flows import MLIPFitMaker
from autoplex.settings import IterativeFitConfig, RssConfig

if TYPE_CHECKING:
    from atomate2.forcefields.jobs import ForceFieldStaticMaker
    from atomate2.vasp.jobs.base import BaseVaspMaker
    from pymatgen.core.structure import Structure

    from autoplex.misc.castep.jobs import CastepStaticMaker
    from autoplex.settings import FittingConfig

__all__ = ["IterativeMaker"]


@dataclass
class IterativeMaker(Maker):
    """
    Generate data, label it and fit an MLIP, round by round, until the MLIP is good enough.

    Like ``RssMaker``, but the structures can come from several methods: those with
    settings under ``config.generation`` (RSS and/or MD). Their candidates are selected
    together, so the selection algorithm alone decides the mix of methods.
    Every round generates candidates, selects some, labels them alike (each keeps its
    origin in ``properties["generation_method"]``), and fits ``config.fitting.mlip_type``
    on everything labelled so far.

    - Round 0 starts from scratch, also labels the isolated atoms and dimers (if
      ``config.dft`` asks for them), and selects ``config.selection.first_round``
      structures. Its isolated-atom energies (E0), used in every round, are those it
      labels, or else those of the dataset to start from (``config.dataset.pre_database_dir``).
    - Every later round relaxes its RSS cells with the MLIP of the round before, reuses
      the isolated-atom energies of round 0, and selects ``config.selection.per_round``
      structures. Its MD runs on the force field of ``config.generation.md``, or on the
      MLIP of the round before from round ``config.generation.md.switch_to_mlip_at`` on.
    - Without a force field of its own (``config.generation.md.force_field_md`` with
      ``force_field_name`` null), e.g. without a foundation model, the MD always runs on
      the MLIP of the round before, so it starts in round 1; round 0 runs the other
      methods (RSS). With MD alone, the workflow fails when it is set up, unless it
      resumes from a fitted MLIP.
    - Every round, the MD starts from the ``config.generation.md.num_starting_structures``
      structures of the dataset so far that are closest to its convex hull (that of the
      GAP regularization, ``config.dataset.scheme``) and that no MD has started from
      yet; while nothing is labelled (round 0 without ``config.dataset.pre_database_dir``),
      from the input structure. The structures an MD started from are kept by their index in the
      files of all labelled structures (``md_start_indices`` and ``labelled_files``
      of the round output).
    - Round 0 is labelled as ``config_types[0]``. Later rounds are labelled as
      ``config_types[1]`` while the Boltzmann temperature kt is above 0.1, then as
      ``config_types[-1]``. As in ``RssMaker``, kt starts at
      ``config.selection.initial_kt`` in round 1 (and after resuming from a state
      without kt) and drops by 0.1 per round, down to 0.1.
    - Every labelled structure gets ``RssMaker``'s default ``rss_group`` traj, so the
      GAP regularization fits it by its distance to the convex hull, except MD frames
      (config type md), which it fits loosely. ``generation.rss.rss_group`` is not used.
    - The loop stops once the test error is at most ``config.loop.stop_criterion``, or
      after ``config.loop.max_iteration_number`` rounds on top of round 0.
    - With ``config.loop.train_from_scratch`` False, an earlier run resumes: round 0 is
      skipped, and the next round builds on ``config.loop.resume_from_previous_state``,
      the output of the last finished round. Give all of it: then its ``kt``,
      ``labelled_files`` and ``md_start_indices`` carry on, and the run goes on with
      the round after its ``current_iter`` (``config.loop.current_iter_index`` for a
      state without one). Only ``pre_database_dir``, ``mlip_path`` and
      ``isolated_atom_energies`` are required.

    Parameters
    ----------
    name : str
        Name of the maker.
    config : IterativeFitConfig | RssConfig | str | Path
        Settings of the workflow: an IterativeFitConfig or the path of an auto_config.yaml,
        which is loaded with ``IterativeFitConfig.from_file``. An RssConfig describes RSS
        only; it is converted with ``IterativeFitConfig.from_rss_config``.
    static_energy_maker : BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker
        Maker for the reference calculations. Defaults to a VASP ``StaticMaker``.
    static_energy_maker_isolated_atoms : BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker | None
        Maker for isolated atoms and dimers. If None, ``static_energy_maker`` with
        Gamma-point settings is used.
    config_kwargs : dict
        Overrides for any setting of ``config`` (anything auto_config.yaml can hold),
        applied when the maker is created: by name alone, e.g.
        ``{"per_round": 50, "max_steps": 300}``, or by section as in the file, e.g.
        ``{"selection": {"per_round": 50}}``. See ``IterativeFitConfig.with_overrides``.
    """

    name: str = "iterative_data_generation"
    config: IterativeFitConfig | RssConfig | str | Path = field(
        default_factory=IterativeFitConfig
    )
    static_energy_maker: BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker = (
        field(default_factory=lambda: _DEFAULT_STATIC_ENERGY_MAKER)
    )
    static_energy_maker_isolated_atoms: (
        BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker | None
    ) = None
    config_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):  # noqa: D105
        if isinstance(self.config, (str, Path)):  # an auto_config.yaml
            self.config = IterativeFitConfig.from_file(self.config)
        elif isinstance(self.config, RssConfig):  # an RssConfig describes RSS only
            self.config = IterativeFitConfig.from_rss_config(self.config)
        if self.config_kwargs:
            self.config = self.config.with_overrides(self.config_kwargs)
        if ignored := self.config.ignored_rss_settings():
            logging.warning(
                f"generation.rss sets {', '.join(ignored)}; the workflow takes these "
                "from the dft, dataset, fitting and loop groups instead (rss_group: not used)."
            )
        _fit_hypers(self.config.fitting)  # a clashing device fails now, not in round 0

    @job
    def make(self, structure: Structure | None = None):
        """
        Run round 0 (or resume an earlier run) and the rounds after it, until the loop stops.

        Parameters
        ----------
        structure : Structure | None
            Input structure; its elements define the species, and the MD starts from it
            while there is no dataset yet.

        Returns
        -------
        dict
            Output of the last round: ``test_error``, ``pre_database_dir``,
            ``mlip_path``, ``isolated_atom_energies``, its index ``current_iter``, its
            Boltzmann temperature ``kt``, the files of all structures labelled so far,
            ``labelled_files``, and the indices in them of the structures an MD has
            started from, ``md_start_indices``.
        """
        # stop before any calculation if atomate2 cannot run the MD (Python 3.10)
        if _md_needs_fitted_mlip(self.config) and not fitted_mlip_md_supported():
            raise RuntimeError(
                "An MD on a fitted MLIP (force_field_md without a force_field_name, "
                "or switch_to_mlip_at) needs atomate2 >= 0.1 (Python 3.11+), not "
                f"{version('atomate2')}. Run the MD on a force field of its own "
                "without switch_to_mlip_at, or use Python 3.11+."
            )
        loop = self.config.loop
        if loop.train_from_scratch:
            jobs, output = self._round(structure)  # round 0
            iteration = 1
        else:  # resume an earlier run with the round after it
            output = loop.resume_from_previous_state.model_dump()
            needed = (
                output["pre_database_dir"],
                output["mlip_path"],
                output["isolated_atom_energies"],
            )
            if None in needed:
                raise ValueError(
                    "Resuming (loop.train_from_scratch: false) needs pre_database_dir, mlip_path "
                    "and isolated_atom_energies in loop.resume_from_previous_state."
                )
            last = output.get("current_iter")  # the round the state comes from
            jobs, iteration = [], loop.current_iter_index if last is None else last + 1
        later_rounds = self._iterate(
            structure=structure, previous=output, iteration=iteration
        )
        return Response(replace=Flow([*jobs, later_rounds], output=later_rounds.output))

    @job
    def _iterate(self, structure: Structure | None, previous: dict, iteration: int):
        """
        Run round ``iteration`` and the rounds after it, unless the loop stops.

        A job of its own, as going on depends on the test error of the round before,
        which is only known at run time.
        """
        loop = self.config.loop
        error = previous["test_error"]  # None if testing is disabled
        converged = error is not None and error <= loop.stop_criterion
        if converged or iteration > loop.max_iteration_number:
            logging.info(f"Stopping before round {iteration}; last test error: {error}")
            return previous

        jobs, output = self._round(structure, previous, iteration)
        later_rounds = self._iterate(
            structure=structure, previous=output, iteration=iteration + 1
        )
        return Response(replace=Flow([*jobs, later_rounds], output=later_rounds.output))

    def _round(
        self,
        structure: Structure | None,
        previous: dict | None = None,
        iteration: int = 0,
    ) -> tuple[list, dict]:
        """
        Build the jobs of one round: generate, select, label, collect, preprocess, fit.

        Round 0 (``previous`` is None) starts from scratch; every later round builds on
        the output of the round before. Returns the jobs and the output of the round.
        """
        config = self.config
        selection, dft, dataset, fitting = (
            config.selection,
            config.dft,
            config.dataset,
            config.fitting,
        )
        first = previous is None
        # Boltzmann temperature, handed on from round to round; round 0 needs none
        kt = None if first else _next_kt(selection.initial_kt, previous.get("kt"))

        # what differs between round 0 and the later rounds
        if first:
            mlip = None  # RSS cells stay unrelaxed
            e0 = None  # isolated-atom energies: read once this round is labelled
            database = dataset.pre_database_dir
            labelled = _dataset_files(database)  # the labelled structures so far
            n_selected = selection.first_round  # None: keep every candidate
        else:
            mlip = {"mlip_type": fitting.mlip_type, "mlip_path": previous["mlip_path"]}
            e0 = previous["isolated_atom_energies"]
            database = previous["pre_database_dir"]
            # a resumed state without labelled_files: the files of its database
            labelled = previous.get("labelled_files") or _dataset_files(database)
            n_selected = selection.per_round

        # 1. generate candidate files: {method: list of files}, as config.generation says
        #    (incl. the MD's switch to the MLIP). The MD starts from the labelled
        #    structures closest to the convex hull that no MD started from
        generation_config = config.generation
        md = generation_config.md
        if md is not None and not md.has_own_force_field and mlip is None:
            # an MD without a force field of its own runs on the MLIP of the round before:
            # not in round 0 (IterativeFitConfig makes sure another method runs)
            generation_config, md = generation_config.with_overrides({"md": None}), None
        generation = StructureGenerationMaker(
            generation_config=generation_config, jobprefix=config.jobprefix
        )
        # the structures MDs started from so far; kept through rounds without MD, as
        # labelled_files only grows at its end and the indices stay valid
        used_md_starts = None if first else previous.get("md_start_indices")
        md_starts = None
        if md is not None:
            md_starts = md_starting_structures(
                labelled_files=labelled,
                structure=structure,
                energy_label=fitting.ref_energy_name,
                scheme=dataset.scheme,
                used_indices=used_md_starts,
                num_structures=md.num_starting_structures,
            )
            md_starts.name = f"{config.jobprefix}{md_starts.name}"
        generate = generation.make(
            structure=structure,
            mlip=mlip,
            iteration=iteration,
            isolated_atom_energies=e0,
            md_starts=None if md_starts is None else md_starts.output["structures"],
        )

        # 2. select from the candidates of all methods together; a Boltzmann selection
        #    (bcur) needs MLIP energies, so round 0 uses cur instead
        boltzmann = selection.method in ("bcur1s", "bcur2i")
        select = sample_candidates(
            files={
                method: generate.output[method] for method in generation_config.methods
            },
            num_of_selection=n_selected,
            selection_method="cur" if first and boltzmann else selection.method,
            bcur_params={
                **selection.bcur_params.model_dump(),
                "kt": kt or selection.initial_kt,
            },
            isolated_atom_energies=e0,
            random_seed=selection.random_seed,
        )
        select.name = f"{config.jobprefix}{select.name}"

        # 3. label all selected structures alike; isolated atoms and dimers in round 0 only.
        #    Config types: RSS structures get the type of the round, other methods their
        #    name (md)
        config_types = assign_config_types(
            structures=select.output, config_type=_config_type(dft.config_types, kt)
        )
        config_types.name = f"{config.jobprefix}{config_types.name}"
        incar = dft.custom_incar
        label = DFTStaticLabelling(
            jobprefix=config.jobprefix,
            e0_spin=dft.e0_spin,
            isolated_atom=first and dft.include_isolated_atom,
            isolatedatom_box=dft.isolatedatom_box,
            dimer=first and dft.include_dimer,
            dimer_box=dft.dimer_box,
            dimer_range=dft.dimer_range,
            dimer_num=dft.dimer_num,
            custom_incar=None if incar is None else incar.model_dump(exclude_none=True),
            custom_potcar=dft.custom_potcar,
            static_energy_maker=self.static_energy_maker,
            static_energy_maker_isolated_atoms=self.static_energy_maker_isolated_atoms,
        ).make(structures=select.output, config_type=config_types.output)

        # 4. collect, add to the database so far, fit
        # RssMaker's default group: the regularization goes by the hull distance (md: loosely)
        collect = collect_dft_data(
            dft_ref_file=dataset.dft_ref_file, rss_group="traj", dft_dirs=label.output
        )
        collect.name = f"{config.jobprefix}{collect.name}"
        e0_jobs = []
        if first:  # the E0 labelled now, or else those of the dataset to start from
            read_e0 = read_isolated_atom_energies(
                labelled_files=[*labelled, collect.output["dft_ref_dir"]],
                energy_label=fitting.ref_energy_name,
            )
            read_e0.name = f"{config.jobprefix}{read_e0.name}"
            e0, e0_jobs = read_e0.output, [read_e0]

        preprocess = preprocess_data(
            test_ratio=dataset.test_ratio,
            disable_testing=dataset.disable_testing,
            regularization=dataset.regularization,
            retain_existing_sigma=dataset.retain_existing_sigma,
            scheme=dataset.scheme,
            distillation=dataset.distillation,
            force_max=dataset.force_max,
            force_label=dataset.force_label or "REF_forces",
            dft_ref_dir=collect.output["dft_ref_dir"],
            pre_database_dir=database,
            reg_minmax=dataset.reg_minmax,
            isolated_atom_energies=e0,
        )
        preprocess.name = f"{config.jobprefix}{preprocess.name}"

        fit = MLIPFitMaker(
            jobprefix=config.jobprefix,
            mlip_type=fitting.mlip_type,
            ref_energy_name=fitting.ref_energy_name,
            ref_force_name=fitting.ref_force_name,
            ref_virial_name=fitting.ref_virial_name,
            num_processes_fit=fitting.num_processes_fit,
            apply_data_preprocessing=False,
            auto_delta=fitting.auto_delta,
            glue_xml=False,
            disable_testing=dataset.disable_testing,
        ).make(
            isolated_atom_energies=e0,
            database_dir=preprocess.output,
            device=fitting.device_for_fitting,
            **_fit_hypers(fitting),
        )

        output = {
            "test_error": fit.output["test_error"],
            "pre_database_dir": preprocess.output,
            "mlip_path": fit.output["mlip_path"][0],
            "isolated_atom_energies": e0,
            "current_iter": iteration,
            "kt": kt,
            # every labelled structure has an index in these files, which only grow:
            # an MD starts from each at most once
            "labelled_files": [*labelled, collect.output["dft_ref_dir"]],
            "md_start_indices": (
                used_md_starts
                if md_starts is None
                else md_starts.output["used_indices"]
            ),
        }
        jobs = [
            generate,
            select,
            config_types,
            label,
            collect,
            *e0_jobs,
            preprocess,
            fit,
        ]
        return ([] if md_starts is None else [md_starts]) + jobs, output


def _md_needs_fitted_mlip(config: IterativeFitConfig) -> bool:
    """Whether a round of this run has its MD run on a fitted MLIP."""
    md, loop = config.generation.md, config.loop
    if md is None:
        return False
    if not md.has_own_force_field:  # every MD after round 0, or after resuming
        return loop.max_iteration_number >= 1 or not loop.train_from_scratch
    # the rounds after round 0 are 1 .. max_iteration_number
    switch_at = md.switch_to_mlip_at
    return switch_at is not None and switch_at <= loop.max_iteration_number


def _dataset_files(database_dir: str | None) -> list[str]:
    """Return the files of a dataset written by ``preprocess_data`` (none without one)."""
    if database_dir is None:
        return []
    return [str(Path(database_dir) / name) for name in ("train.extxyz", "test.extxyz")]


def _fit_hypers(fitting: FittingConfig) -> dict[str, Any]:
    """Return the hyperparameters of ``fitting.mlip_type``, without a ``device``.

    MLIPFitMaker.make takes the device once, from ``device_for_fitting``. A ``device``
    among the hypers (MACE accepts one) may therefore only repeat it.
    """
    hypers = fitting.mlip_hypers.model_dump(by_alias=True, exclude_none=True)
    hypers = hypers[fitting.mlip_type]
    device = hypers.pop("device", fitting.device_for_fitting)
    if device != fitting.device_for_fitting:
        raise ValueError(
            f"mlip_hypers.{fitting.mlip_type}.device={device!r} contradicts "
            f"device_for_fitting={fitting.device_for_fitting!r}; "
            "set the device with device_for_fitting only."
        )
    return hypers


def _next_kt(initial_kt: float, last_kt: float | None) -> float:
    """Return the kt (eV) of a round after one with ``last_kt``, as RssMaker does.

    initial_kt if the round before had none (round 0, or a resumed state without kt),
    else 0.1 less, down to 0.1.
    """
    return initial_kt if last_kt is None else max(last_kt - 0.1, 0.1)


def _config_type(config_types: list[str], kt: float | None) -> str:
    """Pick the config type as RssMaker does: the first in round 0, then the second while kt > 0.1, then the last."""
    if kt is None:  # round 0
        return config_types[0]
    later = config_types[1:] or config_types
    return later[0] if kt > 0.1 else later[-1]
