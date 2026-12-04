"""Unified flow for automatic structure generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from atomate2.forcefields.md import ForceFieldMDMaker
from jobflow import Flow, Job, Maker, Response, job

from autoplex.data.md.flows import ScaledMDMaker, md_with_fitted_mlip
from autoplex.data.rss.flows import RssStructureMaker
from autoplex.settings import GenerationConfig, IterativeFitConfig, Method, RssConfig

if TYPE_CHECKING:
    from pymatgen.core.structure import Structure

    from autoplex.settings import MDConfig

__all__ = ["StructureGenerationMaker"]


@dataclass
class StructureGenerationMaker(Maker):
    """
    Generate candidate structures with several methods (RSS and/or MD).

    Takes the ``generation`` section of auto_config.yaml: every method with settings
    there runs. Every method returns its candidates as files, so they can be sampled
    alike.

    Parameters
    ----------
    name : str
        Name of the maker.
    generation_config : GenerationConfig | IterativeFitConfig | RssConfig | str | Path
        Settings of the methods, as in the ``generation`` section of auto_config.yaml.
        An IterativeFitConfig, or the path of an auto_config.yaml, gives its generation
        section (and its jobprefix, if ``jobprefix`` is empty); an RssConfig gives the
        RSS settings only.
    generation_kwargs : dict
        Overrides for any setting of ``generation_config``, applied when the maker is
        created: by name alone, e.g. ``{"max_steps": 300, "supercell_matrix": ...}``,
        or by method as in the file, e.g. ``{"md": {"temperature_list": [300]}}``,
        which also adds the method (None removes it).
    jobprefix : str
        Prefix that precedes the jobname.
    """

    name: str = "structure_generation"
    generation_config: (
        GenerationConfig | IterativeFitConfig | RssConfig | str | Path
    ) = field(default_factory=lambda: GenerationConfig(rss=RssConfig()))
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    jobprefix: str = ""

    def __post_init__(self):  # noqa: D105
        config = self.generation_config
        if isinstance(config, (str, Path)):  # an auto_config.yaml
            config = IterativeFitConfig.from_file(config)
        if isinstance(config, IterativeFitConfig):  # its generation section
            self.jobprefix = self.jobprefix or config.jobprefix
            config = config.generation
        elif isinstance(config, RssConfig):  # RSS settings only
            config = GenerationConfig(rss=config)
        self.generation_config = config.with_overrides(self.generation_kwargs)
        if not self.generation_config.methods:
            raise ValueError(
                f"generation_config needs the settings of at least one method: {get_args(Method)}."
            )
        self.name = f"{self.jobprefix}{self.name}"

    @job
    def make(
        self,
        structure: Structure | None = None,
        mlip: dict | None = None,
        iteration: int = 0,
        isolated_atom_energies: dict | None = None,
        md_starts: list[Structure] | None = None,
    ):
        """
        Generate candidates with every method of ``generation_config``.

        Parameters
        ----------
        structure : Structure | None
            Input crystal structure. RSS takes its composition as ``tag`` if
            ``generation_config.rss`` has none; MD starts from it, unless ``md_starts``
            is given.
        mlip : dict | None
            ``{"mlip_type": ..., "mlip_path": ...}``. If given, RSS relaxes the buildcell
            cells with it (otherwise RSS runs from scratch), and the MD runs on it from
            round ``generation_config.md.switch_to_mlip_at`` on. An MD without a force
            field of its own always runs on it, so needs it.
        iteration : int
            Index of the current round: in the trajectory file names, and for the MD's
            ``switch_to_mlip_at``.
        isolated_atom_energies : dict | None
            E0 per atomic number, needed to relax with (or run MD on) NequIP.
        md_starts : list[Structure] | None
            Structures the MD starts from (one MD each), if not ``structure``.

        Returns
        -------
        dict
            ``{method: list[str]}``: the candidate files of each method (extxyz files
            for RSS, trajectory files for MD).
        """
        config = self.generation_config.model_copy(
            deep=True
        )  # the tag may be set below
        if structure is not None and config.rss is not None and config.rss.tag is None:
            config.rss.update_parameters(
                {"tag": structure.composition.reduced_formula}
            )  # RSS needs a composition

        # the MD may start from other structures than the other methods
        start = {"md": md_starts} if md_starts is not None else {}
        jobs = {
            m: getattr(self, f"_{m}")(
                getattr(config, m),
                start.get(m, structure),
                mlip,
                iteration,
                isolated_atom_energies,
            )
            for m in config.methods
        }
        return Response(
            replace=Flow(
                list(jobs.values()), output={m: j.output for m, j in jobs.items()}
            )
        )

    # ---- one builder per method, each with its settings ------------------------
    def _rss(
        self,
        config: RssConfig,
        structure=None,
        mlip=None,
        iteration=0,
        isolated_atom_energies=None,
    ) -> Job:
        """Generate random cells with buildcell; relax them with ``mlip`` if given."""
        maker = RssStructureMaker(
            rss_config=config,
            relax_structures=mlip is not None,
            mlip_path=None if mlip is None else mlip["mlip_path"],
            iteration_index=f"{iteration}th",
            isolated_atom_energies=isolated_atom_energies,
            jobprefix=self.jobprefix,
        )
        return maker.make() if mlip is None else maker.make(mlip_type=mlip["mlip_type"])

    def _md(
        self,
        config: MDConfig,
        structure=None,
        mlip=None,
        iteration=0,
        isolated_atom_energies=None,
    ) -> Job:
        """
        Run MD from ``structure`` (one or a list); one trajectory file per MD run.

        The MD runs on the force field of ``config.force_field_md``, or on ``mlip`` from
        round ``config.switch_to_mlip_at`` on; without a force field of its own, on ``mlip``.
        """
        if structure is None:
            raise ValueError("Method 'md' needs a starting `structure`.")
        own = config.has_own_force_field
        if not own and mlip is None:
            raise ValueError(
                "The MD has no force field of its own (force_field_md.force_field_name: null), "
                "so it needs a fitted `mlip`."
            )
        force_field = dict(config.force_field_md)
        if not own:  # atomate2's placeholder until the MLIP is set below
            force_field.pop("force_field_name", None)
        maker = ScaledMDMaker(
            md_maker=ForceFieldMDMaker(**force_field),
            # num_starting_structures is for IterativeMaker, which picks the starts
            **config.model_dump(
                exclude={
                    "force_field_md",
                    "switch_to_mlip_at",
                    "num_starting_structures",
                }
            ),
        )
        switch_at = config.switch_to_mlip_at
        if not own or (
            mlip is not None and switch_at is not None and iteration >= switch_at
        ):
            maker = md_with_fitted_mlip(maker, mlip, isolated_atom_energies)
        return maker.make(structure)
