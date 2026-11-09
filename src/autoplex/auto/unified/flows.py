"""Iterative flow for automatic data generation and MLIP fitting."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from jobflow import Flow, Maker, Response, job

from autoplex.auto.rss.jobs import _DEFAULT_STATIC_ENERGY_MAKER
from autoplex.data.common.flows import DFTStaticLabelling
from autoplex.data.common.jobs import collect_dft_data, preprocess_data, sample_data
from autoplex.data.unified.flows import Method, StructureGenerationMaker
from autoplex.fitting.common.flows import MLIPFitMaker
from autoplex.settings import RssConfig

if TYPE_CHECKING:
    from atomate2.forcefields.jobs import ForceFieldStaticMaker
    from atomate2.vasp.jobs.base import BaseVaspMaker
    from pymatgen.core.structure import Structure

    from autoplex.misc.castep.jobs import CastepStaticMaker

__all__ = ["IterativeMaker"]


@dataclass
class IterativeMaker(Maker):
    """
    Generate structures, sample and label them, and fit an MLIP (first round).

    Works like ``initial_rss``, but structures come from ``StructureGenerationMaker``.

    Parameters
    ----------
    name : str
        Name of the maker.
    methods : str | list[str]
        Generation methods passed to ``StructureGenerationMaker``, e.g.
        ``["rss", "isolated_atom", "dimer"]``. ``"isolated_atom"`` and ``"dimer"``
        switch on the isolated-atom and dimer calculations in ``DFTStaticLabelling``.
    config : RssConfig
        Settings for generation, sampling, labelling and fitting.
    selection_method : {"cur", "random", "uniform"}
        Method to sample the generated structures if ``config.initial_selection_enabled``.
    static_energy_maker : BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker
        Maker for the static reference calculations. Defaults to a VASP ``StaticMaker``.
    static_energy_maker_isolated_atoms : BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker | None
        Maker for isolated atoms and dimers. If None, ``static_energy_maker`` with
        Gamma-point settings is used.
    generation_kwargs : dict
        Keyword arguments for ``RssStructureMaker`` (e.g. ``relax_structures``, ``mlip_path``).
    """

    name: str = "iterative_data_generation"
    methods: Method | list[Method] = "rss"
    config: RssConfig = field(default_factory=RssConfig)
    selection_method: Literal["cur", "random", "uniform"] = "cur"
    static_energy_maker: BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker = (
        field(default_factory=lambda: _DEFAULT_STATIC_ENERGY_MAKER)
    )
    static_energy_maker_isolated_atoms: (
        BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker | None
    ) = None
    generation_kwargs: dict[str, Any] = field(default_factory=dict)

    @job
    def make(self, structure: Structure | None = None, **kwargs):
        """
        Generate, sample, label and fit.

        Parameters
        ----------
        structure : Structure | None
            Optional input structure; its elements define the species.
        kwargs : dict
            Overrides for fields of ``config``.

        Returns
        -------
        dict
            ``test_error``, ``pre_database_dir``, ``mlip_path`` and
            ``isolated_atom_energies``, as in ``initial_rss``.
        """
        config = self.config.model_copy(deep=True)
        if kwargs:
            config.update_parameters(kwargs)
        p = config.model_dump(by_alias=True, exclude_none=True)
        fit_kwargs = p["mlip_hypers"][p["mlip_type"]]
        jobprefix = p.get("jobprefix", "")

        # 1. generate: {method: list[Structure]}
        generation = StructureGenerationMaker(
            methods=self.methods,
            generation_config=config,
            rss_kwargs=self.generation_kwargs,
            jobprefix=jobprefix,
        )
        methods = generation.methods  # normalised list
        # if "rss" not in methods:
        #    raise ValueError("IterativeMaker needs 'rss' in methods to have bulk structures.")
        generate = generation.make(structure=structure)
        jobs = [generate]

        # 2. sample the bulk structures (all of them if sampling is disabled)
        bulk = generate.output["rss"]
        if p["initial_selection_enabled"]:
            sampling = sample_data(
                selection_method=self.selection_method,
                num_of_selection=sum(p["num_of_initial_selected_structs"]),
                structure=bulk,
                random_seed=p.get("random_seed"),
            )
            sampling.name = f"{jobprefix}{sampling.name}"
            jobs.append(sampling)
            bulk = sampling.output

        # 3. label: bulk + isolated atoms/dimers (Gamma-only, IsolatedAtom/dimer config types)
        labelling = DFTStaticLabelling(
            jobprefix=jobprefix,
            e0_spin=p["e0_spin"],
            isolated_atom=False,  # "isolated_atom" in methods,
            dimer=False,
            custom_incar=p.get("custom_incar"),
            custom_potcar=p.get("custom_potcar"),
            static_energy_maker=self.static_energy_maker,
            static_energy_maker_isolated_atoms=self.static_energy_maker_isolated_atoms,
        ).make(structures=bulk, config_type=p["config_types"][0])
        jobs.append(labelling)

        # 4. collect, preprocess, fit (as in initial_rss)
        collection = collect_dft_data(
            dft_ref_file=p["dft_ref_file"],
            rss_group=p["rss_group"][0],
            dft_dirs=labelling.output,
        )
        collection.name = f"{jobprefix}{collection.name}"
        iso_energies = collection.output["isolated_atom_energies"]

        preprocessing = preprocess_data(
            test_ratio=p["test_ratio"],
            disable_testing=p["disable_testing"],
            regularization=p["regularization"],
            retain_existing_sigma=p["retain_existing_sigma"],
            scheme=p.get("scheme"),
            distillation=p["distillation"],
            force_max=p.get("force_max"),
            force_label=p.get("force_label", "REF_forces"),
            dft_ref_dir=collection.output["dft_ref_dir"],
            pre_database_dir=p.get("pre_database_dir"),
            reg_minmax=p.get("reg_minmax"),
            isolated_atom_energies=iso_energies,
        )
        preprocessing.name = f"{jobprefix}{preprocessing.name}"

        fit = MLIPFitMaker(
            jobprefix=jobprefix,
            mlip_type=p["mlip_type"],
            ref_energy_name=p["ref_energy_name"],
            ref_force_name=p["ref_force_name"],
            ref_virial_name=p["ref_virial_name"],
            num_processes_fit=p["num_processes_fit"],
            apply_data_preprocessing=False,
            auto_delta=p["auto_delta"],
            glue_xml=False,
            disable_testing=p["disable_testing"],
        ).make(
            isolated_atom_energies=iso_energies,
            database_dir=preprocessing.output,
            device=p["device_for_fitting"],
            **fit_kwargs,
        )
        jobs += [collection, preprocessing, fit]

        logging.info(f"Iterative workflow with generation methods {methods}")
        return Response(
            replace=Flow(
                jobs,
                output={
                    "test_error": fit.output["test_error"],
                    "pre_database_dir": preprocessing.output,
                    "mlip_path": fit.output["mlip_path"][0],
                    "isolated_atom_energies": iso_energies,
                },
            )
        )


#
# @dataclass
# class IterativeMaker(Maker):
#    """
#    A maker to iteratively generate data and fit an MLIP with it.
#
#    Parameters
#    ----------
#    name : str
#        Name of the maker.
#    methods : {"md", "rss", "rattle"}
#        Select which data generation workflow to run.
#    static_energy_maker: BaseVaspMaker | CastepStaticMaker | ForceFieldStaticMaker
#        Maker for static energy jobs: either BaseVaspMaker (VASP-based) or CastepStaticMaker (CASTEP-based) or
#        ForceFieldStaticMaker (force field-based). Defaults to StaticMaker (VASP-based).
#    static_energy_maker_isolated_atoms: BaseVaspMaker | ForceFieldStaticMaker | None
#        Maker for static energy jobs of isolated atoms: either BaseVaspMaker (VASP-based) or CastepStaticMaker
#        (CASTEP-based) or ForceFieldStaticMaker (force field-based) or None. If set to `None`, the parameters
#        from `static_energy_maker` will be used as the default for isolated atoms. In this case,
#        if `static_energy_maker` is a `StaticMaker`, all major settings will be inherited,
#        except that `kspacing` will be automatically set to 100 to enforce a Gamma-point-only calculation.
#        This is typically suitable for single-atom systems. Default is None. If a non-`StaticMaker` maker
#        is used here, its output must include a `dir_name` field to ensure compatibility with downstream workflows.
#    bulk_relax_maker: BaseVaspMaker | BaseCastepMaker | ForceFieldRelaxMaker
#        Maker used to produce the relaxed structure that will be
#        perturbed. Defaults to _DEFAULT_RELAXATION_MAKER.
#    rss_config
#        RSS configuration object used when ``method="rss"``.
#    rss_kwargs : dict
#        Keyword arguments forwarded to ``RssMaker.make`` when ``method="rss"``.
#    """
#
#    name: str = "data_generation"
#    methods: Literal["md", "rss", "rattle"] = "md"
#    static_energy_maker: BaseVaspMaker | BaseCastepMaker | ForceFieldStaticMaker = (
#        field(default_factory=lambda: _DEFAULT_STATIC_ENERGY_MAKER)
#    )
#    static_energy_maker_isolated_atoms: (
#        BaseVaspMaker | BaseCastepMaker | ForceFieldStaticMaker | None
#    ) = None
#    bulk_relax_maker: BaseVaspMaker | BaseCastepMaker | ForceFieldRelaxMaker = field(
#        default_factory=lambda: _DEFAULT_RELAXATION_MAKER
#    )
#    rss_config: RssConfig | None = None
#    rss_kwargs: dict[str, Any] = field(default_factory=dict)
#
#    @job
#    def make(self, structure: Structure | None = None, **kwargs):
#        """
#        Make to generate reference data.
#
#        Parameters
#        ----------
#        structure : Optional[Structure]
#            Input crystal structure to serve as the starting point. Typically
#            the primitive or conventional cell of a bulk material.
#
#        Returns
#        -------
#        dict
#            A dictionary containing:
#            - pre_database_dir: Path to the directory with collected DFT data.
#            - isolated_atom_energies: Mapping of element symbols to their isolated-atom reference
#            energies.
#            - mlip_path: Path to the fitted MLIP model
#        """
#
#        logging.info(
#            f"Starting a iterative workflow for training an MLIP based on data generated with {self.methods}.."
#        )
#        job_list = []
#        final_job = []
#
#        if self.methods not in ("rss"):
#            raise ValueError("method must be one of: 'md', 'rss', 'rattle'")
#
#
#        if self.method == "rss":
#            if self.rss_config is None:
#                raise ValueError("rss_config must be provided when method='rss'")
#
#
#            rss_maker = RssMaker(
#                name=self.name,
#                rss_config=self.rss_config,
#                **rss_kwargs,
#            )
#
#            job_list.append(rss_maker.make(**self.rss_kwargs))
#
#        do_data_sampling = sample_data(
#            selection_method=rss_selection_method,
#            num_of_selection=num_of_rss_selected_structs,
#            bcur_params=bcur_params,
#            traj_path=do_rss.output,
#            random_seed=random_seed,
#            isolated_atom_energies=input["isolated_atom_energies"],
#            remove_traj_files=remove_traj_files,
#        )
#        do_data_sampling.name = f"{jobprefix}{do_data_sampling.name}"
#        do_dft_static = DFTStaticLabelling(
#            jobprefix=jobprefix,
#            e0_spin=e0_spin,
#            isolatedatom_box=isolatedatom_box,
#            isolated_atom=include_isolated_atom,
#            dimer=include_dimer,
#            dimer_box=dimer_box,
#            dimer_range=dimer_range,
#            dimer_num=dimer_num,
#            custom_incar=custom_incar,
#            custom_potcar=custom_potcar,
#            static_energy_maker=static_energy_maker,
#            static_energy_maker_isolated_atoms=static_energy_maker_isolated_atoms,
#        ).make(structures=do_data_sampling.output, config_type=config_type)
#        do_data_collection = collect_dft_data(
#            dft_ref_file=dft_ref_file,
#            rss_group=rss_group,
#            dft_dirs=do_dft_static.output,
#        )
#        do_data_collection.name = f"{jobprefix}{do_data_collection.name}"
#        do_data_preprocessing = preprocess_data(
#            test_ratio=test_ratio,
#            disable_testing=disable_testing,
#            regularization=regularization,
#            retain_existing_sigma=retain_existing_sigma,
#            scheme=scheme,
#            element_order=element_order,
#            distillation=distillation,
#            force_max=force_max,
#            force_label=force_label,
#            dft_ref_dir=do_data_collection.output["dft_ref_dir"],
#            pre_database_dir=input["pre_database_dir"],
#            reg_minmax=reg_minmax,
#            isolated_atom_energies=input["isolated_atom_energies"],
#        )
#        do_data_preprocessing.name = f"{jobprefix}{do_data_preprocessing.name}"
#        do_mlip_fit = MLIPFitMaker(
#            jobprefix=jobprefix,
#            mlip_type=mlip_type,
#            ref_energy_name=ref_energy_name,
#            ref_force_name=ref_force_name,
#            ref_virial_name=ref_virial_name,
#            num_processes_fit=num_processes_fit,
#            apply_data_preprocessing=False,
#            auto_delta=auto_delta,
#            glue_xml=False,
#            disable_testing=disable_testing,
#        ).make(
#            database_dir=do_data_preprocessing.output,
#            isolated_atom_energies=input["isolated_atom_energies"],
#            device=device_for_fitting,
#            **fit_kwargs,
#        )
#
#        job_list.append(final_job)
#
#        return Response(
#            replace=Flow(job_list),
#            output={
#                "pre_database_dir": final_job.output["pre_database_dir"],
#                "mlip_path": final_job.output["mlip_path"],
#                "isolated_atom_energies": final_job.output[
#                    "isolated_atom_energies"
#                ],
#            },
#        )
#
