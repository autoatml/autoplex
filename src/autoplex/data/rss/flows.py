"""Flows for running RSS."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from ase.io import read, write
from jobflow import Flow, Maker, Response, job
from pymatgen.io.ase import AseAtomsAdaptor

from autoplex.data.common.jobs import (
    sample_data,
)
from autoplex.data.common.utils import (
    flatten,
    handle_rss_trajectory,
)
from autoplex.data.rss.jobs import (
    CustomRandomizedStructure,
    RandomizedStructure,
    do_rss_multi_node,
)
from autoplex.settings import RssConfig

__all__ = ["BuildMultiRandomizedStructure", "RssStructureMaker"]


@dataclass
class BuildMultiRandomizedStructure(Maker):
    """
    Maker to create random structures by 'buildcell', or a user-defined third party package.

    Parameters
    ----------
    tag: str
        Tag of systems. It can also be used for setting up elements and stoichiometry.
        For example, the tag of 'SiO2' will be recognized as a 1:2 ratio of Si to O and
        passed into the parameters of buildcell. However, note that this will be overwritten
        if the stoichiometric ratio of elements is defined in the 'cell_seed_paths' or 'buildcell_options'.
    generated_struct_numbers: list[int]
        Expected number of generated randomized unit cells.
    builder: str | None
        Builder to be used for generating random structures. Currently only accepts 'buildcell'
        or 'custom'. Default is buildcell.
    custom_builder_cmd: str | None
        Command to be called when using 'custom' option for builder. Must be either an absolute path to
        executable, or accessible via $PATH. Default is None.
    custom_builder_args: str | dict[str, str] | None
        Arguments to be passed to the custom builder command. Default is None.
    pass_index_to_builder: bool
        Whether the process index should be included in the final argument string for the custom builder
        command (the index will always be appended as the last argument). Default is False.
    cell_seed_paths: list[str]
        A list of paths to the custom buildcell control files, which ends with '.cell'. If these files exist,
        the buildcell_options argument will no longer take effect.
    buildcell_options: list[dict]
        A list of customized buildcell parameters.
    fragment_file: Atoms | list[Atoms] (optional)
        Fragment(s) for random structures, e.g. molecules, to be placed indivudally intact.
        atoms.arrays should have a 'fragment_id' key with unique identifiers for each fragment if in same Atoms.
        atoms.cell must be defined (e.g. Atoms.cell = np.eye(3)*20).
    fragment_numbers: list[str] (optional)
        Numbers of each fragment to be included in the random structures. Defaults to 1 for all specified.
    remove_tmp_files: bool
        Remove all temporary files raised by buildcell to save memory.
    initial_selection_enabled: bool
        If true, sample structures using CUR.
    selected_struct_numbers: list
        Number of structures to be sampled.
    bcur_params: dict
        Parameters for Boltzmann CUR selection.
    random_seed: int
        A seed to ensure reproducibility of CUR selection.
    num_processes: int
        Number of processes to use for parallel computation.
    name: str
        Name of the flows produced by this maker.
    jobprefix: str
        Prefix that precedes the jobname.

    """

    tag: str
    generated_struct_numbers: list[int]
    builder: str | None = "buildcell"
    custom_builder_cmd: str | None = None
    custom_builder_args: str | None = None
    pass_index_to_builder: bool = False
    cell_seed_paths: list[str] | None = None
    buildcell_options: list[dict] | None = None
    fragment_file: str | None = None
    fragment_numbers: list[str] | None = None
    remove_tmp_files: bool = True
    initial_selection_enabled: bool = False
    selected_struct_numbers: list[int] | None = None
    bcur_params: dict | None = None
    random_seed: int | None = None
    num_processes: int = 1
    name: str = "do_randomized_structure_generation"
    jobprefix: str = ""

    def __post_init__(self):  # noqa: D105
        self.name = f"{self.jobprefix}{self.name}"

    @job
    def make(self):
        """Maker to create random structures by buildcell."""
        job_list = []
        final_structures = []
        for i, struct_number in enumerate(self.generated_struct_numbers):
            if self.builder == "buildcell":
                cell_seed_path = None
                buildcell_option = None
                if self.cell_seed_paths is not None:
                    assert len(self.generated_struct_numbers) == len(
                        self.cell_seed_paths
                    )
                    cell_seed_path = self.cell_seed_paths[i]
                elif self.buildcell_options is not None:
                    assert len(self.generated_struct_numbers) == len(
                        self.buildcell_options
                    )
                    buildcell_option = self.buildcell_options[i]
                job_struct = RandomizedStructure(
                    tag=self.tag,
                    struct_number=struct_number,
                    remove_tmp_files=self.remove_tmp_files,
                    cell_seed_path=cell_seed_path,
                    buildcell_option=buildcell_option,
                    fragment_file=self.fragment_file,
                    fragment_numbers=self.fragment_numbers,
                    num_processes=self.num_processes,
                ).make()
            elif self.builder == "custom":
                job_struct = CustomRandomizedStructure(
                    tag=self.tag,
                    struct_number=struct_number,
                    remove_tmp_files=self.remove_tmp_files,
                    custom_builder_cmd=self.custom_builder_cmd,
                    custom_builder_args=self.custom_builder_args,
                    pass_index_to_builder=self.pass_index_to_builder,
                    num_processes=self.num_processes,
                ).make()
            job_struct.name = f"{self.name}_{i}"

            if self.initial_selection_enabled:
                assert len(self.generated_struct_numbers) == len(
                    self.selected_struct_numbers
                )
                job_cur = sample_data(
                    selection_method="cur",
                    num_of_selection=self.selected_struct_numbers[i],
                    bcur_params=self.bcur_params,
                    dir=job_struct.output,
                    random_seed=self.random_seed,
                )
                job_cur.name = f"{self.jobprefix}sampling_{i}"
                job_list.append(job_struct)
                job_list.append(job_cur)
                final_structures.append(job_cur.output)
            else:
                job_list.append(job_struct)
                final_structures.append(job_struct.output)

        return Response(
            replace=Flow(job_list, output=final_structures),
        )


@dataclass
class RssStructureMaker(Maker):
    """
    Generate random structures with RSS and optionally relax them with an MLIP.

    No sampling, no DFT labelling and no MLIP fitting are performed.

    Parameters
    ----------
    name: str
        Name of the flow.
    rss_config: RssConfig
        Sampling settings are ignored.
    relax_structures: bool
        If True, relax the generated structures with the MLIP at ``mlip_path``.
    mlip_path: str | Path | None
        Path to the MLIP used for the relaxation. Required if ``relax_structures``.
    include_relax_path: bool
        If True, return all frames of the relaxation trajectories.
        If False, return only the final relaxed structures.
        Only used if ``return_files`` is False.
    iteration_index: str
        Label of the relaxation round, e.g. "1th" (used in the trajectory file names).
    isolated_atom_energies: dict | None
        E0 per atomic number; only needed to relax with NequIP.
    return_files: bool
        If True (default), return a flat list of candidate files: one trajectory file per
        relaxation (failed relaxations dropped), or the buildcell files if not relaxed.
        If False, return the output of ``collect_rss_structures`` as before.
    extxyz_file: str
        Name of the extxyz file all returned structures are written to.
        Only used if ``return_files`` is False.
    jobprefix: str
        Prefix that precedes the jobname.

    """

    name: str = "generate_rss_structures"
    rss_config: RssConfig = field(default_factory=RssConfig)
    relax_structures: bool = False
    mlip_path: str | Path | None = None
    include_relax_path: bool = True
    extxyz_file: str = "rss_structures.extxyz"
    iteration_index: str = "0th"
    isolated_atom_energies: dict | None = None
    return_files: bool = True
    jobprefix: str = ""

    def __post_init__(self):  # noqa: D105
        self.name = f"{self.jobprefix}{self.name}"

    @job
    def make(self, **kwargs):
        """
        Generate (and optionally relax) structures.

        Parameters
        ----------
        kwargs: dict
            Overrides for fields of ``rss_config``.

        Returns
        -------
        list[str] | dict
            Output of :func:`collect_rss_files` (``return_files=True``) or
            of :func:`collect_rss_structures` (``return_files=False``).
        """
        config = self.rss_config.model_copy(deep=True)
        if kwargs:
            config.update_parameters(kwargs)
        p = config.model_dump(by_alias=True, exclude_none=True)
        # prefix = p.get("jobprefix", "")

        if self.relax_structures and self.mlip_path is None:
            raise ValueError("'mlip_path' must be set when 'relax_structures' is True.")
        if (
            self.relax_structures
            and p["mlip_type"] == "NEQUIP"
            and self.isolated_atom_energies is None
        ):
            raise ValueError("NequIP relaxation needs isolated-atom energies.")

        generate = BuildMultiRandomizedStructure(
            tag=p["tag"],
            generated_struct_numbers=p["generated_struct_numbers"],
            builder=p.get("builder", "buildcell"),
            custom_builder_cmd=p.get("custom_builder_cmd"),
            custom_builder_args=p.get("custom_builder_args"),
            pass_index_to_builder=p.get("pass_index_to_builder", False),
            cell_seed_paths=p.get("cell_seed_paths"),
            buildcell_options=p.get("buildcell_options"),
            fragment_file=p.get("fragment_file"),
            fragment_numbers=p.get("fragment_numbers"),
            initial_selection_enabled=False,  # no sampling: output is extxyz paths
            num_processes=p.get("num_processes_buildcell", 1),
            jobprefix=self.jobprefix,
        ).make()
        jobs = [generate]

        traj_paths = None
        if self.relax_structures:
            relax = do_rss_multi_node(
                mlip_type=p["mlip_type"],
                mlip_path=self.mlip_path,
                iteration_index=self.iteration_index,
                structure_paths=generate.output,
                scalar_pressure_method=p["scalar_pressure_method"],
                scalar_exp_pressure=p["scalar_exp_pressure"],
                scalar_pressure_exponential_width=p[
                    "scalar_pressure_exponential_width"
                ],
                scalar_pressure_low=p["scalar_pressure_low"],
                scalar_pressure_high=p["scalar_pressure_high"],
                max_steps=p["max_steps"],
                force_tol=p["force_tol"],
                stress_tol=p["stress_tol"],
                hookean_repul=p["hookean_repul"],
                hookean_paras=p.get("hookean_paras"),
                keep_symmetry=p["keep_symmetry"],
                isolated_atom_energies=self.isolated_atom_energies,
                num_processes_rss=p["num_processes_rss"],
                device=p["device_for_rss"],
                num_groups=p["num_groups"],
                config_type=p["config_types"][-1],
                jobprefix=self.jobprefix,
            )
            jobs.append(relax)
            traj_paths = relax.output

        if (
            self.return_files
        ):  # paths only: the frames stay on disk, not in the job store
            collect = collect_rss_files(
                structure_paths=generate.output, traj_paths=traj_paths
            )
        else:
            collect = collect_rss_structures(
                structure_paths=generate.output,
                traj_paths=traj_paths,
                include_relax_path=self.include_relax_path,
                extxyz_file=self.extxyz_file,
            )
        collect.name = f"{self.jobprefix}{collect.name}"
        jobs.append(collect)

        return Response(replace=Flow(jobs, output=collect.output))


@job
def collect_rss_structures(
    structure_paths: list[str],
    traj_paths: list | None = None,
    include_relax_path: bool = True,
    extxyz_file: str = "rss_structures.extxyz",
) -> dict:
    """
    Collect RSS structures and write them to extxyz.

    Parameters
    ----------
    structure_paths: list[str]
        extxyz files with the generated (buildcell) structures.
    traj_paths: list | None
        Output of ``do_rss_multi_node`` (trajectory paths, ``None`` for unconverged
        relaxations). If None, the generated structures are returned.
    include_relax_path: bool
        If True, return all trajectory frames, otherwise only the last frame of each.
    extxyz_file: str
        Name of the written extxyz file (in the job directory).

    Returns
    -------
    dict
        ``structures`` as list[Structure] and
        ``extxyz_file`` (absolute path of the written file).
    """
    generated = flatten(
        [read(path, index=":", format="extxyz") for path in structure_paths],
        recursive=True,
    )

    if traj_paths is None:
        structures = generated
        for atoms in structures:
            atoms.info.setdefault("config_type", "rss")
    else:
        # raises ValueError if no relaxation converged
        trajectories, _ = handle_rss_trajectory(traj_paths, remove_traj_files=False)
        if include_relax_path:
            structures = flatten(trajectories, recursive=True)
        else:
            structures = [trajectory[-1] for trajectory in trajectories]
    write(extxyz_file, structures, format="extxyz")

    adaptor = AseAtomsAdaptor()
    return {
        "structures": [adaptor.get_structure(atoms) for atoms in structures],
        "extxyz_file": os.path.abspath(extxyz_file),
    }


@job
def collect_rss_files(
    structure_paths: list[str], traj_paths: list | None = None
) -> list[str]:
    """
    List the RSS candidates as files, without loading them.

    Parameters
    ----------
    structure_paths: list[str]
        extxyz files with the generated (buildcell) structures, one per batch.
    traj_paths: list | None
        Output of ``do_rss_multi_node``: one trajectory file per relaxation (nested lists,
        ``None`` for failed relaxations). If None, the buildcell files are returned.

    Returns
    -------
    list[str]
        Absolute paths: one per relaxation (failed ones dropped), or one per buildcell batch.
    """
    paths = structure_paths if traj_paths is None else traj_paths
    files = [
        os.path.abspath(p)
        for p in flatten(paths, recursive=True)
        if p is not None and Path(p).exists()
    ]
    if not files:
        raise ValueError(
            "No RSS candidates: nothing was generated or all relaxations failed."
        )
    return files
