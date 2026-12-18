"""Jobs for unified structure generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase.io import read
from jobflow import job
from pymatgen.core.structure import Structure
from scipy.spatial import QhullError

from autoplex.data.common.jobs import sample_data
from autoplex.data.md.flows import IS_MD_CELL
from autoplex.fitting.common.regularization import (
    calculate_hull_nd,
    get_convex_hull,
    get_e_distance_to_hull,
    get_e_distance_to_hull_nd,
    label_stoichiometry_volume,
)

if TYPE_CHECKING:
    from ase import Atoms

__all__ = [
    "assign_config_types",
    "md_starting_structures",
    "read_isolated_atom_energies",
    "sample_candidates",
]

# property that tags every candidate with the method that generated it
_ORIGIN = "generation_method"
# config types of the dataset that are not bulk structures
_NOT_BULK = ("IsolatedAtom", "dimer")
# property by which bcur2i tells the trajectories (one per candidate file) apart
_TRAJECTORY = "unique_starting_index"


@job
def sample_candidates(
    files: dict[str, list[str]],
    num_of_selection: int | None = None,
    selection_method: str = "cur",
    bcur_params: dict | None = None,
    isolated_atom_energies: dict | None = None,
    random_seed: int | None = None,
) -> list[Structure]:
    """
    Read the candidates of all generation methods, tag them, and sample them together.

    The selected structures are bare (results of the generating MLIP, such as its
    energies, are dropped), and each keeps its origin in
    ``properties["generation_method"]``.

    Parameters
    ----------
    files : dict[str, list[str]]
        Candidate files per method, e.g. ``{"rss": [...], "md": [...]}``; every frame
        of every file is a candidate, and every file is one trajectory (from round 1
        on, a relaxation or an MD run).
    num_of_selection : int | None
        Number of structures to select from the candidates of all methods together, so
        the selection algorithm alone decides the mix. If None, every candidate is kept.
    selection_method : str
        Selection algorithm of ``sample_data``: "cur", "random", "uniform", or the
        Boltzmann-weighted "bcur1s" and "bcur2i", which need the MLIP energies that
        relaxations and MD runs store with their frames. "bcur2i" selects among the
        last frames of the trajectories first (the minima of the relaxations, the end
        of the MD runs), then among all frames of the trajectories selected.
    bcur_params : dict | None
        Parameters of the (Boltzmann) CUR selection, e.g. the SOAP descriptor and ``kt``.
    isolated_atom_energies : dict | None
        E0 per atomic number; needed for "bcur1s" and "bcur2i".
    random_seed : int | None
        Seed for a reproducible selection.

    Returns
    -------
    list[Structure]
        The selected structures of all methods.
    """
    # one trajectory per file, numbered, so that bcur2i finds them again
    trajectories = [
        trajectory
        for method, paths in files.items()
        for trajectory in _read_candidates(paths, method)
        if trajectory  # an empty file has no last frame
    ]
    if not trajectories:  # e.g. every RSS relaxation or MD run failed
        counts = ", ".join(
            f"{len(paths)} {method} file(s)" for method, paths in files.items()
        )
        raise ValueError(
            f"No candidate structures to select from ({counts or 'no files'}, all "
            "missing or empty): did every RSS relaxation or MD run of this round fail?"
        )
    for index, trajectory in enumerate(trajectories):
        for structure in trajectory:
            structure.properties[_TRAJECTORY] = index

    if num_of_selection is None:  # keep every candidate
        candidates = [
            structure for trajectory in trajectories for structure in trajectory
        ]
    else:
        candidates = sample_data.original(
            selection_method=selection_method,
            num_of_selection=num_of_selection,
            structure=trajectories,  # bcur2i keeps them apart, all others flatten them
            bcur_params=bcur_params,
            isolated_atom_energies=isolated_atom_energies,
            random_seed=random_seed,
        )
    # bare: results of the generating MLIP are not labels
    return [
        _geometry(structure, {_ORIGIN: structure.properties[_ORIGIN]})
        for structure in candidates
    ]


@job
def assign_config_types(structures: list[Structure], config_type: str) -> list[str]:
    """
    Return the config type of every structure.

    RSS structures get ``config_type``, the type of the round; the structures of every
    other method get the name of the method (MD frames: "md", which the
    GAP regularization fits loosely).
    """
    origins = [structure.properties[_ORIGIN] for structure in structures]
    return [config_type if origin == "rss" else origin for origin in origins]


@job
def md_starting_structures(
    labelled_files: list[str],
    structure: Structure | None = None,
    energy_label: str = "REF_energy",
    scheme: str | None = "linear-hull",
    used_indices: list[int] | None = None,
    num_structures: int = 1,
) -> dict:
    """
    Pick the structures the MD starts from: the closest to the convex hull, each once.

    The candidates are the labelled bulk structures (no isolated atoms or dimers) of
    ``labelled_files``, the closest to their convex hull first (the hull of the GAP
    regularization, see ``scheme``); among equally close ones, e.g. all on the hull,
    the lowest in energy per atom first. The first ``num_structures`` of them that no
    MD has started from (``used_indices``) are picked. While there are no labelled
    structures, the MD starts from ``structure`` only. The starts are returned as they
    are; ScaledMDMaker makes the supercells. MD frames, which already are supercells,
    are marked with ``properties["is_md_cell"]``, so it does not make them into
    supercells again.

    Parameters
    ----------
    labelled_files : list[str]
        Files of all labelled structures in the order they were labelled, e.g. the
        dataset to start from, then the dft_ref file of every round; missing files are
        skipped. The index of a structure is its position in all of them, read one
        after the other: as the list only grows at its end, an index always means the
        same structure. (The training set of ``preprocess_data`` would not do: the GAP
        regularization reorders it and drops structures far above the hull.)
    structure : Structure | None
        Input structure; the start while there are no labelled structures.
    energy_label : str
        Key of the reference (DFT) energy in the labelled files.
    scheme : str | None
        Hull of the GAP regularization (``dataset.scheme``): "linear-hull", energy per
        atom over volume per atom, or "volume-stoichiometry", also over the composition.
    used_indices : list[int] | None
        Indices of the structures an MD has started from already.
    num_structures : int
        Number of structures to start an MD from; fewer if fewer are left.

    Returns
    -------
    dict
        ``structures``: the structures the MD starts from; ``used_indices``:
        ``used_indices`` plus their indices (none for ``structure``).
    """
    used = list(used_indices or [])
    already = set(used)
    dataset = [
        atoms
        for path in labelled_files
        if Path(path).exists()
        for atoms in read(path, index=":")
    ]
    bulk = [
        i
        for i, atoms in enumerate(dataset)
        if atoms.info.get("config_type") not in _NOT_BULK and energy_label in atoms.info
    ]
    if bulk:  # closest to the hull first, skipping the structures used already
        candidates = [dataset[i] for i in bulk]
        distance = np.round(
            _hull_distances(candidates, energy_label, scheme), 6
        )  # 1 µeV/atom: ties
        ranked = [
            bulk[k]
            for k in np.lexsort(
                (_energies_per_atom(candidates, energy_label), distance)
            )
        ]
        picks = [i for i in ranked if i not in already][:num_structures]
        if not picks:
            raise ValueError("An MD has started from every labelled structure already.")
        # MD frames already are supercells
        starts = [
            _geometry(
                dataset[i],
                (
                    {IS_MD_CELL: True}
                    if dataset[i].info.get("config_type") == "md"
                    else None
                ),
            )
            for i in picks
        ]
    elif structure is not None:
        picks, starts = [], [structure]
    else:
        raise ValueError(
            "The MD needs a structure to start from: an input structure or labelled structures."
        )
    if len(starts) < num_structures:
        logging.warning(
            f"The MD starts from {len(starts)} structure(s), not {num_structures}: no more are left."
        )
    return {"structures": starts, "used_indices": used + picks}


@job
def read_isolated_atom_energies(
    labelled_files: list[str], energy_label: str = "REF_energy"
) -> dict[int, float]:
    """
    Return the isolated-atom energies (E0) of the labelled structures, per atomic number.

    Every isolated atom (config type IsolatedAtom) in ``labelled_files`` counts; for an
    element in several files, the last file wins. Given the dataset to start from and
    then this round's labelled file, the E0 labelled now replace those of the dataset,
    and those of the dataset are used if none are labelled now.

    Parameters
    ----------
    labelled_files : list[str]
        Files of labelled structures; missing files are skipped.
    energy_label : str
        Key of the reference (DFT) energy.

    Returns
    -------
    dict[int, float]
        E0 per atomic number, as ``collect_dft_data`` gives them.
    """
    e0 = {
        int(atoms.numbers[0]): atoms.info[energy_label]
        for path in labelled_files
        if Path(path).exists()
        for atoms in read(path, index=":")
        if atoms.info.get("config_type") == "IsolatedAtom"
    }
    if not e0:
        logging.warning(
            "No isolated-atom energies (E0): none labelled, and none in the dataset to start from."
        )
    return e0


def _hull_distances(
    bulk: list[Atoms], energy_label: str, scheme: str | None
) -> np.ndarray:
    """
    Return the distance (eV/atom) of every bulk structure to the convex hull of them all.

    The hull of the GAP regularization (``set_custom_sigma``), built by its functions:
    for "volume-stoichiometry" over mole fractions and volume per atom, otherwise (and
    for one composition, which the former reduces to) over the volume per atom. A hull
    that cannot be built, e.g. as all structures have one volume, is taken as the
    lowest energy per atom.
    """
    compositions = {atoms.get_chemical_formula(empirical=True) for atoms in bulk}
    try:
        if scheme == "volume-stoichiometry" and len(compositions) > 1:
            # elements by atomic number: without an order, every pure element gets the
            # mole fraction 1. Isolated-atom energies shift the energy per atom linearly
            # in the composition, which leaves the distances unchanged: zeros will do
            elements = sorted({int(z) for atoms in bulk for z in atoms.numbers})
            e0 = dict.fromkeys(elements, 0.0)
            hull = calculate_hull_nd(
                label_stoichiometry_volume(
                    bulk, e0, energy_label, element_order=elements
                )
            )
            return np.array(
                [
                    get_e_distance_to_hull_nd(
                        hull,
                        atoms,
                        isolated_atom_energies=e0,
                        energy_name=energy_label,
                        element_order=elements,
                    )
                    for atoms in bulk
                ]
            )
        hull, _ = get_convex_hull(bulk, energy_name=energy_label)
        return np.array(
            [
                get_e_distance_to_hull(hull, atoms, energy_name=energy_label)
                for atoms in bulk
            ]
        )
    except QhullError:
        logging.warning(
            "No convex hull of the dataset (e.g. one volume only); using the lowest energy per atom."
        )
        energies = _energies_per_atom(bulk, energy_label)
        return energies - energies.min()


def _energies_per_atom(structures: list[Atoms], energy_label: str) -> np.ndarray:
    """Return the energy per atom of every structure."""
    return np.array([atoms.info[energy_label] / len(atoms) for atoms in structures])


def _geometry(
    structure: Atoms | Structure, properties: dict | None = None
) -> Structure:
    """Return the geometry of ``structure`` only (cell, species, positions), plus ``properties``."""
    if isinstance(structure, Structure):
        return Structure(
            structure.lattice,
            structure.species,
            structure.frac_coords,
            properties=properties,
        )
    return Structure(
        structure.cell[:],
        structure.get_chemical_symbols(),
        structure.positions,
        coords_are_cartesian=True,
        properties=properties,
    )


def _read_candidates(paths: list[str], method: str) -> list[list[Structure]]:
    """
    Read every frame of ``paths`` as a structure tagged with its generation ``method``.

    One list per file, i.e. per trajectory. Missing or empty files (e.g. of a failed
    run) are skipped: ASE cannot read an empty file.
    """
    readable = [p for p in paths if Path(p).is_file() and Path(p).stat().st_size > 0]
    if len(readable) < len(paths):
        logging.warning(
            f"Skipped {len(paths) - len(readable)} missing or empty {method} file(s)."
        )
    return [
        [_candidate(frame, method) for frame in read(path, index=":")]
        for path in readable
    ]


def _candidate(frame: Atoms, method: str) -> Structure:
    """
    Return the geometry of ``frame``, tagged with its generation ``method``.

    The MLIP energy and the applied pressure (0 for MD) are kept for a Boltzmann
    selection, which weights the candidates by their enthalpy.
    """
    properties = {
        _ORIGIN: method,
        "RSS_applied_pressure": frame.info.get("RSS_applied_pressure", 0.0),
    }
    energy = frame.info.get("energy")
    if energy is None and frame.calc is not None:
        energy = frame.get_potential_energy()
    if energy is not None:  # unrelaxed buildcell cells have none
        properties["energy"] = energy
    return _geometry(frame, properties)
