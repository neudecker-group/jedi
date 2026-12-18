"""Contains fixtures shared for all JEDI tests.

Test systems (tests/resources/):

- ``n2``: a single bond -- the smallest possible case with exactly one RIC.
- ``diethyldisulfid``: an isolated molecule with bonds, angles and dihedral angles.
- ``h2o_crystal``: a periodic water crystal (PBC). Its hydrogen bonds are added as custom bonds,
  and it is analysed with ``run()``, ``run(indices=...)`` and ``partial_analysis()``,
  each with and without custom bonds. One reference directory per case.
- ``h2o2``: only used to check the warnings when the RICs change between the structures.

All reference data are stored in the units strainjedi uses internally (Hartree, Bohr, radians),
so no unit conversion is needed when comparing.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from ase.io import read
from ase.vibrations.vibrations import VibrationsData

from strainjedi.jedi import Jedi
from strainjedi.utils import get_hbonds
from tests.resources import path_to_test_resources

RIC_TYPES = ("bonds", "custom", "angles", "dihedrals")  # order of Jedi.rim_list

# h2o_crystal reference directory -> (custom bonds added?, how the analysis is run)
H2O_CRYSTAL_CASES = {
    "run": (False, "run"),
    "run_custom": (True, "run"),
    "indices_run": (False, "indices"),
    "indices_run_custom": (True, "indices"),
    "partial_analysis": (False, "partial"),
    "partial_analysis_custom": (True, "partial"),
}

# Names accepted by the indirectly parametrized ``jedi_case`` fixture.
JEDI_CASES = ["n2", "diethyldisulfid", *(f"h2o_crystal/{name}" for name in H2O_CRYSTAL_CASES)]


def load_reference(path: Path) -> dict:
    """Load the reference results of one analysis from ``path``.

    The keys are the file names, which are those of the Jedi properties
    (except ``H_cart`` -> ``Jedi.H`` and ``B_matrix`` -> ``Jedi.B``).
    """
    # ndmin: a single RIC (N2) is saved as a scalar/one row, but the arrays keep their dimensions
    ref = {
        "E_RIMs": np.loadtxt(path / "E_RIMs", ndmin=1),
        "proc_E_RIMs": np.loadtxt(path / "proc_E_RIMs", ndmin=1),
        "delta_q": np.loadtxt(path / "delta_q", ndmin=1),
        "E_RIMs_total": float(np.loadtxt(path / "E_RIMs_total")),
        "proc_geom_RIMs": float(np.loadtxt(path / "proc_geom_RIMs")),
        "deltaE": float(np.loadtxt(path / "deltaE")),
        "H_cart": np.loadtxt(path / "H_cart", ndmin=2),
        "B_matrix": np.loadtxt(path / "B_matrix", ndmin=2),
        "H_RICs": np.loadtxt(path / "H_RICs", ndmin=2),
        "indices": np.loadtxt(path / "indices", ndmin=1).astype(int),
    }
    rims = np.load(path / "rim_list.npz")
    ref["rim_list"] = [rims[ric_type] for ric_type in RIC_TYPES]
    return ref


@dataclass(frozen=True)
class JediCase:
    """A Jedi instance after its analysis, together with the reference results."""

    name: str
    jedi: Jedi
    ref: dict
    hessian_atoms: int  # atoms covered by the Hessian: all atoms, or the indices of a partial Hessian
    custom_bonds: np.ndarray | None  # custom bonds as given to add_custom_bonds()


########## ATOMS OBJECTS ############


# N2
@pytest.fixture(scope="session")
def n2_opt():
    return read(path_to_test_resources() / "n2/opt.json")


@pytest.fixture(scope="session")
def n2_dist():
    return read(path_to_test_resources() / "n2/dis.json")


@pytest.fixture(scope="session")
def n2_vibdata():
    return VibrationsData.read(path_to_test_resources() / "n2/modes.json")


# Diethyldisulfide
@pytest.fixture(scope="session")
def deds_opt():
    return read(path_to_test_resources() / "diethyldisulfid/opt.json")


@pytest.fixture(scope="session")
def deds_dist():
    return read(path_to_test_resources() / "diethyldisulfid/dis.json")


@pytest.fixture(scope="session")
def deds_vibdata():
    return VibrationsData.read(path_to_test_resources() / "diethyldisulfid/modes.json")


# Water crystal (periodic)
@pytest.fixture(scope="session")
def h2o_opt():
    return read(path_to_test_resources() / "h2o_crystal/opt.json")


@pytest.fixture(scope="session")
def h2o_dist():
    return read(path_to_test_resources() / "h2o_crystal/dis.json")


@pytest.fixture(scope="session")
def h2o_vibdata():
    return VibrationsData.read(path_to_test_resources() / "h2o_crystal/modes.json")


@pytest.fixture(scope="session")
def h2o_indices():
    """Atoms of the substructure used for run(indices=...) and partial_analysis()."""
    return np.loadtxt(path_to_test_resources() / "h2o_crystal/partial_analysis/indices").astype(int).tolist()


@pytest.fixture(scope="session")
def h2o_partial_vibdata(h2o_opt, h2o_indices):
    """Partial Hessian covering only ``h2o_indices``."""
    parthess = np.loadtxt(path_to_test_resources() / "h2o_crystal/parthess")
    return VibrationsData.from_2d(h2o_opt, parthess, indices=h2o_indices)


@pytest.fixture(scope="session")
def h2o_custom_bonds(h2o_opt):
    """Hydrogen bonds of the relaxed crystal, used as custom bonds."""
    return get_hbonds(h2o_opt)


########## JEDI INSTANCES ###########
@pytest.fixture(scope="session")
def deds_jedi_fresh(deds_opt, deds_dist, deds_vibdata):
    """Fresh Jedi instance with only __init__."""
    return Jedi(deds_opt, deds_dist, deds_vibdata)


def _build_jedi_case(name: str, request, **run_kwargs) -> JediCase:
    """Build a case; run_kwargs (e.g. printout, ase_units) are passed on to run()/partial_analysis()."""
    run_kwargs = {"printout": False, **run_kwargs}
    resources = path_to_test_resources()

    if name in ("n2", "diethyldisulfid"):
        prefix = "n2" if name == "n2" else "deds"
        atoms0 = request.getfixturevalue(f"{prefix}_opt")
        j = Jedi(atoms0, request.getfixturevalue(f"{prefix}_dist"), request.getfixturevalue(f"{prefix}_vibdata"))
        j.run(**run_kwargs)
        return JediCase(name, j, load_reference(resources / name), len(atoms0), None)

    with_custom_bonds, mode = H2O_CRYSTAL_CASES[name.removeprefix("h2o_crystal/")]
    atoms0 = request.getfixturevalue("h2o_opt")
    indices = request.getfixturevalue("h2o_indices")
    custom_bonds = request.getfixturevalue("h2o_custom_bonds") if with_custom_bonds else None
    modes = request.getfixturevalue("h2o_partial_vibdata" if mode == "partial" else "h2o_vibdata")

    j = Jedi(atoms0, request.getfixturevalue("h2o_dist"), modes)
    if custom_bonds is not None:
        j.add_custom_bonds(custom_bonds)
    if mode == "run":
        j.run(**run_kwargs)
    elif mode == "indices":
        j.run(indices=indices, **run_kwargs)
    else:
        j.partial_analysis(indices=indices, **run_kwargs)

    hessian_atoms = len(indices) if mode == "partial" else len(atoms0)
    return JediCase(name, j, load_reference(resources / name), hessian_atoms, custom_bonds)


@pytest.fixture(scope="session")
def jedi_cases(request):
    """Return a function giving the JediCase for a name from JEDI_CASES; each case is built only once.

    Use it in tests that compare several cases; for a single case parametrize ``jedi_case`` indirectly.
    """
    built = {}

    def get(name: str) -> JediCase:
        if name not in built:
            built[name] = _build_jedi_case(name, request)
        return built[name]

    return get


@pytest.fixture(scope="session")
def jedi_case(request, jedi_cases) -> JediCase:
    """Jedi instance after its analysis plus reference data; parametrize indirectly with names from JEDI_CASES."""
    return jedi_cases(request.param)
