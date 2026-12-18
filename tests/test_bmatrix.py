"""Tests of the Wilson B matrix (strainjedi/bmatrix.py), independent of the reference data.

Here the B matrix is checked against what it is by definition, the
derivatives of the RICs with respect to the Cartesian coordinates:

- finite differences: B @ dx = q(x + dx) - q(x) for small displacements dx,
- rigid translations (and rotations of isolated molecules) do not change any RIC.

B maps Cartesian displacements in Bohr onto RIC changes in Bohr (bonds) and radians (angles, dihedrals).

A linear angle (180 degrees) has a kink: it decreases for every displacement perpendicular to the axis,
so it has no derivative in the usual sense. bmatrix.py describes it as bending in one plane, chosen with an
auxiliary vector; it is tested by bending in that plane.
"""

import ase.units
import numpy as np
import pytest
from ase.build import molecule

from strainjedi import bmatrix, rics
from strainjedi.utils import get_hbonds

H = 1e-4  # displacement for the finite differences, Bohr
FD_TOL = {"rtol": 1e-6, "atol": 1e-6}  # the central difference is accurate to O(H**2)


def ric_values(mol, rim_list) -> np.ndarray:
    """Values of all RICs in the order of the B matrix rows: bonds and custom bonds in Bohr, angles in radians."""
    values = [mol.get_distance(*map(int, b[:2]), mic=True) / ase.units.Bohr for b in (*rim_list[0], *rim_list[1])]
    values += [np.radians(mol.get_angle(*map(int, a), mic=True)) for a in rim_list[2]]
    values += [np.radians(mol.get_dihedral(*map(int, d), mic=True)) for d in rim_list[3]]
    return np.array(values)


def displaced(mol, dx_bohr: np.ndarray):
    m = mol.copy()
    m.positions = mol.positions + dx_bohr.reshape(-1, 3) * ase.units.Bohr
    return m


def cartesian_columns(atoms) -> np.ndarray:
    """Columns of B (x, y, z of each atom) belonging to ``atoms``."""
    return (3 * np.asarray(atoms)[:, None] + np.arange(3)).ravel()


def finite_difference_b_matrix(mol, rim_list, atoms) -> np.ndarray:
    """Central finite differences of all RICs with respect to the Cartesian coordinates (Bohr) of ``atoms``."""
    n_cart = 3 * len(mol)
    columns = []
    for k in cartesian_columns(atoms):
        dx = np.zeros(n_cart)
        dx[k] = H
        dq = ric_values(displaced(mol, dx), rim_list) - ric_values(displaced(mol, -dx), rim_list)
        dq = (dq + np.pi) % (2 * np.pi) - np.pi  # dihedrals jump by 2 pi between -180 and 180 degrees
        columns.append(dq / (2 * H))
    return np.array(columns).T


def displaced_atoms(mol, rim_list) -> np.ndarray:
    """Atoms displaced for the finite differences: all atoms of a molecule.

    The crystal is too large for that; there both atoms of a covalent bond and of a custom bond
    across the cell boundary are displaced, so the minimum image convention is tested as well.
    """
    if not mol.pbc.any():
        return np.arange(len(mol))
    atoms = []
    for bonds in (rim_list[0], rim_list[1]):
        crossing = [b for b in bonds if mol.get_distance(*b[:2]) - mol.get_distance(*b[:2], mic=True) > 1e-6]
        assert crossing, "no bond crosses the cell boundary"
        atoms.extend(int(a) for a in crossing[0][:2])
    return np.unique(atoms)


def rim_list_of(mol, custom_bonds=None):
    return rics.calculate(mol, np.arange(len(mol)), custom_bonds)


def is_linear_angle(mol, angle) -> bool:
    return round(mol.get_angle(*map(int, angle), mic=True)) in (0, 180)


########## TEST SYSTEMS ############

LINEAR_MOLECULES = ["CO2", "HCN", "C2H2"]  # geometries from ase.build.molecule, no calculation needed


@pytest.fixture(
    scope="module",
    params=["n2", "diethyldisulfid", "h2o_crystal_custom", *LINEAR_MOLECULES],
)
def system(request):
    """(name, Atoms, rim_list) of a test system; the water crystal is periodic, the last ones have linear angles."""
    name = request.param
    custom = None
    if name == "n2":
        mol = request.getfixturevalue("n2_opt")
    elif name == "diethyldisulfid":
        mol = request.getfixturevalue("deds_opt")
    elif name == "h2o_crystal_custom":
        # shifted and wrapped, so that covalent bonds cross the cell boundary as well, not only hydrogen bonds
        mol = request.getfixturevalue("h2o_opt").copy()
        mol.translate([0.3, 0.3, 0.3] - mol.positions[1])
        mol.wrap()
        custom = get_hbonds(mol)
    else:
        mol = molecule(name)
    return name, mol, rim_list_of(mol, custom)


@pytest.fixture(scope="module", params=LINEAR_MOLECULES)
def linear_molecule(request):
    mol = molecule(request.param)
    return request.param, mol, rim_list_of(mol)


########## B MATRIX = DERIVATIVES OF THE RICs ############


class TestFiniteDifferences:
    def test_b_matrix_equals_finite_differences(self, system):
        """Every RIC except linear angles (see TestLinearAngles) has the derivatives given by B."""
        name, mol, rim_list = system
        B = bmatrix.calculate(mol, rim_list)
        linear = [row for row, _ in linear_angle_rows(mol, rim_list)]
        assert bool(linear) == (name in LINEAR_MOLECULES), name
        rows = np.setdiff1d(np.arange(len(B)), linear)
        atoms = displaced_atoms(mol, rim_list)
        np.testing.assert_allclose(
            B[np.ix_(rows, cartesian_columns(atoms))],
            finite_difference_b_matrix(mol, rim_list, atoms)[rows],
            **FD_TOL,
            err_msg=name,
        )

    def test_substructure_columns(self, system):
        """With indices, B consists of the columns of these atoms."""
        name, mol, rim_list = system
        indices = np.arange(0, len(mol), 2)
        np.testing.assert_allclose(
            bmatrix.calculate(mol, rim_list, indices=indices),
            bmatrix.calculate(mol, rim_list)[:, cartesian_columns(indices)],
            err_msg=name,
        )


class TestRigidMotions:
    def test_translation_changes_no_ric(self, system):
        name, mol, rim_list = system
        B = bmatrix.calculate(mol, rim_list)
        for direction in np.eye(3):
            np.testing.assert_allclose(B @ np.tile(direction, len(mol)), 0, atol=1e-12, err_msg=f"{name} {direction}")

    def test_rotation_changes_no_ric(self, system):
        """Infinitesimal rotation dx_i = axis x r_i (isolated molecules only: a rotation does not fit a crystal)."""
        name, mol, rim_list = system
        if mol.pbc.any():
            pytest.skip("a rotation does not fit a periodic cell")
        B = bmatrix.calculate(mol, rim_list)
        r = (mol.positions - mol.get_center_of_mass()) / ase.units.Bohr
        for axis in np.eye(3):
            np.testing.assert_allclose(B @ np.cross(axis, r).ravel(), 0, atol=1e-10, err_msg=f"{name} {axis}")


########## LINEAR ANGLES ############


def linear_angle_rows(mol, rim_list):
    """(row of B, angle) for every linear angle."""
    n_bonds = len(rim_list[0]) + len(rim_list[1])
    return [(n_bonds + i, angle) for i, angle in enumerate(rim_list[2]) if is_linear_angle(mol, angle)]


def assert_linear_angles_describe_bending_in_their_plane(name, mol, rim_list):
    """Bending in the plane of a linear angle changes it by |B @ dx|; stretching along the axis does not change it.

    The plane is spanned by the axis and the derivative of the central atom.
    """
    B = bmatrix.calculate(mol, rim_list)
    rows = linear_angle_rows(mol, rim_list)
    assert rows, f"{name} has no linear angle"
    for row, (i, j, k) in rows:
        b = B[row].reshape(-1, 3)
        assert np.all(np.isfinite(b)), f"{name} {(i, j, k)}"
        axis = mol.positions[k] - mol.positions[i]
        axis /= np.linalg.norm(axis)
        bend = b[j] / np.linalg.norm(b[j])
        assert abs(bend @ axis) < 1e-12, f"{name} {(i, j, k)}: bending direction not perpendicular to the axis"

        # only the three atoms of the angle are involved
        others = np.setdiff1d(np.arange(len(mol)), [i, j, k])
        np.testing.assert_allclose(b[others], 0, err_msg=f"{name} {(i, j, k)}")

        for atom in (i, j, k):
            # bending: move one atom of the angle in the plane, one-sided because of the kink at 180 degrees
            dx = np.zeros((len(mol), 3))
            dx[atom] = H * bend
            change = np.radians(displaced(mol, dx.ravel()).get_angle(i, j, k)) - np.pi
            np.testing.assert_allclose(
                abs(B[row] @ dx.ravel()), abs(change), rtol=1e-3, err_msg=f"{name} {(i, j, k)}, atom {atom}"
            )
            # stretching along the axis keeps the angle linear
            assert abs(b[atom] @ axis) < 1e-12, f"{name} {(i, j, k)}, atom {atom}"


class TestLinearAngles:
    def test_bending_in_the_plane_of_the_angle(self, linear_molecule):
        assert_linear_angles_describe_bending_in_their_plane(*linear_molecule)

    def test_axis_along_the_auxiliary_vector(self):
        """The bending plane is chosen with the auxiliary vector [1, -1, 1]; an axis along it needs another one."""
        mol = molecule("CO2")
        mol.rotate(mol.positions[2] - mol.positions[1], [1, -1, 1])
        assert_linear_angles_describe_bending_in_their_plane("CO2 along [1, -1, 1]", mol, rim_list_of(mol))

    def test_no_dihedrals_over_linear_angles(self, linear_molecule):
        name, mol, rim_list = linear_molecule
        assert len(rim_list[3]) == 0, name
