"""Tests of the JEDI analysis (Jedi class).

Per test system, every component of the analysis is checked for its shape and against the reference:
RIC list, Hessian, B matrix, delta_q, delta_E, E_RIMs, proc_E_RIMs, E_RIMs_total and proc_geom_RIMs.
A component is only checked for the cases in which it can differ; e.g. the Hessian and the B matrix
are the same for run() and run(indices=...), so they are checked for run() only.
TestJEDIConsistency checks the relations between the results for every case.
"""

import copy

import matplotlib
import numpy as np
import pytest
from ase import io
from ase.vibrations.vibrations import VibrationsData

from strainjedi.jedi import Jedi
from tests.conftest import JEDI_CASES, JediCase
from tests.resources import path_to_test_resources

# Headless backend for testing
matplotlib.use("agg")

# Reference data are written with full precision by the same code path, so the tolerance only
# has to absorb floating-point differences between machines/BLAS versions.
TOL = {"rtol": 1e-6, "atol": 1e-10}

RIC_WIDTHS = (2, 2, 3, 4)  # atoms per bond, custom bond, angle, dihedral


def n_rics(rim_list) -> int:
    return sum(len(rims) for rims in rim_list)


def cases(*names: str):
    """Parametrize a test with the given Jedi cases (see JEDI_CASES in conftest.py)."""
    unknown = set(names) - set(JEDI_CASES)
    assert not unknown, f"unknown cases: {unknown}"
    return pytest.mark.parametrize("jedi_case", names, indirect=True)


H2O_ALL = [name for name in JEDI_CASES if name.startswith("h2o_crystal/")]
H2O_FULL_RUNS = ["h2o_crystal/run", "h2o_crystal/run_custom"]
H2O_PARTIAL = ["h2o_crystal/partial_analysis", "h2o_crystal/partial_analysis_custom"]


########## component checks, shared by the test classes ##########


def check_rim_list_shape(case: JediCase):
    rim_list = case.jedi.rim_list
    assert len(rim_list) == 4
    for rims, ref_rims, width in zip(rim_list, case.ref["rim_list"], RIC_WIDTHS):
        if len(ref_rims) == 0:
            assert np.size(rims) == 0
        else:
            assert np.shape(rims) == (len(ref_rims), width)


def check_rim_list_reference(case: JediCase):
    for rims, ref_rims in zip(case.jedi.rim_list, case.ref["rim_list"]):
        if len(ref_rims) == 0:
            assert np.size(rims) == 0
        else:
            np.testing.assert_array_equal(rims, ref_rims)


def check_hessian_shape(case: JediCase):
    n = 3 * case.hessian_atoms
    assert case.jedi.H.shape == (n, n)
    np.testing.assert_allclose(case.jedi.H, case.jedi.H.T, **TOL)


def check_hessian_reference(case: JediCase):
    np.testing.assert_allclose(case.jedi.H, case.ref["H_cart"], **TOL)


def check_b_matrix_shape(case: JediCase):
    """B is always 2D: one row per RIC, one column per Cartesian coordinate of the Hessian atoms."""
    B = case.jedi.B
    assert B.ndim == 2
    if case.name in H2O_PARTIAL:
        # partial_analysis() keeps B for the RICs before post_process() selects the substructure,
        # so the number of rows is not that of the final rim_list and is taken from the reference.
        n_rows = case.ref["B_matrix"].shape[0]
    else:
        n_rows = n_rics(case.jedi.rim_list)
    assert B.shape == (n_rows, 3 * case.hessian_atoms)


def check_b_matrix_reference(case: JediCase):
    np.testing.assert_allclose(case.jedi.B, case.ref["B_matrix"], **TOL)


def check_h_rics_shape(case: JediCase):
    """H_RICs is square and symmetric, with one row/column per row of B (same RICs as B)."""
    H_RICs = case.jedi.H_RICs
    n = case.jedi.B.shape[0]
    assert H_RICs.shape == (n, n)
    np.testing.assert_allclose(H_RICs, H_RICs.T, **TOL)


def check_h_rics_reference(case: JediCase):
    np.testing.assert_allclose(case.jedi.H_RICs, case.ref["H_RICs"], **TOL)


def check_per_ric_shape(case: JediCase, attr: str):
    assert np.shape(getattr(case.jedi, attr)) == (n_rics(case.ref["rim_list"]),)


def check_scalar(case: JediCase, attr: str):
    value = getattr(case.jedi, attr)
    assert np.ndim(value) == 0
    np.testing.assert_allclose(value, case.ref[attr], **TOL)


class TestJEDIN2:
    """
    N2: a single bond, so exactly one RIC and no angles or dihedrals.
    """

    pytestmark = cases("n2")

    def test_rim_list_shape(self, jedi_case):
        check_rim_list_shape(jedi_case)

    def test_rim_list(self, jedi_case):
        check_rim_list_reference(jedi_case)

    def test_b_matrix_shape(self, jedi_case):
        """One RIC still gives a 2D B matrix (1 x 6)"""
        check_b_matrix_shape(jedi_case)

    def test_b_matrix(self, jedi_case):
        check_b_matrix_reference(jedi_case)

    def test_h_rics_shape(self, jedi_case):
        """One RIC still gives a 2D Hessian in RICs (1 x 1)"""
        check_h_rics_shape(jedi_case)

    def test_h_rics(self, jedi_case):
        check_h_rics_reference(jedi_case)

    def test_delta_q_shape(self, jedi_case):
        check_per_ric_shape(jedi_case, "delta_q")

    def test_delta_q(self, jedi_case):
        np.testing.assert_allclose(jedi_case.jedi.delta_q, jedi_case.ref["delta_q"], **TOL)

    def test_energies(self, jedi_case):
        """Test if the ab initio energy difference is correct"""
        check_scalar(jedi_case, "deltaE")

    def test_erims_shape(self, jedi_case):
        check_per_ric_shape(jedi_case, "E_RIMs")
        check_per_ric_shape(jedi_case, "proc_E_RIMs")

    def test_erims(self, jedi_case):
        """Test if E_RIMs are correct"""
        np.testing.assert_allclose(jedi_case.jedi.E_RIMs, jedi_case.ref["E_RIMs"], **TOL)

    def test_erims_total(self, jedi_case):
        check_scalar(jedi_case, "E_RIMs_total")

    def test_proc_geom_rims(self, jedi_case):
        check_scalar(jedi_case, "proc_geom_RIMs")


class TestJEDIdiethyldisulfid:
    """
    Diethyldisulfide: isolated molecule with bonds, angles and dihedral angles.
    """

    pytestmark = cases("diethyldisulfid")

    def test_rim_list_shape(self, jedi_case):
        check_rim_list_shape(jedi_case)

    def test_rim_list(self, jedi_case):
        check_rim_list_reference(jedi_case)

    def test_hessian_shape(self, jedi_case):
        check_hessian_shape(jedi_case)

    def test_hessian(self, jedi_case):
        """Test if hessian inside of JEDI is correct (JEDI-hessian has transformed units)"""
        check_hessian_reference(jedi_case)

    def test_b_matrix_shape(self, jedi_case):
        check_b_matrix_shape(jedi_case)

    def test_b_matrix(self, jedi_case):
        """Test if bmatrix are correct"""
        check_b_matrix_reference(jedi_case)

    def test_h_rics_shape(self, jedi_case):
        check_h_rics_shape(jedi_case)

    def test_h_rics(self, jedi_case):
        check_h_rics_reference(jedi_case)

    def test_delta_q_shape(self, jedi_case):
        check_per_ric_shape(jedi_case, "delta_q")

    def test_delta_q(self, jedi_case):
        """Test if delta_q are correct"""
        np.testing.assert_allclose(jedi_case.jedi.delta_q, jedi_case.ref["delta_q"], **TOL)

    def test_energies(self, jedi_case):
        """Test if the ab initio energy difference is correct"""
        check_scalar(jedi_case, "deltaE")

    def test_erims_shape(self, jedi_case):
        check_per_ric_shape(jedi_case, "E_RIMs")
        check_per_ric_shape(jedi_case, "proc_E_RIMs")

    def test_erims(self, jedi_case):
        """Test if E_RIMs are correct"""
        np.testing.assert_allclose(jedi_case.jedi.E_RIMs, jedi_case.ref["E_RIMs"], **TOL)

    def test_proc_erims(self, jedi_case):
        """Test if proc_E_RIMs are correct"""
        np.testing.assert_allclose(jedi_case.jedi.proc_E_RIMs, jedi_case.ref["proc_E_RIMs"], **TOL)

    def test_erims_total(self, jedi_case):
        check_scalar(jedi_case, "E_RIMs_total")

    def test_proc_geom_rims(self, jedi_case):
        check_scalar(jedi_case, "proc_geom_RIMs")


class TestJEDIH2OCrystal:
    """
    Periodic water crystal (PBC), with hydrogen bonds as custom bonds, analysed with run(),
    run(indices=...) and partial_analysis() (partial Hessian of the same substructure).
    """

    @cases(*H2O_ALL)
    def test_rim_list_shape(self, jedi_case):
        check_rim_list_shape(jedi_case)

    @cases(*H2O_ALL)
    def test_rim_list(self, jedi_case):
        """RICs of the whole crystal, or of the substructure after run(indices=...)/partial_analysis()"""
        check_rim_list_reference(jedi_case)

    @cases(*H2O_ALL)
    def test_indices(self, jedi_case):
        np.testing.assert_array_equal(jedi_case.jedi.indices, jedi_case.ref["indices"])

    @cases("h2o_crystal/run", "h2o_crystal/partial_analysis")
    def test_hessian_shape(self, jedi_case):
        """Full (108 x 108) and partial (27 x 27) Hessian; custom bonds and indices do not change it"""
        check_hessian_shape(jedi_case)

    @cases("h2o_crystal/run", "h2o_crystal/partial_analysis")
    def test_hessian(self, jedi_case):
        check_hessian_reference(jedi_case)

    @cases(*H2O_FULL_RUNS, *H2O_PARTIAL)
    def test_b_matrix_shape(self, jedi_case):
        """run(indices=...) uses the same B matrix as run(), so it is not checked separately"""
        check_b_matrix_shape(jedi_case)

    @cases(*H2O_FULL_RUNS, *H2O_PARTIAL)
    def test_b_matrix(self, jedi_case):
        check_b_matrix_reference(jedi_case)

    @cases(*H2O_FULL_RUNS, *H2O_PARTIAL)
    def test_h_rics_shape(self, jedi_case):
        """H_RICs follows from B and the Hessian, so run(indices=...) is not checked separately"""
        check_h_rics_shape(jedi_case)

    @cases(*H2O_FULL_RUNS, *H2O_PARTIAL)
    def test_h_rics(self, jedi_case):
        check_h_rics_reference(jedi_case)

    @cases(*H2O_ALL)
    def test_delta_q_shape(self, jedi_case):
        check_per_ric_shape(jedi_case, "delta_q")

    @cases(*H2O_ALL)
    def test_delta_q(self, jedi_case):
        np.testing.assert_allclose(jedi_case.jedi.delta_q, jedi_case.ref["delta_q"], **TOL)

    @cases("h2o_crystal/run")
    def test_energies(self, jedi_case):
        """deltaE only depends on the two structures, so it is the same in every case"""
        check_scalar(jedi_case, "deltaE")

    @cases(*H2O_ALL)
    def test_erims_shape(self, jedi_case):
        check_per_ric_shape(jedi_case, "E_RIMs")
        check_per_ric_shape(jedi_case, "proc_E_RIMs")

    @cases(*H2O_ALL)
    def test_erims(self, jedi_case):
        np.testing.assert_allclose(jedi_case.jedi.E_RIMs, jedi_case.ref["E_RIMs"], **TOL)

    @cases(*H2O_ALL)
    def test_proc_erims(self, jedi_case):
        np.testing.assert_allclose(jedi_case.jedi.proc_E_RIMs, jedi_case.ref["proc_E_RIMs"], **TOL)

    @cases(*H2O_ALL)
    def test_erims_total(self, jedi_case):
        check_scalar(jedi_case, "E_RIMs_total")

    @cases(*H2O_ALL)
    def test_proc_geom_rims(self, jedi_case):
        check_scalar(jedi_case, "proc_geom_RIMs")


@cases(*JEDI_CASES)
class TestJEDIConsistency:
    """
    Relations between the results that must hold in every case, independent of the reference values.
    """

    def test_energy_consistency(self, jedi_case):
        j = jedi_case.jedi
        assert abs(sum(j.proc_E_RIMs) - 100.0) < 1e-3
        assert abs(j.E_RIMs_total - sum(j.E_RIMs)) < 1e-10

    def test_proc_geom_rims_from_energies(self, jedi_case):
        """proc_geom_RIMs is the deviation of the harmonic estimate from the ab initio energy"""
        j = jedi_case.jedi
        np.testing.assert_allclose(j.proc_geom_RIMs, 100 * (j.E_RIMs_total - j.deltaE) / j.deltaE, **TOL)

    def test_results_aligned_with_rim_list(self, jedi_case):
        """One delta_q, E_RIM and percentage per RIC, also after selecting a substructure"""
        j = jedi_case.jedi
        n = n_rics(j.rim_list)
        assert len(j.delta_q) == len(j.E_RIMs) == len(j.proc_E_RIMs) == n

    def test_custom_bonds_unchanged(self, jedi_case):
        """run(indices=...) and partial_analysis() filter custom bonds internally but restore the user input"""
        if jedi_case.custom_bonds is None:
            assert jedi_case.jedi.custom_bonds is None
        else:
            expected = np.sort(jedi_case.custom_bonds, axis=1)
            expected = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
            np.testing.assert_array_equal(jedi_case.jedi.custom_bonds, expected)


# Only the cases without a substructure: after run(indices=...) and partial_analysis(), H_RICs still covers
# the RICs before the substructure was selected, while delta_q and E_RIMs only cover the selected ones.
@cases("n2", "diethyldisulfid", *H2O_FULL_RUNS)
def test_erims_from_h_rics(jedi_case):
    """E_RIMs are the harmonic energies 0.5 * dq_i * (H_RICs @ dq)_i of the RICs"""
    j = jedi_case.jedi
    np.testing.assert_allclose(j.E_RIMs, 0.5 * j.delta_q * (j.H_RICs @ j.delta_q), **TOL)


def flat_rics(rim_list) -> list[tuple]:
    """All RICs as (RIC type, atom indices), in the order of E_RIMs and delta_q."""
    return [(ric_type, tuple(ric)) for ric_type, rims in enumerate(rim_list) for ric in np.asarray(rims).tolist()]


@pytest.mark.parametrize("custom", ["", "_custom"], ids=["no_custom_bonds", "custom_bonds"])
class TestSubstructureSelection:
    """
    Logic of selecting a substructure via run(indices=...) (post_process()) and partial_analysis(),
    checked between the h2o_crystal cases with the same indices.
    """

    def test_indices_run_and_partial_analysis_have_same_rics(self, jedi_cases, custom):
        """Both select the same RICs in the same order and therefore get the same delta_q"""
        indices_run = jedi_cases(f"h2o_crystal/indices_run{custom}").jedi
        partial = jedi_cases(f"h2o_crystal/partial_analysis{custom}").jedi
        assert flat_rics(partial.rim_list) == flat_rics(indices_run.rim_list)
        np.testing.assert_allclose(partial.delta_q, indices_run.delta_q, **TOL)

    def test_substructure_has_exactly_the_rics_within_indices(self, jedi_cases, h2o_indices, custom):
        """run(indices=...) keeps every RIC of run() whose atoms are all in indices, and no other RIC"""
        full = jedi_cases(f"h2o_crystal/run{custom}").jedi
        indices_run = jedi_cases(f"h2o_crystal/indices_run{custom}").jedi
        inside = [ric for ric in flat_rics(full.rim_list) if set(ric[1]) <= set(h2o_indices)]
        assert inside, "the substructure has no RICs"
        assert sorted(flat_rics(indices_run.rim_list)) == sorted(inside)

    def test_indices_run_is_ordered_subset_of_run(self, jedi_cases, custom):
        """The RICs of run(indices=...) appear in run() in the same order and with the same delta_q and E_RIMs"""
        full = jedi_cases(f"h2o_crystal/run{custom}").jedi
        indices_run = jedi_cases(f"h2o_crystal/indices_run{custom}").jedi
        full_rics = flat_rics(full.rim_list)
        positions = [full_rics.index(ric) for ric in flat_rics(indices_run.rim_list)]
        assert positions == sorted(positions)
        np.testing.assert_allclose(indices_run.delta_q, np.asarray(full.delta_q)[positions], **TOL)
        np.testing.assert_allclose(indices_run.E_RIMs, np.asarray(full.E_RIMs)[positions], **TOL)

    def test_indices_with_all_atoms_equal_run(self, jedi_cases, h2o_opt, h2o_dist, h2o_vibdata, custom):
        """run(indices=all atoms) gives the same results as run()"""
        full = jedi_cases(f"h2o_crystal/run{custom}")
        j = Jedi(h2o_opt, h2o_dist, h2o_vibdata)
        if full.custom_bonds is not None:
            j.add_custom_bonds(full.custom_bonds)
        j.run(indices=list(range(len(h2o_opt))), printout=False)
        assert flat_rics(j.rim_list) == flat_rics(full.jedi.rim_list)
        for attr in ("delta_q", "E_RIMs", "proc_E_RIMs", "E_RIMs_total", "proc_geom_RIMs"):
            np.testing.assert_allclose(getattr(j, attr), getattr(full.jedi, attr), err_msg=attr, **TOL)


class TestGetRims:
    """
    Tests for the RIC list that are not covered by the reference data.
    """

    def test_custom_bonds_none_by_default(self, deds_jedi_fresh):
        j = copy.deepcopy(deds_jedi_fresh)
        assert j.custom_bonds is None


class TestGetDeltaQ:
    """
    Tests for delta_q that are not covered by the reference data.
    """

    def test_delta_q_identical_structure(self, deds_opt, deds_vibdata):
        j = Jedi(deds_opt, deds_opt, deds_vibdata)
        np.testing.assert_allclose(j.delta_q, 0.0, atol=1e-05)


class TestSetBondParams:
    """
    Tests the set_bond_params() function.
    """

    def test_default_bond_params(self, deds_jedi_fresh):
        j = copy.deepcopy(deds_jedi_fresh)
        assert j.covf == 1.3
        assert j.vdwf == 0.9

    def test_set_bond_params(self, deds_jedi_fresh):
        j = copy.deepcopy(deds_jedi_fresh)
        j.set_bond_params(covf=1.6, vdwf=0.75)
        assert j.covf == 1.6
        assert j.vdwf == 0.75


class TestJediWarnings:
    @pytest.mark.parametrize("warning", ["broken_bond", "no_dihedral"])
    def test_rim_change_warning(self, warning):
        mol = io.read(path_to_test_resources() / "h2o2/h2o2.json")
        mol2 = io.read(path_to_test_resources() / f"h2o2/{warning}.json")
        hessian = VibrationsData.read(path_to_test_resources() / "h2o2/h2o2_hessian.json")
        with pytest.warns(UserWarning):
            _analysis = Jedi(mol, mol2, hessian)


class TestVisualize:
    """
    Tests the visualize() method.
    """

    def test_visualization_data_keys(self, deds_jedi_fresh, tmp_path):
        """visualization_data should contain correct mode keys."""
        j = copy.deepcopy(deds_jedi_fresh)
        j.run(printout=False)
        j.visualize(output_dir=tmp_path, show=False)
        assert set(j.visualization_data.keys()) == {"bl", "ba", "da", "all"}

    def test_visualization_data_bond_structure(self, deds_jedi_fresh, tmp_path):
        """Each mode should have the expected bond_data structure."""
        j = copy.deepcopy(deds_jedi_fresh)
        j.run(printout=False)
        j.visualize(output_dir=tmp_path, single_mode="all", show=False)
        bond_data = j.visualization_data["all"]["bond_data"]
        assert "bonds" in bond_data
        assert "energies" in bond_data
        assert "custom_bonds" in bond_data
        assert "custom_energies" in bond_data
        assert "atoms" in bond_data

    def test_bonds_and_energies_same_length(self, deds_jedi_fresh, tmp_path):
        """Number of bonds and energies must match."""
        j = copy.deepcopy(deds_jedi_fresh)
        j.run(printout=False)
        j.visualize(output_dir=tmp_path, single_mode="all", show=False)
        bond_data = j.visualization_data["all"]["bond_data"]
        assert len(bond_data["bonds"]) == len(bond_data["energies"])
        assert len(bond_data["custom_bonds"]) == len(bond_data["custom_energies"])

    def test_color_data_structure(self, deds_jedi_fresh, tmp_path):
        """color_data should have the expected keys."""
        j = copy.deepcopy(deds_jedi_fresh)
        j.run(printout=False)
        j.visualize(output_dir=tmp_path, single_mode="all", show=False)
        color_data = j.visualization_data["all"]["color_data"]
        assert "atom_colors" in color_data
        assert "max_strain" in color_data
        assert "colormap" in color_data
