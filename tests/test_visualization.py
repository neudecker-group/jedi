"""Tests of the visualization (Jedi.visualize, ColorMapper and the Matplotlib/VMD visualizers).

Most tests check the data computed by ColorMapper (which energy is drawn on which bond), without rendering.
Covered are custom bonds, bonds that were not analysed (substructure: energy NaN, drawn black) and
periodic structures (bonds across the cell boundary split in halves or drawn to image atoms).
"""

import copy

import ase.units
import matplotlib
import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator
from ase.vibrations.vibrations import VibrationsData
from matplotlib import colormaps

from strainjedi import rics
from strainjedi.jedi import Jedi
from strainjedi.visualization.color_mapper import ColorMapper
from strainjedi.visualization.matplotlib_visualizer import MatplotlibVisualizer

# Headless backend for testing
matplotlib.use("agg")

MODES = ["bl", "ba", "da", "all"]
KCAL_PER_HARTREE = ase.units.Hartree * ase.units.mol / ase.units.kcal

# Longest line that may be drawn: longer than any bond or hydrogen bond, shorter than a line through the cell.
MAX_LINE_LENGTH = 3.0  # Angstrom

H2O_SUBSTRUCTURE_CASES = [
    "h2o_crystal/indices_run",
    "h2o_crystal/indices_run_custom",
    "h2o_crystal/partial_analysis",
    "h2o_crystal/partial_analysis_custom",
]

DEDS_CUSTOM_BONDS = np.array([[0, 5]])
DEDS_SUBSTRUCTURE = [0, 1, 2, 3, 4, 6, 7]  # atom 5 is left out, so the custom bond [0, 5] is not analysed


def mapped(jedi: Jedi, modes=MODES, ase_units=False, **kwargs) -> dict:
    """Visualization data of ColorMapper for ``modes`` (no rendering)."""
    return ColorMapper(jedi, ase_units).get_visualization_data(modes, **kwargs)


def pair(i, j) -> tuple[int, int]:
    return (min(int(i), int(j)), max(int(i), int(j)))


def pairs(bonds) -> set[tuple[int, int]]:
    return {pair(*b) for b in bonds}


def drawn_bonds(bond_data: dict, n_atoms: int) -> dict:
    """All drawn bonds as pairs of original atom indices, with the energies they are drawn with.

    Image atoms (index >= n_atoms) are mapped back to their original atom via their tag. A bond across
    the cell boundary is drawn twice (from both sides), so every pair maps to a list of energies.
    """
    atoms = bond_data["atoms"]

    def original(k):
        return int(k) if k < n_atoms else int(atoms[int(k)].tag)

    drawn = {"regular": {}, "custom": {}}
    for kind, bonds, energies in (
        ("regular", bond_data["bonds"], bond_data["energies"]),
        ("custom", bond_data["custom_bonds"], bond_data["custom_energies"]),
    ):
        for (i, j), energy in zip(bonds, energies):
            drawn[kind].setdefault(pair(original(i), original(j)), []).append(energy)
    for half_bond in bond_data["pbc_split_bonds"]:
        kind = "custom" if half_bond.get("is_custom", False) else "regular"
        drawn[kind].setdefault(pair(*half_bond["original_bond"]), []).append(half_bond["energy"])
    return drawn


def line_lengths(bond_data: dict) -> np.ndarray:
    """Lengths of all lines drawn for bonds (half bonds of split PBC bonds included)."""
    pos = bond_data["atoms"].positions
    lengths = [np.linalg.norm(pos[i] - pos[j]) for i, j in (*bond_data["bonds"], *bond_data["custom_bonds"])]
    lengths += [np.linalg.norm(pos[b["atom_index"]] - b["dummy_position"]) / 2 for b in bond_data["pbc_split_bonds"]]
    return np.array(lengths)


def assert_unanalysed_bonds_are_nan(jedi: Jedi, split_bonds: bool):
    """All bonds of the whole structure are drawn; exactly those not analysed have the energy NaN.

    Which bonds are drawn and which are NaN does not depend on the mode, so only 'all' is checked.
    """
    full_rims = rics.calculate(jedi.atomsF, np.arange(len(jedi.atomsF)), jedi.custom_bonds)
    for mode, data in mapped(jedi, ["all"], split_bonds=split_bonds).items():
        bond_data = data["bond_data"]
        drawn = drawn_bonds(bond_data, len(jedi.atomsF))
        for kind, analysed, everything in (
            ("regular", jedi.rim_list[0], full_rims[0]),
            ("custom", jedi.rim_list[1], full_rims[1]),
        ):
            assert drawn[kind].keys() == pairs(everything), f"{mode}/{kind}"
            for bond, energies in drawn[kind].items():
                if bond in pairs(analysed):
                    assert np.all(np.isfinite(energies)), f"{mode}/{kind}: analysed bond {bond} drawn as NaN"
                else:
                    assert np.all(np.isnan(energies)), f"{mode}/{kind}: unanalysed bond {bond} has an energy"
        assert np.isfinite(data["color_data"]["max_strain"]), mode
        np.testing.assert_array_equal(np.isnan(bond_data["norm_energies"]), np.isnan(bond_data["energies"]))
        np.testing.assert_array_equal(
            np.isnan(bond_data["norm_custom_energies"]), np.isnan(bond_data["custom_energies"])
        )


########## FIXTURES ############


@pytest.fixture(scope="module")
def deds_custom_jedi(deds_opt, deds_dist, deds_vibdata):
    j = Jedi(deds_opt, deds_dist, deds_vibdata)
    j.add_custom_bonds(DEDS_CUSTOM_BONDS)
    j.run(printout=False)
    return j


@pytest.fixture(scope="module")
def deds_substructure_jedi(deds_opt, deds_dist, deds_vibdata):
    j = Jedi(deds_opt, deds_dist, deds_vibdata)
    j.add_custom_bonds(DEDS_CUSTOM_BONDS)
    j.run(indices=DEDS_SUBSTRUCTURE, printout=False)
    return j


@pytest.fixture(scope="module")
def h2o_shifted_jedi(h2o_opt, h2o_dist, h2o_vibdata, h2o_indices):
    """Water crystal shifted and wrapped so that a bond of the substructure crosses the cell boundary."""
    shift = np.array([0.3, 0.3, 0.3]) - h2o_opt.positions[h2o_indices[0]]
    structures = []
    for atoms in (h2o_opt, h2o_dist):
        shifted = atoms.copy()
        shifted.translate(shift)
        shifted.wrap()
        shifted.calc = SinglePointCalculator(shifted, energy=atoms.get_potential_energy())
        structures.append(shifted)
    hessian = VibrationsData.from_2d(structures[0], h2o_vibdata.get_hessian_2d())
    j = Jedi(*structures, hessian)
    j.run(indices=h2o_indices, printout=False)

    pos = j.atomsF.positions
    assert any(np.linalg.norm(pos[a] - pos[b]) > MAX_LINE_LENGTH for a, b in j.rim_list[0]), (
        "no analysed bond crosses the cell boundary: the test system does not test what it should"
    )
    return j


########## STRUCTURE OF THE VISUALIZATION DATA ############


class TestVisualize:
    """Structure of Jedi.visualization_data as stored by visualize() (rendering is tested in TestRenderers)."""

    @pytest.mark.parametrize(("single_mode", "modes"), [(None, MODES), ("da", ["da"])])
    def test_visualization_data_structure(self, deds_custom_jedi, tmp_path, monkeypatch, single_mode, modes):
        monkeypatch.setattr(MatplotlibVisualizer, "run", lambda self, *args, **kwargs: None)
        j = copy.deepcopy(deds_custom_jedi)
        j.visualize(output_dir=tmp_path, single_mode=single_mode)
        assert list(j.visualization_data) == modes

        for mode, data in j.visualization_data.items():
            bond_data, color_data = data["bond_data"], data["color_data"]
            assert {"bonds", "energies", "norm_energies", "atoms"} <= bond_data.keys(), mode
            assert {"custom_bonds", "custom_energies", "norm_custom_energies"} <= bond_data.keys(), mode
            assert {"atom_colors", "max_strain", "colormap"} <= color_data.keys(), mode

            assert len(bond_data["bonds"]) == len(bond_data["energies"]) == len(bond_data["norm_energies"]) > 0
            assert (
                len(bond_data["custom_bonds"])
                == len(bond_data["custom_energies"])
                == len(bond_data["norm_custom_energies"])
                == len(DEDS_CUSTOM_BONDS)
            )
            assert len(color_data["atom_colors"]) == len(bond_data["atoms"])


########## ENERGIES PER BOND ############


class TestEnergyMapping:
    """Which energy is drawn on which bond (diethyl disulfide with the custom bond [0, 5], no PBC)."""

    def test_bond_lengths_mode_draws_the_bond_energies(self, deds_custom_jedi):
        j = deds_custom_jedi
        n_bonds, n_custom = len(j.rim_list[0]), len(j.rim_list[1])
        bond_data = mapped(j, ["bl"])["bl"]["bond_data"]
        E_kcal = j.E_RIMs * KCAL_PER_HARTREE
        np.testing.assert_array_equal(bond_data["bonds"], j.rim_list[0])
        np.testing.assert_allclose(bond_data["energies"], E_kcal[:n_bonds])
        np.testing.assert_array_equal(bond_data["custom_bonds"], j.rim_list[1])
        np.testing.assert_allclose(bond_data["custom_energies"], E_kcal[n_bonds : n_bonds + n_custom])

    @pytest.mark.parametrize(("mode", "ric_type"), [("bl", 0), ("ba", 2), ("da", 3)])
    def test_energy_of_each_ric_type_is_distributed_completely(self, deds_custom_jedi, mode, ric_type):
        """Angles give 1/2, dihedrals 1/3 of their energy to each of their bonds: nothing is lost."""
        j = deds_custom_jedi
        sizes = [len(r) for r in j.rim_list]
        if ric_type == 0:  # bonds and custom bonds
            start, stop = 0, sizes[0] + sizes[1]
        else:
            start = sum(sizes[:ric_type])
            stop = start + sizes[ric_type]
        bond_data = mapped(j, [mode])[mode]["bond_data"]
        drawn = bond_data["energies"].sum() + bond_data["custom_energies"].sum()
        np.testing.assert_allclose(drawn, j.E_RIMs[start:stop].sum() * KCAL_PER_HARTREE)

    def test_all_mode_is_the_sum_of_the_other_modes(self, deds_custom_jedi):
        data = mapped(deds_custom_jedi)
        for key in ("energies", "custom_energies"):
            summed = sum(data[mode]["bond_data"][key] for mode in ("bl", "ba", "da"))
            np.testing.assert_allclose(data["all"]["bond_data"][key], summed, err_msg=key)

    def test_ase_units_give_ev(self, deds_custom_jedi):
        kcal, ev = mapped(deds_custom_jedi, ase_units=False), mapped(deds_custom_jedi, ase_units=True)
        for mode in MODES:
            for key in ("energies", "custom_energies"):
                np.testing.assert_allclose(
                    ev[mode]["bond_data"][key],
                    kcal[mode]["bond_data"][key] * ase.units.kcal / ase.units.mol,
                    err_msg=f"{mode}/{key}",
                )


########## CUSTOM BONDS ############


class TestCustomBonds:
    def test_custom_bonds_are_drawn_separately(self, deds_custom_jedi):
        for mode, data in mapped(deds_custom_jedi).items():
            bond_data = data["bond_data"]
            assert pairs(bond_data["custom_bonds"]) == pairs(DEDS_CUSTOM_BONDS), mode
            assert not pairs(bond_data["bonds"]) & pairs(DEDS_CUSTOM_BONDS), mode

    @pytest.mark.parametrize("split_bonds", [True, False])
    def test_custom_bonds_in_crystal(self, jedi_cases, split_bonds):
        j = jedi_cases("h2o_crystal/run_custom").jedi
        for mode, data in mapped(j, ["all"], split_bonds=split_bonds).items():
            drawn = drawn_bonds(data["bond_data"], len(j.atomsF))
            assert drawn["regular"].keys() == pairs(j.rim_list[0]), mode
            assert drawn["custom"].keys() == pairs(j.rim_list[1]), mode
            for kind in ("regular", "custom"):
                assert all(np.all(np.isfinite(e)) for e in drawn[kind].values()), f"{mode}/{kind}"


########## BONDS THAT WERE NOT ANALYSED ############


@pytest.mark.filterwarnings("ignore:Mode '.*' has no strain energy:UserWarning")
class TestUnanalysedBonds:
    """In a substructure analysis all bonds are drawn; those not analysed have the energy NaN (black)."""

    @pytest.mark.parametrize("split_bonds", [True, False])
    @pytest.mark.parametrize("jedi_case", H2O_SUBSTRUCTURE_CASES, indirect=True)
    def test_crystal_substructure(self, jedi_case, split_bonds):
        assert_unanalysed_bonds_are_nan(jedi_case.jedi, split_bonds)

    def test_molecule_substructure_with_unanalysed_custom_bond(self, deds_substructure_jedi):
        assert_unanalysed_bonds_are_nan(deds_substructure_jedi, split_bonds=True)

    def test_full_analysis_has_no_nan(self, deds_custom_jedi):
        for mode, data in mapped(deds_custom_jedi).items():
            bond_data = data["bond_data"]
            assert np.all(np.isfinite(bond_data["energies"])), mode
            assert np.all(np.isfinite(bond_data["custom_energies"])), mode

    @pytest.mark.parametrize("split_bonds", [True, False])
    def test_analysed_bond_across_the_cell_boundary(self, h2o_shifted_jedi, split_bonds):
        """Regression: a bond across the cell boundary was additionally drawn as unanalysed through the cell."""
        assert_unanalysed_bonds_are_nan(h2o_shifted_jedi, split_bonds)
        for mode, data in mapped(h2o_shifted_jedi, ["all"], split_bonds=split_bonds).items():
            assert line_lengths(data["bond_data"]).max() < MAX_LINE_LENGTH, mode


########## PERIODIC STRUCTURES ############


class TestPBC:
    @pytest.mark.parametrize("name", ["h2o_crystal/run_custom", "h2o_crystal/partial_analysis_custom"])
    @pytest.mark.parametrize("split_bonds", [True, False])
    def test_no_line_through_the_cell(self, jedi_cases, name, split_bonds):
        for mode, data in mapped(jedi_cases(name).jedi, ["all"], split_bonds=split_bonds).items():
            assert line_lengths(data["bond_data"]).max() < MAX_LINE_LENGTH, mode

    def test_split_bonds_come_in_halves_with_the_same_energy(self, jedi_cases):
        bond_data = mapped(jedi_cases("h2o_crystal/run_custom").jedi, ["all"], split_bonds=True)["all"]["bond_data"]
        halves = {}
        for half_bond in bond_data["pbc_split_bonds"]:
            halves.setdefault(half_bond["original_bond"], []).append(half_bond)
        assert halves, "no bond crosses the cell boundary"
        for bond, (first, second, *rest) in halves.items():
            assert not rest, bond
            assert {first["atom_index"], second["atom_index"]} == set(bond)
            assert first["energy"] == second["energy"]

    def test_image_atoms_are_lattice_translations(self, jedi_cases):
        j = jedi_cases("h2o_crystal/run_custom").jedi
        bond_data = mapped(j, ["all"], split_bonds=False)["all"]["bond_data"]
        atoms, n_atoms = bond_data["atoms"], len(j.atomsF)
        assert len(atoms) > n_atoms, "no image atoms were added"
        assert not bond_data["pbc_split_bonds"]
        for image in atoms[n_atoms:]:
            original = j.atomsF[image.tag]
            assert image.symbol == original.symbol
            shift = np.linalg.solve(j.atomsF.cell.T, image.position - original.position)
            np.testing.assert_allclose(shift, np.round(shift), atol=1e-6)


########## RENDERING ############


class TestRenderers:
    def test_vmd_draws_unanalysed_bonds_black(self, jedi_cases, tmp_path):
        j = copy.deepcopy(jedi_cases("h2o_crystal/partial_analysis_custom").jedi)
        j.visualize(visualizer="vmd", output_dir=tmp_path, single_mode="all", split_bonds=False)
        bond_data = j.visualization_data["all"]["bond_data"]
        script = (tmp_path / "all.vmd").read_text()
        assert (tmp_path / "allcolorbar.pdf").exists()

        bond_colors = [line.split()[-1].rstrip("}") for line in script.splitlines() if "modcolor" in line]
        n_atom_reps = len(bond_colors) - len(bond_data["bonds"])
        assert bond_colors[n_atom_reps:].count("32") == np.isnan(bond_data["energies"]).sum()

        custom_colors = [line.split()[-1] for line in script.splitlines() if line.startswith("draw color")]
        assert script.count("style dashed") == len(bond_data["custom_bonds"])
        assert custom_colors.count("32") == np.isnan(bond_data["custom_energies"]).sum() > 0

    def test_matplotlib_renders_crystal_substructure(self, jedi_cases, tmp_path):
        """Smoke test: unanalysed (NaN) bonds, dashed custom bonds, split PBC bonds, cell box and indices."""
        j = copy.deepcopy(jedi_cases("h2o_crystal/partial_analysis_custom").jedi)
        j.visualize(output_dir=tmp_path, single_mode="all", box=True, show_indices=True)
        assert (tmp_path / "all_matplotlib.pdf").exists()


########## PARAMETERS OF visualize() ############


class TestVisualizeParameters:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"single_mode": "xx"}, "Unknown mode"),
            ({"visualizer": "pymol", "split_bonds": False}, "Unknown visualizer"),
        ],
    )
    def test_invalid_arguments_raise(self, deds_custom_jedi, tmp_path, kwargs, message):
        j = copy.deepcopy(deds_custom_jedi)
        with pytest.raises(ValueError, match=message):
            j.visualize(output_dir=tmp_path, **kwargs)

    def test_unknown_colormap_raises(self, deds_custom_jedi):
        with pytest.raises(ValueError, match="Unknown color scheme"):
            ColorMapper(deds_custom_jedi, False).generate_colors("not_a_colormap", 8)

    @pytest.mark.parametrize("colormap", ["green_red", "cyan_red", "magma", "viridis", colormaps["plasma"]])
    @pytest.mark.parametrize("n_colors", [7, 8])
    def test_colormaps_give_rgb_values(self, deds_custom_jedi, colormap, n_colors):
        colors = ColorMapper(deds_custom_jedi, False).generate_colors(colormap, n_colors)
        assert colors.shape == (n_colors, 3)
        assert np.all((colors >= 0) & (colors <= 1))

    @pytest.mark.parametrize("option", ["show", "show_indices"])
    def test_mpl_only_options_warn_for_vmd(self, deds_custom_jedi, tmp_path, option):
        j = copy.deepcopy(deds_custom_jedi)
        with pytest.warns(UserWarning, match=f"'{option}=True' only works"):
            j.visualize(visualizer="vmd", output_dir=tmp_path, single_mode="bl", split_bonds=False, **{option: True})

    def test_manual_strain_sets_the_color_scale(self, deds_custom_jedi):
        data = mapped(deds_custom_jedi, ["all"], man_strain=0.5)["all"]
        bond_data = data["bond_data"]
        assert data["color_data"]["max_strain"] == 0.5
        np.testing.assert_allclose(bond_data["norm_energies"], np.clip(bond_data["energies"] / 0.5, 0, 1))
        np.testing.assert_allclose(bond_data["norm_custom_energies"], np.clip(bond_data["custom_energies"] / 0.5, 0, 1))

    def test_mode_without_strain_energy_warns(self, jedi_cases):
        j = jedi_cases("h2o_crystal/partial_analysis").jedi
        with pytest.warns(UserWarning, match="Mode 'ba' has no strain energy"):
            data = mapped(j, ["ba"])
        assert data["ba"]["color_data"]["max_strain"] == 1.0
