"""Round-trip tests for saving and loading Jedi results via JSON (Jedi.write / Jedi.read).

A loaded Jedi state is meant for retrieving and visualizing stored results, not for re-running the analysis.
"""

import io

import ase.io
import numpy as np
import pytest
from ase.vibrations.vibrations import VibrationsData

from strainjedi.io.json_jedi import read_json, write_json
from strainjedi.jedi import Jedi

HCN_PARTIAL_INDICES = [2, 3, 5, 8, 9, 11]

# Public properties that make up the Jedi state stored by todict().
STATE_PROPERTIES = [
    "H",
    "B",
    "delta_q",
    "rim_list",
    "custom_bonds",
    "indices",
    "energies",
    "deltaE",
    "E_RIMs",
    "proc_E_RIMs",
    "E_RIMs_total",
    "proc_geom_RIMs",
]


def assert_same_value(actual, expected, name):
    if expected is None:
        assert actual is None, f"{name}: expected None, got {actual!r}"
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{name}: expected list, got {type(actual).__name__}"
        assert len(actual) == len(expected), f"{name}: length differs"
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_same_value(a, e, f"{name}[{i}]")
    else:
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), err_msg=name)


def assert_same_state(actual: Jedi, expected: Jedi):
    for atoms_attr in ("atoms0", "atomsF"):
        a, e = getattr(actual, atoms_attr), getattr(expected, atoms_attr)
        assert a.get_chemical_symbols() == e.get_chemical_symbols(), atoms_attr
        np.testing.assert_allclose(a.positions, e.positions, err_msg=atoms_attr)
    for prop in STATE_PROPERTIES:
        assert_same_value(getattr(actual, prop), getattr(expected, prop), prop)


def roundtrip(jedi: Jedi, tmp_path) -> Jedi:
    path = tmp_path / "jedi.json"
    jedi.write(path)
    loaded = Jedi.read(path)
    assert isinstance(loaded, Jedi)
    return loaded


@pytest.fixture
def deds_run(deds_opt, deds_dist, deds_vibdata):
    j = Jedi(deds_opt, deds_dist, deds_vibdata)
    j.run(printout=False)
    return j


@pytest.fixture
def hcn_partial(hcn_opt, hcn_dist, hcn_ref):
    parthess = VibrationsData.from_2d(hcn_opt, hcn_ref["parthess"], indices=HCN_PARTIAL_INDICES)
    j = Jedi(hcn_opt, hcn_dist, parthess)
    j.partial_analysis(indices=HCN_PARTIAL_INDICES)
    return j


def test_roundtrip_before_run(deds_opt, deds_dist, deds_vibdata, tmp_path):
    j = Jedi(deds_opt, deds_dist, deds_vibdata)
    assert_same_state(roundtrip(j, tmp_path), j)


def test_roundtrip_after_run(deds_run, tmp_path):
    assert_same_state(roundtrip(deds_run, tmp_path), deds_run)


def test_roundtrip_after_run_linear_molecule(hcn_opt, hcn_dist, hcn_vibdata, tmp_path):
    j = Jedi(hcn_opt, hcn_dist, hcn_vibdata)
    j.run(printout=False)
    assert_same_state(roundtrip(j, tmp_path), j)


def test_roundtrip_after_partial_analysis(hcn_partial, tmp_path):
    loaded = roundtrip(hcn_partial, tmp_path)
    assert_same_state(loaded, hcn_partial)
    assert list(loaded.indices) == HCN_PARTIAL_INDICES


def test_roundtrip_with_custom_bonds(deds_opt, deds_dist, deds_vibdata, tmp_path):
    j = Jedi(deds_opt, deds_dist, deds_vibdata)
    j.add_custom_bonds(np.array([[0, 5]]))
    j.run(printout=False)
    loaded = roundtrip(j, tmp_path)
    assert_same_state(loaded, j)
    np.testing.assert_array_equal(loaded.custom_bonds, [[0, 5]])


def visualization_summary(jedi: Jedi, output_dir, **kwargs) -> dict:
    """Run visualize() and return the per-mode bonds, energies and colours it produced."""
    jedi.visualize(output_dir=output_dir, show=False, **kwargs)
    summary = {}
    for mode, data in jedi.visualization_data.items():
        bond_data, color_data = data["bond_data"], data["color_data"]
        summary[mode] = {
            "bonds": bond_data["bonds"],
            "energies": bond_data["energies"],
            "custom_bonds": bond_data["custom_bonds"],
            "custom_energies": bond_data["custom_energies"],
            "atom_colors": color_data["atom_colors"],
            "max_strain": color_data["max_strain"],
        }
    return summary


def assert_same_visualization(actual: dict, expected: dict):
    assert actual.keys() == expected.keys()
    for mode in expected:
        for key, value in expected[mode].items():
            np.testing.assert_allclose(
                np.asarray(actual[mode][key], dtype=float),
                np.asarray(value, dtype=float),
                err_msg=f"{mode}/{key}",
            )


@pytest.mark.parametrize("ase_units", [False, True])
def test_loaded_run_visualizes_like_the_original(deds_run, tmp_path, ase_units):
    expected = visualization_summary(deds_run, tmp_path / "original", ase_units=ase_units)
    loaded = roundtrip(deds_run, tmp_path)
    actual = visualization_summary(loaded, tmp_path / "loaded", ase_units=ase_units)
    assert_same_visualization(actual, expected)


def test_loaded_partial_analysis_visualizes_like_the_original(hcn_partial, tmp_path):
    expected = visualization_summary(hcn_partial, tmp_path / "original")
    loaded = roundtrip(hcn_partial, tmp_path)
    actual = visualization_summary(loaded, tmp_path / "loaded")
    assert_same_visualization(actual, expected)


def test_loaded_custom_bonds_visualize_like_the_original(deds_opt, deds_dist, deds_vibdata, tmp_path):
    j = Jedi(deds_opt, deds_dist, deds_vibdata)
    j.add_custom_bonds(np.array([[0, 5]]))
    j.run(printout=False)
    expected = visualization_summary(j, tmp_path / "original")
    loaded = roundtrip(j, tmp_path)
    actual = visualization_summary(loaded, tmp_path / "loaded")
    assert_same_visualization(actual, expected)


@pytest.mark.filterwarnings("ignore:'split_bonds=True' only works:UserWarning")
def test_loaded_run_writes_the_same_vmd_files(deds_run, tmp_path):
    original_dir, loaded_dir = tmp_path / "original", tmp_path / "loaded"
    deds_run.visualize(visualizer="vmd", output_dir=original_dir)
    loaded = roundtrip(deds_run, tmp_path)
    loaded.visualize(visualizer="vmd", output_dir=loaded_dir)

    original_files = sorted(p.relative_to(original_dir) for p in original_dir.rglob("*"))
    loaded_files = sorted(p.relative_to(loaded_dir) for p in loaded_dir.rglob("*"))
    assert loaded_files == original_files
    assert original_files, "the VMD visualizer wrote no files"
    for rel in original_files:
        if rel.suffix == ".xyz":
            # Energy/forces in the header come from the calculator, which is not stored; geometry must match.
            original_atoms, loaded_atoms = ase.io.read(original_dir / rel), ase.io.read(loaded_dir / rel)
            assert loaded_atoms.get_chemical_symbols() == original_atoms.get_chemical_symbols(), str(rel)
            np.testing.assert_allclose(loaded_atoms.positions, original_atoms.positions, err_msg=str(rel))
        elif rel.suffix in {".vmd", ".tcl", ".txt"}:
            # VMD scripts reference their output directory by absolute path.
            original_text = (original_dir / rel).read_text().replace(str(original_dir), "<OUT>")
            loaded_text = (loaded_dir / rel).read_text().replace(str(loaded_dir), "<OUT>")
            assert loaded_text == original_text, str(rel)


def test_visualizing_a_loaded_state_without_results_raises(deds_opt, deds_dist, deds_vibdata, tmp_path):
    loaded = roundtrip(Jedi(deds_opt, deds_dist, deds_vibdata), tmp_path)
    with pytest.raises(ValueError, match="Analysis has not been run"):
        loaded.visualize(output_dir=tmp_path / "vis", show=False)


def test_write_and_read_via_file_objects(deds_run):
    buffer = io.StringIO()
    write_json(buffer, deds_run)
    buffer.seek(0)
    assert_same_state(read_json(buffer), deds_run)


def test_reading_a_non_jedi_json_raises(deds_opt, tmp_path):
    path = tmp_path / "atoms.json"
    write_json(path, deds_opt)
    with pytest.raises(TypeError):
        Jedi.read(path)


def test_fromdict_without_vibration_data_raises(deds_run):
    data = deds_run.todict()
    del data["hessian"]
    with pytest.raises(ValueError, match="No valid vibration data"):
        Jedi.fromdict(data)
