"""Round-trip tests for saving and loading Jedi results via JSON (Jedi.write / Jedi.read).

A loaded Jedi state is meant for retrieving and visualizing stored results, not for re-running the analysis.
"""

import io

import numpy as np
import pytest

from strainjedi.io.json_jedi import read_json, write_json
from strainjedi.jedi import Jedi
from strainjedi.visualization.matplotlib_visualizer import MatplotlibVisualizer

# Public properties that make up the Jedi state stored by todict().
STATE_PROPERTIES = [
    "H",
    "B",
    "H_RICs",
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
def h2o_partial(h2o_opt, h2o_dist, h2o_partial_vibdata, h2o_indices):
    j = Jedi(h2o_opt, h2o_dist, h2o_partial_vibdata)
    j.partial_analysis(indices=h2o_indices, printout=False)
    return j


def test_roundtrip_before_run(deds_opt, deds_dist, deds_vibdata, tmp_path):
    j = Jedi(deds_opt, deds_dist, deds_vibdata)
    assert_same_state(roundtrip(j, tmp_path), j)


def test_roundtrip_after_run(deds_run, tmp_path):
    assert_same_state(roundtrip(deds_run, tmp_path), deds_run)


def test_roundtrip_after_run_linear_molecule(n2_opt, n2_dist, n2_vibdata, tmp_path):
    j = Jedi(n2_opt, n2_dist, n2_vibdata)
    j.run(printout=False)
    assert_same_state(roundtrip(j, tmp_path), j)


def test_roundtrip_after_partial_analysis(h2o_partial, h2o_indices, tmp_path):
    loaded = roundtrip(h2o_partial, tmp_path)
    assert_same_state(loaded, h2o_partial)
    assert list(loaded.indices) == h2o_indices


@pytest.fixture(scope="module")
def h2o_custom_run(h2o_opt, h2o_dist, h2o_vibdata, h2o_custom_bonds):
    """Water crystal with its hydrogen bonds as custom bonds."""
    j = Jedi(h2o_opt, h2o_dist, h2o_vibdata)
    j.add_custom_bonds(h2o_custom_bonds)
    j.run(printout=False)
    return j


def test_roundtrip_with_custom_bonds(h2o_custom_run, h2o_custom_bonds, tmp_path):
    loaded = roundtrip(h2o_custom_run, tmp_path)
    assert_same_state(loaded, h2o_custom_run)
    # Jedi stores the custom bonds sorted; they must still be the hydrogen bonds that were given
    assert {tuple(sorted(b)) for b in loaded.custom_bonds.tolist()} == {
        tuple(sorted(b)) for b in h2o_custom_bonds.tolist()
    }


@pytest.fixture
def no_rendering(monkeypatch):
    """Skip drawing and saving the plots: these tests only compare the visualization data.

    Rendering itself is tested in test_visualization.py.
    """
    monkeypatch.setattr(MatplotlibVisualizer, "run", lambda self, *args, **kwargs: None)


def visualization_summary(jedi: Jedi, output_dir, **kwargs) -> dict:
    """Run visualize() and return the per-mode bonds, energies and colours it produced.

    Bonds across the cell boundary of periodic structures are drawn as halves (pbc_split_bonds).
    """
    jedi.visualize(output_dir=output_dir, show=False, **kwargs)
    summary = {}
    for mode, data in jedi.visualization_data.items():
        bond_data, color_data = data["bond_data"], data["color_data"]
        summary[mode] = {
            "bonds": bond_data["bonds"],
            "energies": bond_data["energies"],
            "custom_bonds": bond_data["custom_bonds"],
            "custom_energies": bond_data["custom_energies"],
            "split_bonds": [b["original_bond"] for b in bond_data["pbc_split_bonds"]],
            "split_energies": [b["energy"] for b in bond_data["pbc_split_bonds"]],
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
@pytest.mark.usefixtures("no_rendering")
def test_loaded_run_visualizes_like_the_original(deds_run, tmp_path, ase_units):
    expected = visualization_summary(deds_run, tmp_path / "original", ase_units=ase_units)
    loaded = roundtrip(deds_run, tmp_path)
    actual = visualization_summary(loaded, tmp_path / "loaded", ase_units=ase_units)
    assert_same_visualization(actual, expected)


@pytest.mark.usefixtures("no_rendering")
@pytest.mark.filterwarnings("ignore:Mode '.*' has no strain energy:UserWarning")
def test_loaded_partial_analysis_visualizes_like_the_original(h2o_partial, tmp_path):
    expected = visualization_summary(h2o_partial, tmp_path / "original")
    loaded = roundtrip(h2o_partial, tmp_path)
    actual = visualization_summary(loaded, tmp_path / "loaded")
    assert_same_visualization(actual, expected)


@pytest.mark.usefixtures("no_rendering")
def test_loaded_custom_bonds_visualize_like_the_original(h2o_custom_run, tmp_path):
    j = h2o_custom_run
    expected = visualization_summary(j, tmp_path / "original")
    loaded = roundtrip(j, tmp_path)
    actual = visualization_summary(loaded, tmp_path / "loaded")
    assert_same_visualization(actual, expected)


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
