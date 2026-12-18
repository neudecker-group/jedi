"""Tests for the command-line script (strainjedi/main.py) with the ethane example in tests/resources/ethane_cli.

main() only prints its results, so the Jedi instance it creates is captured to check them. ORCA is not
available in the tests: where main() builds an ASE calculator from --oinp, it gets ASE's EMT instead.
"""

import sys

import numpy as np
import pytest
from ase.calculators.emt import EMT
from ase.io import read
from ase.units import Hartree, kcal, mol
from ase.vibrations import Vibrations

import strainjedi.main
from strainjedi.constants import HESSIAN_AU_TO_ASE
from strainjedi.io import read_hessian
from strainjedi.jedi import Jedi
from tests.resources import path_to_test_resources

ETHANE = path_to_test_resources() / "ethane_cli"
OPT, STRETCH, HESS, ENERGIES = (
    str(ETHANE / name) for name in ("opt.xyz", "stretch.xyz", "orcafreq.hess", "energies.txt")
)
E_I, E_F = -79.699527170545, -79.692276936349  # energies.txt, Hartree
TOL = {"rtol": 1e-6, "atol": 1e-10}


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """Run main() with the given command-line arguments in tmp_path and return the Jedi instance it created."""
    monkeypatch.chdir(tmp_path)  # Vibrations writes its cache to the working directory
    monkeypatch.setattr(strainjedi.main, "build_calc", lambda inputfile, prog: EMT())

    created = []

    class CapturingJedi(Jedi):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(strainjedi.main, "Jedi", CapturingJedi)

    def run(*args) -> Jedi:
        monkeypatch.setattr(sys, "argv", ["strainjedi", *args])
        strainjedi.main.main()
        assert len(created) == 1
        return created[0]

    return run


def emt_delta_e() -> float:
    """Energy difference of the ethane structures with EMT, in Hartree."""
    atoms0, atomsF = read(OPT), read(STRETCH)
    atoms0.calc, atomsF.calc = EMT(), EMT()
    return (atomsF.get_potential_energy() - atoms0.get_potential_energy()) / Hartree


class TestHessianAndEnergiesFromFiles:
    """The usual call: everything is read from files, no calculator is needed."""

    ARGS = ("--xyzi", OPT, "--xyzf", STRETCH, "--hessi", HESS, "--energies", ENERGIES)

    def test_inputs(self, run_main):
        """Structures, Hessian (Hartree/Bohr^2) and energy difference (Hartree) are passed on unchanged"""
        j = run_main(*self.ARGS)
        assert j.atoms0.get_chemical_symbols() == read(OPT).get_chemical_symbols()
        np.testing.assert_allclose(j.atoms0.positions, read(OPT).positions)
        np.testing.assert_allclose(j.atomsF.positions, read(STRETCH).positions)
        np.testing.assert_allclose(j.H, read_hessian(HESS), rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(j.deltaE, E_F - E_I, rtol=1e-10)

    def test_results(self, run_main):
        """Ethane C-C stretch: 7 bonds, 12 angles, 9 dihedrals; the C-C bond takes all the strain energy"""
        j = run_main(*self.ARGS)
        assert [len(rims) for rims in j.rim_list] == [7, 0, 12, 9]
        np.testing.assert_allclose(j.E_RIMs_total, 0.009215473218994987, **TOL)
        np.testing.assert_allclose(j.proc_geom_RIMs, 27.105869546667467, **TOL)
        np.testing.assert_allclose(j.E_RIMs[0], 0.009240011772852651, **TOL)
        np.testing.assert_allclose(j.proc_E_RIMs[0], 100.26627557016914, **TOL)

    def test_printout(self, run_main, capsys):
        run_main(*self.ARGS)
        out = capsys.readouterr().out
        assert "Final " + STRETCH + ": E: 4.5 kcal/mol" in out
        assert "Reading Hessian from: " + HESS in out
        assert "JEDI ANALYSIS" in out
        assert "Either Hessian or energies not provided" not in out


class TestCalculatorFromInputFile:
    """Without --hessi or --energies, main() computes them with the calculator built from --oinp (EMT here)."""

    def test_energies_from_calculator(self, run_main):
        j = run_main("--xyzi", OPT, "--xyzf", STRETCH, "--hessi", HESS, "--oinp", "job.inp")
        np.testing.assert_allclose(j.deltaE, emt_delta_e(), rtol=1e-10)
        np.testing.assert_allclose(j.H, read_hessian(HESS), rtol=1e-10, atol=1e-14)

    def test_hessian_from_calculator(self, run_main, tmp_path):
        """The Hessian is computed numerically for the initial structure"""
        j = run_main("--xyzi", OPT, "--xyzf", STRETCH, "--energies", ENERGIES, "--oinp", "job.inp")

        atoms0 = read(OPT)
        atoms0.calc = EMT()
        vib = Vibrations(atoms0, name=str(tmp_path / "reference"))
        vib.run()
        expected = vib.get_vibrations().get_hessian_2d() / HESSIAN_AU_TO_ASE
        np.testing.assert_allclose(j.H, expected, rtol=1e-8, atol=1e-12)

    def test_energies_from_file_ignored_with_calculated_hessian(self, run_main, capsys):
        """If the Hessian is computed, the energies are computed as well, so that both come from the same method"""
        j = run_main("--xyzi", OPT, "--xyzf", STRETCH, "--energies", ENERGIES, "--oinp", "job.inp")
        out = capsys.readouterr().out
        assert f"Energies from {ENERGIES} are ignored and computed with job.inp like the Hessian." in out
        assert "(from ASE)" in out
        np.testing.assert_allclose(j.deltaE, emt_delta_e(), rtol=1e-10)
        # the energies passed as epot (kcal/mol) are those of the calculator as well
        np.testing.assert_allclose(j.energies[0] * kcal / mol / Hartree, emt_delta_e(), rtol=1e-10)


class TestInvalidInput:
    @pytest.mark.parametrize(
        "args",
        [
            ("--hessi", HESS),
            ("--energies", ENERGIES),
            (),
        ],
        ids=["without_energies", "without_hessian", "without_both"],
    )
    def test_missing_input_without_input_file_raises(self, run_main, args):
        with pytest.raises(ValueError, match="Need a valid input file"):
            run_main("--xyzi", OPT, "--xyzf", STRETCH, *args)

    def test_atom_count_mismatch_raises(self, run_main, tmp_path):
        atoms = read(STRETCH)
        del atoms[-1]
        short = tmp_path / "short.xyz"
        atoms.write(short)
        with pytest.raises(ValueError, match="Atom count mismatch: 8 \\(initial\\) != 7 \\(final\\)"):
            run_main("--xyzi", OPT, "--xyzf", str(short), "--hessi", HESS, "--energies", ENERGIES)
