"""Tests for the argument parsing and the energy file reader of the command-line script (strainjedi/cli.py)."""

import sys

import numpy as np
import pytest

from strainjedi.cli import jedi_parser, read_energies
from tests.resources import path_to_test_resources

ETHANE = path_to_test_resources() / "ethane_cli"
E_I, E_F = -79.699527170545, -79.692276936349  # tests/resources/ethane_cli/energies.txt, Hartree


class TestReadEnergies:
    def test_ethane(self, capsys):
        """Returns [E_f - E_i, E_i, E_f] in Hartree, without a warning for E_i < E_f"""
        energies = read_energies(str(ETHANE / "energies.txt"))
        np.testing.assert_allclose(energies, [E_F - E_I, E_I, E_F], rtol=0, atol=1e-12)
        assert "Warning" not in capsys.readouterr().out

    def test_blank_lines_are_ignored(self, tmp_path):
        path = tmp_path / "energies.txt"
        path.write_text(f"\n{E_I}\n\n  {E_F}  \n\n")
        np.testing.assert_allclose(read_energies(str(path)), [E_F - E_I, E_I, E_F], rtol=0, atol=1e-12)

    def test_swapped_energies_warn(self, tmp_path, capsys):
        """E_i > E_f is accepted but reported, with the difference in kcal/mol"""
        path = tmp_path / "energies.txt"
        path.write_text(f"{E_F}\n{E_I}\n")
        energies = read_energies(str(path))
        np.testing.assert_allclose(energies, [E_I - E_F, E_F, E_I], rtol=0, atol=1e-12)
        assert "Warning: E_i > E_f by -4.55 kcal/mol" in capsys.readouterr().out

    @pytest.mark.parametrize("content", ["-79.7\n", "-79.7\n-79.6\n-79.5\n", ""], ids=["one", "three", "empty"])
    def test_not_two_energies_raises(self, tmp_path, content):
        path = tmp_path / "energies.txt"
        path.write_text(content)
        with pytest.raises(ValueError, match="must contain initial, final energy"):
            read_energies(str(path))

    def test_no_number_raises(self, tmp_path):
        path = tmp_path / "energies.txt"
        path.write_text("E_i\nE_f\n")
        with pytest.raises(ValueError):
            read_energies(str(path))


class TestJediParser:
    def parse(self, monkeypatch, *args):
        monkeypatch.setattr(sys, "argv", ["strainjedi", *args])
        return jedi_parser()

    def test_all_arguments(self, monkeypatch):
        args = self.parse(
            monkeypatch,
            *("--xyzi", "opt.xyz", "--xyzf", "stretch.xyz", "--hessi", "orcafreq.hess"),
            *("--energies", "energies.txt", "--oinp", "job.inp"),
        )
        assert (args.xyzi, args.xyzf, args.hessi, args.energies, args.oinp) == (
            "opt.xyz",
            "stretch.xyz",
            "orcafreq.hess",
            "energies.txt",
            "job.inp",
        )

    def test_optional_arguments_default_to_none(self, monkeypatch):
        args = self.parse(monkeypatch, "--xyzi", "opt.xyz", "--xyzf", "stretch.xyz")
        assert args.hessi is None
        assert args.energies is None
        assert args.oinp is None

    @pytest.mark.parametrize(
        "args",
        [("--xyzf", "stretch.xyz"), ("--xyzi", "opt.xyz"), ()],
        ids=["without_xyzi", "without_xyzf", "without_any"],
    )
    def test_structures_are_required(self, monkeypatch, capsys, args):
        with pytest.raises(SystemExit) as exc:
            self.parse(monkeypatch, *args)
        assert exc.value.code == 2
        assert "required" in capsys.readouterr().err
