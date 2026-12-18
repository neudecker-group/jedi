"""Tests for the printout of the JEDI analysis (strainjedi/reporting.py), as printed by run() and partial_analysis().

The printout is parsed by its meaning instead of being compared as text, so that the layout (column widths,
alignment, banner, quote, column order, number of decimals) can change without breaking the tests. Checked are
the unit conversion and that every row assigns the right RIC to its delta_q, percentage and energy.

The expected values are converted from the internal units (Hartree, Bohr, radians) with ase.units directly,
not with utils._convert_units, so that errors in the conversion show up.
"""

import contextlib
import io
import re
from dataclasses import dataclass

import numpy as np
import pytest
from ase.units import Bohr, Hartree, kcal, mol

from tests.conftest import _build_jedi_case
from tests.test_jedi import flat_rics, n_rics

RIC_TYPE_NAMES = ("bond", "custom", "angle", "dihedral")  # order of Jedi.rim_list
LENGTH_TYPES = {"bond", "custom"}  # all other RICs are angles
NUMBER = r"[-+]?\d+(?:\.\d+)?"
ATOM_LABEL = re.compile(r"([A-Z][a-z]?)(\d+)")


########## parser ##########


@dataclass(frozen=True)
class Value:
    """A printed number together with the precision it was printed with."""

    value: float
    tol: float

    @classmethod
    def parse(cls, token: str) -> "Value":
        decimals = len(token.partition(".")[2])
        # half a unit in the last printed digit, with some slack for the rounding of floats
        return cls(float(token), 0.51 * 10.0**-decimals + 1e-12)

    def matches(self, expected: float) -> bool:
        return abs(self.value - expected) <= self.tol


@dataclass(frozen=True)
class Row:
    no: int
    type: str
    atoms: list[tuple[str, int]]
    delta_q: Value | None
    percentage: Value
    energy: Value


@dataclass(frozen=True)
class Report:
    summary_energy_unit: str
    table_energy_unit: str
    delta_q_unit: str | None
    ab_initio: Value
    jedi_total: Value
    deviation: Value
    rows: list[Row]


def _unit(pattern: str, text: str) -> str | None:
    match = re.search(pattern + r"\s*\(([^)]*)\)", text)
    return match.group(1).replace(" ", "") if match else None


def _numbers(line: str) -> list[Value]:
    return [Value.parse(token) for token in re.findall(NUMBER, line)]


def parse_report(text: str) -> Report:
    lines = text.splitlines()

    (ab_initio_line,) = [line for line in lines if re.match(r"\s*Ab\s+Initio\b", line)]
    (jedi_line,) = [line for line in lines if re.match(r"\s*JEDI\s+" + NUMBER, line)]
    (header,) = [line for line in lines if "Percentage" in line]
    ab_initio = _numbers(ab_initio_line)[0]
    jedi_total, deviation = _numbers(jedi_line)[:2]

    # order of the numeric columns as given by the header
    positions = {"delta_q": header.find("delta_q"), "percentage": header.find("Percentage")}
    positions["energy"] = re.search(r"(?<!Strain )Energy\s*\(", header).start()
    columns = sorted((key for key, pos in positions.items() if pos >= 0), key=positions.get)

    rows = []
    for line in lines:
        # A row has one RIC type, one row number (integer), atom labels and the numeric columns, in any order.
        tokens = line.split()
        ric_types = [token for token in tokens if token in RIC_TYPE_NAMES]
        integers = [token for token in tokens if token.isdigit()]
        if len(ric_types) != 1 or len(integers) != 1:
            continue
        atoms = [(m.group(1), int(m.group(2))) for m in map(ATOM_LABEL.fullmatch, tokens) if m]
        if len(atoms) < 2:
            continue
        numbers = [Value.parse(token) for token in tokens if re.fullmatch(NUMBER, token) and "." in token]
        assert len(numbers) == len(columns), f"cannot assign the numbers in row {line!r} to {columns}"
        values = dict(zip(columns, numbers))
        rows.append(
            Row(int(integers[0]), ric_types[0], atoms, values.get("delta_q"), values["percentage"], values["energy"])
        )

    return Report(
        summary_energy_unit=_unit(r"Strain Energy", text),
        table_energy_unit=_unit(r"(?<!Strain )Energy", header),
        delta_q_unit=_unit(r"delta_q", header),
        ab_initio=ab_initio,
        jedi_total=jedi_total,
        deviation=deviation,
        rows=rows,
    )


########## expected values ##########


def energy_factor(ase_units: bool) -> float:
    """Hartree -> printed energy unit"""
    return Hartree if ase_units else Hartree * mol / kcal


def convert_delta_q(value: float, ric_type: str, ase_units: bool) -> float:
    """Internal units (Bohr, radians) -> printed unit (a.u. or Å/°)"""
    if not ase_units:
        return value
    return value * Bohr if ric_type in LENGTH_TYPES else float(np.degrees(value))


########## tests ##########

CASES = ["diethyldisulfid", "h2o_crystal/indices_run_custom", "h2o_crystal/partial_analysis_custom"]


@pytest.fixture(scope="module", params=[(case, ase_units) for case in CASES for ase_units in (False, True)])
def printout(request):
    """(Jedi instance, parsed printout, ase_units) after run()/partial_analysis() with printout=True"""
    name, ase_units = request.param
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        case = _build_jedi_case(name, request, printout=True, ase_units=ase_units)
    return case.jedi, parse_report(out.getvalue()), ase_units


def test_units_in_headers(printout):
    _, report, ase_units = printout
    energy_unit = "eV" if ase_units else "kcal/mol"
    assert report.summary_energy_unit == energy_unit
    assert report.table_energy_unit == energy_unit
    assert report.delta_q_unit == ("Å,°" if ase_units else "a.u.")


def test_energy_summary(printout):
    j, report, ase_units = printout
    assert report.ab_initio.matches(j.deltaE * energy_factor(ase_units)), report.ab_initio
    assert report.jedi_total.matches(j.E_RIMs_total * energy_factor(ase_units)), report.jedi_total
    assert report.deviation.matches(j.proc_geom_RIMs), report.deviation


def test_one_row_per_ric_in_order(printout):
    j, report, _ = printout
    assert [row.no for row in report.rows] == list(range(1, n_rics(j.rim_list) + 1))
    assert [row.type for row in report.rows] == [RIC_TYPE_NAMES[ric_type] for ric_type, _ in flat_rics(j.rim_list)]


def test_rows_assigned_to_rics(printout):
    j, report, ase_units = printout
    symbols = j.atoms0.get_chemical_symbols()
    rics = flat_rics(j.rim_list)
    assert len(report.rows) == len(rics)
    for k, (row, (_, atoms)) in enumerate(zip(report.rows, rics)):
        assert row.atoms == [(symbols[i], i) for i in atoms], f"row {row.no}"
        expected_dq = convert_delta_q(j.delta_q[k], row.type, ase_units)
        assert row.delta_q.matches(expected_dq), f"row {row.no}: delta_q {row.delta_q} != {expected_dq}"
        assert row.percentage.matches(j.proc_E_RIMs[k]), f"row {row.no}: percentage {row.percentage}"
        expected_energy = j.E_RIMs[k] * energy_factor(ase_units)
        assert row.energy.matches(expected_energy), f"row {row.no}: energy {row.energy} != {expected_energy}"
