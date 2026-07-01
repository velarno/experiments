from __future__ import annotations

import pytest
from pydantic import ValidationError

from signavio_bpmn_parser.exceptions import WorkbookFormatError
from signavio_bpmn_parser.raw import (
    RawRow,
    find_header_row,
    parse_report_meta,
    rows_to_mappings,
)

from conftest import HEADER, make_row


def test_find_header_row_locates_header_after_metadata_block():
    rows = [
        ("Report: ", "Process characteristics"),
        ("Date: ", "29.06.2026"),
        (),
        tuple(HEADER),
        tuple(make_row("D", "E", "Task (BPMN 2.0)")),
    ]
    assert find_header_row(rows) == 3


def test_find_header_row_raises_when_missing():
    rows = [("Report: ", "x"), ("nothing", "here")]
    with pytest.raises(WorkbookFormatError):
        find_header_row(rows)


def test_rows_to_mappings_skips_blank_rows():
    rows = [
        tuple(HEADER),
        tuple(make_row("D1", "E1", "Task (BPMN 2.0)")),
        tuple([None] * len(HEADER)),
        tuple(make_row("D2", "E2", "Task (BPMN 2.0)")),
    ]
    mappings = list(rows_to_mappings(rows, 0))
    assert len(mappings) == 2
    assert mappings[0]["Diagram"] == "D1"
    assert mappings[1]["Element"] == "E2"


def test_parse_report_meta_extracts_labelled_block():
    rows = [
        ("Report: ", "Process characteristics"),
        ("Date: ", "29.06.2026"),
        ("Time: ", "13:33:42"),
        ("User: ", "Stephanie Lewis"),
        ("Workspace: ", "Fiskars"),
        (),
        tuple(HEADER),
    ]
    meta = parse_report_meta(rows, 6)
    assert meta.report_title == "Process characteristics"
    assert meta.generated_on == "29.06.2026"
    assert meta.generated_at_time == "13:33:42"
    assert meta.generated_by == "Stephanie Lewis"
    assert meta.workspace == "Fiskars"


def test_parse_report_meta_handles_missing_rows():
    meta = parse_report_meta([], 0)
    assert meta.report_title is None
    assert meta.workspace is None


def test_raw_row_stringifies_non_string_cells():
    row = RawRow.model_validate({"Diagram": "D", "Element": "E", "Element type": "Task (BPMN 2.0)", "Level": 3})
    assert row.level == "3"


def test_raw_row_requires_core_columns():
    with pytest.raises(ValidationError):
        RawRow.model_validate({"Diagram": None, "Element": "E", "Element type": "Task (BPMN 2.0)"})


def test_raw_row_ignores_unknown_columns():
    row = RawRow.model_validate(
        {"Diagram": "D", "Element": "E", "Element type": "Task (BPMN 2.0)", "Some Future Column": "value"}
    )
    assert row.diagram == "D"
