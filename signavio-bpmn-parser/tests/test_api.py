from __future__ import annotations

import io
from pathlib import Path

import pytest

from signavio_bpmn_parser import DiagramNotFoundError, parse_report
from signavio_bpmn_parser.models import DiagramKind


def test_parse_report_from_path(tmp_path: Path, sample_workbook_bytes: bytes):
    file_path = tmp_path / "report.xlsx"
    file_path.write_bytes(sample_workbook_bytes)

    report = parse_report(file_path)

    assert report.meta.workspace == "Acme"
    assert report.get_diagram("Order to Cash (L2)") is not None


def test_parse_report_from_str_path(tmp_path: Path, sample_workbook_bytes: bytes):
    file_path = tmp_path / "report.xlsx"
    file_path.write_bytes(sample_workbook_bytes)

    report = parse_report(str(file_path))

    assert report.get_diagram("Order to Cash (L2)") is not None


def test_parse_report_from_bytesio(sample_workbook_bytes: bytes):
    report = parse_report(io.BytesIO(sample_workbook_bytes))
    assert len(report.diagrams) > 0


def test_parse_report_from_bytes(sample_workbook_bytes: bytes):
    report = parse_report(sample_workbook_bytes)
    assert len(report.diagrams) > 0


def test_parse_report_from_url(monkeypatch: pytest.MonkeyPatch, sample_workbook_bytes: bytes):
    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self) -> bytes:
            return sample_workbook_bytes

    monkeypatch.setattr(
        "signavio_bpmn_parser.loader.urllib.request.urlopen",
        lambda url, timeout=30: _FakeResponse(),
    )
    report = parse_report("https://example.com/report.xlsx")
    assert report.get_diagram("Order to Cash (L2)") is not None


def test_full_pipeline_find_resolve_unroll(sample_workbook_bytes: bytes):
    report = parse_report(sample_workbook_bytes)

    o2c = report.get_diagram("Order to Cash (L2)")
    assert o2c is not None

    matches = report.find_diagrams("Process Payment", limit=3)
    assert matches
    assert matches[0].diagram.name == "1 Process Payment Details (L3)"

    subprocess = next(s for s in o2c.subprocesses if s.name == "Process Payment")
    resolved = report.resolve_subprocess(subprocess)
    assert resolved is not None
    assert resolved.name == "1 Process Payment Details (L3)"

    unresolved_subprocess = next(s for s in o2c.subprocesses if s.name == "Unmatched Sub Step")
    assert report.resolve_subprocess(unresolved_subprocess) is None

    unrolled = report.unroll(o2c)
    assert not unrolled.is_fully_unrolled  # "Unmatched Sub Step" cannot resolve
    element_names = {e.element.name for e in unrolled.elements}
    assert "Charge Card" in element_names  # inlined from the payment sub-diagram
    assert "Create Order" in element_names
    reasons = {u.reason for u in unrolled.unresolved}
    assert reasons == {"no_match", "cycle"}

    # unroll by name is equivalent to unroll by Diagram object
    unrolled_by_name = report.unroll("Order to Cash (L2)")
    assert unrolled_by_name.root == unrolled.root


def test_unroll_unknown_diagram_name_raises():
    from signavio_bpmn_parser.models import ProcessReport

    report = ProcessReport()
    with pytest.raises(DiagramNotFoundError):
        report.unroll("does not exist")


def test_value_chain_diagram_kind_is_parsed(sample_workbook_bytes: bytes):
    report = parse_report(sample_workbook_bytes)
    diagram = report.get_diagram("Value Chain Overview")
    assert diagram is not None
    assert diagram.kind == DiagramKind.VALUE_CHAIN
