from __future__ import annotations

from signavio_bpmn_parser.models import (
    DiagramKind,
    EventKind,
    Gateway,
    GatewayKind,
    UnknownElement,
)
from signavio_bpmn_parser.parser import (
    _ELEMENT_FACTORIES,
    _event_kind_for,
    _gateway_kind_for,
    notation_for,
    parse_risks_summary,
    parse_rows,
    register_element_factory,
)
from signavio_bpmn_parser.raw import find_header_row

from conftest import HEADER, build_workbook_bytes, make_row
from signavio_bpmn_parser.loader import iter_rows


def _rows_for(*data_rows: list[object]) -> list[tuple]:
    """Assemble a minimal metadata+header+data row list for parse_rows()."""

    meta = [("Report: ", "R"), ()]
    return meta + [tuple(HEADER)] + [tuple(row) for row in data_rows]


def test_parse_risks_summary_both_counts():
    summary = parse_risks_summary("Number of Risks defined: 3\nNumber of Controls defined: 2")
    assert summary.risks_defined == 3
    assert summary.controls_defined == 2
    assert summary.raw is None


def test_parse_risks_summary_only_risks():
    summary = parse_risks_summary("Number of Risks defined: 5")
    assert summary.risks_defined == 5
    assert summary.controls_defined is None


def test_parse_risks_summary_unrecognized_text_falls_back_to_raw():
    summary = parse_risks_summary("some other free text")
    assert summary.raw == "some other free text"
    assert summary.risks_defined is None


def test_parse_risks_summary_none_is_empty():
    assert parse_risks_summary(None).is_empty


def test_notation_for_value_chain_vs_bpmn():
    assert notation_for("Task (BPMN 2.0)") == DiagramKind.BPMN
    assert notation_for("Process (Value Chain)") == DiagramKind.VALUE_CHAIN


def test_gateway_kind_for_all_branches():
    assert _gateway_kind_for("Exclusive (XOR) Gateway (BPMN 2.0)") == GatewayKind.EXCLUSIVE
    assert _gateway_kind_for("Parallel Gateway (BPMN 2.0)") == GatewayKind.PARALLEL
    assert _gateway_kind_for("Inclusive Gateway (BPMN 2.0)") == GatewayKind.INCLUSIVE
    assert _gateway_kind_for("Complex Gateway (BPMN 2.0)") == GatewayKind.COMPLEX
    assert _gateway_kind_for("Event-based Gateway (BPMN 2.0)") == GatewayKind.EVENT_BASED
    assert _gateway_kind_for("Something Else (BPMN 2.0)") == GatewayKind.OTHER


def test_event_kind_for_all_branches():
    assert _event_kind_for("Start Event (BPMN 2.0)") == EventKind.START
    assert _event_kind_for("End Event (BPMN 2.0)") == EventKind.END
    assert _event_kind_for("Intermediate Timer Event (BPMN 2.0)") == EventKind.INTERMEDIATE
    assert _event_kind_for("Boundary Event (BPMN 2.0)") == EventKind.OTHER


def test_find_header_row_smoke():
    assert find_header_row([("Diagram", "Element", "Element type")]) == 0


def test_parse_rows_builds_expected_diagram_structure(sample_rows):
    rows = _rows_for(*sample_rows)
    report = parse_rows(rows)

    names = [d.name for d in report.diagrams]
    assert "Order to Cash (L2)" in names
    assert "1 Process Payment Details (L3)" in names
    assert "No Meta Diagram" in names

    o2c = report.get_diagram("Order to Cash (L2)")
    assert o2c is not None
    assert o2c.kind == DiagramKind.BPMN
    assert o2c.description == "Top level O2C process."
    assert o2c.global_process_owner == "Grace Owner"
    assert o2c.risks_summary.risks_defined == 3
    assert len(o2c.tasks) == 1
    assert o2c.tasks[0].raci.accountable == ("Alice", "Bob")
    assert o2c.tasks[0].raci.consulted == ("Carol",)
    assert o2c.tasks[0].it_systems_manual == ("SAP ECC", "Excel")
    assert len(o2c.subprocesses) == 2
    assert len(o2c.gateways) == 3
    assert len(o2c.events) == 2
    assert len(o2c.pools) == 1
    assert len(o2c.lanes) == 1
    assert len(o2c.data_objects) == 1

    # "Interrupting Boundary Event (BPMN 2.0)" is not in the registry.
    unknown = [e for e in o2c.elements if isinstance(e, UnknownElement)]
    assert len(unknown) == 1
    assert unknown[0].name == "New Fancy Shape"
    assert "Interrupting Boundary Event (BPMN 2.0)" in report.unknown_element_types

    no_meta = report.get_diagram("No Meta Diagram")
    assert no_meta is not None
    assert no_meta.kind == DiagramKind.UNKNOWN
    assert len(no_meta.tasks) == 1

    value_chain = report.get_diagram("Value Chain Overview")
    assert value_chain is not None
    assert value_chain.kind == DiagramKind.VALUE_CHAIN
    assert len(value_chain.tasks) == 1
    assert len(value_chain.subprocesses) == 1
    assert len(value_chain.groups) == 1

    # malformed / blank rows must not create phantom diagrams or crash parsing
    assert report.get_diagram("Orphan") is None


def test_parse_rows_via_real_workbook_bytes(sample_rows):
    data = build_workbook_bytes(sample_rows)
    report = parse_rows(iter_rows(data))
    assert report.meta.workspace == "Acme"
    assert report.get_diagram("Order to Cash (L2)") is not None


def test_register_element_factory_extends_registry():
    def _build_complex_gateway(row, notation):
        return Gateway(name=row.element, raw_type=row.element_type, notation=notation, gateway_kind=GatewayKind.COMPLEX)

    register_element_factory("Complex Gateway (BPMN 2.0)", _build_complex_gateway)
    try:
        assert "Complex Gateway (BPMN 2.0)" in _ELEMENT_FACTORIES

        rows = _rows_for(make_row("D", "Fancy Gateway", "Complex Gateway (BPMN 2.0)"))
        report = parse_rows(rows)
        diagram = report.get_diagram("D")
        assert diagram is not None
        gateway = diagram.gateways[0]
        assert isinstance(gateway, Gateway)
        assert gateway.gateway_kind == GatewayKind.COMPLEX
        assert not report.unknown_element_types
    finally:
        del _ELEMENT_FACTORIES["Complex Gateway (BPMN 2.0)"]
