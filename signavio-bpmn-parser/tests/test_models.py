from __future__ import annotations

from signavio_bpmn_parser.models import (
    Diagram,
    DiagramKind,
    Event,
    EventKind,
    Gateway,
    GatewayKind,
    ProcessReport,
    RaciInfo,
    RisksSummary,
    Task,
)


def test_raci_info_is_empty_true_for_default():
    assert RaciInfo().is_empty


def test_raci_info_is_empty_false_when_populated():
    assert not RaciInfo(accountable=("Alice",)).is_empty
    assert not RaciInfo(global_process_owner="Bob").is_empty


def test_risks_summary_is_empty_true_for_default():
    assert RisksSummary().is_empty


def test_risks_summary_is_empty_false_when_populated():
    assert not RisksSummary(risks_defined=1).is_empty
    assert not RisksSummary(raw="something").is_empty


def _task(name: str) -> Task:
    return Task(name=name, raw_type="Task (BPMN 2.0)")


def test_diagram_normalized_name_is_cached_and_correct():
    diagram = Diagram(name="3 Implement Spend Category Strategy (L3)")
    assert "normalized_name" not in diagram.__dict__
    assert diagram.normalized_name == "implement spend category strategy"
    # functools.cached_property stores the computed value on the instance
    assert diagram.__dict__["normalized_name"] == "implement spend category strategy"


def test_diagram_element_kind_properties():
    gateway = Gateway(name="G", raw_type="Exclusive (XOR) Gateway (BPMN 2.0)", gateway_kind=GatewayKind.EXCLUSIVE)
    event = Event(name="Start", raw_type="Start Event (BPMN 2.0)", event_kind=EventKind.START)
    task = _task("Do It")
    diagram = Diagram(name="D", elements=(gateway, event, task))

    assert diagram.tasks == (task,)
    assert diagram.gateways == (gateway,)
    assert diagram.events == (event,)
    assert diagram.subprocesses == ()
    assert diagram.pools == ()
    assert diagram.lanes == ()
    assert diagram.data_objects == ()
    assert diagram.groups == ()
    assert not diagram.has_subprocesses


def test_process_report_iteration_and_length():
    diagrams = (Diagram(name="A"), Diagram(name="B"))
    report = ProcessReport(diagrams=diagrams)
    assert len(report) == 2
    assert list(report) == list(diagrams)
    assert list(report.iter_diagrams()) == list(diagrams)


def test_process_report_get_diagram_case_insensitive():
    report = ProcessReport(diagrams=(Diagram(name="Order To Cash"),))
    assert report.get_diagram("order to cash ") is not None
    assert report.get_diagram("nope") is None


def test_diagram_kind_default_is_unknown():
    assert Diagram(name="X").kind == DiagramKind.UNKNOWN
