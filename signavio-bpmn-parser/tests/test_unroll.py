from __future__ import annotations

from signavio_bpmn_parser.models import Diagram, Event, EventKind, Task
from signavio_bpmn_parser.resolver import SubprocessResolver
from signavio_bpmn_parser.unroll import DiagramUnroller


class _FakeLookup:
    def __init__(self, diagrams: list[Diagram]) -> None:
        self._diagrams = diagrams

    def iter_diagrams(self):
        return iter(self._diagrams)


def _task(name: str) -> Task:
    return Task(name=name, raw_type="Task (BPMN 2.0)")


def _event(name: str, kind: EventKind) -> Event:
    return Event(name=name, raw_type=f"{kind.value.title()} Event (BPMN 2.0)", event_kind=kind)


def _subprocess(name: str):
    from signavio_bpmn_parser.models import Subprocess

    return Subprocess(name=name, raw_type="Collapsed Subprocess (BPMN 2.0)")


def test_unroll_inlines_resolvable_nested_subprocess():
    leaf = Diagram(name="Payment Details", elements=(_task("Charge Card"),))
    root = Diagram(
        name="Root",
        elements=(
            _event("Start", EventKind.START),
            _subprocess("Payment Details"),
            _event("End", EventKind.END),
        ),
    )
    lookup = _FakeLookup([root, leaf])
    unroller = DiagramUnroller(lookup, SubprocessResolver(lookup, threshold=0.5))

    result = unroller.unroll(root)

    assert result.is_fully_unrolled
    assert [e.element.name for e in result.elements] == ["Start", "Charge Card", "End"]
    inlined = next(e for e in result.elements if e.element.name == "Charge Card")
    assert inlined.source_path == ("Payment Details",)


def test_unroll_reports_unresolved_when_no_match():
    root = Diagram(name="Root", elements=(_subprocess("Nothing Like Any Diagram"),))
    lookup = _FakeLookup([root])
    unroller = DiagramUnroller(lookup, SubprocessResolver(lookup, threshold=0.99))

    result = unroller.unroll(root)

    assert not result.is_fully_unrolled
    assert result.elements == ()
    assert len(result.unresolved) == 1
    assert result.unresolved[0].reason == "no_match"
    assert result.unresolved[0].source_diagram == "Root"


def test_unroll_detects_cycles():
    # A references B, B references back to A.
    a = Diagram(name="Diagram A", elements=(_subprocess("Diagram B"),))
    b = Diagram(name="Diagram B", elements=(_task("B Task"), _subprocess("Diagram A")))
    lookup = _FakeLookup([a, b])
    unroller = DiagramUnroller(lookup, SubprocessResolver(lookup, threshold=0.5))

    result = unroller.unroll(a)

    assert [e.element.name for e in result.elements] == ["B Task"]
    assert len(result.unresolved) == 1
    assert result.unresolved[0].reason == "cycle"
    assert result.unresolved[0].source_diagram == "Diagram B"


def test_unroll_respects_max_depth():
    a = Diagram(name="Diagram A", elements=(_subprocess("Diagram B"),))
    b = Diagram(name="Diagram B", elements=(_task("B Task"),))
    lookup = _FakeLookup([a, b])
    unroller = DiagramUnroller(lookup, SubprocessResolver(lookup, threshold=0.5), max_depth=0)

    result = unroller.unroll(a)

    assert not result.is_fully_unrolled
    assert result.unresolved[0].reason == "max_depth"
    assert result.elements == ()


def test_unroll_diagram_with_only_simple_elements_is_a_noop():
    diagram = Diagram(name="Simple", elements=(_task("Only Task"),))
    lookup = _FakeLookup([diagram])
    unroller = DiagramUnroller(lookup)

    result = unroller.unroll(diagram)

    assert result.is_fully_unrolled
    assert [e.element.name for e in result.elements] == ["Only Task"]
    assert result.unresolved == ()
