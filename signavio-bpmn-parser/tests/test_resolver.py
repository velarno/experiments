from __future__ import annotations

from signavio_bpmn_parser.models import Diagram, Subprocess
from signavio_bpmn_parser.resolver import SubprocessResolver


class _FakeLookup:
    """Minimal DiagramLookup double, independent of ProcessReport."""

    def __init__(self, diagrams: list[Diagram]) -> None:
        self._diagrams = diagrams

    def iter_diagrams(self):
        return iter(self._diagrams)


def _subprocess(name: str) -> Subprocess:
    return Subprocess(name=name, raw_type="Collapsed Subprocess (BPMN 2.0)")


def test_resolve_returns_best_match_above_threshold():
    lookup = _FakeLookup(
        [
            Diagram(name="3 Implement Spend Category Strategy (L3)"),
            Diagram(name="Completely Unrelated"),
        ]
    )
    resolver = SubprocessResolver(lookup, threshold=0.6)
    result = resolver.resolve(_subprocess("Implement Sourcing Category Strategy"))
    assert result is not None
    assert result.name == "3 Implement Spend Category Strategy (L3)"


def test_resolve_returns_none_below_threshold():
    lookup = _FakeLookup([Diagram(name="Nothing Alike")])
    resolver = SubprocessResolver(lookup, threshold=0.9)
    assert resolver.resolve(_subprocess("Implement Sourcing Category Strategy")) is None


def test_resolve_returns_none_when_no_diagrams():
    resolver = SubprocessResolver(_FakeLookup([]))
    assert resolver.resolve(_subprocess("Anything")) is None


def test_candidates_ignores_threshold_and_respects_limit():
    lookup = _FakeLookup([Diagram(name=f"Diagram {i}") for i in range(10)])
    resolver = SubprocessResolver(lookup, threshold=0.99)
    results = resolver.candidates(_subprocess("Diagram 1"), limit=3)
    assert len(results) == 3


def test_resolve_excludes_given_diagram():
    self_diagram = Diagram(name="Same Name Subprocess")
    other = Diagram(name="Same Name Subprocess Alt")
    lookup = _FakeLookup([self_diagram, other])
    resolver = SubprocessResolver(lookup, threshold=0.0)
    result = resolver.resolve(_subprocess("Same Name Subprocess"), exclude=self_diagram)
    assert result is other
