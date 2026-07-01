from __future__ import annotations

from signavio_bpmn_parser.matching import find_best_matches, normalize_name, similarity
from signavio_bpmn_parser.models import Diagram


def test_normalize_name_strips_level_suffix_and_numbering():
    assert normalize_name("3.2.1 Implement Spend Category Strategy (L3)") == "implement spend category strategy"


def test_normalize_name_strips_mod_suffix():
    assert normalize_name("Create PIR for SAP factories (L5) (mod)") == "create pir for sap factories"


def test_normalize_name_collapses_whitespace_and_case():
    assert normalize_name("  Do   THE Thing  ") == "do the thing"


def test_similarity_identical_strings_is_one():
    assert similarity("abc", "abc") == 1.0


def test_similarity_unrelated_strings_is_low():
    assert similarity("abc", "xyz") == 0.0


def test_find_best_matches_ranks_and_limits():
    diagrams = [
        Diagram(name="Implement Spend Category Strategy (L3)"),
        Diagram(name="Completely Unrelated Diagram"),
        Diagram(name="Implement Sourcing Category Strategy Extra"),
    ]
    results = find_best_matches("Implement Sourcing Category Strategy", diagrams, limit=2)
    assert len(results) == 2
    assert results[0].score >= results[1].score
    assert results[0].diagram.name.startswith("Implement")


def test_find_best_matches_respects_threshold():
    diagrams = [Diagram(name="Totally Unrelated")]
    results = find_best_matches("Implement Spend Category Strategy", diagrams, threshold=0.9)
    assert results == []
