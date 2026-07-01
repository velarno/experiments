"""Fuzzy name matching between subprocess labels and diagram names.

Signavio process libraries are hierarchical: a diagram like
``"3 Implement Spend Category Strategy (L3)"`` is referenced by a
collapsed-subprocess shape named e.g. ``"Implement Sourcing Category
Strategy"`` -- close, but rarely identical (numbering prefixes, level
suffixes, and small wording drift are common). This module is a thin,
dependency-free (stdlib ``difflib``) similarity layer; it is intentionally
simple today and can be swapped for a smarter matcher later without
changing its call sites.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .models import Diagram

DEFAULT_MATCH_THRESHOLD = 0.75

_LEVEL_SUFFIX_RE = re.compile(r"(?:\(\s*(?:mod|l\d+|level\s*\d+)\s*\)\s*)+$", re.IGNORECASE)
_LEADING_NUMBERING_RE = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_name(name: str) -> str:
    """Normalize a diagram/subprocess name for fuzzy comparison.

    Strips trailing level annotations such as ``"(L3)"`` or ``"(mod)"``,
    leading hierarchy numbering such as ``"3.2.1 "``, and collapses
    whitespace, then lowercases.
    """

    stripped = _LEVEL_SUFFIX_RE.sub("", name)
    stripped = _LEADING_NUMBERING_RE.sub("", stripped)
    stripped = _WHITESPACE_RE.sub(" ", stripped).strip()
    return stripped.casefold()


def similarity(left: str, right: str) -> float:
    """Similarity ratio in ``[0.0, 1.0]`` between two already-normalized strings."""

    from difflib import SequenceMatcher

    return SequenceMatcher(None, left, right).ratio()


@dataclass(frozen=True, slots=True)
class MatchResult:
    """A candidate diagram for a subprocess name, with its similarity score."""

    diagram: Diagram
    score: float


def find_best_matches(
    query: str,
    diagrams: Iterable[Diagram],
    *,
    limit: int = 5,
    threshold: float = 0.0,
) -> list[MatchResult]:
    """Rank diagrams by name similarity to ``query``, best first.

    ``threshold`` filters out weak candidates before ranking/limiting;
    pass ``0.0`` (the default) to see every candidate regardless of score.
    """

    normalized_query = normalize_name(query)
    results = [
        MatchResult(diagram=diagram, score=similarity(normalized_query, diagram.normalized_name))
        for diagram in diagrams
    ]
    results = [result for result in results if result.score >= threshold]
    results.sort(key=lambda result: result.score, reverse=True)
    return results[:limit]
