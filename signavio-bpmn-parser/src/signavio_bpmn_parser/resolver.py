"""Resolve a :class:`~signavio_bpmn_parser.models.Subprocess` element to the
diagram it expands into.

Depends only on the :class:`DiagramLookup` protocol rather than the
concrete ``ProcessReport`` class (dependency inversion), so it can be
unit-tested against a small fake and reused if the report type ever
changes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Protocol, runtime_checkable

from .matching import DEFAULT_MATCH_THRESHOLD, MatchResult, find_best_matches
from .models import Diagram, Subprocess


@runtime_checkable
class DiagramLookup(Protocol):
    """Anything that can enumerate diagrams -- satisfied by ``ProcessReport``."""

    def iter_diagrams(self) -> Iterator[Diagram]: ...


class SubprocessResolver:
    """Finds the diagram a collapsed subprocess shape most likely refers to."""

    def __init__(self, lookup: DiagramLookup, *, threshold: float = DEFAULT_MATCH_THRESHOLD) -> None:
        self._lookup = lookup
        self.threshold = threshold

    def _diagrams(self, exclude: Diagram | None = None) -> Iterable[Diagram]:
        for diagram in self._lookup.iter_diagrams():
            if exclude is not None and diagram.name == exclude.name:
                continue
            yield diagram

    def candidates(
        self,
        subprocess: Subprocess,
        *,
        limit: int = 5,
        exclude: Diagram | None = None,
    ) -> list[MatchResult]:
        """Return up to ``limit`` diagrams ranked by name similarity, regardless of threshold."""

        return find_best_matches(
            subprocess.name,
            self._diagrams(exclude=exclude),
            limit=limit,
            threshold=0.0,
        )

    def resolve(self, subprocess: Subprocess, *, exclude: Diagram | None = None) -> Diagram | None:
        """Return the best-matching diagram for ``subprocess``, or ``None``.

        ``None`` is returned both when nothing meets ``self.threshold`` and
        when there are no diagrams to search -- callers that need to
        distinguish those cases should use :meth:`candidates` instead.
        """

        matches = self.candidates(subprocess, limit=1, exclude=exclude)
        if not matches or matches[0].score < self.threshold:
            return None
        return matches[0].diagram
