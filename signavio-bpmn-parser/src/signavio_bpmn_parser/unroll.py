"""Flatten a diagram's subprocesses into a diagram of only simple elements.

"Unrolling" walks each :class:`~signavio_bpmn_parser.models.Subprocess`
element, resolves it to a diagram (via a :class:`SubprocessResolver`),
recursively unrolls that diagram, and inlines its elements in place of the
subprocess shape. The result contains no ``Subprocess`` elements -- unless
a subprocess couldn't be resolved (no match, cycle, or depth limit), which
is reported explicitly rather than silently dropped or raised as an error.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .models import Diagram, SimpleElement, Subprocess
from .resolver import DiagramLookup, SubprocessResolver

DEFAULT_MAX_DEPTH = 25


class UnresolvedSubprocess(BaseModel):
    """A subprocess shape that could not be expanded further."""

    model_config = ConfigDict(frozen=True)

    element: Subprocess
    source_diagram: str
    path: tuple[str, ...]
    reason: str


class UnrolledElement(BaseModel):
    """A simple element plus the chain of subprocesses it was inlined through."""

    model_config = ConfigDict(frozen=True)

    element: SimpleElement
    source_path: tuple[str, ...]


class UnrolledDiagram(BaseModel):
    """The flattened result of unrolling a diagram."""

    model_config = ConfigDict(frozen=True)

    root: str
    elements: tuple[UnrolledElement, ...]
    unresolved: tuple[UnresolvedSubprocess, ...] = ()

    @property
    def is_fully_unrolled(self) -> bool:
        return not self.unresolved


class DiagramUnroller:
    """Recursively inlines subprocesses to produce a flat, simple diagram."""

    def __init__(
        self,
        lookup: DiagramLookup,
        resolver: SubprocessResolver | None = None,
        *,
        max_depth: int = DEFAULT_MAX_DEPTH,
    ) -> None:
        self._lookup = lookup
        self._resolver = resolver or SubprocessResolver(lookup)
        self.max_depth = max_depth

    def unroll(self, diagram: Diagram) -> UnrolledDiagram:
        elements: list[UnrolledElement] = []
        unresolved: list[UnresolvedSubprocess] = []
        self._unroll_into(
            diagram,
            path=(),
            visited={diagram.name},
            elements=elements,
            unresolved=unresolved,
        )
        return UnrolledDiagram(root=diagram.name, elements=tuple(elements), unresolved=tuple(unresolved))

    def _unroll_into(
        self,
        diagram: Diagram,
        *,
        path: tuple[str, ...],
        visited: frozenset[str],
        elements: list[UnrolledElement],
        unresolved: list[UnresolvedSubprocess],
    ) -> None:
        if len(path) >= self.max_depth:
            for subprocess in diagram.subprocesses:
                unresolved.append(
                    UnresolvedSubprocess(
                        element=subprocess,
                        source_diagram=diagram.name,
                        path=path,
                        reason="max_depth",
                    )
                )
            for element in diagram.elements:
                if not isinstance(element, Subprocess):
                    elements.append(UnrolledElement(element=element, source_path=path))
            return

        for element in diagram.elements:
            if not isinstance(element, Subprocess):
                elements.append(UnrolledElement(element=element, source_path=path))
                continue

            target = self._resolver.resolve(element, exclude=diagram)
            if target is None:
                unresolved.append(
                    UnresolvedSubprocess(
                        element=element,
                        source_diagram=diagram.name,
                        path=path,
                        reason="no_match",
                    )
                )
                continue

            if target.name in visited:
                unresolved.append(
                    UnresolvedSubprocess(
                        element=element,
                        source_diagram=diagram.name,
                        path=path,
                        reason="cycle",
                    )
                )
                continue

            self._unroll_into(
                target,
                path=path + (element.name,),
                visited=visited | {target.name},
                elements=elements,
                unresolved=unresolved,
            )
