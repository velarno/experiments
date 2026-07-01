"""Typed domain model for a Signavio attribute report.

These models are the "parsed" side of the parse-don't-validate boundary:
once raw spreadsheet rows have been turned into these objects (see
``parser.py``), the rest of the library never re-inspects strings or
handles ``None``-shaped ambiguity again.
"""

from __future__ import annotations

from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from .matching import MatchResult
    from .unroll import UnrolledDiagram


class DiagramKind(StrEnum):
    """The notation a diagram (or an element within it) is expressed in."""

    BPMN = "bpmn"
    VALUE_CHAIN = "value_chain"
    UNKNOWN = "unknown"


class ElementKind(StrEnum):
    """Discriminator for the :data:`Element` union."""

    TASK = "task"
    SUBPROCESS = "subprocess"
    GATEWAY = "gateway"
    EVENT = "event"
    POOL = "pool"
    LANE = "lane"
    DATA_OBJECT = "data_object"
    GROUP = "group"
    UNKNOWN = "unknown"


class GatewayKind(StrEnum):
    EXCLUSIVE = "exclusive"
    PARALLEL = "parallel"
    INCLUSIVE = "inclusive"
    COMPLEX = "complex"
    EVENT_BASED = "event_based"
    OTHER = "other"


class EventKind(StrEnum):
    START = "start"
    END = "end"
    INTERMEDIATE = "intermediate"
    OTHER = "other"


class RaciInfo(BaseModel):
    """Responsible/Accountable/Consulted/Informed assignments for an element."""

    model_config = ConfigDict(frozen=True)

    accountable: tuple[str, ...] = ()
    consulted: tuple[str, ...] = ()
    informed: tuple[str, ...] = ()
    global_process_owner: str | None = None

    @property
    def is_empty(self) -> bool:
        return not (
            self.accountable
            or self.consulted
            or self.informed
            or self.global_process_owner
        )


class RisksSummary(BaseModel):
    """Structured view of the free-text "Risks" column.

    Signavio renders this column as e.g. ``"Number of Risks defined: 1\\n
    Number of Controls defined: 1"``. When the text matches that pattern we
    extract the counts; otherwise we keep the raw text so no information is
    silently dropped.
    """

    model_config = ConfigDict(frozen=True)

    risks_defined: int | None = None
    controls_defined: int | None = None
    raw: str | None = None

    @property
    def is_empty(self) -> bool:
        return self.risks_defined is None and self.controls_defined is None and not self.raw


class ElementBase(BaseModel):
    """Fields shared by every element kind."""

    model_config = ConfigDict(frozen=True)

    name: str
    raw_type: str
    notation: DiagramKind = DiagramKind.BPMN
    description: str | None = None
    raci: RaciInfo = RaciInfo()
    business_area: str | None = None
    business_capability: str | None = None
    it_systems_automatic: tuple[str, ...] = ()
    it_systems_manual: tuple[str, ...] = ()
    kpis: tuple[str, ...] = ()
    level: str | None = None
    local_process: str | None = None
    related_documents: tuple[str, ...] = ()
    risk: str | None = None
    risks_summary: RisksSummary = RisksSummary()
    sap_sub_module: str | None = None


class Task(ElementBase):
    kind: Literal[ElementKind.TASK] = ElementKind.TASK


class Subprocess(ElementBase):
    """A collapsed sub-process / sub-process reference.

    Its ``name`` is the label shown on the shape, which is what must be
    fuzzy-matched against other diagram names to find the diagram it
    expands into (see ``resolver.py``).
    """

    kind: Literal[ElementKind.SUBPROCESS] = ElementKind.SUBPROCESS


class Gateway(ElementBase):
    kind: Literal[ElementKind.GATEWAY] = ElementKind.GATEWAY
    gateway_kind: GatewayKind = GatewayKind.OTHER


class Event(ElementBase):
    kind: Literal[ElementKind.EVENT] = ElementKind.EVENT
    event_kind: EventKind = EventKind.OTHER


class Pool(ElementBase):
    kind: Literal[ElementKind.POOL] = ElementKind.POOL


class Lane(ElementBase):
    kind: Literal[ElementKind.LANE] = ElementKind.LANE


class DataObject(ElementBase):
    kind: Literal[ElementKind.DATA_OBJECT] = ElementKind.DATA_OBJECT


class Group(ElementBase):
    kind: Literal[ElementKind.GROUP] = ElementKind.GROUP


class UnknownElement(ElementBase):
    """Fallback for element types not yet known to this library.

    Signavio occasionally introduces new shape types; rather than raising
    partway through a large report, unrecognised rows are captured here so
    callers can inspect ``raw_type`` and the report stays parseable.
    """

    kind: Literal[ElementKind.UNKNOWN] = ElementKind.UNKNOWN


Element = Annotated[
    Union[
        Task,
        Subprocess,
        Gateway,
        Event,
        Pool,
        Lane,
        DataObject,
        Group,
        UnknownElement,
    ],
    Field(discriminator="kind"),
]

SimpleElement = Annotated[
    Union[Task, Gateway, Event, Pool, Lane, DataObject, Group, UnknownElement],
    Field(discriminator="kind"),
]
"""Any element kind except :class:`Subprocess` -- what remains after unrolling."""


class Diagram(BaseModel):
    """One diagram (BPMN or value-chain) and its member elements."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: DiagramKind = DiagramKind.UNKNOWN
    description: str | None = None
    global_process_owner: str | None = None
    level: str | None = None
    risks_summary: RisksSummary = RisksSummary()
    elements: tuple[Element, ...] = ()

    @cached_property
    def normalized_name(self) -> str:
        from .matching import normalize_name

        return normalize_name(self.name)

    def _of_kind(self, element_kind: ElementKind) -> tuple[Element, ...]:
        return tuple(e for e in self.elements if e.kind == element_kind)

    @property
    def tasks(self) -> tuple[Task, ...]:
        return self._of_kind(ElementKind.TASK)  # type: ignore[return-value]

    @property
    def subprocesses(self) -> tuple[Subprocess, ...]:
        return self._of_kind(ElementKind.SUBPROCESS)  # type: ignore[return-value]

    @property
    def gateways(self) -> tuple[Gateway, ...]:
        return self._of_kind(ElementKind.GATEWAY)  # type: ignore[return-value]

    @property
    def events(self) -> tuple[Event, ...]:
        return self._of_kind(ElementKind.EVENT)  # type: ignore[return-value]

    @property
    def pools(self) -> tuple[Pool, ...]:
        return self._of_kind(ElementKind.POOL)  # type: ignore[return-value]

    @property
    def lanes(self) -> tuple[Lane, ...]:
        return self._of_kind(ElementKind.LANE)  # type: ignore[return-value]

    @property
    def data_objects(self) -> tuple[DataObject, ...]:
        return self._of_kind(ElementKind.DATA_OBJECT)  # type: ignore[return-value]

    @property
    def groups(self) -> tuple[Group, ...]:
        return self._of_kind(ElementKind.GROUP)  # type: ignore[return-value]

    @property
    def has_subprocesses(self) -> bool:
        return any(e.kind == ElementKind.SUBPROCESS for e in self.elements)


class ReportMeta(BaseModel):
    """The small key/value header block above the data table."""

    model_config = ConfigDict(frozen=True)

    report_title: str | None = None
    generated_on: str | None = None
    generated_at_time: str | None = None
    generated_by: str | None = None
    workspace: str | None = None


class ProcessReport(BaseModel):
    """The fully parsed attribute report: metadata plus every diagram."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    meta: ReportMeta = ReportMeta()
    diagrams: tuple[Diagram, ...] = ()
    unknown_element_types: frozenset[str] = frozenset()

    def __iter__(self):  # type: ignore[override]
        return iter(self.diagrams)

    def __len__(self) -> int:
        return len(self.diagrams)

    def iter_diagrams(self):
        return iter(self.diagrams)

    def get_diagram(self, name: str) -> Diagram | None:
        """Exact (case-insensitive) diagram lookup by name."""

        target = name.strip().casefold()
        for diagram in self.diagrams:
            if diagram.name.strip().casefold() == target:
                return diagram
        return None

    def find_diagrams(self, query: str, *, limit: int = 5, threshold: float = 0.0) -> list["MatchResult"]:
        """Fuzzy-search diagram names, best match first.

        Useful for interactive/dynamic lookups (e.g. resolving a subprocess
        label that doesn't exactly match any diagram name).
        """

        from .matching import find_best_matches

        return find_best_matches(query, self.diagrams, limit=limit, threshold=threshold)

    def resolve_subprocess(self, subprocess: "Subprocess", *, threshold: float = 0.75) -> Diagram | None:
        """Find the diagram a collapsed-subprocess element most likely expands into."""

        from .resolver import SubprocessResolver

        return SubprocessResolver(self, threshold=threshold).resolve(subprocess)

    def unroll(
        self,
        diagram: "Diagram | str",
        *,
        threshold: float = 0.75,
        max_depth: int = 25,
    ) -> "UnrolledDiagram":
        """Flatten ``diagram`` into a diagram of only simple (non-subprocess) elements.

        ``diagram`` may be a :class:`Diagram` or a diagram name (resolved via
        :meth:`get_diagram`). Raises :class:`~signavio_bpmn_parser.exceptions.DiagramNotFoundError`
        if a name is given that doesn't match any diagram in this report.
        """

        from .exceptions import DiagramNotFoundError
        from .resolver import SubprocessResolver
        from .unroll import DiagramUnroller

        if isinstance(diagram, str):
            found = self.get_diagram(diagram)
            if found is None:
                raise DiagramNotFoundError(f"no diagram named {diagram!r} in this report")
            diagram = found

        resolver = SubprocessResolver(self, threshold=threshold)
        unroller = DiagramUnroller(self, resolver, max_depth=max_depth)
        return unroller.unroll(diagram)
