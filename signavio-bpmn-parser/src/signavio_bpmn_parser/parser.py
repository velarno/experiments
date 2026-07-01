"""Raw rows -> :class:`~signavio_bpmn_parser.models.ProcessReport`.

This is the single place where "Element type" strings from the
spreadsheet are interpreted. It is deliberately table-driven (see
``_ELEMENT_FACTORIES``) and open for extension via
:func:`register_element_factory`, so new Signavio shape types can be
supported without touching the dispatch logic itself.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import TypeAlias

from pydantic import ValidationError

from .models import (
    DataObject,
    Diagram,
    DiagramKind,
    Element,
    Event,
    EventKind,
    Gateway,
    GatewayKind,
    Group,
    Lane,
    Pool,
    ProcessReport,
    RaciInfo,
    RisksSummary,
    Subprocess,
    Task,
    UnknownElement,
)
from .raw import RawRow, find_header_row, parse_report_meta, rows_to_mappings

ElementFactory: TypeAlias = Callable[[RawRow, DiagramKind], Element]

_DIAGRAM_META_TYPES: dict[str, DiagramKind] = {
    "BPMN-Diagram (BPMN 2.0)": DiagramKind.BPMN,
    "Diagram (Value Chain)": DiagramKind.VALUE_CHAIN,
}

_RISKS_DEFINED_RE = re.compile(r"Number of Risks defined:\s*(\d+)", re.IGNORECASE)
_CONTROLS_DEFINED_RE = re.compile(r"Number of Controls defined:\s*(\d+)", re.IGNORECASE)


def _split_list(value: str | None) -> tuple[str, ...]:
    """Split a multi-value cell (comma and/or newline separated) into parts."""

    if not value:
        return ()
    parts: list[str] = []
    for line in value.replace("\r", "\n").split("\n"):
        parts.extend(chunk.strip() for chunk in line.split(","))
    return tuple(part for part in parts if part)


def parse_risks_summary(value: str | None) -> RisksSummary:
    """Extract structured risk/control counts from the free-text "Risks" cell."""

    if not value:
        return RisksSummary()
    risks_match = _RISKS_DEFINED_RE.search(value)
    controls_match = _CONTROLS_DEFINED_RE.search(value)
    if risks_match is None and controls_match is None:
        return RisksSummary(raw=value)
    return RisksSummary(
        risks_defined=int(risks_match.group(1)) if risks_match else None,
        controls_defined=int(controls_match.group(1)) if controls_match else None,
    )


def notation_for(raw_type: str) -> DiagramKind:
    return DiagramKind.VALUE_CHAIN if "Value Chain" in raw_type else DiagramKind.BPMN


def _gateway_kind_for(raw_type: str) -> GatewayKind:
    lowered = raw_type.casefold()
    if "exclusive" in lowered:
        return GatewayKind.EXCLUSIVE
    if "parallel" in lowered:
        return GatewayKind.PARALLEL
    if "inclusive" in lowered:
        return GatewayKind.INCLUSIVE
    if "complex" in lowered:
        return GatewayKind.COMPLEX
    if "event" in lowered:
        return GatewayKind.EVENT_BASED
    return GatewayKind.OTHER


def _event_kind_for(raw_type: str) -> EventKind:
    lowered = raw_type.casefold()
    if "start" in lowered:
        return EventKind.START
    if "end" in lowered:
        return EventKind.END
    if "intermediate" in lowered:
        return EventKind.INTERMEDIATE
    return EventKind.OTHER


def _common_fields(row: RawRow, notation: DiagramKind) -> dict[str, object]:
    return dict(
        name=row.element,
        raw_type=row.element_type,
        notation=notation,
        description=row.description,
        raci=RaciInfo(
            accountable=_split_list(row.accountable),
            consulted=_split_list(row.consulted),
            informed=_split_list(row.informed),
            global_process_owner=row.global_process_owner,
        ),
        business_area=row.business_area,
        business_capability=row.business_capability,
        it_systems_automatic=_split_list(row.it_system_automatic),
        it_systems_manual=_split_list(row.it_system_manual),
        kpis=_split_list(row.kpis),
        level=row.level,
        local_process=row.local_process,
        related_documents=_split_list(row.related_documents),
        risk=row.risk,
        risks_summary=parse_risks_summary(row.risks),
        sap_sub_module=row.sap_sub_module,
    )


def _build_task(row: RawRow, notation: DiagramKind) -> Task:
    return Task(**_common_fields(row, notation))


def _build_subprocess(row: RawRow, notation: DiagramKind) -> Subprocess:
    return Subprocess(**_common_fields(row, notation))


def _build_gateway(row: RawRow, notation: DiagramKind) -> Gateway:
    return Gateway(**_common_fields(row, notation), gateway_kind=_gateway_kind_for(row.element_type))


def _build_event(row: RawRow, notation: DiagramKind) -> Event:
    return Event(**_common_fields(row, notation), event_kind=_event_kind_for(row.element_type))


def _build_pool(row: RawRow, notation: DiagramKind) -> Pool:
    return Pool(**_common_fields(row, notation))


def _build_lane(row: RawRow, notation: DiagramKind) -> Lane:
    return Lane(**_common_fields(row, notation))


def _build_data_object(row: RawRow, notation: DiagramKind) -> DataObject:
    return DataObject(**_common_fields(row, notation))


def _build_group(row: RawRow, notation: DiagramKind) -> Group:
    return Group(**_common_fields(row, notation))


def build_unknown(row: RawRow, notation: DiagramKind) -> UnknownElement:
    return UnknownElement(**_common_fields(row, notation))


_ELEMENT_FACTORIES: dict[str, ElementFactory] = {
    "Task (BPMN 2.0)": _build_task,
    "Process (Value Chain)": _build_task,
    "Collapsed Subprocess (BPMN 2.0)": _build_subprocess,
    "Collapsed Process (Value Chain)": _build_subprocess,
    "Exclusive (XOR) Gateway (BPMN 2.0)": _build_gateway,
    "Parallel Gateway (BPMN 2.0)": _build_gateway,
    "Inclusive Gateway (BPMN 2.0)": _build_gateway,
    "Start Event (BPMN 2.0)": _build_event,
    "End Event (BPMN 2.0)": _build_event,
    "Pool (BPMN 2.0)": _build_pool,
    "Lane (BPMN 2.0)": _build_lane,
    "Data Object (BPMN 2.0)": _build_data_object,
    "Group (Value Chain)": _build_group,
}


def register_element_factory(raw_type: str, factory: ElementFactory) -> None:
    """Register (or override) how a raw "Element type" string is parsed.

    Lets callers extend support for new Signavio shape types without
    forking this module.
    """

    _ELEMENT_FACTORIES[raw_type] = factory


class _DiagramBuilder:
    """Accumulates the rows belonging to one diagram before finalising it."""

    __slots__ = ("kind", "description", "global_process_owner", "level", "risks_summary", "elements")

    def __init__(self) -> None:
        self.kind: DiagramKind = DiagramKind.UNKNOWN
        self.description: str | None = None
        self.global_process_owner: str | None = None
        self.level: str | None = None
        self.risks_summary: RisksSummary = RisksSummary()
        self.elements: list[Element] = []

    def apply_meta_row(self, row: RawRow, kind: DiagramKind) -> None:
        self.kind = kind
        self.description = row.description
        self.global_process_owner = row.global_process_owner
        self.level = row.level
        self.risks_summary = parse_risks_summary(row.risks)

    def build(self, name: str) -> Diagram:
        return Diagram(
            name=name,
            kind=self.kind,
            description=self.description,
            global_process_owner=self.global_process_owner,
            level=self.level,
            risks_summary=self.risks_summary,
            elements=tuple(self.elements),
        )


def parse_rows(rows: Sequence[tuple]) -> ProcessReport:
    """Transform raw worksheet rows into a fully typed :class:`ProcessReport`."""

    header_row_index = find_header_row(rows)
    meta = parse_report_meta(rows, header_row_index)

    builders: dict[str, _DiagramBuilder] = {}
    order: list[str] = []
    unknown_types: set[str] = set()

    for mapping in rows_to_mappings(rows, header_row_index):
        try:
            row = RawRow.model_validate(mapping)
        except ValidationError:
            # Blank separator rows or malformed data: skip rather than abort
            # parsing the rest of a multi-thousand-row report.
            continue

        builder = builders.get(row.diagram)
        if builder is None:
            builder = _DiagramBuilder()
            builders[row.diagram] = builder
            order.append(row.diagram)

        diagram_kind = _DIAGRAM_META_TYPES.get(row.element_type)
        if diagram_kind is not None:
            builder.apply_meta_row(row, diagram_kind)
            continue

        notation = notation_for(row.element_type)
        factory = _ELEMENT_FACTORIES.get(row.element_type)
        if factory is None:
            unknown_types.add(row.element_type)
            factory = build_unknown
        builder.elements.append(factory(row, notation))

    diagrams = tuple(builders[name].build(name) for name in order)
    return ProcessReport(meta=meta, diagrams=diagrams, unknown_element_types=frozenset(unknown_types))
