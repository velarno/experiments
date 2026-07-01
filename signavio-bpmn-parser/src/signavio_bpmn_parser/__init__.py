"""Parse SAP Signavio "attribute report" exports into typed structures.

Quick start::

    from signavio_bpmn_parser import parse_report

    report = parse_report("attributesreport.xlsx")
    diagram = report.diagrams[0]
    unrolled = report.unroll(diagram)

See :func:`parse_report` for accepted input types and
:class:`~signavio_bpmn_parser.models.ProcessReport` for the resulting
object's API (``find_diagrams``, ``resolve_subprocess``, ``unroll``).
"""

from .api import parse_report
from .exceptions import (
    DiagramNotFoundError,
    SignavioParserError,
    SourceLoadError,
    WorkbookFormatError,
)
from .matching import MatchResult, find_best_matches, normalize_name
from .models import (
    DataObject,
    Diagram,
    DiagramKind,
    Element,
    ElementKind,
    Event,
    EventKind,
    Gateway,
    GatewayKind,
    Group,
    Lane,
    Pool,
    ProcessReport,
    RaciInfo,
    ReportMeta,
    RisksSummary,
    SimpleElement,
    Subprocess,
    Task,
    UnknownElement,
)
from .resolver import DiagramLookup, SubprocessResolver
from .unroll import DiagramUnroller, UnresolvedSubprocess, UnrolledDiagram, UnrolledElement

__all__ = [
    "parse_report",
    "SignavioParserError",
    "SourceLoadError",
    "WorkbookFormatError",
    "DiagramNotFoundError",
    "MatchResult",
    "find_best_matches",
    "normalize_name",
    "DataObject",
    "Diagram",
    "DiagramKind",
    "Element",
    "ElementKind",
    "Event",
    "EventKind",
    "Gateway",
    "GatewayKind",
    "Group",
    "Lane",
    "Pool",
    "ProcessReport",
    "RaciInfo",
    "ReportMeta",
    "RisksSummary",
    "SimpleElement",
    "Subprocess",
    "Task",
    "UnknownElement",
    "DiagramLookup",
    "SubprocessResolver",
    "DiagramUnroller",
    "UnresolvedSubprocess",
    "UnrolledDiagram",
    "UnrolledElement",
]
