from __future__ import annotations

import io
from collections.abc import Sequence

import openpyxl
import pytest

HEADER = [
    "Diagram",
    "Element",
    "Element type",
    "Description",
    "accountable",
    "Business Area",
    "Business capability",
    "consulted",
    "Global Process Owner",
    "informed",
    "IT System (automatic)",
    "IT System (manually)",
    "KPIs",
    "Level",
    "Local Process",
    "Related documents",
    "Risk",
    "Risks",
    "SAP sub-module",
]

_SNAKE_TO_HEADER = {
    "description": "Description",
    "accountable": "accountable",
    "business_area": "Business Area",
    "business_capability": "Business capability",
    "consulted": "consulted",
    "global_process_owner": "Global Process Owner",
    "informed": "informed",
    "it_system_automatic": "IT System (automatic)",
    "it_system_manual": "IT System (manually)",
    "kpis": "KPIs",
    "level": "Level",
    "local_process": "Local Process",
    "related_documents": "Related documents",
    "risk": "Risk",
    "risks": "Risks",
    "sap_sub_module": "SAP sub-module",
}


def make_row(diagram: str, element: str, element_type: str, **overrides: object) -> list[object]:
    """Build one worksheet row (in HEADER column order) with named overrides."""

    values: dict[str, object] = dict.fromkeys(HEADER)
    values["Diagram"] = diagram
    values["Element"] = element
    values["Element type"] = element_type
    for key, value in overrides.items():
        header_key = _SNAKE_TO_HEADER.get(key)
        if header_key is None:
            raise KeyError(f"unknown column override {key!r}")
        values[header_key] = value
    return [values[h] for h in HEADER]


def build_workbook_bytes(
    data_rows: Sequence[Sequence[object]],
    *,
    meta: dict[str, str] | None = None,
    sheet_title: str = "Process characteristics",
    include_header: bool = True,
) -> bytes:
    if meta is None:
        meta = {
            "Report: ": "Process characteristics",
            "Date: ": "29.06.2026",
            "Time: ": "13:33:42",
            "User: ": "Tester",
            "Workspace: ": "Acme",
        }
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = sheet_title
    for label, value in meta.items():
        worksheet.append([label, value])
    worksheet.append([])
    if include_header:
        worksheet.append(HEADER)
    for row in data_rows:
        worksheet.append(list(row))
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def sample_rows() -> list[list[object]]:
    rows: list[list[object]] = []

    # Diagram A: BPMN, references diagram B (fuzzy) and a cyclic-back subprocess.
    rows.append(
        make_row(
            "Order to Cash (L2)",
            "Diagram level",
            "BPMN-Diagram (BPMN 2.0)",
            description="Top level O2C process.",
            global_process_owner="Grace Owner",
            risks="Number of Risks defined: 3\nNumber of Controls defined: 2",
        )
    )
    rows.append(make_row("Order to Cash (L2)", "Start", "Start Event (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "Company", "Pool (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "Sales", "Lane (BPMN 2.0)"))
    rows.append(
        make_row(
            "Order to Cash (L2)",
            "Create Order",
            "Task (BPMN 2.0)",
            accountable="Alice, Bob",
            consulted="Carol",
            it_system_manual="SAP ECC\nExcel",
            risks="Number of Risks defined: 1\nNumber of Controls defined: 0",
            sap_sub_module="SD",
        )
    )
    rows.append(make_row("Order to Cash (L2)", "Check Stock?", "Exclusive (XOR) Gateway (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "Split Work", "Parallel Gateway (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "Either Path", "Inclusive Gateway (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "Order Form", "Data Object (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "Process Payment", "Collapsed Subprocess (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "Unmatched Sub Step", "Collapsed Subprocess (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "New Fancy Shape", "Interrupting Boundary Event (BPMN 2.0)"))
    rows.append(make_row("Order to Cash (L2)", "End", "End Event (BPMN 2.0)"))

    # Diagram B: fuzzy-matches "Process Payment" subprocess, itself loops back to A.
    rows.append(
        make_row(
            "1 Process Payment Details (L3)",
            "Diagram level",
            "BPMN-Diagram (BPMN 2.0)",
            description="Payment sub-process.",
            level="Level 3",
        )
    )
    rows.append(make_row("1 Process Payment Details (L3)", "Start Payment", "Start Event (BPMN 2.0)"))
    rows.append(make_row("1 Process Payment Details (L3)", "Charge Card", "Task (BPMN 2.0)"))
    rows.append(
        make_row(
            "1 Process Payment Details (L3)",
            "Back To Order To Cash",
            "Collapsed Subprocess (BPMN 2.0)",
        )
    )
    rows.append(make_row("1 Process Payment Details (L3)", "End Payment", "End Event (BPMN 2.0)"))

    # Diagram C: unrelated, used for ranking/exact-match tests.
    rows.append(
        make_row(
            "Unrelated Diagram",
            "Diagram level",
            "BPMN-Diagram (BPMN 2.0)",
            description="Nothing to do with the above.",
        )
    )
    rows.append(make_row("Unrelated Diagram", "Do Something Else", "Task (BPMN 2.0)"))

    # Diagram D: value-chain notation.
    rows.append(
        make_row(
            "Value Chain Overview",
            "Diagram level",
            "Diagram (Value Chain)",
            description="High level value chain.",
        )
    )
    rows.append(make_row("Value Chain Overview", "Source", "Process (Value Chain)"))
    rows.append(make_row("Value Chain Overview", "Make", "Collapsed Process (Value Chain)"))
    rows.append(make_row("Value Chain Overview", "Notes", "Group (Value Chain)"))

    # Diagram E: no "Diagram level" meta row at all (defensive fallback).
    rows.append(make_row("No Meta Diagram", "Lonely Task", "Task (BPMN 2.0)"))

    # A malformed row (missing Diagram) that must be skipped, not crash the parse.
    rows.append([None, "Orphan Element", "Task (BPMN 2.0)"] + [None] * (len(HEADER) - 3))

    # A fully blank row, also must be skipped.
    rows.append([None] * len(HEADER))

    return rows


@pytest.fixture
def sample_workbook_bytes(sample_rows: list[list[object]]) -> bytes:
    return build_workbook_bytes(sample_rows)
