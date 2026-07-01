# signavio-bpmn-parser

A lightweight Python library for parsing SAP Signavio **"attribute
report"** exports (`.xlsx`) into typed, structured BPMN/value-chain
objects — and for flattening ("unrolling") diagrams that reference
subprocesses into diagrams containing only simple elements (tasks,
gateways, events, pools, lanes, ...).

Requires Python 3.11+. Only two runtime dependencies: `pydantic` and
`openpyxl`.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```python
from signavio_bpmn_parser import parse_report

# source can be a path, an http(s) URL, a BytesIO, or raw bytes
report = parse_report("attributesreport_2026_Sandbox.xlsx")

for diagram in report.diagrams:
    print(diagram.name, diagram.kind, len(diagram.tasks), "tasks")

# Fuzzy-find a diagram by (approximate) name
matches = report.find_diagrams("Implement Spend Category Strategy", limit=3)
for match in matches:
    print(match.score, match.diagram.name)

# Resolve a specific subprocess shape to the diagram it expands into
diagram = report.diagrams[0]
for subprocess in diagram.subprocesses:
    target = report.resolve_subprocess(subprocess)
    print(subprocess.name, "->", target.name if target else "no match")

# Unroll a diagram: inline every resolvable subprocess recursively
unrolled = report.unroll(diagram)  # or report.unroll("diagram name")
print(unrolled.is_fully_unrolled, len(unrolled.elements), len(unrolled.unresolved))
```

## Design

* **Parse, don't validate** — the only place that trusts raw spreadsheet
  cell values is `raw.RawRow` (`model_validate`); everything downstream
  operates on fully typed, immutable pydantic models. Free-text cells
  that encode structured data (e.g. `"Number of Risks defined: 1"`) are
  parsed into structured fields (`RisksSummary`) at that same boundary.
* **Element kinds are a discriminated union** (`Task`, `Subprocess`,
  `Gateway`, `Event`, `Pool`, `Lane`, `DataObject`, `Group`, plus an
  `UnknownElement` fallback for shape types not yet mapped) so callers get
  exhaustive `match`/`isinstance` handling instead of stringly-typed
  branching.
* **Open/closed element parsing** — new "Element type" strings can be
  supported via `parser.register_element_factory(...)` without modifying
  the library.
* **Dependency inversion for matching/unrolling** — `SubprocessResolver`
  and `DiagramUnroller` depend on a small `DiagramLookup` protocol, not on
  the concrete `ProcessReport`, so they're independently testable.
* **Fuzzy subprocess matching** is deliberately simple today (stdlib
  `difflib`, name normalization that strips level suffixes like `(L3)`
  and leading hierarchy numbering like `"3.2.1 "`) — swappable later
  without changing call sites.
* **Unrolling** is cycle- and depth-guarded: unresolved or cyclic
  subprocess references are reported in `UnrolledDiagram.unresolved`
  rather than raising or looping forever.

## Layout

```
src/signavio_bpmn_parser/
    models.py     domain model (Element union, Diagram, ProcessReport)
    raw.py        raw-row boundary (RawRow, header/meta detection)
    parser.py     raw rows -> ProcessReport
    loader.py     path / URL / BytesIO -> workbook rows
    matching.py   name normalization + fuzzy similarity
    resolver.py   SubprocessResolver (DiagramLookup protocol)
    unroll.py     DiagramUnroller (flattening)
    api.py        parse_report() entry point
```

## Testing

```bash
pytest --cov
```

Coverage is configured to fail under 70% (`pyproject.toml`); tests use
synthetic in-memory workbooks built with `openpyxl` (no real client data
is bundled with this library).
