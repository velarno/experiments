# gliner2 (Rust port)

A Rust port of [GLiNER2](https://github.com/fastino-ai/GLiNER2) — a single
DeBERTa-v2/v3-backed model that does schema-driven **named entity
recognition**, **text classification**, **structured JSON extraction**, and
**relation extraction** in one forward pass.

This is an **inference-only** port built on [`candle`](https://github.com/huggingface/candle)
(`candle-transformers`' `DebertaV2Model` for the backbone, hand-ported
GLiNER2-specific heads on top). It is not a Python binding — it's a from-scratch
Rust reimplementation of the extraction pipeline, verified piece-by-piece
against the real upstream Python library (see [Testing](#testing) below).

## Scope

**Included** — the full inference-time schema system, ported from
`gliner2.inference.engine.GLiNER2` and `gliner2.inference.schema.Schema`:

- `extract_entities` / `batch_extract_entities` / `extract_entities_long` / `batch_extract_entities_long`
- `classify_text` / `batch_classify_text`
- `extract_json` / `batch_extract_json`
- `extract_relations` / `batch_extract_relations`
- `extract` / `batch_extract` / `extract_long` / `batch_extract_long` (schema-driven, mixing all task types in one call)
- `Schema` builder (`entities`, `classification`, `structure`/`add_structure`, `relations`, `from_dict`, `from_json`, `to_dict`) and `RegexValidator`

**Excluded**, per the porting brief:

- `gliner2.api_client` / `GLiNER2.from_api` — the hosted/cloud API client.
- `gliner2.training.*`, `old_trainer.py`, LoRA adapter methods
  (`apply_lora`/`load_adapter`/`unload_adapter`/`merge_lora`/`save_adapter`),
  `push_to_hub`, `save_pretrained`, `quantize()`, `compile()` — training,
  fine-tuning, and deployment tooling, not extraction functionality.

## Quick start

```rust
use gliner2::{EntityTypesArg, ExtractOptions, GLiNER2};

let model = GLiNER2::from_pretrained("fastino/gliner2-base-v1")?;

let result = model.extract_entities(
    "Apple CEO Tim Cook announced the iPhone 15 launch in Cupertino.",
    EntityTypesArg::from(vec!["company", "person", "product", "location"]),
    &ExtractOptions::default(),
)?;

println!("{}", serde_json::to_string_pretty(&result)?);
```

`from_pretrained` accepts either a local directory (containing `config.json`,
`encoder_config/config.json`, `tokenizer.json`, `model.safetensors` — the same
files Python's `Extractor.from_pretrained` reads) or a Hugging Face Hub repo
id, downloaded via [`hf-hub`](https://docs.rs/hf-hub) on first use.

See `examples/extract_entities.rs` for a runnable CLI, and
`examples/full_schema.rs` for combining entities + classification +
structured fields + relations in a single schema/call, mirroring the
Python README's combined-schema example:

```sh
cargo run --example extract_entities -- fastino/gliner2-base-v1
cargo run --example full_schema -- fastino/gliner2-base-v1
```

## Result shape

Every extraction method returns `ExtractResult` (a `serde_json::Value`),
mirroring Python's dynamically-shaped `Dict[str, Any]` — the same JSON shape
the Python library produces, including the `include_confidence`/
`include_spans` flag-dependent formatting and the `relation_extraction`
sub-object for relation results.

## Design deviations from upstream (and why)

- **`StructureBuilder` is a consuming builder, not Python's fluent
  auto-finish.** Python's `schema.structure("x").field("a")` works because
  `StructureBuilder.__getattr__` dynamically redirects back to `Schema` the
  moment a `Schema`-only attribute is touched. Rust's borrow checker doesn't
  support that. Here, `StructureBuilder::new("x").field("a", opts).field("b", opts)`
  builds a structure, and you commit it explicitly with
  `schema.add_structure(builder)`. Every schema shape upstream can build is
  still reachable — only the chaining syntax changes.
- **Deterministic `json_structures` field order.** Upstream's
  `_process_json_structures` unions field names across occurrences via
  Python's `set(...)`, whose iteration order depends on (randomized-by-default)
  string hashing — i.e. even upstream's prompt field order isn't fully
  deterministic across process restarts. This port uses first-seen insertion
  order instead, which matches upstream exactly in the common case of one
  occurrence per structure (`extract_json`'s usage pattern) and is otherwise
  strictly more predictable.
- **`format_results=false` uses a Rust-specific JSON encoding.** Python's raw
  (pre-`format_results`) dict contains real tuples for classification/relation
  results, which have no canonical JSON shape. `format_results: true` (the
  default) reproduces the documented Python output exactly; the raw encoding
  used when `false` is documented in `engine.rs::raw_result_to_value` and is a
  reasonable, but Rust-specific, choice.
- **A faithfully-reproduced upstream quirk, not a deviation:** when
  `format_results=true` (the default), two occurrences of the *same entity
  text* at *different positions* collapse to one in `entities`/structure
  list-dtype fields (`_format_entity_dict`/`_format_struct` dedup by text
  alone on the real dict/string-shaped code path, even though span-level
  overlap dedup earlier in the pipeline would have kept both). This is
  reproduced exactly — see `engine.rs`'s
  `format_entity_dict_dedupes_by_text_only_dropping_distinct_positions` test,
  verified against the real Python method.
- **Only `deberta-v2` (which also covers DeBERTa-v3, same runtime module
  class) backbones are supported.** Python's `Extractor` loads any
  `AutoModel` architecture; this port hard-codes `candle-transformers`'
  `DebertaV2Model` and fails fast with a clear error if a checkpoint's
  `encoder_config/config.json` declares a different `model_type`, rather than
  silently producing wrong output.

## Testing

This crate was developed in a network-restricted sandbox that can reach
`crates.io`/`pypi.org` but not `huggingface.co`, so no real GLiNER2 checkpoint
could be downloaded during development. Verification strategy:

- **Pure logic** (word splitting, schema building, chunk splitting/merging,
  prompt/subword construction, span-finding/formatting/dedup rules) is
  unit-tested directly against the **real upstream Python library** — either
  the torch-free modules (`gliner2.inference.chunking`, `gliner2.inference.schema`)
  or, with `torch`/`transformers`/`peft` installed, the real
  `SchemaTransformer`/`GLiNER2` methods called directly (bypassing model
  loading — these methods don't touch model weights). Run:

  ```sh
  cargo test
  ```

- **Tensor math** (encoder forward pass, span/count heads) is shape-tested
  with randomly-initialized weights (`cargo test --lib`), but **cannot** be
  numerically verified against real weights in this environment. The
  `CountLSTMv2`/`CountLSTMoE` heads and the classification/relation/
  json-structure task types in particular are ported by careful reading of
  `gliner2/layers.py`/`gliner2/model.py`/`gliner2/inference/engine.py`, not
  execution.
- Once you have a real checkpoint, run the end-to-end integration test:

  ```sh
  GLINER2_TEST_MODEL_DIR=/path/to/gliner2-base-v1 \
    cargo test --test model_integration -- --ignored --nocapture
  ```

  (or point it at a Hub repo id, e.g. `fastino/gliner2-base-v1`, to download
  on first run). Please report any numerical/behavioral mismatch you find —
  the pure-logic pieces have a strong oracle-verified foundation, but the
  tensor pipeline has not been exercised against real weights.

## License

Apache-2.0, matching upstream GLiNER2.
