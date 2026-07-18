//! End-to-end integration test against a **real** downloaded GLiNER2
//! checkpoint. Ignored by default — this sandbox's network policy blocks
//! `huggingface.co`, so it cannot be exercised here (see the crate README).
//!
//! To run it yourself once you have model weights (either downloaded ahead
//! of time to a local directory, or reachable via the Hugging Face Hub):
//!
//! ```sh
//! # Local directory (config.json, encoder_config/config.json, tokenizer.json,
//! # model.safetensors — the same files `Extractor.from_pretrained` reads):
//! GLINER2_TEST_MODEL_DIR=/path/to/gliner2-base-v1 \
//!   cargo test --test model_integration -- --ignored --nocapture
//!
//! # Hugging Face Hub repo id (downloads on first run):
//! GLINER2_TEST_MODEL_DIR=fastino/gliner2-base-v1 \
//!   cargo test --test model_integration -- --ignored --nocapture
//! ```
//!
//! If `GLINER2_TEST_MODEL_DIR` is unset, the test fails with a message
//! explaining how to set it, rather than silently passing.

use gliner2::{EntityTypesArg, ExtractOptions, GLiNER2};

fn model_dir() -> String {
    std::env::var("GLINER2_TEST_MODEL_DIR").expect(
        "set GLINER2_TEST_MODEL_DIR to a local GLiNER2 checkpoint directory \
         or a Hugging Face Hub repo id (e.g. fastino/gliner2-base-v1) to run this test",
    )
}

#[test]
#[ignore = "requires a real GLiNER2 checkpoint; see module docs"]
fn extract_entities_end_to_end() {
    let model = GLiNER2::from_pretrained(&model_dir()).expect("load model");

    let text = "Apple CEO Tim Cook announced the iPhone 15 launch in Cupertino on September 12.";
    let entity_types =
        EntityTypesArg::from(vec!["company", "person", "product", "location", "date"]);

    let result = model
        .extract_entities(text, entity_types, &ExtractOptions::default())
        .expect("extract_entities");

    let entities = result
        .get("entities")
        .expect("result has an \"entities\" key")
        .as_object()
        .expect("entities is an object");

    // Structural sanity checks — this is a real model, so we don't assert
    // exact predictions, just that the pipeline produced well-formed,
    // in-bounds output.
    for (label, spans) in entities {
        let spans = spans
            .as_array()
            .unwrap_or_else(|| panic!("{label} should be a list of spans"));
        for span in spans {
            let text_val = span
                .as_str()
                .unwrap_or_else(|| panic!("{label} span should be plain text by default"));
            assert!(
                text.contains(text_val),
                "extracted span {text_val:?} for {label} not found verbatim in source text"
            );
        }
    }

    println!("{}", serde_json::to_string_pretty(&result).unwrap());
}

#[test]
#[ignore = "requires a real GLiNER2 checkpoint; see module docs"]
fn extract_entities_with_spans_round_trip() {
    let model = GLiNER2::from_pretrained(&model_dir()).expect("load model");

    let text = "Apple CEO Tim Cook announced the iPhone 15 launch in Cupertino.";
    let entity_types = EntityTypesArg::from(vec!["company", "person", "product", "location"]);
    let opts = ExtractOptions {
        include_spans: true,
        include_confidence: true,
        ..ExtractOptions::default()
    };

    let result = model
        .extract_entities(text, entity_types, &opts)
        .expect("extract_entities");
    let entities = result
        .get("entities")
        .expect("entities key")
        .as_object()
        .expect("entities object");

    for (label, spans) in entities {
        for span in spans.as_array().expect("list of span dicts") {
            let obj = span
                .as_object()
                .unwrap_or_else(|| panic!("{label} span should be a dict when include_spans=true"));
            let text_val = obj["text"].as_str().expect("text field");
            let start = obj["start"].as_i64().expect("start field") as usize;
            let end = obj["end"].as_i64().expect("end field") as usize;
            let confidence = obj["confidence"].as_f64().expect("confidence field");

            let sliced: String = text.chars().skip(start).take(end - start).collect();
            assert_eq!(
                sliced, text_val,
                "char-offset span for {label} must match the reported text exactly"
            );
            assert!(
                (0.0..=1.0).contains(&confidence),
                "confidence must be a probability"
            );
        }
    }
}
