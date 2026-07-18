//! Demonstrates the full schema system (entities + classification +
//! structured JSON + relations) in one call, mirroring the Python README's
//! combined-schema example:
//!
//! ```python
//! schema = (
//!     extractor.create_schema()
//!     .entities(["person", "company"])
//!     .classification("sentiment", ["positive", "negative", "neutral"])
//!     .structure("restaurant")
//!         .field("name")
//!         .field("cuisine")
//!     .relations(["works_for"])
//! )
//! results = extractor.extract(text, schema, include_confidence=True)
//! ```
//!
//! Run with a local model directory or a Hugging Face Hub repo id:
//!
//! ```sh
//! cargo run --example full_schema -- fastino/gliner2-base-v1
//! ```

use gliner2::schema::{FieldOptions, StructureBuilder};
use gliner2::{EntityTypesArg, ExtractOptions, GLiNER2, LabelsArg};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repo_or_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "fastino/gliner2-base-v1".to_string());

    eprintln!("Loading model from {repo_or_dir:?}...");
    let model = GLiNER2::from_pretrained(&repo_or_dir)?;

    let text = "Tim Cook, CEO of Apple, said the new Cafe Luna offers great indoor seating. \
                Customers love it.";

    let mut schema = model.create_schema();
    schema
        .entities(EntityTypesArg::from(vec!["person", "company"]))
        .classification(
            "sentiment",
            LabelsArg::from(vec!["positive", "negative", "neutral"]),
            false,
            0.5,
        )
        .relations(vec!["works_for"].into(), None);
    schema.add_structure(
        StructureBuilder::new("restaurant")
            .field("name", FieldOptions::default())
            .field(
                "seating",
                FieldOptions::default().with_choices(["indoor", "outdoor"]),
            ),
    );

    let opts = ExtractOptions {
        include_confidence: true,
        ..ExtractOptions::default()
    };
    let result = model.extract(text, schema, &opts)?;
    println!("{}", serde_json::to_string_pretty(&result)?);

    Ok(())
}
