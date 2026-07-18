//! Minimal entity-extraction example, mirroring the Python README's:
//!
//! ```python
//! extractor = GLiNER2.from_pretrained("fastino/gliner2-base-v1")
//! results = extractor.extract_entities(
//!     "Apple CEO Tim Cook announced the iPhone 15 launch in Cupertino.",
//!     ["company", "person", "product", "location"],
//! )
//! ```
//!
//! Run with a local model directory or a Hugging Face Hub repo id:
//!
//! ```sh
//! cargo run --example extract_entities -- fastino/gliner2-base-v1
//! cargo run --example extract_entities -- /path/to/local/gliner2-base-v1
//! ```
//!
//! Downloading a repo id requires network access to huggingface.co (not
//! available in every environment — see the crate README).

use gliner2::{EntityTypesArg, ExtractOptions, GLiNER2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repo_or_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "fastino/gliner2-base-v1".to_string());

    eprintln!("Loading model from {repo_or_dir:?}...");
    let model = GLiNER2::from_pretrained(&repo_or_dir)?;

    let text = "Apple CEO Tim Cook announced the iPhone 15 launch in Cupertino.";
    let entity_types = EntityTypesArg::from(vec!["company", "person", "product", "location"]);

    let result = model.extract_entities(text, entity_types, &ExtractOptions::default())?;
    println!("{}", serde_json::to_string_pretty(&result)?);

    Ok(())
}
