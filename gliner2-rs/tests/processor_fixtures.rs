//! Cross-checked against the **real** upstream `gliner2.processor.SchemaTransformer`
//! (torch/transformers installed in the verification sandbox specifically for this),
//! driven with a small synthetic BPE tokenizer (`fixtures/tiny_tokenizer.json`, trained
//! locally with the Python `tokenizers` package, no network involved) so the oracle
//! doesn't depend on downloading the real GLiNER2 model/tokenizer.
//!
//! Regenerate fixtures with the script recorded in this file's git history / PR
//! description if the tokenizer or test cases ever change.

use candle_core::{Device, Tensor};
use gliner2::processor::{SchemaEncoder, TaskType, TokenPooling};
use gliner2::schema::{
    EntityTypesArg, FieldOptions, LabelsArg, RelationTypesArg, Schema, StructureBuilder,
};
use tokenizers::Tokenizer;

fn make_encoder() -> SchemaEncoder {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/tiny_tokenizer.json"
    );
    let tokenizer = Tokenizer::from_file(path).expect("load tiny tokenizer");
    SchemaEncoder::new(tokenizer, TokenPooling::First).expect("build encoder")
}

#[test]
fn entities_with_description_matches_python_oracle() {
    let encoder = make_encoder();
    let mut schema = Schema::new();
    schema.entities(EntityTypesArg::WithMeta(vec![
        (
            "company".to_string(),
            gliner2::schema::EntityMeta {
                dtype: gliner2::schema::Dtype::List,
                threshold: None,
                description: Some("a business".to_string()),
            },
        ),
        ("person".to_string(), Default::default()),
    ]));
    let doc = schema.build();

    let rec = encoder
        .transform_record("Apple hired Tim Cook in Cupertino.", &doc, None)
        .unwrap();

    let expected_input_ids: Vec<u32> = vec![
        3, 222, 45, 38, 38, 98, 229, 181, 158, 7, 11, 12, 31, 29, 51, 98, 29, 3, 224, 181, 158,
        224, 190, 4, 4, 221, 179, 18, 19, 28, 15, 14, 73, 182, 51, 183, 154, 6,
    ];
    assert_eq!(rec.input_ids, expected_input_ids);
    assert_eq!(
        rec.text_tokens,
        vec!["apple", "hired", "tim", "cook", "in", "cupertino", "."]
    );
    assert_eq!(
        rec.schema_tokens_list,
        vec![vec![
            "(".to_string(),
            "[P]".to_string(),
            "entities [DESCRIPTION] company: a business".to_string(),
            "(".to_string(),
            "[E]".to_string(),
            "company".to_string(),
            "[E]".to_string(),
            "person".to_string(),
            ")".to_string(),
            ")".to_string(),
        ]]
    );
    assert_eq!(rec.task_types, vec![TaskType::Entities]);
    assert_eq!(rec.start_token_idx, vec![0, 6, 12, 16, 21, 24, 33]);
    assert_eq!(rec.end_token_idx, vec![5, 11, 15, 20, 23, 33, 34]);
    assert_eq!(rec.schema_special_positions, vec![vec![1, 18, 21]]);

    let expected_buckets: Vec<Vec<usize>> = vec![
        vec![26],
        vec![27, 28, 29, 30, 31],
        vec![32],
        vec![33],
        vec![34],
        vec![35, 36],
        vec![37],
    ];
    assert_eq!(rec.text_word_subword_positions, expected_buckets);
}

#[test]
fn structure_with_choice_field_matches_python_oracle() {
    let encoder = make_encoder();
    let mut schema = Schema::new();
    schema.add_structure(
        StructureBuilder::new("restaurant")
            .field(
                "seating",
                FieldOptions::default().with_choices(["indoor", "outdoor"]),
            )
            .field("price", FieldOptions::default()),
    );
    let doc = schema.build();

    let rec = encoder
        .transform_record("We want indoor seating and cheap price.", &doc, None)
        .unwrap();

    let expected_input_ids: Vec<u32> = vec![
        3, 222, 137, 178, 30, 3, 223, 192, 223, 219, 4, 4, 221, 3, 137, 178, 30, 7, 192, 3, 169,
        37, 217, 4, 4, 33, 15, 33, 43, 30, 169, 192, 43, 14, 201, 219, 6,
    ];
    assert_eq!(rec.input_ids, expected_input_ids);
    assert_eq!(
        rec.text_tokens,
        vec![
            "(",
            "restaurant:",
            "seating",
            "(",
            "indoor",
            "|",
            "outdoor",
            ")",
            ")",
            "we",
            "want",
            "indoor",
            "seating",
            "and",
            "cheap",
            "price",
            "."
        ]
    );
    assert_eq!(
        rec.schema_tokens_list,
        vec![vec![
            "(".to_string(),
            "[P]".to_string(),
            "restaurant".to_string(),
            "(".to_string(),
            "[C]".to_string(),
            "seating".to_string(),
            "[C]".to_string(),
            "price".to_string(),
            ")".to_string(),
            ")".to_string(),
        ]]
    );
    assert_eq!(rec.task_types, vec![TaskType::JsonStructures]);
    // NB: start/end_token_idx cover only the real words (prefix has no char offsets) —
    // matches the python oracle's `start_token_idx`/`end_token_idx` exactly (they are
    // built before the prefix is prepended to `text_tokens` upstream too).
    assert_eq!(rec.start_token_idx, vec![0, 3, 8, 15, 23, 27, 33, 38]);
    assert_eq!(rec.end_token_idx, vec![2, 7, 14, 22, 26, 32, 38, 39]);
    assert_eq!(rec.schema_special_positions, vec![vec![1, 6, 8]]);
    // Prefix occupies text_tokens[0..9) (9 tokens: "(","restaurant:","seating","(","indoor","|","outdoor",")",")"),
    // matching text_tokens.len() (17) - start_token_idx.len() (8) == 9.
    assert_eq!(rec.text_tokens.len() - rec.start_token_idx.len(), 9);
}

#[test]
fn classification_with_label_descriptions_matches_python_oracle() {
    let encoder = make_encoder();
    let mut schema = Schema::new();
    schema.classification(
        "sentiment",
        LabelsArg::WithDescriptions(vec![
            ("positive".to_string(), "good".to_string()),
            ("negative".to_string(), "bad".to_string()),
        ]),
        false,
        0.5,
    );
    let doc = schema.build();

    let rec = encoder
        .transform_record("This is great.", &doc, None)
        .unwrap();

    let expected_input_ids: Vec<u32> = vec![
        3, 222, 139, 195, 229, 188, 153, 7, 105, 25, 14, 229, 173, 42, 7, 12, 78, 3, 226, 188, 153,
        226, 173, 42, 4, 4, 221, 30, 18, 19, 29, 19, 29, 17, 28, 15, 11, 30, 6,
    ];
    assert_eq!(rec.input_ids, expected_input_ids);
    assert_eq!(rec.text_tokens, vec!["this", "is", "great", "."]);
    assert_eq!(
        rec.schema_tokens_list,
        vec![vec![
            "(".to_string(),
            "[P]".to_string(),
            "sentiment [DESCRIPTION] positive: good [DESCRIPTION] negative: bad".to_string(),
            "(".to_string(),
            "[L]".to_string(),
            "positive".to_string(),
            "[L]".to_string(),
            "negative".to_string(),
            ")".to_string(),
            ")".to_string(),
        ]]
    );
    assert_eq!(rec.task_types, vec![TaskType::Classifications]);
    assert_eq!(rec.schema_special_positions, vec![vec![1, 18, 21]]);
}

#[test]
fn relations_matches_python_oracle() {
    let encoder = make_encoder();
    let mut schema = Schema::new();
    schema.relations(RelationTypesArg::from(vec!["works_for"]), None);
    let doc = schema.build();

    let rec = encoder
        .transform_record("Tim works for Apple.", &doc, None)
        .unwrap();

    let expected_input_ids: Vec<u32> = vec![
        3, 222, 151, 211, 3, 225, 157, 225, 177, 4, 4, 221, 73, 151, 113, 16, 39, 179, 6,
    ];
    assert_eq!(rec.input_ids, expected_input_ids);
    assert_eq!(rec.text_tokens, vec!["tim", "works", "for", "apple", "."]);
    assert_eq!(
        rec.schema_tokens_list,
        vec![vec![
            "(".to_string(),
            "[P]".to_string(),
            "works_for".to_string(),
            "(".to_string(),
            "[R]".to_string(),
            "head".to_string(),
            "[R]".to_string(),
            "tail".to_string(),
            ")".to_string(),
            ")".to_string(),
        ]]
    );
    assert_eq!(rec.task_types, vec![TaskType::Relations]);
    assert_eq!(rec.schema_special_positions, vec![vec![1, 5, 7]]);
}

#[test]
fn unicode_text_char_offsets_match_python_oracle() {
    let encoder = make_encoder();
    let mut schema = Schema::new();
    schema.entities(EntityTypesArg::from(vec!["person"]));
    let doc = schema.build();

    let rec = encoder
        .transform_record("café owner André smiled.", &doc, None)
        .unwrap();

    let expected_input_ids: Vec<u32> = vec![
        3, 222, 45, 38, 38, 98, 3, 224, 190, 4, 4, 221, 13, 11, 16, 0, 25, 150, 49, 43, 14, 28, 0,
        29, 23, 19, 52, 14, 6,
    ];
    assert_eq!(rec.input_ids, expected_input_ids);
    // Python's `len()`/slicing is code-point based; these must be char offsets,
    // not byte offsets (both "café" and "andré" contain a 2-byte, 1-char é).
    assert_eq!(
        rec.text_tokens,
        vec!["café", "owner", "andré", "smiled", "."]
    );
    assert_eq!(rec.start_token_idx, vec![0, 5, 11, 17, 23]);
    assert_eq!(rec.end_token_idx, vec![4, 10, 16, 23, 24]);
    assert_eq!(rec.schema_special_positions, vec![vec![1, 7]]);
}

/// End-to-end shape check for `pad_batch` + `extract_embeddings`: not an
/// oracle comparison (no real encoder weights available in this sandbox —
/// see the crate README), but confirms the batching/gather plumbing lines
/// up correctly with a fabricated encoder output of the right shape.
#[test]
fn extract_embeddings_shapes_match_batch_metadata() {
    let encoder = make_encoder();
    let mut schema = Schema::new();
    schema.entities(EntityTypesArg::from(vec!["company", "person"]));
    let doc = schema.build();

    let rec1 = encoder
        .transform_record("Apple hired Tim Cook.", &doc, None)
        .unwrap();
    let rec2 = encoder
        .transform_record("Google hired Bob.", &doc, None)
        .unwrap();
    let device = Device::Cpu;
    let batch = encoder.pad_batch(&[rec1, rec2], &device).unwrap();

    let (batch_size, seq_len) = batch.input_ids.dims2().unwrap();
    let hidden = 6usize;
    let fake_encoder_output =
        Tensor::randn(0f32, 1f32, (batch_size, seq_len, hidden), &device).unwrap();

    let (word_embs, schema_embs) = encoder
        .extract_embeddings(&fake_encoder_output, &batch)
        .unwrap();

    assert_eq!(word_embs.len(), 2);
    for (i, we) in word_embs.iter().enumerate() {
        assert_eq!(we.dims(), &[batch.text_tokens[i].len(), hidden]);
    }

    assert_eq!(schema_embs.len(), 2);
    for (i, sample_schema_embs) in schema_embs.iter().enumerate() {
        assert_eq!(sample_schema_embs.len(), batch.schema_tokens_list[i].len());
        for (j, emb) in sample_schema_embs.iter().enumerate() {
            // [P] + one marker per field ("company", "person") == 3 rows.
            assert_eq!(
                emb.dims(),
                &[batch.schema_special_positions[i][j].len(), hidden]
            );
            assert_eq!(emb.dim(0).unwrap(), 3);
        }
    }
}
