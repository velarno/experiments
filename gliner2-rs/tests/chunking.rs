//! Cross-checked against the actual upstream Python
//! `gliner2.inference.chunking` module (torch-free, run directly as an
//! oracle — see comments per test for the exact python invocation used).

use gliner2::chunking::{merge_chunk_results, split_text_into_chunks, TextChunk};
use serde_json::json;

#[test]
fn split_matches_python_oracle() {
    // python:
    //   text = ' '.join([f'word{i}' for i in range(20)]) + '.'
    //   split_text_into_chunks(text, chunk_size=8, chunk_overlap=2)
    let text: String = (0..20)
        .map(|i| format!("word{i}"))
        .collect::<Vec<_>>()
        .join(" ")
        + ".";
    assert_eq!(text.chars().count(), 130);

    let chunks = split_text_into_chunks(&text, 8, 2).unwrap();
    assert_eq!(chunks.len(), 4);

    let expected = [
        (
            "word0 word1 word2 word3 word4 word5 word6 word7",
            0,
            47,
            0,
            8,
        ),
        (
            "word6 word7 word8 word9 word10 word11 word12 word13",
            36,
            87,
            6,
            14,
        ),
        (
            "word12 word13 word14 word15 word16 word17 word18 word19",
            74,
            129,
            12,
            20,
        ),
        ("word18 word19.", 116, 130, 18, 21),
    ];

    for (chunk, (text, start_char, end_char, start_word, end_word)) in chunks.iter().zip(expected) {
        assert_eq!(chunk.text, text);
        assert_eq!(chunk.start_char, start_char);
        assert_eq!(chunk.end_char, end_char);
        assert_eq!(chunk.start_word, start_word);
        assert_eq!(chunk.end_word, end_word);
    }
}

#[test]
fn split_empty_text_yields_single_empty_chunk() {
    // python: split_text_into_chunks('', chunk_size=8, chunk_overlap=2) ->
    //   [TextChunk(text='', start_char=0, end_char=0, start_word=0, end_word=0)]
    let chunks = split_text_into_chunks("", 8, 2).unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].text, "");
    assert_eq!(chunks[0].start_char, 0);
    assert_eq!(chunks[0].end_char, 0);
}

#[test]
fn split_rejects_invalid_overlap() {
    assert!(split_text_into_chunks("hello world", 4, 4).is_err());
    assert!(split_text_into_chunks("hello world", 0, 0).is_err());
}

fn oracle_chunks() -> (String, TextChunk, TextChunk) {
    let original_text =
        "Apple hired Bob in Cupertino. Later Bob left Apple for Google.".to_string();
    let chunk1 = TextChunk {
        text: original_text.chars().take(30).collect(),
        start_char: 0,
        end_char: 30,
        start_word: 0,
        end_word: 6,
    };
    let n = original_text.chars().count();
    let chunk2 = TextChunk {
        text: original_text.chars().skip(20).collect(),
        start_char: 20,
        end_char: n,
        start_word: 4,
        end_word: 12,
    };
    (original_text, chunk1, chunk2)
}

#[test]
fn merge_with_confidence_and_spans_matches_python_oracle() {
    // python: see merge_chunk_results_oracle.py in this test's sibling comment;
    // chunk1/chunk2 cover [0,30) / [20,64) of `original_text`, each producing
    // chunk-local entity spans + a whole-doc classification field.
    let (original_text, chunk1, chunk2) = oracle_chunks();

    let r1 = json!({
        "entities": {
            "company": [{"text": "Apple", "confidence": 0.9, "start": 0, "end": 5}],
            "person": [{"text": "Bob", "confidence": 0.8, "start": 12, "end": 15}]
        },
        "sentiment": {"label": "neutral", "confidence": 0.6}
    });
    let r2 = json!({
        "entities": {
            "company": [
                {"text": "Apple", "confidence": 0.95, "start": 26, "end": 31},
                {"text": "Google", "confidence": 0.85, "start": 56, "end": 62}
            ],
            "person": [{"text": "Bob", "confidence": 0.7, "start": 17, "end": 20}]
        },
        "sentiment": {"label": "negative", "confidence": 0.75}
    });

    let merged =
        merge_chunk_results(&original_text, &[chunk1, chunk2], &[r1, r2], true, true).unwrap();

    let expected = json!({
        "entities": {
            "company": [
                {"text": "Apple", "confidence": 0.9, "start": 0, "end": 5},
                {"text": "pple ", "confidence": 0.95, "start": 46, "end": 51},
                {"text": "Google", "confidence": 0.85, "start": 76, "end": 82}
            ],
            "person": [
                {"text": "Bob", "confidence": 0.8, "start": 12, "end": 15},
                {"text": "ob ", "confidence": 0.7, "start": 37, "end": 40}
            ]
        },
        "sentiment": {"label": "negative", "confidence": 0.75}
    });

    assert_eq!(merged, expected);
}

#[test]
fn merge_without_confidence_or_spans_strips_to_plain_text() {
    let (original_text, chunk1, chunk2) = oracle_chunks();

    let r1 = json!({
        "entities": {
            "company": [{"text": "Apple", "confidence": 0.9, "start": 0, "end": 5}],
            "person": [{"text": "Bob", "confidence": 0.8, "start": 12, "end": 15}]
        },
        "sentiment": {"label": "neutral", "confidence": 0.6}
    });
    let r2 = json!({
        "entities": {
            "company": [
                {"text": "Apple", "confidence": 0.95, "start": 26, "end": 31},
                {"text": "Google", "confidence": 0.85, "start": 56, "end": 62}
            ],
            "person": [{"text": "Bob", "confidence": 0.7, "start": 17, "end": 20}]
        },
        "sentiment": {"label": "negative", "confidence": 0.75}
    });

    let merged =
        merge_chunk_results(&original_text, &[chunk1, chunk2], &[r1, r2], false, false).unwrap();

    let expected = json!({
        "entities": {
            "company": ["Apple", "pple ", "Google"],
            "person": ["Bob", "ob "]
        },
        "sentiment": {"label": "negative", "confidence": 0.75}
    });

    assert_eq!(merged, expected);
}

#[test]
fn merge_rejects_mismatched_lengths() {
    let (_original_text, chunk1, _chunk2) = oracle_chunks();
    let err = merge_chunk_results("x", &[chunk1], &[], false, false).unwrap_err();
    assert!(err.to_string().contains("same length"));
}
