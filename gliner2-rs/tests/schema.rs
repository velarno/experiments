//! Cross-checked against the actual upstream Python `gliner2.inference.schema.Schema`
//! (torch-free module, run directly as an oracle — see comments per case for the
//! exact python invocation used to freeze the expected JSON).

use gliner2::schema::{
    Dtype, EntityTypesArg, FieldOptions, LabelsArg, RelationTypesArg, Schema, StructureBuilder,
};
use serde_json::json;

#[test]
fn entities_only_no_descriptions() {
    // python: Schema().entities(['person', 'company']).to_dict()
    let mut s = Schema::new();
    s.entities(EntityTypesArg::from(vec!["person", "company"]));
    assert_eq!(s.to_dict(), json!({"entities": ["person", "company"]}));
}

#[test]
fn entities_with_descriptions_preserve_order() {
    // python: Schema().entities({'person': 'a human being', 'company': 'a business organization'}).to_dict()
    let mut s = Schema::new();
    s.entities(EntityTypesArg::with_descriptions([
        ("person", "a human being"),
        ("company", "a business organization"),
    ]));
    assert_eq!(
        s.to_dict(),
        json!({"entities": {"person": "a human being", "company": "a business organization"}})
    );
}

#[test]
fn structure_with_choices_and_description() {
    // python:
    //   s = Schema()
    //   s.structure('restaurant').field('name').field('seating', choices=['indoor','outdoor'], description='seating pref').field('price', dtype='str')
    //   s.build()
    //   s.to_dict()
    let mut s = Schema::new();
    s.add_structure(
        StructureBuilder::new("restaurant")
            .field("name", FieldOptions::default())
            .field(
                "seating",
                FieldOptions::default()
                    .with_choices(["indoor", "outdoor"])
                    .with_description("seating pref"),
            )
            .field("price", FieldOptions::default().with_dtype(Dtype::Str)),
    );
    assert_eq!(
        s.to_dict(),
        json!({"structures": {"restaurant": {"fields": [
            {"name": "name"},
            {"name": "seating", "choices": ["indoor", "outdoor"], "description": "seating pref"},
            {"name": "price", "dtype": "str"}
        ]}}})
    );
}

#[test]
fn classifications_single_and_multi_label() {
    // python:
    //   s = Schema()
    //   s.classification('sentiment', ['positive','negative'])
    //   s.classification('topic', ['sports','politics'], multi_label=True)
    //   s.to_dict()
    let mut s = Schema::new();
    s.classification(
        "sentiment",
        LabelsArg::from(vec!["positive", "negative"]),
        false,
        0.5,
    );
    s.classification(
        "topic",
        LabelsArg::from(vec!["sports", "politics"]),
        true,
        0.5,
    );
    assert_eq!(
        s.to_dict(),
        json!({"classifications": [
            {"task": "sentiment", "labels": ["positive", "negative"]},
            {"task": "topic", "labels": ["sports", "politics"], "multi_label": true}
        ]})
    );
}

#[test]
fn relations_list() {
    // python: Schema().relations(['works_for','founded_by']).to_dict()
    let mut s = Schema::new();
    s.relations(
        RelationTypesArg::from(vec!["works_for", "founded_by"]),
        None,
    );
    assert_eq!(
        s.to_dict(),
        json!({"relations": ["works_for", "founded_by"]})
    );
}

#[test]
fn from_dict_roundtrip() {
    // python:
    //   d = {'entities': ['company','person'],
    //        'structures': {'product_info': {'fields': [{'name':'company','dtype':'str'},{'name':'product'}]}}},
    //        'classifications': [{'task':'sentiment','labels':['positive','negative']}],
    //        'relations': ['works_for','founded_by']}
    //   Schema.from_dict(d).to_dict()
    let input = json!({
        "entities": ["company", "person"],
        "structures": {"product_info": {"fields": [
            {"name": "company", "dtype": "str"},
            {"name": "product"}
        ]}},
        "classifications": [{"task": "sentiment", "labels": ["positive", "negative"]}],
        "relations": ["works_for", "founded_by"]
    });
    let s = Schema::from_dict(input).expect("valid schema");
    assert_eq!(
        s.to_dict(),
        json!({
            "entities": ["company", "person"],
            "structures": {"product_info": {"fields": [
                {"name": "company", "dtype": "str"},
                {"name": "product"}
            ]}},
            "classifications": [{"task": "sentiment", "labels": ["positive", "negative"]}],
            "relations": ["works_for", "founded_by"]
        })
    );
}

#[test]
fn from_dict_rejects_empty_schema() {
    // python: Schema.from_dict({}) raises ValidationError
    // (root_validator: "At least one of entities, structures, classifications, or relations must be provided")
    let err = Schema::from_dict(json!({})).unwrap_err();
    assert!(err.to_string().contains("At least one of"));
}

#[test]
fn from_dict_rejects_duplicate_classification_tasks() {
    let input = json!({
        "classifications": [
            {"task": "sentiment", "labels": ["a", "b"]},
            {"task": "sentiment", "labels": ["c", "d"]}
        ]
    });
    let err = Schema::from_dict(input).unwrap_err();
    assert!(err.to_string().contains("unique"));
}
