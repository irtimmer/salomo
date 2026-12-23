//! JSON Schemas of Rust types, for tool parameters and response formats.

use schemars::JsonSchema;
use schemars::generate::SchemaSettings;
use serde_json::{Map, Value};

/// The JSON Schema of `T`, without its `$schema` key.
///
/// With `inline`, nested types are written in place instead of referring to
/// definitions under `$defs`.
pub(crate) fn schema_for<T: JsonSchema>(inline: bool) -> Map<String, Value> {
    let schema = SchemaSettings::draft2020_12()
        .with(|s| s.inline_subschemas = inline)
        .into_generator()
        .into_root_schema_for::<T>();
    let mut schema = match schema.to_value() {
        Value::Object(schema) => schema,
        _ => Map::new(),
    };
    schema.remove("$schema");
    schema
}

/// The description of a schema: the doc comment of its type.
pub(crate) fn description(schema: &Map<String, Value>) -> Option<String> {
    schema
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_owned)
}
