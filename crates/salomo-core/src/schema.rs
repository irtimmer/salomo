// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! JSON Schemas of Rust types, for tool parameters and response formats.

use schemars::JsonSchema;
use schemars::generate::{Contract, SchemaSettings};
use serde_json::{Map, Value};

/// The JSON Schema of `T`, without its `$schema` key.
///
/// With `inline`, nested types are written in place instead of referring to
/// definitions under `$defs`. The `contract` tells whether it describes what is
/// read or written.
pub(crate) fn schema_for<T: JsonSchema>(inline: bool, contract: Contract) -> Map<String, Value> {
    let schema = SchemaSettings::draft2020_12()
        .with(|s| {
            s.inline_subschemas = inline;
            s.contract = contract;
        })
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
