// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Converting between JSON and the values of the sandbox.

use std::io;

use monty_types::{MontyObject, ObjectRef};
use serde::ser::{Error as _, Serialize, SerializeMap, Serializer};
use serde_json::value::RawValue;
use serde_json::{Error, Value};

/// How deep values may be nested, as they are converted recursively.
const MAX_DEPTH: usize = 100;

const TOO_LARGE: &str = "the value is too large or too deeply nested";

/// Parses the result of a tool: JSON if possible, else the text itself.
pub fn parse(text: &str) -> MontyObject {
    serde_json::from_str(text).map_or_else(|_| MontyObject::string(text), from_json)
}

pub fn from_json(value: Value) -> MontyObject {
    match value {
        Value::Null => MontyObject::none(),
        Value::Bool(value) => MontyObject::bool(value),
        Value::Number(number) => match (number.as_i64(), number.as_u64()) {
            (Some(int), _) => MontyObject::int(int),
            (None, Some(int)) => MontyObject::bigint(int.into()),
            (None, None) => MontyObject::float(number.as_f64().unwrap_or(f64::NAN)),
        },
        Value::String(text) => MontyObject::string(text),
        Value::Array(items) => MontyObject::list(items.into_iter().map(from_json)),
        Value::Object(entries) => {
            let entries = entries.into_iter();
            let pairs = entries.map(|(key, value)| (MontyObject::string(key), from_json(value)));
            MontyObject::dict(pairs)
        }
    }
}

/// Writes a value as compact JSON, failing on values JSON does not have.
///
/// Fails above `limit` bytes. A value that contains itself many times is
/// small in the sandbox but can be immense when written out.
pub fn to_json(value: ObjectRef<'_>, limit: usize) -> Result<String, Error> {
    let mut out = Limited::new(limit);
    serde_json::to_writer(&mut out, &Json::new(value, limit, false))?;
    Ok(out.into_text())
}

/// Shows a value to the model: strings as they are, the rest as indented JSON,
/// with the `repr` of what JSON does not have. Stops above `limit` bytes.
pub fn render(value: ObjectRef<'_>, limit: usize) -> String {
    if let Some(text) = value.as_str() {
        return text.to_owned();
    }
    let mut out = Limited::new(limit);
    match serde_json::to_writer_pretty(&mut out, &Json::new(value, limit, true)) {
        Ok(()) => out.into_text(),
        Err(e) => out.into_text() + &format!("\n... [stopped: {e}]"),
    }
}

/// Collects what is written, failing once there is more than `limit`.
struct Limited {
    out: Vec<u8>,
    limit: usize,
}

impl Limited {
    fn new(limit: usize) -> Self {
        let out = Vec::new();
        Self { out, limit }
    }

    fn into_text(self) -> String {
        String::from_utf8(self.out).expect("JSON is valid UTF-8")
    }
}

impl io::Write for Limited {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.out.len() > self.limit {
            return Err(io::Error::other(TOO_LARGE));
        }
        self.out.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Json<'a> {
    value: ObjectRef<'a>,
    limit: usize,
    /// Write what JSON does not have as text.
    lenient: bool,
    depth: usize,
}

impl<'a> Json<'a> {
    fn new(value: ObjectRef<'a>, limit: usize, lenient: bool) -> Self {
        Self {
            value,
            limit,
            lenient,
            depth: 0,
        }
    }

    fn nested(self, value: ObjectRef<'a>) -> Self {
        let depth = self.depth + 1;
        Self {
            value,
            depth,
            ..self
        }
    }

    /// A dictionary key, which is always a string in JSON.
    fn key(self, key: ObjectRef<'_>) -> Result<String, Error> {
        if let Some(text) = key.as_str() {
            return Ok(text.to_owned());
        }
        if self.lenient {
            let json = to_json(key, self.limit);
            return Ok(json.unwrap_or_else(|_| format!("<{}>", key.type_name())));
        }
        match key.items() {
            Some(_) => Err(unsupported(key.type_name())),
            None => to_json(key, self.limit),
        }
    }
}

impl Serialize for Json<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.depth > MAX_DEPTH {
            return Err(S::Error::custom(TOO_LARGE));
        }

        let Self { value, lenient, .. } = *self;
        let kind = value.type_name();
        if kind == "NoneType" {
            serializer.serialize_unit()
        } else if let Some(value) = value.as_bool() {
            serializer.serialize_bool(value)
        } else if let Some(text) = value.as_str() {
            serializer.serialize_str(text)
        } else if value.as_float().is_some_and(f64::is_finite) {
            // Raw, as integers can be larger than those of Rust
            let number = RawValue::from_string(value.py_repr());
            number.map_err(S::Error::custom)?.serialize(serializer)
        } else if let Some(items) = value.items()
            && (lenient || !matches!(kind, "set" | "frozenset"))
        {
            serializer.collect_seq(items.into_iter().map(|item| self.nested(item)))
        } else if let Some(pairs) = value.pairs()
            && (lenient || kind == "dict")
        {
            let mut map = serializer.serialize_map(Some(pairs.len()))?;
            for (key, value) in pairs {
                let key = self.key(key).map_err(S::Error::custom)?;
                map.serialize_entry(&key, &self.nested(value))?;
            }
            map.end()
        } else if !lenient {
            Err(unsupported(kind))
        } else if kind == "int" {
            // Writing out all its digits could take very long
            serializer.serialize_str("<int too large to show>")
        } else {
            serializer.serialize_str(&value.py_repr())
        }
    }
}

fn unsupported<E: serde::ser::Error>(kind: &str) -> E {
    E::custom(format!("Object of type {kind} is not JSON serializable"))
}
