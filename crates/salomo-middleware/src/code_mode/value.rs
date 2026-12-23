//! Converting between JSON and the values of the sandbox.
//!
//! Always directly, not by way of [`serde_json::Value`]: that would sort the
//! keys of dictionaries.

use std::fmt;

use monty_types::{MontyObject, ObjectRef};
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

/// How deep values may be nested, as they are converted recursively.
const MAX_DEPTH: usize = 100;

#[derive(Debug, thiserror::Error)]
pub enum JsonError {
    #[error("Object of type {0} is not JSON serializable")]
    Unsupported(String),
    #[error("the value is too large or too deeply nested")]
    TooLarge,
}

/// Parses the result of a tool: JSON if possible, else the text itself.
pub fn parse(text: &str) -> MontyObject {
    match serde_json::from_str::<Parsed>(text) {
        Ok(Parsed(value)) => value,
        Err(_) => MontyObject::string(text),
    }
}

/// Writes a value as compact JSON, failing on values JSON does not have.
///
/// Fails above `limit` bytes. A value that contains itself many times is
/// small in the sandbox but can be immense when written out.
pub fn to_json(value: ObjectRef<'_>, limit: usize) -> Result<String, JsonError> {
    let mut writer = Writer {
        out: String::new(),
        limit,
        lenient: false,
    };
    writer.write(value, 0)?;
    Ok(writer.out)
}

/// Shows a value to the model: strings as they are, the rest as indented JSON,
/// with the `repr` of what JSON does not have. Stops above `limit` bytes.
pub fn render(value: ObjectRef<'_>, limit: usize) -> String {
    if let Some(text) = value.as_str() {
        return text.to_owned();
    }
    let mut writer = Writer {
        out: String::new(),
        limit,
        lenient: true,
    };
    match writer.write(value, 0) {
        Ok(()) => writer.out,
        Err(e) => writer.out + &format!("\n... [stopped: {e}]"),
    }
}

struct Writer {
    out: String,
    limit: usize,
    /// Indent, and write unsupported values as text.
    lenient: bool,
}

impl Writer {
    fn write(&mut self, value: ObjectRef<'_>, depth: usize) -> Result<(), JsonError> {
        if self.out.len() > self.limit || depth > MAX_DEPTH {
            return Err(JsonError::TooLarge);
        }

        let kind = value.type_name();
        if kind == "NoneType" {
            self.out += "null";
        } else if let Some(value) = value.as_bool() {
            self.out += if value { "true" } else { "false" };
        } else if let Some(value) = value.as_int() {
            self.out += &value.to_string();
        } else if let Some(text) = value.as_str() {
            self.string(text);
        } else if value.as_float().is_some_and(f64::is_finite) {
            self.out += &value.py_repr();
        } else if let Some(items) = value.items()
            && (self.lenient || !matches!(kind, "set" | "frozenset"))
        {
            self.out.push('[');
            for (i, item) in items.iter().enumerate() {
                self.separate(i, depth);
                self.write(*item, depth + 1)?;
            }
            self.end(']', items.len(), depth);
        } else if let Some(pairs) = value.pairs()
            && (self.lenient || kind == "dict")
        {
            self.out.push('{');
            for (i, (key, value)) in pairs.iter().enumerate() {
                self.separate(i, depth);
                self.key(*key, depth + 1)?;
                self.out += ": ";
                self.write(*value, depth + 1)?;
            }
            self.end('}', pairs.len(), depth);
        } else if !self.lenient {
            return Err(JsonError::Unsupported(kind.to_owned()));
        } else if kind == "int" {
            // Writing out all its digits could take very long
            self.string("<int too large to show>");
        } else {
            self.string(&value.py_repr());
        }
        Ok(())
    }

    /// Writes a dictionary key, which is always a string in JSON.
    fn key(&mut self, key: ObjectRef<'_>, depth: usize) -> Result<(), JsonError> {
        if let Some(text) = key.as_str() {
            self.string(text);
            return Ok(());
        }
        if !self.lenient && key.items().is_some() {
            return Err(JsonError::Unsupported(key.type_name().to_owned()));
        }
        let mut writer = Writer {
            out: String::new(),
            limit: self.limit.saturating_sub(self.out.len()),
            lenient: false,
        };
        match writer.write(key, depth) {
            Err(JsonError::Unsupported(kind)) if self.lenient => {
                self.string(&format!("<{kind}>"));
                Ok(())
            }
            result => {
                self.string(&writer.out);
                result
            }
        }
    }

    fn string(&mut self, text: &str) {
        self.out += &serde_json::Value::from(text).to_string();
    }

    fn separate(&mut self, index: usize, depth: usize) {
        if index > 0 {
            self.out += if self.lenient { "," } else { ", " };
        }
        self.indent(depth + 1);
    }

    fn end(&mut self, bracket: char, len: usize, depth: usize) {
        if len > 0 {
            self.indent(depth);
        }
        self.out.push(bracket);
    }

    fn indent(&mut self, depth: usize) {
        if self.lenient {
            self.out.push('\n');
            self.out.extend(std::iter::repeat_n("  ", depth));
        }
    }
}

struct Parsed(MontyObject);

impl<'de> Deserialize<'de> for Parsed {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ParsedVisitor)
    }
}

struct ParsedVisitor;

impl<'de> Visitor<'de> for ParsedVisitor {
    type Value = Parsed;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Parsed, E> {
        Ok(Parsed(MontyObject::none()))
    }

    fn visit_bool<E>(self, value: bool) -> Result<Parsed, E> {
        Ok(Parsed(MontyObject::bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Parsed, E> {
        Ok(Parsed(MontyObject::int(value)))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Parsed, E> {
        Ok(Parsed(match i64::try_from(value) {
            Ok(value) => MontyObject::int(value),
            Err(_) => MontyObject::bigint(value.into()),
        }))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Parsed, E> {
        Ok(Parsed(MontyObject::float(value)))
    }

    fn visit_str<E>(self, value: &str) -> Result<Parsed, E> {
        Ok(Parsed(MontyObject::string(value)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Parsed, A::Error> {
        let mut items = Vec::new();
        while let Some(Parsed(item)) = seq.next_element()? {
            items.push(item);
        }
        Ok(Parsed(MontyObject::list(items)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Parsed, A::Error> {
        let mut pairs = Vec::new();
        while let Some((key, Parsed(value))) = map.next_entry::<String, _>()? {
            pairs.push((MontyObject::string(key), value));
        }
        Ok(Parsed(MontyObject::dict(pairs)))
    }
}
