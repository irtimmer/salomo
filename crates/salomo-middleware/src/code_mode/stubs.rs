//! Python signatures of tools, for the model to read and Monty to type check.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write};

use salomo_llm::{FunctionDefinition, Tool};
use serde_json::{Map, Value};

const HEADER: &str = "from typing import Any, Literal, NotRequired, TypedDict\n\n\n";

/// Schemas nested deeper than this are described as `Any`.
const MAX_DEPTH: usize = 8;

const KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

/// Names that generated ones must not hide: the soft keywords, the builtins,
/// and what the stubs and most scripts import.
#[rustfmt::skip]
const RESERVED: &[&str] = &[
    "_", "case", "match", "type", "Any", "Literal", "NotRequired", "TypedDict", "asyncio",
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes", "callable", "chr",
    "classmethod", "compile", "complex", "delattr", "dict", "dir", "divmod", "enumerate",
    "eval", "exec", "filter", "float", "format", "frozenset", "getattr", "globals", "hasattr",
    "hash", "help", "hex", "id", "input", "int", "isinstance", "issubclass", "iter", "len",
    "list", "locals", "map", "max", "memoryview", "min", "next", "object", "oct", "open",
    "ord", "pow", "print", "property", "range", "repr", "reversed", "round", "set", "setattr",
    "slice", "sorted", "staticmethod", "str", "sum", "super", "tuple", "vars", "zip",
    "Exception", "KeyError", "RuntimeError", "TimeoutError", "TypeError", "ValueError",
    "Warning",
];

/// A tool as an async Python function.
pub struct Function {
    pub name: String,
    pub tool: Tool,
    /// The required ones first, so that they can be passed by position.
    pub params: Vec<Param>,
}

pub struct Param {
    pub name: String,
    /// The name in the JSON arguments of the tool.
    pub json_name: String,
    pub required: bool,
}

/// The functions for `tools` and the Python code declaring them.
pub struct Stubs {
    pub functions: Vec<Function>,
    declarations: String,
}

impl Stubs {
    pub fn new(tools: &[Tool]) -> Self {
        let mut names = Names::default();
        let mut classes = Vec::new();
        let mut signatures = Vec::new();
        let mut functions = Vec::new();
        for tool in tools {
            let name = names.unique(&tool.function.name);
            let mut types = TypeBuilder {
                names: &mut names,
                classes: &mut classes,
                definitions: Definitions::new(tool.function.parameters.as_ref()),
            };
            let (signature, params) = declare(&name, &tool.function, &mut types);
            signatures.push(signature);
            functions.push(Function {
                name,
                tool: tool.clone(),
                params,
            });
        }
        classes.append(&mut signatures);
        Self {
            functions,
            declarations: classes.join("\n\n"),
        }
    }

    /// The declarations without the imports they need.
    pub fn declarations(&self) -> &str {
        self.declarations.trim_end()
    }

    /// The complete stub file.
    pub fn file(&self) -> String {
        format!("{HEADER}{}", self.declarations)
    }
}

fn declare(
    name: &str,
    function: &FunctionDefinition,
    types: &mut TypeBuilder,
) -> (String, Vec<Param>) {
    let schema = function.parameters.as_ref();
    let mut properties: Vec<_> = entries(schema.and_then(|s| s.get("properties"))).collect();
    let required = required(schema);
    properties.sort_by_key(|(name, _)| !required.contains(name.as_str()));

    let description = function.description.as_deref().unwrap_or_default().trim();
    let mut names = Names::default();
    let mut params = Vec::new();
    let mut signature = Vec::new();
    let mut docs = Vec::new();
    for (json_name, schema) in properties {
        let param = Param {
            name: names.unique(json_name),
            json_name: json_name.clone(),
            required: required.contains(json_name.as_str()),
        };
        let kind = types.build(schema, &(camel(name) + &camel(json_name)), 0);
        let default = schema.get("default").filter(|d| !d.is_null());
        signature.push(match default.and_then(literal) {
            _ if param.required => format!("{}: {kind}", param.name),
            Some(default) => format!("{}: {kind} = {default}", param.name),
            None => format!(
                "{}: {} = None",
                param.name,
                Type::union([kind, Type::new("None")])
            ),
        });

        let mut doc = one_line(schema.get("description"));
        if one_line(Some(&description.into())).contains(&doc) {
            doc.clear(); // already in the description of the function
        }
        if let Some(format) = schema.get("format").and_then(Value::as_str) {
            doc = format!("{doc} (format: {format})").trim_start().to_owned();
        }
        if !doc.is_empty() {
            docs.push(format!("    {}: {doc}", param.name));
        }
        params.push(param);
    }

    let mut parts = Vec::new();
    if !description.is_empty() {
        parts.push(description.to_owned());
    }
    if !docs.is_empty() {
        parts.push(format!("Args:\n{}", docs.join("\n")));
    }
    let docstring = docstring(&parts.join("\n\n"));
    let signature = signature.join(", ");
    let code = format!("async def {name}({signature}) -> Any:\n{docstring}    ...\n");
    (code, params)
}

/// The alternatives of a Python type hint; without any it is `Any`.
#[derive(Clone)]
struct Type(Vec<String>);

impl Type {
    const ANY: Self = Self(Vec::new());

    fn new(hint: impl Into<String>) -> Self {
        Self(vec![hint.into()])
    }

    fn literal<'v>(values: impl IntoIterator<Item = &'v Value>) -> Self {
        let values: Option<Vec<_>> = values
            .into_iter()
            .map(|value| literal(value).filter(|_| !value.is_f64()))
            .collect();
        match values {
            Some(values) if !values.is_empty() => {
                Self::new(format!("Literal[{}]", values.join(", ")))
            }
            _ => Self::ANY,
        }
    }

    fn union(types: impl IntoIterator<Item = Self>) -> Self {
        let mut hints = Vec::new();
        for Self(alternatives) in types {
            if alternatives.is_empty() {
                return Self::ANY;
            }
            for hint in alternatives {
                if !hints.contains(&hint) {
                    hints.push(hint);
                }
            }
        }
        Self(hints)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.as_slice() {
            [] => f.write_str("Any"),
            hints => f.write_str(&hints.join(" | ")),
        }
    }
}

/// The definitions a schema can refer to, with their types once built.
struct Definitions<'a> {
    schema: Option<&'a Map<String, Value>>,
    built: HashMap<&'a str, Type>,
}

impl<'a> Definitions<'a> {
    fn new(schema: Option<&'a Map<String, Value>>) -> Self {
        Self {
            schema,
            built: HashMap::new(),
        }
    }

    /// Finds `#/$defs/Name` or `#/definitions/Name`.
    fn find(&self, reference: &str) -> Option<(&'a str, &'a Value)> {
        let (key, name) = reference.strip_prefix("#/")?.split_once('/')?;
        if !matches!(key, "$defs" | "definitions") {
            return None;
        }
        let definitions = self.schema?.get(key)?.as_object()?;
        let (name, schema) = definitions.get_key_value(name)?;
        Some((name, schema))
    }
}

/// Converts JSON Schemas to type hints, declaring a `TypedDict` for objects.
struct TypeBuilder<'a> {
    names: &'a mut Names,
    classes: &'a mut Vec<String>,
    definitions: Definitions<'a>,
}

impl TypeBuilder<'_> {
    /// `hint` names the class if one is needed.
    fn build(&mut self, schema: &Value, hint: &str, depth: usize) -> Type {
        if depth > MAX_DEPTH {
            return Type::ANY;
        }
        let depth = depth + 1;

        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            return self.reference(reference, depth);
        }
        if let Some(value) = schema.get("const") {
            return Type::literal([value]);
        }
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            return Type::literal(values);
        }
        let any_of = schema.get("anyOf").or_else(|| schema.get("oneOf"));
        if let Some(schemas) = any_of.and_then(Value::as_array) {
            return Type::union(schemas.iter().map(|s| self.build(s, hint, depth)));
        }
        if let Some([schema]) = schema
            .get("allOf")
            .and_then(|s| Some(s.as_array()?.as_slice()))
        {
            return self.build(schema, hint, depth);
        }

        match schema.get("type") {
            Some(Value::Array(kinds)) => Type::union(
                kinds
                    .iter()
                    .map(|kind| self.typed(schema, kind.as_str(), hint, depth)),
            ),
            kind => self.typed(schema, kind.and_then(Value::as_str), hint, depth),
        }
    }

    fn typed(&mut self, schema: &Value, kind: Option<&str>, hint: &str, depth: usize) -> Type {
        match kind {
            Some("string") => Type::new("str"),
            Some("integer") => Type::new("int"),
            Some("number") => Type::new("float"),
            Some("boolean") => Type::new("bool"),
            Some("null") => Type::new("None"),
            Some("array") => {
                let items = schema.get("items").unwrap_or(&Value::Null);
                let item = self.build(items, &format!("{hint}Item"), depth);
                Type::new(format!("list[{item}]"))
            }
            Some("object") | None if schema.get("properties").is_some() => {
                self.typed_dict(schema, hint, depth)
            }
            Some("object") => {
                let values = schema.get("additionalProperties").unwrap_or(&Value::Null);
                let value = self.build(values, &format!("{hint}Value"), depth);
                Type::new(format!("dict[str, {value}]"))
            }
            _ => Type::ANY,
        }
    }

    fn reference(&mut self, reference: &str, depth: usize) -> Type {
        let Some((name, schema)) = self.definitions.find(reference) else {
            return Type::ANY;
        };
        if let Some(kind) = self.definitions.built.get(name) {
            return kind.clone();
        }
        // A recursive reference is not expanded again
        self.definitions.built.insert(name, Type::ANY);
        let kind = self.build(schema, &camel(name), depth);
        self.definitions.built.insert(name, kind.clone());
        kind
    }

    fn typed_dict(&mut self, schema: &Value, hint: &str, depth: usize) -> Type {
        let class = self.names.unique(&camel(hint));
        let required = required(schema.as_object());
        let mut fields = Vec::new();
        for (name, schema) in entries(schema.get("properties")) {
            let kind = self.build(schema, &(class.clone() + &camel(name)), depth);
            let kind = match required.contains(name.as_str()) {
                true => kind.to_string(),
                false => format!("NotRequired[{kind}]"),
            };
            fields.push((name, kind, one_line(schema.get("description"))));
        }

        let mut code = String::new();
        if fields.iter().all(|(name, ..)| is_identifier(name)) {
            code += &format!("class {class}(TypedDict):\n");
            code += &docstring(&one_line(schema.get("description")));
            for (name, kind, description) in &fields {
                if !description.is_empty() {
                    code += &format!("    # {description}\n");
                }
                code += &format!("    {name}: {kind}\n");
            }
            if fields.is_empty() {
                code += "    pass\n";
            }
        } else {
            let fields: Vec<_> = fields
                .iter()
                .map(|(name, kind, _)| format!("{}: {kind}", string(name)))
                .collect();
            code += &format!(
                "{class} = TypedDict({}, {{{}}})\n",
                string(&class),
                fields.join(", ")
            );
        }
        self.classes.push(code);
        Type::new(class)
    }
}

/// The names in use.
#[derive(Default)]
struct Names(HashSet<String>);

impl Names {
    /// Makes a valid Python identifier of `name` that is not in use yet.
    fn unique(&mut self, name: &str) -> String {
        let mut base = name.replace(|c| !in_identifier(c), "_");
        if base.is_empty() || base.starts_with(|c: char| c.is_ascii_digit()) {
            base.insert(0, '_');
        }
        if KEYWORDS.contains(&&*base) || RESERVED.contains(&&*base) {
            base.push('_');
        }

        let mut unique = base.clone();
        let mut n = 2;
        while !self.0.insert(unique.clone()) {
            unique = format!("{base}{n}");
            n += 1;
        }
        unique
    }
}

fn in_identifier(c: char) -> bool {
    c.is_alphabetic() || c.is_ascii_digit() || c == '_'
}

fn is_identifier(name: &str) -> bool {
    !KEYWORDS.contains(&name)
        && !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name.chars().all(in_identifier)
}

fn camel(name: &str) -> String {
    let mut out = String::new();
    for part in name.split(|c: char| !c.is_alphanumeric()) {
        let mut chars = part.chars();
        out.extend(chars.next().into_iter().flat_map(char::to_uppercase));
        out += chars.as_str();
    }
    out
}

fn entries(object: Option<&Value>) -> impl Iterator<Item = (&String, &Value)> {
    object.and_then(Value::as_object).into_iter().flatten()
}

fn required(schema: Option<&Map<String, Value>>) -> HashSet<&str> {
    let names = schema.and_then(|s| s.get("required")?.as_array());
    names
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}

/// A plain value as Python code.
fn literal(value: &Value) -> Option<String> {
    match value {
        Value::Null => Some("None".to_owned()),
        Value::Bool(true) => Some("True".to_owned()),
        Value::Bool(false) => Some("False".to_owned()),
        Value::Number(number) => Some(number.to_string()),
        Value::String(text) => Some(string(text)),
        Value::Array(_) | Value::Object(_) => None,
    }
}

/// A Python string: the escapes of JSON mean the same in Python.
fn string(text: &str) -> String {
    Value::from(text).to_string()
}

fn one_line(text: Option<&Value>) -> String {
    let words = text.and_then(Value::as_str).unwrap_or_default();
    words.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn docstring(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let text = text.replace('\\', "\\\\").replace("\"\"\"", "\\\"\\\"\\\"");
    let mut out = "    \"\"\"\n".to_owned();
    for line in text.lines() {
        let indent = if line.is_empty() { "" } else { "    " };
        writeln!(out, "{indent}{line}").expect("writing to a string does not fail");
    }
    out + "    \"\"\"\n"
}
