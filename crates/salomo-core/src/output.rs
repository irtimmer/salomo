//! The output of an agent run: its final reply, parsed.

use std::ops::{Deref, DerefMut};

use salomo_llm::{self as llm, ResponseFormat};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use crate::schema;

/// What the final reply of the agent is parsed into.
pub trait Output: Sized + Send {
    /// The response format asked from the model, if any.
    fn response_format() -> Option<ResponseFormat>;

    fn parse(content: &str) -> Result<Self, serde_json::Error>;
}

/// Plain text, without a response format.
impl Output for String {
    fn response_format() -> Option<ResponseFormat> {
        None
    }

    fn parse(content: &str) -> Result<Self, serde_json::Error> {
        Ok(content.to_owned())
    }
}

/// A reply in JSON, constrained to the JSON Schema of `T`.
///
/// The name of `T` names the schema and its doc comment describes it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Json<T>(pub T);

impl<T> Json<T> {
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for Json<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for Json<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: DeserializeOwned + JsonSchema + Send> Output for Json<T> {
    fn response_format() -> Option<ResponseFormat> {
        let schema = schema::schema_for::<T>(false);
        Some(ResponseFormat::JsonSchema {
            json_schema: llm::JsonSchema {
                name: T::schema_name().into_owned(),
                description: schema::description(&schema),
                schema: Some(schema),
                strict: None,
            },
        })
    }

    fn parse(content: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(content).map(Json)
    }
}
