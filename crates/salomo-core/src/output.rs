// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The output of an agent run: its final reply, parsed.

use derive_more::{Deref, DerefMut};
use salomo_llm::{self as llm, ResponseFormat};
use schemars::JsonSchema;
use schemars::generate::Contract;
use serde::de::DeserializeOwned;

use crate::schema;

/// What the final reply of the agent is parsed into.
pub trait Output: Sized + Send {
    /// The response format asked from the model, if any.
    fn response_format() -> Option<ResponseFormat>;

    fn parse(content: &str) -> Result<Self, serde_json::Error>;
}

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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deref, DerefMut)]
pub struct Json<T>(pub T);

impl<T> Json<T> {
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T: DeserializeOwned + JsonSchema + Send> Output for Json<T> {
    fn response_format() -> Option<ResponseFormat> {
        let schema = schema::schema_for::<T>(false, Contract::Deserialize);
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
