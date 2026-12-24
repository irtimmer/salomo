// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! TypeSafe System One decisions: questions about a state, answered with
//! probabilities.

use std::collections::BTreeMap;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_with::{DisplayFromStr, serde_as, skip_serializing_none};

/// A question; `instructions` is a string, object or array.
#[skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Question {
    Choice {
        instructions: Option<Value>,
        /// The options with their (optional) description.
        criteria: IndexMap<String, Option<String>>,
    },
    Score {
        instructions: Option<Value>,
        /// The level descriptions, lowest level first (at least 1, usually 2 to 10).
        criteria: Vec<String>,
    },
    /// Yes/no question, answered with the probability of `true`.
    Noul {
        instructions: Option<Value>,
        criteria: Option<NoulCriteria>,
    },
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoulCriteria {
    pub r#true: Option<String>,
    pub r#false: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    /// Not part of the TypeSafe specification, selects the model in llama.cpp
    /// router mode.
    pub model: Option<String>,
    /// A value that is not a string is given to the model as JSON text; may be
    /// null for some models.
    pub state: Value,
    pub questions: IndexMap<String, Question>,
    /// Data URLs (`data:image/...;base64,...` or `data:audio/...;base64,...`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

#[serde_as]
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Choice {
        choice: String,
        /// Per option, sum to 1.
        probabilities: IndexMap<String, f64>,
        /// 0 (all options equally likely) to 1.
        confidence: f64,
    },
    Score {
        /// Expected level index weighted by probability, can be between two levels.
        score: f64,
        #[serde_as(as = "BTreeMap<DisplayFromStr, _>")]
        legend: BTreeMap<u32, String>,
        /// Per level index, sum to 1.
        #[serde_as(as = "BTreeMap<DisplayFromStr, _>")]
        probabilities: BTreeMap<u32, f64>,
        /// 0 (all levels equally likely) to 1.
        confidence: f64,
    },
    Noul {
        /// Probability that the answer is true.
        noul: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DecisionUsage {
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct DecisionResponse {
    pub model: Option<String>,
    pub answers: IndexMap<String, Answer>,
    pub usage: Option<DecisionUsage>,
}
