//! TypeSafe System One decisions: questions about a state, answered with
//! probabilities.

use std::collections::BTreeMap;

use indexmap::IndexMap;
use serde::{Deserialize, Deserializer, Serialize, de};
use serde_json::Value;

/// A question; `instructions` is a string, object or array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Question {
    /// Pick one of the options.
    Choice {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<Value>,
        /// The options with their (optional) description.
        criteria: IndexMap<String, Option<String>>,
    },
    /// Rate on a scale.
    Score {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<Value>,
        /// The level descriptions, lowest level first (at least 1, usually 2 to 10).
        criteria: Vec<String>,
    },
    /// Yes/no question, answered with the probability of `true`.
    Noul {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        criteria: Option<NoulCriteria>,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoulCriteria {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#true: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#false: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    /// Not part of the TypeSafe specification, selects the model in llama.cpp
    /// router mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// A value that is not a string is given to the model as JSON text; may be
    /// null for some models.
    pub state: Value,
    pub questions: IndexMap<String, Question>,
    /// Data URLs (`data:image/...;base64,...` or `data:audio/...;base64,...`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Choice {
        /// The option with the highest probability.
        choice: String,
        /// Per option, sum to 1.
        probabilities: IndexMap<String, f64>,
        /// 0 (all options equally likely) to 1.
        confidence: f64,
    },
    Score {
        /// Expected level index weighted by probability, can be between two levels.
        score: f64,
        /// Level index to description.
        #[serde(deserialize_with = "level_map")]
        legend: BTreeMap<u32, String>,
        /// Per level index, sum to 1.
        #[serde(deserialize_with = "level_map")]
        probabilities: BTreeMap<u32, f64>,
        /// 0 (all levels equally likely) to 1.
        confidence: f64,
    },
    Noul {
        /// Probability that the answer is true.
        noul: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionUsage {
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The answers by the name of their question.
    pub answers: IndexMap<String, Answer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<DecisionUsage>,
}

/// Parses the level indices from the JSON keys: serde does not convert string
/// keys to integers inside a tagged enum.
fn level_map<'de, D, T>(deserializer: D) -> Result<BTreeMap<u32, T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    BTreeMap::<String, T>::deserialize(deserializer)?
        .into_iter()
        .map(|(level, value)| Ok((level.parse().map_err(de::Error::custom)?, value)))
        .collect()
}
