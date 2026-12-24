//! Choosing a model on the command line.

use std::fmt;
use std::str::FromStr;

use clap::Args;
use salomo_llm::{BoxProvider, ChatModel, MixtureModel, ProviderKind};

/// A model as `<provider>/<model>`, e.g. `openai/gpt-4o` or `llamacpp/qwen`.
///
/// Parses with [`FromStr`], so it can be a `clap` argument directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub provider: ProviderKind,
    /// The model name; may contain more slashes.
    pub model: String,
}

impl ModelSpec {
    /// Creates the provider from the environment and binds the model to it.
    pub fn chat_model(&self) -> salomo_llm::Result<ChatModel<BoxProvider>> {
        let provider = self.provider.provider_from_env()?;
        Ok(ChatModel::new(provider, self.model.clone()))
    }
}

/// Command line options for a model or a mixture of them, to use with
/// `#[command(flatten)]`.
#[derive(Debug, Clone, Args)]
pub struct ModelArgs {
    /// model as <provider>/<model>, e.g. openai/gpt-4o or llamacpp/qwen
    #[arg(short, long, default_value = "llamacpp/default")]
    pub model: ModelSpec,

    /// comma separated proposers for a mixture of agents, merged by --model
    #[arg(long, value_name = "MODELS", value_delimiter = ',')]
    pub moa: Vec<ModelSpec>,

    /// how often the proposers refine their answers
    #[arg(long, default_value_t = 0, requires = "moa")]
    pub rounds: usize,
}

impl ModelArgs {
    /// The model, which answers alone if there are no proposers.
    pub fn chat_model(&self) -> salomo_llm::Result<ChatModel<MixtureModel<BoxProvider>>> {
        let mut mixture = MixtureModel::new(self.model.chat_model()?).rounds(self.rounds);
        for proposer in &self.moa {
            mixture = mixture.proposer(proposer.chat_model()?);
        }
        Ok(mixture.into())
    }
}

impl fmt::Display for ModelSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.provider, self.model)
    }
}

/// The text is not a valid [`ModelSpec`].
#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "model must be in the form <provider>/<model> with provider one of: {}",
    provider_names()
)]
pub struct InvalidModelSpec;

fn provider_names() -> String {
    let names: Vec<_> = ProviderKind::ALL.iter().map(|kind| kind.name()).collect();
    names.join(", ")
}

impl FromStr for ModelSpec {
    type Err = InvalidModelSpec;

    fn from_str(value: &str) -> Result<Self, InvalidModelSpec> {
        let (provider, model) = value.split_once('/').ok_or(InvalidModelSpec)?;
        Ok(Self {
            provider: provider.parse().map_err(|_| InvalidModelSpec)?,
            model: model.to_owned(),
        })
    }
}
