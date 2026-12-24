// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Mixture of agents on the level of a single model call.

use std::fmt::Write;
use std::sync::Arc;

use async_trait::async_trait;
use futures::TryStreamExt;
use futures::future::join_all;

use crate::messages::{
    AssistantMessage, ChatCompletion, ChatCompletionRequest, CompletionOptions, Message, Messages,
    Usage,
};
use crate::model::ChatModel;
use crate::provider::{ChunkStream, LlmProvider};
use crate::{Error, Result};

const REFINE_PROMPT: &str = "\
You have been provided with a set of responses from various models to the latest step of this conversation. Responses may propose tool calls.
Critically evaluate these responses, recognizing that some of them may be biased or incorrect, and use them to give a better response yourself.
Your response may call tools when that is the best next step.";

const AGGREGATE_PROMPT: &str = "\
You have been provided with a set of responses from various models to the latest step of this conversation. Responses may propose tool calls.
Your task is to synthesize these responses into a single, high-quality response. Critically evaluate them, recognizing that some may be biased or incorrect.
Do not simply replicate the given answers, but give a refined, accurate and comprehensive reply.
If calling a tool is the best next step, make that tool call yourself; the proposed tool calls have not been executed.";

/// A provider answering each request with several models.
///
/// All proposers answer in parallel, in each extra round again with the answers
/// of the previous one. The aggregator merges the last answers into the reply,
/// and is the only one whose tool calls, stream and logprobs are used. Proposers
/// that fail are left out, unless all of them do.
///
/// Convert it into a [`ChatModel`] to use it as any other model. The settings of
/// that one go before those of the models in the mixture:
///
/// ```ignore
/// let mixture = MixtureModel::new(aggregator).proposer(a).proposer(b);
/// let agent = Agent::builder(mixture.into()).build().await?;
/// ```
pub struct MixtureModel {
    aggregator: ChatModel,
    proposers: Vec<ChatModel>,
    rounds: usize,
    refine_prompt: String,
    aggregate_prompt: String,
}

impl MixtureModel {
    pub fn new(aggregator: ChatModel) -> Self {
        Self {
            aggregator,
            proposers: Vec::new(),
            rounds: 0,
            refine_prompt: REFINE_PROMPT.to_owned(),
            aggregate_prompt: AGGREGATE_PROMPT.to_owned(),
        }
    }

    pub fn proposer(mut self, model: ChatModel) -> Self {
        self.proposers.push(model);
        self
    }

    /// How often the proposers refine their answers; not at all by default.
    pub fn rounds(mut self, rounds: usize) -> Self {
        self.rounds = rounds;
        self
    }

    /// Replaces the instructions to the proposers for refining the answers.
    pub fn refine_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.refine_prompt = prompt.into();
        self
    }

    /// Replaces the instructions to the aggregator for merging the answers.
    pub fn aggregate_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.aggregate_prompt = prompt.into();
        self
    }

    /// Runs the proposers; returns the messages for the aggregator and the
    /// usage so far.
    async fn propose(&self, request: &ChatCompletionRequest) -> Result<(Messages, Option<Usage>)> {
        let messages = &request.messages;
        if self.proposers.is_empty() {
            return Ok((messages.clone(), None));
        }

        let options = CompletionOptions {
            logprobs: None,
            top_logprobs: None,
            ..request.options.clone()
        };
        let mut usage = None;
        let mut answers = self.answers(messages, &options, &mut usage).await?;
        for _ in 0..self.rounds {
            let messages = with_answers(messages, &self.refine_prompt, &answers);
            answers = self.answers(&messages, &options, &mut usage).await?;
        }

        let messages = with_answers(messages, &self.aggregate_prompt, &answers);
        Ok((messages, usage))
    }

    /// The answers of the proposers that succeed, at least one.
    async fn answers(
        &self,
        messages: &Messages,
        options: &CompletionOptions,
        usage: &mut Option<Usage>,
    ) -> Result<Vec<AssistantMessage>> {
        let proposers = self.proposers.iter();
        let requests = proposers.map(|p| p.completion(messages.clone(), options.clone()));

        let mut answers = Vec::with_capacity(self.proposers.len());
        let mut error = None;
        for result in join_all(requests).await {
            match result {
                Ok(completion) => {
                    add_usage(usage, completion.usage);
                    answers.extend(completion.choices.into_iter().next().map(|c| c.message));
                }
                Err(e) => error = error.or(Some(e)),
            }
        }

        if answers.is_empty() {
            return Err(error.unwrap_or(Error::NoProposals));
        }
        Ok(answers)
    }
}

#[async_trait]
impl LlmProvider for MixtureModel {
    async fn completion(&self, request: &ChatCompletionRequest) -> Result<ChatCompletion> {
        let (messages, usage) = self.propose(request).await?;
        let options = request.options.clone();
        let mut completion = self.aggregator.completion(messages, options).await?;
        add_usage(&mut completion.usage, usage);
        Ok(completion)
    }

    async fn stream(&self, request: &ChatCompletionRequest) -> Result<ChunkStream> {
        let (messages, usage) = self.propose(request).await?;
        let options = request.options.clone();
        let chunks = self.aggregator.stream(messages, options).await?;
        let Some(usage) = usage else {
            return Ok(chunks);
        };
        // Added to every chunk with usage: a later one replaces the earlier
        Ok(Box::pin(chunks.map_ok(move |mut chunk| {
            if let Some(total) = &mut chunk.usage {
                *total += usage.clone();
            }
            chunk
        })))
    }
}

/// The models of the mixture have their own names, so it is just "mixture".
impl From<MixtureModel> for ChatModel {
    fn from(mixture: MixtureModel) -> Self {
        Self::new(Arc::new(mixture), "mixture")
    }
}

fn add_usage(total: &mut Option<Usage>, usage: Option<Usage>) {
    if let Some(usage) = usage {
        *total.get_or_insert_default() += usage;
    }
}

/// Adds the prompt and answers to the leading system message, as some chat
/// templates reject a second one.
fn with_answers(messages: &Messages, prompt: &str, answers: &[AssistantMessage]) -> Messages {
    let text = format!("{prompt}\n\n{}", format_answers(answers));
    let mut messages = messages.clone();
    match messages.first().map(Arc::as_ref) {
        Some(Message::System { content }) => {
            let text = match &*content.text() {
                "" => text,
                content => format!("{content}\n\n{text}"),
            };
            messages[0] = Message::system(text).into();
        }
        _ => messages.insert(0, Message::system(text).into()),
    }
    messages
}

fn format_answers(answers: &[AssistantMessage]) -> String {
    let mut text = "Responses from models:".to_owned();
    for (i, answer) in answers.iter().enumerate() {
        let content = answer.content.as_deref().unwrap_or_default().trim();
        let calls = answer.tool_calls.as_deref().unwrap_or_default();

        // Writing to a string does not fail
        let _ = write!(text, "\n<response model=\"{}\">", i + 1);
        if !content.is_empty() {
            let _ = write!(text, "\n{content}");
        }
        for call in calls {
            let function = &call.function;
            let _ = write!(
                text,
                "\nProposed tool call: {}({})",
                function.name, function.arguments
            );
        }
        if content.is_empty() && calls.is_empty() {
            text += "\n(empty response)";
        }
        text += "\n</response>";
    }
    text
}
