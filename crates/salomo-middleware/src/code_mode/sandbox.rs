// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Running a script in a Monty session.

use futures::future::BoxFuture;
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt};
use monty_pool::{Checkout, OnPrint, PoolError, ResumeValue, TurnEvent, on_print_sync};
use monty_types::{CallArgs, ExcType, MontyException, MontyObject, NameLookupResult};
use salomo_core::Error;

use super::stubs::{Function, Stubs};
use super::value::to_json;

/// The size of the arguments of one tool call.
const MAX_ARGUMENTS: usize = 16 * 1024 * 1024;

pub enum Stop {
    /// It failed, or its sandbox did.
    Script(PoolError),
    /// The run of the agent has to end: not a failing tool, but for example a
    /// middleware between the script and the tool.
    Agent(Error),
}

impl From<PoolError> for Stop {
    fn from(error: PoolError) -> Self {
        Self::Script(error)
    }
}

/// Calls a function with its JSON arguments, giving what it returns or raises
/// in the script.
pub type Call<'a> =
    dyn FnMut(&'a Function, String) -> BoxFuture<'a, Result<ResumeValue, Error>> + Send + 'a;

/// Runs `code`, giving what it printed, up to about `max_output` bytes, and
/// the value of its last expression.
pub async fn run<'a>(
    session: &mut Checkout,
    code: String,
    stubs: &'a Stubs,
    max_output: usize,
    call: &mut Call<'a>,
) -> (String, Result<MontyObject, Stop>) {
    let mut output = String::new();
    let mut on_print = on_print_sync(|_, text: &str| {
        if output.len() < max_output {
            output += text;
        }
    });
    let result = drive(session, code, stubs, call, &mut on_print).await;
    drop(on_print);
    (output, result)
}

async fn drive<'a>(
    session: &mut Checkout,
    code: String,
    stubs: &'a Stubs,
    call: &mut Call<'a>,
    on_print: OnPrint<'_>,
) -> Result<MontyObject, Stop> {
    let find = |name: &str| stubs.functions.iter().find(|f| f.name == name);
    let mut running: FuturesUnordered<BoxFuture<'a, (u32, Result<ResumeValue, Error>)>> =
        FuturesUnordered::new();

    let mut event = session.feed(code, vec![], vec![], false, on_print).await?;
    loop {
        event = match event {
            TurnEvent::Complete(value) => return Ok(value),
            TurnEvent::FunctionCall {
                function_name,
                args,
                call_id,
                object_id,
                ..
            } => {
                let function = find(&function_name).filter(|_| object_id.is_none());
                let value = match function.map(|f| (f, f.bind(&args))) {
                    Some((function, Ok(arguments))) => {
                        let result = call(function, arguments);
                        running.push(result.map(move |result| (call_id, result)).boxed());
                        ResumeValue::Future
                    }
                    Some((_, Err(message))) => {
                        ResumeValue::Error(MontyException::new(ExcType::TypeError, Some(message)))
                    }
                    // A `TypedDict` is only declared, calling it makes a dict
                    None if object_id.is_none()
                        && args.args().len() == 0
                        && stubs.is_type(&function_name) =>
                    {
                        let fields = args.kwargs();
                        let fields = fields.map(|(key, value)| (key.to_owned(), value.to_owned()));
                        ResumeValue::Return(MontyObject::dict(fields))
                    }
                    None => ResumeValue::NotFound,
                };
                session.resume(value, on_print).await?
            }
            // A function that is used without calling it
            TurnEvent::NameLookup {
                name, object_id, ..
            } => {
                let value = match find(&name).filter(|_| object_id.is_none()) {
                    Some(_) => NameLookupResult::Value(MontyObject::async_function(name, None)),
                    None => NameLookupResult::Undefined,
                };
                session.resume_name_lookup(value, on_print).await?
            }
            TurnEvent::OsCall {
                system_sleep: Some(delay),
                allow_eager_await,
                call_id,
                ..
            } => {
                let sleep = tokio::time::sleep(delay);
                let done = || ResumeValue::Return(MontyObject::none());
                let value = if allow_eager_await {
                    running.push(sleep.map(move |()| (call_id, Ok(done()))).boxed());
                    ResumeValue::Future
                } else {
                    sleep.await;
                    done()
                };
                session.resume(value, on_print).await?
            }
            // Files, the environment and so on do not exist
            TurnEvent::OsCall { .. } => session.resume(ResumeValue::NotHandled, on_print).await?,
            TurnEvent::ResolveFutures {
                pending_call_ids, ..
            } => {
                let mut results = Vec::new();
                let mut next = running.next().await;
                while let Some((call_id, result)) = next {
                    results.push((call_id, result.map_err(Stop::Agent)?));
                    next = running.next().now_or_never().flatten();
                }
                if results.is_empty() {
                    // Calls of an earlier script in the same session
                    results.extend(pending_call_ids.into_iter().map(|call_id| {
                        let error = "the call was stopped when the script making it ended";
                        let error = MontyException::runtime_error(error);
                        (call_id, ResumeValue::Error(error))
                    }));
                }
                session.resume_futures(results, on_print).await?
            }
        };
    }
}

impl Function {
    /// Maps the arguments of a Python call to the JSON arguments of the tool,
    /// or gives the message of the `TypeError` to raise.
    fn bind(&self, args: &CallArgs) -> Result<String, String> {
        let name = &self.name;
        let count = args.args().len();
        if count > self.params.len() {
            let expected = self.params.len();
            return Err(format!(
                "{name}() takes {expected} arguments but {count} were given"
            ));
        }

        let mut given = vec![None; self.params.len()];
        for (slot, value) in given.iter_mut().zip(args.args()) {
            *slot = Some(value);
        }
        for (key, value) in args.kwargs() {
            let key = key.as_str().unwrap_or_default();
            let Some(i) = self.params.iter().position(|p| p.name == key) else {
                return Err(format!(
                    "{name}() got an unexpected keyword argument '{key}'"
                ));
            };
            if given[i].replace(value).is_some() {
                return Err(format!("{name}() got multiple values for argument '{key}'"));
            }
        }

        let mut arguments = Vec::new();
        for (param, value) in self.params.iter().zip(given) {
            match value {
                None if param.required => {
                    let param = &param.name;
                    return Err(format!("{name}() missing required argument '{param}'"));
                }
                None => {}
                // Means "not given": tools may not accept null
                Some(value) if !param.required && value.type_name() == "NoneType" => {}
                Some(value) => {
                    let json = to_json(value, MAX_ARGUMENTS)
                        .map_err(|e| format!("{name}() argument '{}': {e}", param.name))?;
                    let key = serde_json::Value::from(param.json_name.as_str());
                    arguments.push(format!("{key}: {json}"));
                }
            }
        }
        Ok(format!("{{{}}}", arguments.join(", ")))
    }
}
