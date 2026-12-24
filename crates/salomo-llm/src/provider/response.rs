// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reading responses, with the errors reported by the server.

use reqwest::Response;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::{Error, Result};

/// The number of characters kept of an error that is not in the usual format,
/// such as the HTML page of a proxy.
const MAX_ERROR: usize = 1000;

#[derive(Deserialize)]
struct ErrorBody {
    error: Option<Value>,
}

/// Turns an error status into the error explained in the body.
pub(super) async fn check(response: Response) -> Result<Response> {
    let Err(error) = response.error_for_status_ref() else {
        return Ok(response);
    };

    let status = response.status();
    // The status is still worth reporting when the body cannot be read
    let body = response.bytes().await.unwrap_or_default();
    let message = error_message(&body).unwrap_or_else(|| {
        let text = String::from_utf8_lossy(&body);
        text.trim().chars().take(MAX_ERROR).collect()
    });
    if message.is_empty() {
        return Err(error.into());
    }
    Err(Error::Api(format!("{status}: {message}")))
}

/// Reads a whole reply.
pub(super) async fn read<T: DeserializeOwned>(response: Response) -> Result<T> {
    parse(&check(response).await?.bytes().await?)
}

/// Parses a reply, or an event of a streamed one. Servers also report errors
/// this way, as the status is already sent once a stream has started.
pub(super) fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T> {
    match error_message(body) {
        Some(message) => Err(Error::Api(message)),
        None => Ok(serde_json::from_slice(body)?),
    }
}

/// The message of `{"error": {"message": "…"}}` or `{"error": "…"}`; any other
/// error is given as JSON.
fn error_message(body: &[u8]) -> Option<String> {
    let error = serde_json::from_slice::<ErrorBody>(body).ok()?.error?;
    let message = error["message"].as_str().or(error.as_str());
    Some(message.map_or_else(|| error.to_string(), str::to_owned))
}
