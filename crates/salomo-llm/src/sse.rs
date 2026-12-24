// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Server-sent events: the payloads of `data:` lines.

use std::future::ready;
use std::io;

use futures::{AsyncBufReadExt, Stream, TryStreamExt};

/// Turns a byte stream into the payloads of its `data:` lines, which may be
/// split across the chunks of bytes.
pub(crate) fn data<S, B, E>(bytes: S) -> impl Stream<Item = io::Result<String>>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let lines = bytes.map_err(io::Error::other).into_async_read().lines();
    lines.try_filter_map(|line| {
        let data = line.strip_prefix("data:");
        ready(Ok(data.map(|data| data.trim().to_owned())))
    })
}
