// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::future::Future;
use std::marker::PhantomData;

use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::{BoxError, Tool};

/// A [`Tool`] calling a closure; see [`toolify`].
pub struct FunctionTool<F, A> {
    name: String,
    func: F,
    args: PhantomData<fn(A)>,
}

impl<C, A, O, F, Fut> Tool<C> for FunctionTool<F, A>
where
    F: Fn(A, &C) -> Fut + Send + Sync,
    Fut: Future<Output = Result<O, BoxError>> + Send,
    A: DeserializeOwned + JsonSchema + Send,
    O: Serialize + JsonSchema,
{
    type Args = A;
    type Output = O;

    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, args: A, ctx: &C) -> impl Future<Output = Result<O, BoxError>> + Send {
        (self.func)(args, ctx)
    }
}

/// Makes a tool from a closure taking the arguments and the context.
///
/// The doc comment of the arguments type describes the tool. The returned
/// future cannot borrow the context: take what it needs before going async.
pub fn toolify<C, A, O, F, Fut>(name: impl Into<String>, func: F) -> FunctionTool<F, A>
where
    F: Fn(A, &C) -> Fut + Send + Sync,
    Fut: Future<Output = Result<O, BoxError>> + Send,
{
    FunctionTool {
        name: name.into(),
        func,
        args: PhantomData,
    }
}
