// Copyright 2026 The Jujutsu Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Requests and request-local outcomes for preparing backend object reads.
//!
//! Readers own the request order and retain outcomes only until their reads.
//! Backends prepare the objects without retaining these outcomes across
//! requests.

use std::fmt::Debug;
use std::sync::Arc;

use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::backend::FileId;
use crate::backend::MergedTreeValue;
use crate::backend::SymlinkId;
use crate::backend::TreeId;
use crate::backend::TreeValue;
use crate::repo_path::RepoPath;
use crate::repo_path::RepoPathBuf;

/// A borrowed ID of an object that a reader can prepare before reading it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ObjectIdRef<'a> {
    /// Regular file contents.
    File(&'a FileId),
    /// A symbolic link's target.
    Symlink(&'a SymlinkId),
    /// A directory's direct entries, not its descendants or file contents.
    Tree(&'a TreeId),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum ObjectKind {
    File,
    Symlink,
    Tree,
}

impl ObjectIdRef<'_> {
    /// Returns the underlying ID.
    pub fn object_id(&self) -> &(dyn crate::object_id::ObjectId + Sync) {
        match self {
            Self::File(id) => *id,
            Self::Symlink(id) => *id,
            Self::Tree(id) => *id,
        }
    }

    fn kind(&self) -> ObjectKind {
        match self {
            Self::File(_) => ObjectKind::File,
            Self::Symlink(_) => ObjectKind::Symlink,
            Self::Tree(_) => ObjectKind::Tree,
        }
    }
}

/// An object read at a path, including the path needed by access checks.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ObjectRead<'a> {
    /// The path at which the object is read.
    pub path: &'a RepoPath,
    /// The kind and ID that the reader expects.
    pub id: ObjectIdRef<'a>,
}

impl<'a> ObjectRead<'a> {
    /// Returns a read of regular file contents at `path`.
    pub fn file(path: &'a RepoPath, id: &'a FileId) -> Self {
        Self {
            path,
            id: ObjectIdRef::File(id),
        }
    }

    /// Returns the read performed for this tree value. Submodules are external
    /// repositories and do not request an object from this backend.
    pub fn from_tree_value(path: &'a RepoPath, value: &'a TreeValue) -> Option<Self> {
        let id = match value {
            TreeValue::File { id, .. } => ObjectIdRef::File(id),
            TreeValue::Symlink(id) => ObjectIdRef::Symlink(id),
            TreeValue::Tree(id) => ObjectIdRef::Tree(id),
            TreeValue::GitSubmodule(_) => return None,
        };
        Some(Self { path, id })
    }

    /// Returns the ordered reads for all terms named by a virtual-base marker.
    pub fn marker(path: &'a RepoPath, terms: &'a MergedTreeValue) -> Vec<Self> {
        terms
            .iter()
            .flatten()
            .filter_map(|term| Self::from_tree_value(path, term))
            .collect()
    }
}

/// Reads discovered together. Marker terms remain in their original order.
///
/// A marker stops needing its exclusive suffix at the first definitely absent
/// term. Its suffix can still be required independently or by another marker.
#[derive(Debug, Default)]
pub struct ObjectRequest<'a> {
    /// Independent reads, such as IDs obtained from tree entries.
    pub required: Vec<ObjectRead<'a>>,
    /// Ordered speculative groups, such as IDs named by virtual-base contents.
    pub markers: Vec<Vec<ObjectRead<'a>>>,
}

#[derive(Debug)]
struct ObjectReadFailure {
    path: RepoPathBuf,
    bytes: Vec<u8>,
    kind: ObjectKind,
    error: Arc<BackendError>,
}

/// The cause of a recorded failure that names the same object as its reader.
///
/// It stands for the failure below the reader's error, so that the object
/// context is not repeated.
struct SharedCause(Arc<BackendError>);

impl SharedCause {
    fn cause(&self) -> &(dyn std::error::Error + 'static) {
        std::error::Error::source(&*self.0).unwrap_or(&*self.0)
    }
}

impl Debug for SharedCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Debug::fmt(self.cause(), f)
    }
}

impl std::fmt::Display for SharedCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self.cause(), f)
    }
}

impl std::error::Error for SharedCause {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(&*self.0)?.source()
    }
}

/// Outcomes of one preparation, retained only by its immediate readers.
///
/// Preparation does not report speculative failures eagerly. Readers call
/// [`Self::check()`] in their semantic order before their normal object read.
/// No outcomes or failures are retained by the backend for a later request.
#[derive(Debug, Default)]
pub struct ObjectReadResults {
    failures: Vec<ObjectReadFailure>,
}

impl ObjectReadResults {
    /// Records an outcome. Successful preparation needs no retained entry.
    pub fn record(&mut self, read: ObjectRead<'_>, result: BackendResult<()>) {
        if let Err(error) = result {
            self.record_shared(read, Arc::new(error));
        }
    }

    /// Records a shared failure outcome without wrapping it again.
    pub fn record_shared(&mut self, read: ObjectRead<'_>, error: Arc<BackendError>) {
        let id = read.id.object_id();
        self.failures.push(ObjectReadFailure {
            path: read.path.to_owned(),
            bytes: id.to_bytes(),
            kind: read.id.kind(),
            error,
        });
    }

    /// Combines outcomes, for example after access-checking a request.
    pub fn extend(&mut self, other: Self) {
        self.failures.extend(other.failures);
    }

    /// Reports this read's outcome without starting recovery again.
    pub fn check(&self, read: ObjectRead<'_>) -> BackendResult<()> {
        if self.failures.is_empty() {
            return Ok(());
        }
        let id = read.id.object_id();
        let kind = read.id.kind();
        let Some(failure) = self.failures.iter().find(|failure| {
            failure.kind == kind
                && failure.path.as_ref() == read.path
                && failure.bytes == id.as_bytes()
        }) else {
            return Ok(());
        };
        let error = &failure.error;
        let object_type = id.object_type();
        let hash = id.hex();
        // A failure recorded with this object's own context gives its cause,
        // not itself, to the reader's error, which repeats that context.
        let names_object = match &**error {
            BackendError::ObjectNotFound {
                object_type: failed_type,
                hash: failed_hash,
                ..
            }
            | BackendError::ReadAccessDenied {
                object_type: failed_type,
                hash: failed_hash,
                ..
            }
            | BackendError::ReadObject {
                object_type: failed_type,
                hash: failed_hash,
                ..
            } => *failed_type == object_type && *failed_hash == hash,
            _ => false,
        };
        let shared_source = || -> Box<dyn std::error::Error + Send + Sync> {
            if names_object {
                Box::new(SharedCause(error.clone()))
            } else {
                Box::new(error.clone())
            }
        };
        Err(match &**error {
            BackendError::InvalidHashLength {
                expected, actual, ..
            } => BackendError::InvalidHashLength {
                expected: *expected,
                actual: *actual,
                object_type,
                hash,
            },
            BackendError::ObjectNotFound { source, .. } => BackendError::ObjectNotFound {
                object_type,
                hash,
                source: source.as_ref().map(|_| shared_source()),
            },
            BackendError::ReadAccessDenied { .. } => BackendError::ReadAccessDenied {
                object_type,
                hash,
                source: shared_source(),
            },
            _ => BackendError::ReadObject {
                object_type,
                hash,
                source: shared_source(),
            },
        })
    }

    /// Checks the independent inputs in their original order.
    pub fn check_required(&self, request: &ObjectRequest<'_>) -> BackendResult<()> {
        for &read in &request.required {
            self.check(read)?;
        }
        Ok(())
    }
}
