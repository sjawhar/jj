// Copyright 2024 The Jujutsu Authors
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

//! Provides a backend for testing ACLs

use std::path::Path;
use std::pin::Pin;
use std::time::SystemTime;

use async_trait::async_trait;
use futures::AsyncRead;
use futures::stream::BoxStream;
use jj_core::backend::Backend;
use jj_core::backend::BackendError;
use jj_core::backend::BackendLoadError;
use jj_core::backend::BackendResult;
use jj_core::backend::ChangeId;
use jj_core::backend::Commit;
use jj_core::backend::CommitId;
use jj_core::backend::CopyHistory;
use jj_core::backend::CopyId;
use jj_core::backend::CopyRecord;
use jj_core::backend::FileId;
use jj_core::backend::RelatedCopy;
use jj_core::backend::SigningFn;
use jj_core::backend::SymlinkId;
use jj_core::backend::Tree;
use jj_core::backend::TreeId;
use jj_core::object_id::ObjectId as _;
use jj_core::object_read::ObjectIdRef;
use jj_core::object_read::ObjectRead;
use jj_core::object_read::ObjectReadResults;
use jj_core::object_read::ObjectRequest;
use jj_core::repo_path::RepoPath;
use jj_core::repo_path::RepoPathBuf;

use crate::git_backend::GitBackend;
use crate::git_backend::GitBackendSettings;

const SECRET_CONTENTS_HEX: [&str; 4] = [
    // SHA-1
    "d97c5eada5d8c52079031eef0107a4430a9617c5", // "secret\n"
    "536aca34dbae6b2b8af26bebdcba83543c9546f0", // "secret"
    // SHA-256
    "6ecf416550a9e53369aebefa2071a4de6e03ed9a10136e60c3fcbd3bd05897fc", // "secret\n"
    "ed23037c9393c06980d673c327ad1b6719aec4ba614e1a34544d0cabe35f8be8", // "secret"
];

/// A commit backend that's completely compatible with the Git backend, except
/// that it refuses to read files and symlinks with the word "secret" in the
/// path, or "secret" or "secret\n" in the content.
#[derive(Debug)]
pub struct SecretBackend {
    inner: GitBackend,
}

impl SecretBackend {
    /// "secret"
    pub const NAME: &str = "secret";

    /// Loads the backend from the given path.
    pub fn load(
        settings: &GitBackendSettings,
        store_path: &Path,
    ) -> Result<Self, BackendLoadError> {
        let inner = GitBackend::load(settings, store_path)?;
        Ok(Self { inner })
    }

    /// Convert a git repo to using `SecretBackend`
    // TODO: Avoid this hack
    pub fn adopt_git_repo(workspace_path: &Path) {
        std::fs::write(
            workspace_path
                .join(".jj")
                .join("repo")
                .join("store")
                .join("type"),
            Self::NAME,
        )
        .unwrap();
    }
}

/// Refuses to read the object with the id `hex` at `path` if the path has the
/// word "secret" in it, or the object's contents are "secret" or "secret\n".
fn check_access(path: &RepoPath, object_type: &str, hex: String) -> BackendResult<()> {
    if path.as_internal_file_string().contains("secret")
        || SECRET_CONTENTS_HEX.contains(&hex.as_str())
    {
        return Err(BackendError::ReadAccessDenied {
            object_type: object_type.to_string(),
            hash: hex,
            source: "No access".into(),
        });
    }
    Ok(())
}

#[async_trait]
impl Backend for SecretBackend {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn commit_id_length(&self) -> usize {
        self.inner.commit_id_length()
    }

    fn change_id_length(&self) -> usize {
        self.inner.change_id_length()
    }

    fn root_commit_id(&self) -> &CommitId {
        self.inner.root_commit_id()
    }

    fn root_change_id(&self) -> &ChangeId {
        self.inner.root_change_id()
    }

    fn empty_tree_id(&self) -> &TreeId {
        self.inner.empty_tree_id()
    }

    fn concurrency(&self) -> usize {
        1
    }

    fn supports_object_recovery(&self) -> bool {
        self.inner.supports_object_recovery()
    }

    async fn prefetch_objects(&self, request: &ObjectRequest<'_>) -> ObjectReadResults {
        let mut outcomes = ObjectReadResults::default();
        let filtered = {
            let mut check_read = |read: ObjectRead<'_>| {
                let result = match read.id {
                    ObjectIdRef::File(id) => check_access(read.path, "file", id.hex()),
                    ObjectIdRef::Symlink(id) => check_access(read.path, "symlink", id.hex()),
                    ObjectIdRef::Tree(_) => Ok(()),
                };
                let permitted = result.is_ok();
                outcomes.record(read, result);
                permitted
            };
            let mut required = Vec::with_capacity(request.required.len());
            for &read in &request.required {
                if check_read(read) {
                    required.push(read);
                }
            }
            let mut markers = Vec::with_capacity(request.markers.len());
            for marker in &request.markers {
                let mut allowed = Vec::with_capacity(marker.len());
                for &read in marker {
                    if !check_read(read) {
                        break;
                    }
                    allowed.push(read);
                }
                if !allowed.is_empty() {
                    markers.push(allowed);
                }
            }
            ObjectRequest { required, markers }
        };
        // Denied-only IDs never reach Git. Their outcome is delivered only to
        // the reader that reaches them; checkout keeps its existing skip path.
        if !filtered.required.is_empty() || !filtered.markers.is_empty() {
            outcomes.extend(self.inner.prefetch_objects(&filtered).await);
        }
        outcomes
    }

    async fn read_file(
        &self,
        path: &RepoPath,
        id: &FileId,
    ) -> BackendResult<Pin<Box<dyn AsyncRead + Send>>> {
        check_access(path, "file", id.hex())?;
        self.inner.read_file(path, id).await
    }

    async fn file_size(&self, path: &RepoPath, id: &FileId) -> BackendResult<Option<u64>> {
        // The size of a file that can't be read is not told either.
        check_access(path, "file", id.hex())?;
        self.inner.file_size(path, id).await
    }

    async fn write_file(
        &self,
        path: &RepoPath,
        contents: &mut (dyn AsyncRead + Send + Unpin),
    ) -> BackendResult<FileId> {
        self.inner.write_file(path, contents).await
    }

    async fn read_symlink(&self, path: &RepoPath, id: &SymlinkId) -> BackendResult<String> {
        check_access(path, "symlink", id.hex())?;
        self.inner.read_symlink(path, id).await
    }

    async fn write_symlink(&self, path: &RepoPath, target: &str) -> BackendResult<SymlinkId> {
        self.inner.write_symlink(path, target).await
    }

    async fn read_copy(&self, _id: &CopyId) -> BackendResult<CopyHistory> {
        Err(BackendError::Unsupported(
            "The secret backend doesn't support copies".to_string(),
        ))
    }

    async fn write_copy(&self, _contents: &CopyHistory) -> BackendResult<CopyId> {
        Err(BackendError::Unsupported(
            "The secret backend doesn't support copies".to_string(),
        ))
    }

    async fn get_related_copies(&self, _copy_id: &CopyId) -> BackendResult<Vec<RelatedCopy>> {
        Err(BackendError::Unsupported(
            "The secret backend doesn't support copies".to_string(),
        ))
    }

    async fn read_tree(&self, path: &RepoPath, id: &TreeId) -> BackendResult<Tree> {
        self.inner.read_tree(path, id).await
    }

    async fn write_tree(&self, path: &RepoPath, contents: &Tree) -> BackendResult<TreeId> {
        self.inner.write_tree(path, contents).await
    }

    async fn read_commit(&self, id: &CommitId) -> BackendResult<Commit> {
        self.inner.read_commit(id).await
    }

    async fn write_commit(
        &self,
        contents: Commit,
        sign_with: Option<&mut SigningFn>,
    ) -> BackendResult<(CommitId, Commit)> {
        self.inner.write_commit(contents, sign_with).await
    }

    fn get_copy_records(
        &self,
        paths: Option<&[RepoPathBuf]>,
        root: &CommitId,
        head: &CommitId,
    ) -> BackendResult<BoxStream<'_, BackendResult<CopyRecord>>> {
        self.inner.get_copy_records(paths, root, head)
    }

    async fn gc(&self, heads: &[CommitId], keep_newer: SystemTime) -> BackendResult<()> {
        self.inner.gc(heads, keep_newer).await
    }
}
