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

//! A repo whose index records the prefixes it is asked to prefetch.

use std::sync::Arc;
use std::sync::Mutex;

use async_trait::async_trait;
use itertools::Itertools as _;
use jj_lib::backend::ChangeId;
use jj_lib::backend::CommitId;
use jj_lib::index::Index;
use jj_lib::index::IndexError;
use jj_lib::index::IndexResult;
use jj_lib::index::ResolvedChangeTargets;
use jj_lib::object_id::HexPrefix;
use jj_lib::object_id::PrefixResolution;
use jj_lib::op_store::OpStore;
use jj_lib::repo::ReadonlyRepo;
use jj_lib::repo::Repo;
use jj_lib::repo_path::RepoPathBuf;
use jj_lib::revset::ResolvedExpression;
use jj_lib::revset::Revset;
use jj_lib::revset::RevsetEvaluationError;
use jj_lib::store::Store;
use jj_lib::submodule_store::SubmoduleStore;
use jj_lib::view::View;

/// The prefixes of one [`Index::prefetch_prefixes()`] call: commit ID prefixes
/// in hex and change ID prefixes in reverse hex, each list sorted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Prefetch {
    pub commit_prefixes: Vec<String>,
    pub change_prefixes: Vec<String>,
}

/// A [`Repo`] that answers everything from another repo, except that its
/// index records each [`Index::prefetch_prefixes()`] call.
pub struct PrefetchRecordingRepo<'a> {
    repo: &'a dyn Repo,
    index: PrefetchRecordingIndex<'a>,
}

impl<'a> PrefetchRecordingRepo<'a> {
    /// Wraps `repo`. Its index's prefetches succeed.
    pub fn new(repo: &'a dyn Repo) -> Self {
        Self::with_prefetch_error(repo, None)
    }

    /// Wraps `repo`. Its index's prefetches fail with `message`.
    pub fn failing(repo: &'a dyn Repo, message: &'static str) -> Self {
        Self::with_prefetch_error(repo, Some(message))
    }

    fn with_prefetch_error(repo: &'a dyn Repo, prefetch_error: Option<&'static str>) -> Self {
        Self {
            repo,
            index: PrefetchRecordingIndex {
                inner: repo.index(),
                prefetch_error,
                prefetches: Mutex::new(vec![]),
            },
        }
    }

    /// Returns the prefetches recorded so far, oldest first, and forgets them.
    pub fn take_prefetches(&self) -> Vec<Prefetch> {
        std::mem::take(&mut *self.index.prefetches.lock().unwrap())
    }
}

#[async_trait(?Send)]
impl Repo for PrefetchRecordingRepo<'_> {
    fn base_repo(&self) -> &ReadonlyRepo {
        self.repo.base_repo()
    }

    fn store(&self) -> &Arc<Store> {
        self.repo.store()
    }

    fn op_store(&self) -> &Arc<dyn OpStore> {
        self.repo.op_store()
    }

    fn index(&self) -> &dyn Index {
        &self.index
    }

    fn view(&self) -> &View {
        self.repo.view()
    }

    fn submodule_store(&self) -> &Arc<dyn SubmoduleStore> {
        self.repo.submodule_store()
    }

    async fn resolve_change_id_prefix(
        &self,
        prefix: &HexPrefix,
    ) -> IndexResult<PrefixResolution<ResolvedChangeTargets>> {
        self.repo.resolve_change_id_prefix(prefix).await
    }

    async fn shortest_unique_change_id_prefix_len(
        &self,
        target_id_bytes: &ChangeId,
    ) -> IndexResult<usize> {
        self.repo
            .shortest_unique_change_id_prefix_len(target_id_bytes)
            .await
    }
}

struct PrefetchRecordingIndex<'a> {
    inner: &'a dyn Index,
    prefetch_error: Option<&'static str>,
    prefetches: Mutex<Vec<Prefetch>>,
}

#[async_trait]
impl Index for PrefetchRecordingIndex<'_> {
    async fn shortest_unique_commit_id_prefix_len(
        &self,
        commit_id: &CommitId,
    ) -> IndexResult<usize> {
        self.inner
            .shortest_unique_commit_id_prefix_len(commit_id)
            .await
    }

    async fn resolve_commit_id_prefix(
        &self,
        prefix: &HexPrefix,
    ) -> IndexResult<PrefixResolution<CommitId>> {
        self.inner.resolve_commit_id_prefix(prefix).await
    }

    async fn prefetch_prefixes(
        &self,
        commit_prefixes: &[HexPrefix],
        change_prefixes: &[HexPrefix],
    ) -> IndexResult<()> {
        self.prefetches.lock().unwrap().push(Prefetch {
            commit_prefixes: commit_prefixes
                .iter()
                .map(HexPrefix::hex)
                .sorted()
                .collect(),
            change_prefixes: change_prefixes
                .iter()
                .map(HexPrefix::reverse_hex)
                .sorted()
                .collect(),
        });
        match self.prefetch_error {
            Some(message) => Err(IndexError::Other(message.into())),
            None => {
                self.inner
                    .prefetch_prefixes(commit_prefixes, change_prefixes)
                    .await
            }
        }
    }

    async fn has_id(&self, commit_id: &CommitId) -> IndexResult<bool> {
        self.inner.has_id(commit_id).await
    }

    async fn is_ancestor(
        &self,
        ancestor_id: &CommitId,
        descendant_id: &CommitId,
    ) -> IndexResult<bool> {
        self.inner.is_ancestor(ancestor_id, descendant_id).await
    }

    async fn common_ancestors(
        &self,
        set1: &[CommitId],
        set2: &[CommitId],
    ) -> IndexResult<Vec<CommitId>> {
        self.inner.common_ancestors(set1, set2).await
    }

    fn all_heads_for_gc(&self) -> IndexResult<Box<dyn Iterator<Item = CommitId> + '_>> {
        self.inner.all_heads_for_gc()
    }

    async fn heads(
        &self,
        candidates: &mut (dyn Iterator<Item = &CommitId> + Send),
    ) -> IndexResult<Vec<CommitId>> {
        self.inner.heads(candidates).await
    }

    async fn changed_paths_in_commit(
        &self,
        commit_id: &CommitId,
    ) -> IndexResult<Option<Box<dyn Iterator<Item = RepoPathBuf> + '_>>> {
        self.inner.changed_paths_in_commit(commit_id).await
    }

    fn evaluate_revset(
        &self,
        expression: &ResolvedExpression,
        store: &Arc<Store>,
    ) -> Result<Box<dyn Revset>, RevsetEvaluationError> {
        self.inner.evaluate_revset(expression, store)
    }
}
