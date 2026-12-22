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

//! An index store whose indexes answer from jj's default index and record the
//! change ids jj notes as fresh.

use std::sync::Arc;
use std::sync::Mutex;

use async_trait::async_trait;
use jj_core::backend::ChangeId;
use jj_core::backend::CommitId;
use jj_core::commit::Commit;
use jj_core::index::ChangeIdIndex;
use jj_core::index::Index;
use jj_core::index::IndexResult;
use jj_core::index::MutableIndex;
use jj_core::index::ReadonlyIndex;
use jj_core::index_store::IndexStore;
use jj_core::index_store::IndexStoreResult;
use jj_core::object_id::HexPrefix;
use jj_core::object_id::PrefixResolution;
use jj_core::operation::Operation;
use jj_core::repo_path::RepoPathBuf;
use jj_core::revset_backend::ResolvedExpression;
use jj_core::revset_backend::Revset;
use jj_core::revset_backend::RevsetEvaluationError;
use jj_core::store::Store;
use jj_lib::default_index::DefaultIndexStore;
use jj_lib::default_index::DefaultMutableIndex;

/// The change ids passed to [`Index::note_fresh_change_id()`], in call order.
pub type FreshChangeIds = Arc<Mutex<Vec<ChangeId>>>;

/// An index store of another type than jj's default one, whose indexes answer
/// every query from the default index and record each fresh change id jj
/// notes.
#[derive(Debug)]
pub struct RecordingIndexStore {
    inner: DefaultIndexStore,
    noted: FreshChangeIds,
}

impl RecordingIndexStore {
    pub fn new(inner: DefaultIndexStore, noted: FreshChangeIds) -> Self {
        Self { inner, noted }
    }
}

#[async_trait(?Send)]
impl IndexStore for RecordingIndexStore {
    fn name(&self) -> &'static str {
        "recording"
    }

    async fn get_index_at_op(
        &self,
        op: &Operation,
        store: &Arc<Store>,
    ) -> IndexStoreResult<Box<dyn ReadonlyIndex>> {
        let inner = self.inner.get_index_at_op(op, store).await?;
        Ok(Box::new(RecordingReadonlyIndex {
            inner,
            noted: self.noted.clone(),
        }))
    }

    fn write_index(
        &self,
        index: Box<dyn MutableIndex>,
        op: &Operation,
    ) -> IndexStoreResult<Box<dyn ReadonlyIndex>> {
        let index = index
            .downcast::<RecordingMutableIndex>()
            .expect("index to write must be a RecordingMutableIndex");
        let inner = self.inner.write_index(Box::new(index.inner), op)?;
        Ok(Box::new(RecordingReadonlyIndex {
            inner,
            noted: self.noted.clone(),
        }))
    }
}

struct RecordingReadonlyIndex {
    inner: Box<dyn ReadonlyIndex>,
    noted: FreshChangeIds,
}

impl ReadonlyIndex for RecordingReadonlyIndex {
    fn as_index(&self) -> &dyn Index {
        self
    }

    fn change_id_index(
        &self,
        heads: &mut dyn Iterator<Item = &CommitId>,
    ) -> IndexResult<Box<dyn ChangeIdIndex>> {
        self.inner.change_id_index(heads)
    }

    fn start_modification(&self) -> Box<dyn MutableIndex> {
        let inner = self
            .inner
            .start_modification()
            .downcast::<DefaultMutableIndex>()
            .expect("the wrapped index must be the default index");
        Box::new(RecordingMutableIndex {
            inner: *inner,
            noted: self.noted.clone(),
        })
    }
}

struct RecordingMutableIndex {
    inner: DefaultMutableIndex,
    noted: FreshChangeIds,
}

#[async_trait]
impl MutableIndex for RecordingMutableIndex {
    fn as_index(&self) -> &dyn Index {
        self
    }

    fn change_id_index(
        &self,
        heads: &mut dyn Iterator<Item = &CommitId>,
    ) -> IndexResult<Box<dyn ChangeIdIndex + '_>> {
        MutableIndex::change_id_index(&self.inner, heads)
    }

    async fn add_commit(&mut self, commit: &Commit) -> IndexResult<()> {
        MutableIndex::add_commit(&mut self.inner, commit).await
    }

    fn merge_in(&mut self, other: &dyn ReadonlyIndex) -> IndexResult<()> {
        let other = other
            .downcast_ref::<RecordingReadonlyIndex>()
            .expect("index to merge in must be a RecordingReadonlyIndex");
        MutableIndex::merge_in(&mut self.inner, other.inner.as_ref())
    }
}

macro_rules! impl_recording_index {
    ($wrapper:ty, $inner:ident => $index:expr) => {
        #[async_trait]
        impl Index for $wrapper {
            async fn shortest_unique_commit_id_prefix_len(
                &self,
                commit_id: &CommitId,
            ) -> IndexResult<usize> {
                let $inner = &self.inner;
                $index.shortest_unique_commit_id_prefix_len(commit_id).await
            }

            async fn resolve_commit_id_prefix(
                &self,
                prefix: &HexPrefix,
            ) -> IndexResult<PrefixResolution<CommitId>> {
                let $inner = &self.inner;
                $index.resolve_commit_id_prefix(prefix).await
            }

            async fn has_id(&self, commit_id: &CommitId) -> IndexResult<bool> {
                let $inner = &self.inner;
                $index.has_id(commit_id).await
            }

            fn note_fresh_change_id(&self, change_id: &ChangeId) {
                self.noted.lock().unwrap().push(change_id.clone());
                let $inner = &self.inner;
                $index.note_fresh_change_id(change_id);
            }

            async fn is_ancestor(
                &self,
                ancestor_id: &CommitId,
                descendant_id: &CommitId,
            ) -> IndexResult<bool> {
                let $inner = &self.inner;
                $index.is_ancestor(ancestor_id, descendant_id).await
            }

            async fn common_ancestors(
                &self,
                set1: &[CommitId],
                set2: &[CommitId],
            ) -> IndexResult<Vec<CommitId>> {
                let $inner = &self.inner;
                $index.common_ancestors(set1, set2).await
            }

            fn all_heads_for_gc(&self) -> IndexResult<Box<dyn Iterator<Item = CommitId> + '_>> {
                let $inner = &self.inner;
                $index.all_heads_for_gc()
            }

            async fn heads(
                &self,
                candidates: &mut (dyn Iterator<Item = &CommitId> + Send),
            ) -> IndexResult<Vec<CommitId>> {
                let $inner = &self.inner;
                $index.heads(candidates).await
            }

            async fn changed_paths_in_commit(
                &self,
                commit_id: &CommitId,
            ) -> IndexResult<Option<Box<dyn Iterator<Item = RepoPathBuf> + '_>>> {
                let $inner = &self.inner;
                $index.changed_paths_in_commit(commit_id).await
            }

            fn evaluate_revset(
                &self,
                expression: &ResolvedExpression,
                store: &Arc<Store>,
            ) -> Result<Box<dyn Revset>, RevsetEvaluationError> {
                let $inner = &self.inner;
                $index.evaluate_revset(expression, store)
            }
        }
    };
}

impl_recording_index!(RecordingReadonlyIndex, inner => inner.as_index());
impl_recording_index!(RecordingMutableIndex, inner => MutableIndex::as_index(inner));
