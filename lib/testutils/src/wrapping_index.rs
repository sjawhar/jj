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

use std::sync::Arc;

use async_trait::async_trait;
use jj_lib::backend::CommitId;
use jj_lib::commit::Commit;
use jj_lib::default_index::DefaultIndexStore;
use jj_lib::default_index::DefaultMutableIndex;
use jj_lib::index::ChangeIdIndex;
use jj_lib::index::Index;
use jj_lib::index::IndexResult;
use jj_lib::index::MutableIndex;
use jj_lib::index::ReadonlyIndex;
use jj_lib::index_store::IndexStore;
use jj_lib::index_store::IndexStoreResult;
use jj_lib::object_id::HexPrefix;
use jj_lib::object_id::PrefixResolution;
use jj_lib::operation::Operation;
use jj_lib::repo_path::RepoPathBuf;
use jj_lib::revset::ResolvedExpression;
use jj_lib::revset::Revset;
use jj_lib::revset::RevsetEvaluationError;
use jj_lib::store::Store;

/// An index store of a type other than jj's default one. Its indexes answer
/// every query from the default index. When `EXACT` is set they say they
/// support exact queries; otherwise they keep the trait's default answer.
#[derive(Debug)]
pub(crate) struct WrappingIndexStore<const EXACT: bool> {
    pub(crate) inner: DefaultIndexStore,
}

#[async_trait(?Send)]
impl<const EXACT: bool> IndexStore for WrappingIndexStore<EXACT>
where
    WrappingReadonlyIndex<EXACT>: Index,
    WrappingMutableIndex<EXACT>: Index,
{
    fn name(&self) -> &'static str {
        "wrapping"
    }

    async fn get_index_at_op(
        &self,
        op: &Operation,
        store: &Arc<Store>,
    ) -> IndexStoreResult<Box<dyn ReadonlyIndex>> {
        let inner = self.inner.get_index_at_op(op, store).await?;
        Ok(Box::new(WrappingReadonlyIndex::<EXACT> { inner }))
    }

    fn write_index(
        &self,
        index: Box<dyn MutableIndex>,
        op: &Operation,
    ) -> IndexStoreResult<Box<dyn ReadonlyIndex>> {
        let index = index
            .downcast::<WrappingMutableIndex<EXACT>>()
            .expect("index to write must be a WrappingMutableIndex");
        let inner = self.inner.write_index(Box::new(index.inner), op)?;
        Ok(Box::new(WrappingReadonlyIndex::<EXACT> { inner }))
    }
}

pub(crate) struct WrappingReadonlyIndex<const EXACT: bool> {
    inner: Box<dyn ReadonlyIndex>,
}

impl<const EXACT: bool> ReadonlyIndex for WrappingReadonlyIndex<EXACT>
where
    Self: Index,
    WrappingMutableIndex<EXACT>: Index,
{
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
        Box::new(WrappingMutableIndex::<EXACT> { inner: *inner })
    }
}

pub(crate) struct WrappingMutableIndex<const EXACT: bool> {
    inner: DefaultMutableIndex,
}

#[async_trait]
impl<const EXACT: bool> MutableIndex for WrappingMutableIndex<EXACT>
where
    Self: Index,
    WrappingReadonlyIndex<EXACT>: Index,
{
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
            .downcast_ref::<WrappingReadonlyIndex<EXACT>>()
            .expect("index to merge in must be a WrappingReadonlyIndex");
        MutableIndex::merge_in(&mut self.inner, other.inner.as_ref())
    }
}

macro_rules! impl_index_by_wrapped {
    ($wrapper:ty, $inner:ident => $index:expr, { $($exact:item)* }) => {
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

            $($exact)*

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

impl_index_by_wrapped!(WrappingReadonlyIndex<true>, inner => inner.as_index(), {
    fn supports_exact_queries(&self) -> bool {
        true
    }
});
impl_index_by_wrapped!(WrappingMutableIndex<true>, inner => MutableIndex::as_index(inner), {
    fn supports_exact_queries(&self) -> bool {
        true
    }
});
impl_index_by_wrapped!(WrappingReadonlyIndex<false>, inner => inner.as_index(), {});
impl_index_by_wrapped!(WrappingMutableIndex<false>, inner => MutableIndex::as_index(inner), {});
