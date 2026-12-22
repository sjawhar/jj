// Copyright 2020 The Jujutsu Authors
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

//! A commit loaded from the [`Store`], with convenient accessors.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Debug;
use std::fmt::Error;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::mem;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering as AtomicOrdering;

use futures::future::try_join_all;
use futures::try_join;
use itertools::Itertools as _;
use tracing::instrument;

use crate::backend;
use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::backend::ChangeId;
use crate::backend::CommitId;
use crate::backend::Signature;
use crate::backend::TreeId;
use crate::conflict_labels::ConflictLabels;
use crate::index::Index;
use crate::merge::Merge;
use crate::merge_contributions;
use crate::merge_contributions::MemberToken;
use crate::merge_contributions::MergeContributions;
use crate::merge_contributions::PathOrigins;
use crate::merge_fold::FoldedMerge;
use crate::merge_rule;
use crate::merged_tree::MergedTree;
use crate::repo_path::RepoPathBuf;
use crate::signing::SignResult;
use crate::signing::Verification;
use crate::store::Store;

/// A commit object read from the backend, along with its ID and the store it
/// came from.
///
/// Equality, ordering, and hashing are based on the commit ID only.
#[derive(Clone, serde::Serialize)]
pub struct Commit {
    #[serde(skip)]
    store: Arc<Store>,
    #[serde(rename = "commit_id")]
    id: CommitId,
    #[serde(flatten)]
    data: Arc<backend::Commit>,
}

impl Debug for Commit {
    fn fmt(&self, f: &mut Formatter) -> Result<(), Error> {
        f.debug_struct("Commit").field("id", &self.id).finish()
        // We intentionally don't print the `data` field. You can debug-print
        // `commit.store_commit()` to get those details.
        //
        // The reason is that `Commit` objects are debug-printed as part of many
        // other data structures and in tracing.
    }
}

impl PartialEq for Commit {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Commit {}

impl Ord for Commit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.id.cmp(&other.id)
    }
}

impl PartialOrd for Commit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for Commit {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl Commit {
    /// Creates a commit object from its backend representation.
    pub fn new(store: Arc<Store>, id: CommitId, data: Arc<backend::Commit>) -> Self {
        Self { store, id, data }
    }

    /// The store this commit was loaded from.
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// The commit ID.
    pub fn id(&self) -> &CommitId {
        &self.id
    }

    /// The IDs of the commit's parents.
    pub fn parent_ids(&self) -> &[CommitId] {
        &self.data.parents
    }

    /// Loads the commit's parents from the store.
    pub async fn parents(&self) -> BackendResult<Vec<Self>> {
        try_join_all(
            self.data
                .parents
                .iter()
                .map(|id| self.store.get_commit_async(id)),
        )
        .await
    }

    /// The commit's (possibly conflicted) root tree.
    pub fn tree(&self) -> MergedTree {
        MergedTree::new(
            self.store.clone(),
            self.data.root_tree.clone(),
            ConflictLabels::from_merge(self.data.conflict_labels.clone()),
        )
    }

    /// The IDs of the terms of the commit's root tree.
    pub fn tree_ids(&self) -> &Merge<TreeId> {
        &self.data.root_tree
    }

    /// Return the parent tree, merging the parent trees if there are multiple
    /// parents.
    pub async fn parent_tree(&self, index: &dyn Index) -> BackendResult<MergedTree> {
        // Avoid merging parent trees if known to be empty. The index could be
        // queried only when parents.len() > 1, but index query would be cheaper
        // than extracting parent commit from the store.
        if is_commit_empty_by_index(index, &self.id).await? == Some(true) {
            return Ok(self.tree());
        }
        let parents = self.parents().await?;
        merge_commit_trees(self.store(), index, &parents).await
    }

    /// Returns the parent tree, merging the parent trees if there are multiple
    /// parents, without resolving conflicts.
    pub async fn parent_tree_no_resolve(&self, index: &dyn Index) -> BackendResult<MergedTree> {
        // Avoid merging parent trees if known to be empty. The index could be
        // queried only when parents.len() > 1, but index query would be cheaper
        // than extracting parent commit from the store.
        if is_commit_empty_by_index(index, &self.id).await? == Some(true) {
            return Ok(self.tree());
        }
        let parents = self.parents().await?;
        merge_commit_trees_no_resolve(self.store(), index, &parents).await
    }

    /// Returns whether commit's content is empty. Commit description is not
    /// taken into consideration.
    pub async fn is_empty(&self, index: &dyn Index) -> BackendResult<bool> {
        if let Some(empty) = is_commit_empty_by_index(index, &self.id).await? {
            return Ok(empty);
        }
        is_backend_commit_empty(index, &self.store, &self.data).await
    }

    /// Returns whether the commit's root tree has conflicts.
    pub fn has_conflict(&self) -> bool {
        !self.tree_ids().is_resolved()
    }

    /// The commit's change ID.
    pub fn change_id(&self) -> &ChangeId {
        &self.data.change_id
    }

    /// The backend representation of the commit.
    pub fn store_commit(&self) -> &Arc<backend::Commit> {
        &self.data
    }

    /// The commit description.
    pub fn description(&self) -> &str {
        &self.data.description
    }

    /// The commit's author.
    pub fn author(&self) -> &Signature {
        &self.data.author
    }

    /// The commit's committer.
    pub fn committer(&self) -> &Signature {
        &self.data.committer
    }

    /// A commit is discardable if it has no change from its parent, and an
    /// empty description.
    pub async fn is_discardable(&self, index: &dyn Index) -> BackendResult<bool> {
        Ok(self.description().is_empty() && self.is_empty(index).await?)
    }

    /// A quick way to just check if a signature is present.
    pub fn is_signed(&self) -> bool {
        self.data.secure_sig.is_some()
    }

    /// A slow (but cached) way to get the full verification.
    pub fn verification(&self) -> SignResult<Option<Verification>> {
        self.data
            .secure_sig
            .as_ref()
            .map(|sig| self.store.signer().verify(&self.id, &sig.data, &sig.sig))
            .transpose()
    }

    /// A string describing the commit to be used in conflict markers. If a
    /// description is set, it will include the first line of the description.
    pub fn conflict_label(&self) -> String {
        if let Some(subject) = self.description().lines().next() {
            // Example: nlqwxzwn 7dd24e73 "first line of description"
            format!(
                "{} \"{}\"",
                self.conflict_label_short(),
                // Control characters shouldn't be written in conflict markers, and '\0' isn't
                // supported by the Git backend, so we just remove them. Unicode characters are
                // supported, so we don't have to remove them.
                subject.trim().replace(char::is_control, "")
            )
        } else {
            self.conflict_label_short()
        }
    }

    /// A short string describing the commit to be used in conflict markers.
    /// Does not include the commit description.
    fn conflict_label_short(&self) -> String {
        // Example: nlqwxzwn 7dd24e73
        format!("{:.8} {:.8}", self.change_id(), self.id())
    }

    /// A string describing the commit's parents to be used in conflict markers.
    pub async fn parents_conflict_label(&self) -> BackendResult<String> {
        let parents = self.parents().await?;
        Ok(conflict_label_for_commits(&parents))
    }
}

/// A string describing `commits` to be used in conflict markers.
///
/// If there is a single commit, returns the detailed conflict label for that
/// commit. If there are multiple commits, joins the short conflict labels of
/// each commit.
pub fn conflict_label_for_commits(commits: &[Commit]) -> String {
    if commits.len() == 1 {
        commits[0].conflict_label()
    } else {
        commits.iter().map(Commit::conflict_label_short).join(", ")
    }
}

/// Merges `commits`, resolving conflicts if possible.
///
/// Each commit is merged into the merge of the commits before it, against V,
/// the merge of their merge bases, by the rule of [`crate::merge_rule`].
#[instrument(skip(index))]
pub async fn merge_commit_trees(
    store: &Arc<Store>,
    index: &dyn Index,
    commits: &[Commit],
) -> BackendResult<MergedTree> {
    if let [commit] = commits {
        return Ok(commit.tree());
    }
    merge_trees_of_commits(store, index, commits, true).await
}

/// Merges `commits` without attempting to resolve file conflicts in the
/// result.
///
/// The merge bases of `commits` are still merged and resolved, which writes
/// trees and files to the store, and a virtual merge base can be written to the
/// store as a file (see [`crate::virtual_base::virtual_merge_base`]). Only the
/// outer merge is left unresolved.
#[instrument(skip(index))]
pub async fn merge_commit_trees_no_resolve(
    store: &Arc<Store>,
    index: &dyn Index,
    commits: &[Commit],
) -> BackendResult<MergedTree> {
    if let [commit] = commits {
        return Ok(commit.tree());
    }
    merge_trees_of_commits(store, index, commits, false).await
}

/// Merges `commits`, each with the token of the member it belongs to, as
/// [`merge_commit_trees`] does, and says what the members contribute at each
/// of `paths`, as [`crate::merge_contributions`] defines it: for each region of
/// the merge's conflicts there, which members wrote each byte of each side,
/// and which deleted text of the region's bases there.
///
/// `reference` names other commits of the members, with their tokens, such as
/// their tips in another merge of the same members, and `bases` the history
/// that no member contributed, such as the trunk the members are built on;
/// both only decide the history each commit is measured against. The merge
/// this returns is the one [`merge_commit_trees`] gives. A text conflict is
/// read once with each distinct base first
/// ([`crate::merge_contributions::Split`]). The other terms are ordered
/// canonically and serialized virtual-base annotations cannot anchor an
/// alignment. Materialized hunks still use jj's stored terms in their own
/// order. Where the reading of the merge
/// does not rebuild what jj merged, this fails with a
/// [`crate::merge_contributions::ContributionError`] rather than give a
/// partial answer.
pub async fn merge_commit_trees_with_contributions(
    store: &Arc<Store>,
    index: &dyn Index,
    commits: &[(Commit, MemberToken)],
    reference: &[(Commit, MemberToken)],
    bases: &[Commit],
    paths: &[RepoPathBuf],
) -> BackendResult<MergeContributions> {
    let entering =
        merge_contributions::entering_origins(store, index, commits, reference, bases, paths)
            .await?;
    let named_ids = commits
        .iter()
        .map(|(commit, _)| commit.id().clone())
        .collect_vec();
    let call = merge_contributions::Call::new(&named_ids);
    // The commits are merged in the order `merge_trees_of_commits` merges them.
    let mut commit_ids = named_ids.clone();
    if commit_ids.len() > 2 {
        commit_ids.sort_unstable();
    }
    let fold = ContributionFold {
        order: &commit_ids,
        paths,
        entering: &entering,
        started: AtomicBool::new(false),
        call: &call,
    };
    let merged = Box::pin(fold_commits(store, index, &fold, commit_ids.clone(), true)).await?;
    merge_contributions::contributions(store, merged.tree, merged.held, paths, &call).await
}

async fn merge_trees_of_commits(
    store: &Arc<Store>,
    index: &dyn Index,
    commits: &[Commit],
    resolve: bool,
) -> BackendResult<MergedTree> {
    let mut commit_ids = commits
        .iter()
        .map(|commit| commit.id().clone())
        .collect_vec();
    // The commits of a merge of three or more are merged in the order of their
    // commit ids, so the merge does not depend on the order they are named in.
    if commit_ids.len() > 2 {
        commit_ids.sort_unstable();
    }
    // The merge's future is boxed so that its nested type does not reach the
    // callers: unboxed, rustc overflows its recursion limit when it lays out
    // the futures of jj-cli.
    Box::pin(fold_commits(store, index, &TreeFold, commit_ids, resolve)).await
}

/// What [`fold_commits`] builds from a list of commits: their merge, one
/// commit at a time.
trait CommitFold {
    /// The merge of some commits.
    type Merged: Clone;

    /// The merge of some commits, as the fold carries it from one commit of a
    /// list to the next.
    type Folding;

    /// Whether V merges the merge bases in the order of their commit ids,
    /// rather than in the order the index returns them.
    const SORTS_BASES: bool;

    /// The merge of the one commit `id`.
    async fn commit(&self, store: &Arc<Store>, id: &CommitId) -> BackendResult<Self::Merged>;

    /// `merged`, the merge that a list of commits starts from.
    fn start(&self, merged: Self::Merged) -> BackendResult<Self::Folding>;

    /// Merges the commit `next_id` into `merged`, the merge of the commits
    /// `merged_ids`, against `base`, V, with the merge bases V merged, in the
    /// order the index returns them, and resolves the result if `resolve` is
    /// set.
    async fn merge_next(
        &self,
        store: &Arc<Store>,
        merged: Self::Folding,
        merged_ids: &[CommitId],
        next_id: &CommitId,
        base: (Self::Merged, &[CommitId]),
        resolve: bool,
    ) -> BackendResult<Self::Folding>;

    /// `merged`, the merge of a whole list of commits.
    async fn finish(&self, merged: Self::Folding) -> BackendResult<Self::Merged>;
}

/// Merges `commit_ids` one at a time, in the given order, as `fold` merges
/// them: each commit is merged into the merge of the commits before it,
/// against V, the merge of their merge bases. With no merge base, V is the
/// root commit, and with one, that commit. Two or more merge bases are merged
/// the same way, in the order [`CommitFold::SORTS_BASES`] gives, before the
/// merge that needs them goes on. V of merge bases is merged once for each
/// list of them in that order: where the same list comes up again, at a later
/// step or at another level, the fold takes the V it merged before.
///
/// Each merge is resolved but the last one, and the last one too if `resolve`
/// is set. The merges that wait for their V are kept in a `Vec`, so merge
/// bases nested to any depth take no more of the call stack than one merge.
async fn fold_commits<F: CommitFold>(
    store: &Arc<Store>,
    index: &dyn Index,
    fold: &F,
    commit_ids: Vec<CommitId>,
    resolve: bool,
) -> BackendResult<F::Merged> {
    /// The commits being merged, the position of the next one, and the merge
    /// of the commits before it.
    struct WorkItem<M> {
        commit_ids: Vec<CommitId>,
        pos: usize,
        merged: M,
    }

    /// A work item whose next commit waits for V, with the merge bases V
    /// merges, in the order the index returns them.
    struct Waiting<M> {
        item: WorkItem<M>,
        base_ids: Vec<CommitId>,
    }

    let Some(first_id) = commit_ids.first() else {
        return fold.commit(store, store.root_commit_id()).await;
    };
    let merged = fold.start(fold.commit(store, first_id).await?)?;
    let mut item = WorkItem {
        commit_ids,
        pos: 1,
        merged,
    };
    // The work items below `item`, the last of which waits for the merge that
    // `item` builds.
    let mut waiting: Vec<Waiting<F::Folding>> = vec![];
    // V of each set of two or more merge bases merged so far, by their ids in
    // the order the fold merges them in.
    let mut merged_bases: HashMap<Vec<CommitId>, F::Merged> = HashMap::new();
    loop {
        let (base, base_ids) = if let Some(next_id) = item.commit_ids.get(item.pos) {
            let base_ids = index
                .common_ancestors(&item.commit_ids[..item.pos], slice::from_ref(next_id))
                .await
                // TODO: indexing error shouldn't be a "BackendError"
                .map_err(|err| BackendError::Other(err.into()))?;
            if base_ids.len() < 2 {
                let base_id = base_ids.first().unwrap_or(store.root_commit_id());
                let base = fold.commit(store, base_id).await?;
                (base, base_ids)
            } else {
                let mut fold_ids = base_ids.clone();
                if F::SORTS_BASES {
                    fold_ids.sort_unstable();
                }
                if let Some(base) = merged_bases.get(&fold_ids) {
                    (base.clone(), base_ids)
                } else {
                    let merged = fold.start(fold.commit(store, &fold_ids[0]).await?)?;
                    let bases = WorkItem {
                        commit_ids: fold_ids,
                        pos: 1,
                        merged,
                    };
                    waiting.push(Waiting {
                        item: mem::replace(&mut item, bases),
                        base_ids,
                    });
                    continue;
                }
            }
        } else if let Some(below) = waiting.pop() {
            let bases = mem::replace(&mut item, below.item);
            let merged = fold.finish(bases.merged).await?;
            merged_bases.insert(bases.commit_ids, merged.clone());
            (merged, below.base_ids)
        } else {
            return fold.finish(item.merged).await;
        };
        let resolve = resolve || item.pos + 1 < item.commit_ids.len() || !waiting.is_empty();
        let (merged_ids, next_ids) = item.commit_ids.split_at(item.pos);
        item.merged = fold
            .merge_next(
                store,
                item.merged,
                merged_ids,
                &next_ids[0],
                (base, &base_ids),
                resolve,
            )
            .await?;
        item.pos += 1;
    }
}

/// The merge of the trees of commits, two at a time by the rule of
/// [`merge_rule`]: where V does not resolve, [`merge_rule::merge_parent_values`]
/// gives the value at that path, so that V's terms cannot cancel content that
/// the merged trees hold (<https://github.com/jj-vcs/jj/issues/6369>).
///
/// A merge that resolves is carried to the next commit as a [`FoldedMerge`],
/// whose trees are not written, where the step is one it carries; its trees
/// are written when the list's merge is done, or when a step it does not carry
/// needs them.
struct TreeFold;

/// The number of steps of merges of many commits that wrote the trees of the
/// merge they start from, because that merge could not be carried to the next
/// commit unwritten, on this thread since it started. A merge runs on the
/// thread that asks for it, so a test reads here what its own merges did,
/// whatever the tests beside it do; nothing else reads it.
pub fn steps_writing_trees() -> usize {
    STEPS_WRITING_TREES.get()
}

thread_local! {
    static STEPS_WRITING_TREES: Cell<usize> = const { Cell::new(0) };
}

/// The merge of the commits so far, as [`TreeFold`] carries it.
enum TreeFolding {
    /// A merge whose trees are written. `merged` says that it is what
    /// [`MergedTree::resolve`] gave, its terms not simplified after the merge
    /// of its trees (see [`FoldedMerge::from_tree`]).
    Tree { tree: MergedTree, merged: bool },
    /// A merge whose trees are not written.
    Folded(FoldedMerge),
}

impl CommitFold for TreeFold {
    type Merged = MergedTree;
    type Folding = TreeFolding;

    /// V merges the merge bases in the order of their commit ids, so that V
    /// does not depend on the order they were made in.
    const SORTS_BASES: bool = true;

    async fn commit(&self, store: &Arc<Store>, id: &CommitId) -> BackendResult<MergedTree> {
        Ok(store.get_commit_async(id).await?.tree())
    }

    fn start(&self, tree: MergedTree) -> BackendResult<TreeFolding> {
        Ok(TreeFolding::Tree {
            tree,
            merged: false,
        })
    }

    /// V's label lists the merge bases in the order the index returns them.
    async fn merge_next(
        &self,
        store: &Arc<Store>,
        merged: TreeFolding,
        merged_ids: &[CommitId],
        next_id: &CommitId,
        (base, base_ids): (MergedTree, &[CommitId]),
        resolve: bool,
    ) -> BackendResult<TreeFolding> {
        let StepLabels {
            label,
            base_label,
            next_tree,
            next_label,
        } = step_labels(store, merged_ids, base_ids, next_id).await?;
        if resolve {
            let seeded;
            let folded = match &merged {
                TreeFolding::Folded(folded) => Some(folded),
                TreeFolding::Tree { tree, merged } => {
                    seeded = FoldedMerge::from_tree(tree, *merged).await?;
                    seeded.as_ref()
                }
            };
            if let Some(folded) = folded {
                let step = folded.merge_next(
                    &label,
                    (&base, base_label.as_str()),
                    (&next_tree, next_label.as_str()),
                );
                if let Some(folded) = Box::pin(step).await? {
                    return Ok(TreeFolding::Folded(folded));
                }
            }
        }
        STEPS_WRITING_TREES.set(STEPS_WRITING_TREES.get() + 1);
        let tree = match merged {
            TreeFolding::Tree { tree, .. } => tree,
            TreeFolding::Folded(folded) => folded.into_tree().await?,
        };
        let num_terms: usize = [&tree, &base, &next_tree]
            .iter()
            .map(|tree| tree.tree_ids().as_slice().len())
            .sum();
        let step = written_step(
            store,
            (tree, label),
            (base, base_label),
            (next_tree, next_label),
        )
        .await?;
        let tree = resolve_step(step.unresolved, resolve).await?;
        // The merge resolved its terms as they were, unless it simplified them
        // or replaced a virtual merge base, either of which changes the number
        // of terms or replaces some.
        let merged =
            resolve && step.replaced.is_empty() && tree.tree_ids().as_slice().len() == num_terms;
        Ok(TreeFolding::Tree { tree, merged })
    }

    async fn finish(&self, merged: TreeFolding) -> BackendResult<MergedTree> {
        match merged {
            TreeFolding::Tree { tree, .. } => Ok(tree),
            TreeFolding::Folded(folded) => folded.into_tree().await,
        }
    }
}

/// The labels of a step of the merge of many commits, and the tree of the
/// commit it merges in: the label of the commits merged so far, V's label,
/// which lists the merge bases in the order the index returns them, and the
/// commit's tree and label.
struct StepLabels {
    label: String,
    base_label: String,
    next_tree: MergedTree,
    next_label: String,
}

/// The [`StepLabels`] of the step that merges the commit `next_id` into the
/// merge of `merged_ids` against V, the merge of `base_ids`.
async fn step_labels(
    store: &Arc<Store>,
    merged_ids: &[CommitId],
    base_ids: &[CommitId],
    next_id: &CommitId,
) -> BackendResult<StepLabels> {
    let merged_commits = try_join_all(merged_ids.iter().map(|id| store.get_commit_async(id)));
    let base_commits = try_join_all(base_ids.iter().map(|id| store.get_commit_async(id)));
    let next = store.get_commit_async(next_id);
    let (merged_commits, base_commits, next) = try_join!(merged_commits, base_commits, next)?;
    Ok(StepLabels {
        label: conflict_label_for_commits(&merged_commits),
        base_label: conflict_label_for_commits(&base_commits),
        next_tree: next.tree(),
        next_label: next.conflict_label(),
    })
}

/// A step of the merge of many commits that writes the trees it merges: jj's
/// merge of `merged` and `next` against `base`, V, each with its label, left
/// unresolved as [`merge_rule::merge_parent_trees`] gives it, and the paths
/// where it replaced a virtual merge base.
struct WrittenStep {
    unresolved: MergedTree,
    replaced: Vec<RepoPathBuf>,
}

/// The [`WrittenStep`] that [`TreeFold`] takes where [`FoldedMerge`] does not
/// carry the step, and [`ContributionFold`] at every step; [`resolve_step`]
/// resolves it.
async fn written_step(
    store: &Arc<Store>,
    merged: (MergedTree, String),
    base: (MergedTree, String),
    next: (MergedTree, String),
) -> BackendResult<WrittenStep> {
    let (unresolved, replaced) =
        merge_rule::merge_parent_trees(store, merged, base, next, false).await?;
    Ok(WrittenStep {
        unresolved,
        replaced,
    })
}

/// `unresolved`, a [`WrittenStep`]'s merge, resolved if `resolve` is set,
/// exactly as `merge_rule::merge_parent_trees(.., resolve)` resolves it.
async fn resolve_step(unresolved: MergedTree, resolve: bool) -> BackendResult<MergedTree> {
    if resolve {
        unresolved.resolve_unchecked().await
    } else {
        Ok(unresolved)
    }
}

/// The merge of the trees of commits as [`TreeFold`] merges them, with what
/// the members contribute at some paths (see
/// [`crate::merge_contributions`]). It takes the written step at every step,
/// never [`FoldedMerge`]'s, as it reads jj's own terms of each step; the
/// merge it gives is the one [`TreeFold`] gives.
struct ContributionFold<'a> {
    /// The commits merged, in the order the fold merges them.
    order: &'a [CommitId],
    paths: &'a [RepoPathBuf],
    /// The origins each commit merged enters with, at each path.
    entering: &'a HashMap<CommitId, Vec<PathOrigins>>,
    /// Whether the fold started the list of commits merged. [`fold_commits`]
    /// starts that list before any list of merge bases, whose merges are V
    /// and carry no contributions.
    started: AtomicBool,
    call: &'a merge_contributions::Call<'a>,
}

/// The merge of some commits, as [`ContributionFold`] gives it: the merge, and,
/// for the list of commits merged, what the fold holds at each path.
#[derive(Clone)]
struct ContributionMerged {
    tree: MergedTree,
    held: Option<Vec<PathOrigins>>,
}

/// The merge of some commits, as [`ContributionFold`] carries it.
enum ContributionFolding {
    /// The merge of the commits merged so far, with what the fold holds at
    /// each path.
    Commits {
        tree: MergedTree,
        held: Vec<PathOrigins>,
    },
    /// The merge of some merge bases, for V.
    Bases(MergedTree),
}

impl ContributionFold<'_> {
    /// The origins the first commit merged enters with; the call enters every
    /// commit it merges, so none missing is an error, never empty origins.
    fn first_origins(&self) -> BackendResult<Vec<PathOrigins>> {
        self.order
            .first()
            .and_then(|id| self.entering.get(id))
            .cloned()
            .ok_or_else(|| self.call.out_of_order())
    }
}

impl CommitFold for ContributionFold<'_> {
    type Merged = ContributionMerged;
    type Folding = ContributionFolding;

    /// As [`TreeFold`]'s, so that V is the same.
    const SORTS_BASES: bool = true;

    async fn commit(&self, store: &Arc<Store>, id: &CommitId) -> BackendResult<ContributionMerged> {
        Ok(ContributionMerged {
            tree: store.get_commit_async(id).await?.tree(),
            held: None,
        })
    }

    fn start(&self, merged: ContributionMerged) -> BackendResult<ContributionFolding> {
        if self.started.swap(true, AtomicOrdering::Relaxed) {
            return Ok(ContributionFolding::Bases(merged.tree));
        }
        Ok(ContributionFolding::Commits {
            tree: merged.tree,
            held: self.first_origins()?,
        })
    }

    async fn merge_next(
        &self,
        store: &Arc<Store>,
        merged: ContributionFolding,
        merged_ids: &[CommitId],
        next_id: &CommitId,
        (base, base_ids): (ContributionMerged, &[CommitId]),
        resolve: bool,
    ) -> BackendResult<ContributionFolding> {
        let StepLabels {
            label,
            base_label,
            next_tree,
            next_label,
        } = step_labels(store, merged_ids, base_ids, next_id).await?;
        let (tree, held) = match merged {
            ContributionFolding::Bases(tree) => {
                let step = written_step(
                    store,
                    (tree, label),
                    (base.tree, base_label),
                    (next_tree, next_label),
                )
                .await?;
                let tree = resolve_step(step.unresolved, resolve).await?;
                return Ok(ContributionFolding::Bases(tree));
            }
            ContributionFolding::Commits { tree, held } => (tree, held),
        };
        let position = merged_ids.len();
        if self.order.get(..position) != Some(merged_ids)
            || self.order.get(position) != Some(next_id)
        {
            return Err(self.call.out_of_order());
        }
        let entering = self
            .entering
            .get(next_id)
            .ok_or_else(|| self.call.out_of_order())?;
        let step = written_step(
            store,
            (tree.clone(), label),
            (base.tree.clone(), base_label),
            (next_tree.clone(), next_label),
        )
        .await?;
        // The contribution fold reads the step both unresolved and resolved.
        let resolved = resolve_step(step.unresolved.clone(), resolve).await?;
        let trees = merge_contributions::StepTrees {
            merged: &tree,
            base: &base.tree,
            next: &next_tree,
            unresolved: &step.unresolved,
            resolved: &resolved,
        };
        let held = merge_contributions::step(store, &trees, self.paths, &held, entering, self.call)
            .await?;
        Ok(ContributionFolding::Commits {
            tree: resolved,
            held,
        })
    }

    async fn finish(&self, merged: ContributionFolding) -> BackendResult<ContributionMerged> {
        Ok(match merged {
            ContributionFolding::Commits { tree, held } => ContributionMerged {
                tree,
                held: Some(held),
            },
            ContributionFolding::Bases(tree) => ContributionMerged { tree, held: None },
        })
    }
}

/// Finds the commits to use as input to the recursive merge algorithm, as a
/// merge of commit ids: each commit of `commit_ids` after the first is merged
/// into the merge of the commits before it, against the merge of their merge
/// bases, which are merged the same way in the order the index returns them,
/// and each merge is flattened.
///
/// The merge of commits' trees no longer flattens this merge: it merges the
/// merge bases in the order of their commit ids and resolves each step, so
/// that V, the merge of the merge bases, cannot cancel content that the merged
/// trees hold. This function is kept for the callers of the library.
pub async fn find_recursive_merge_commits(
    store: &Arc<Store>,
    index: &dyn Index,
    commit_ids: Vec<CommitId>,
) -> BackendResult<Merge<CommitId>> {
    fold_commits(store, index, &CommitIdFold, commit_ids, false).await
}

/// The merge of commit ids, where each merge is flattened.
struct CommitIdFold;

impl CommitFold for CommitIdFold {
    type Merged = Merge<CommitId>;
    type Folding = Merge<CommitId>;

    const SORTS_BASES: bool = false;

    async fn commit(&self, _store: &Arc<Store>, id: &CommitId) -> BackendResult<Merge<CommitId>> {
        Ok(Merge::resolved(id.clone()))
    }

    fn start(&self, merged: Merge<CommitId>) -> BackendResult<Merge<CommitId>> {
        Ok(merged)
    }

    async fn merge_next(
        &self,
        _store: &Arc<Store>,
        merged: Merge<CommitId>,
        _merged_ids: &[CommitId],
        next_id: &CommitId,
        (base, _base_ids): (Merge<CommitId>, &[CommitId]),
        _resolve: bool,
    ) -> BackendResult<Merge<CommitId>> {
        let next = Merge::resolved(next_id.clone());
        Ok(Merge::from_vec(vec![merged, base, next]).flatten())
    }

    async fn finish(&self, merged: Merge<CommitId>) -> BackendResult<Merge<CommitId>> {
        Ok(merged)
    }
}

/// Returns whether the backend commit's tree is the same as its parent tree
/// (the merged parent trees if there are multiple parents).
pub async fn is_backend_commit_empty(
    index: &dyn Index,
    store: &Arc<Store>,
    commit: &backend::Commit,
) -> BackendResult<bool> {
    if let [parent_id] = &*commit.parents {
        return Ok(commit.root_tree == *store.get_commit_async(parent_id).await?.tree_ids());
    }
    let parents = try_join_all(commit.parents.iter().map(|id| store.get_commit_async(id))).await?;
    let parent_tree = merge_commit_trees(store, index, &parents).await?;
    Ok(commit.root_tree == *parent_tree.tree_ids())
}

async fn is_commit_empty_by_index(index: &dyn Index, id: &CommitId) -> BackendResult<Option<bool>> {
    let maybe_paths = index
        .changed_paths_in_commit(id)
        .await
        // TODO: index error shouldn't be a "BackendError"
        .map_err(|err| BackendError::Other(err.into()))?;
    Ok(maybe_paths.map(|mut paths| paths.next().is_none()))
}

/// Extension methods for iterators over [`Commit`]s.
pub trait CommitIteratorExt<'c, I> {
    /// Maps the commits to their IDs.
    fn ids(self) -> impl Iterator<Item = &'c CommitId>;
}

impl<'c, I> CommitIteratorExt<'c, I> for I
where
    I: Iterator<Item = &'c Commit>,
{
    fn ids(self) -> impl Iterator<Item = &'c CommitId> {
        self.map(|commit| commit.id())
    }
}

/// Wrapper to sort `Commit` by committer timestamp.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CommitByCommitterTimestamp(pub Commit);

impl Ord for CommitByCommitterTimestamp {
    fn cmp(&self, other: &Self) -> Ordering {
        let self_timestamp = &self.0.committer().timestamp.timestamp;
        let other_timestamp = &other.0.committer().timestamp.timestamp;
        self_timestamp
            .cmp(other_timestamp)
            .then_with(|| self.0.cmp(&other.0)) // to comply with Eq
    }
}

impl PartialOrd for CommitByCommitterTimestamp {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_contribution_fold_without_its_first_commits_origins_fails() {
        let order = [CommitId::from_hex("0123"), CommitId::from_hex("abcd")];
        let call = merge_contributions::Call::new(&order);
        let entering = HashMap::from([(order[1].clone(), vec![PathOrigins::new()])]);
        let paths = [RepoPathBuf::from_internal_string("f").unwrap()];
        let fold = ContributionFold {
            order: &order,
            paths: &paths,
            entering: &entering,
            started: AtomicBool::new(false),
            call: &call,
        };
        let error = fold.first_origins().unwrap_err();
        assert_eq!(
            error.to_string(),
            "The contribution fold of 0123, abcd took a step out of the commits' order"
        );
    }
}
