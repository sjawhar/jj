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

#![expect(missing_docs)]

use std::cell::Cell;
use std::collections::HashMap;
use std::collections::HashSet;
use std::iter;
use std::mem;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use futures::StreamExt as _;
use futures::TryStreamExt as _;
use futures::future::ready;
use futures::future::try_join_all;
use futures::try_join;
use indexmap::IndexMap;
use indexmap::IndexSet;
use itertools::Itertools as _;
use tracing::instrument;

use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::backend::CommitId;
use crate::backend::MergedTreeValue;
use crate::backend::MergedTreeValueExt as _;
use crate::commit::Commit;
use crate::commit::CommitIteratorExt as _;
use crate::commit::conflict_label_for_commits;
use crate::commit_builder::CommitBuilder;
use crate::conflict_labels::ConflictLabels;
use crate::index::Index;
use crate::index::IndexResult;
use crate::index::ResolvedChangeTargets;
use crate::iter_util::fallible_any;
use crate::matchers::FilesMatcher;
use crate::matchers::Matcher;
use crate::matchers::Visit;
use crate::merge::Diff;
use crate::merge::Merge;
use crate::merge_contributions;
use crate::merge_contributions::MemberToken;
use crate::merge_contributions::MergeContributions;
use crate::merge_contributions::PathOrigins;
use crate::merge_fold::FoldedMerge;
use crate::merge_rule;
use crate::merged_tree::MergedTree;
use crate::merged_tree_builder::MergedTreeBuilder;
use crate::repo::MutableRepo;
use crate::repo::Repo;
use crate::repo_path::RepoPath;
use crate::repo_path::RepoPathBuf;
use crate::revset::RevsetExpression;
use crate::revset::RevsetStreamExt as _;
use crate::store::Store;
use crate::virtual_base;

/// Merges `commits` and tries to resolve any conflicts recursively.
#[instrument(skip(repo))]
pub async fn merge_commit_trees(repo: &dyn Repo, commits: &[Commit]) -> BackendResult<MergedTree> {
    if let [commit] = commits {
        Ok(commit.tree())
    } else {
        merge_trees_of_commits(repo.store(), repo.index(), commits, true).await
    }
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
/// read once with each of its distinct bases first, the other terms in a
/// canonical order ([`crate::merge_contributions::Split`]), so that the same
/// terms are read the same way whatever order the fold left them in, and
/// every hunk any order of them shows is in some split. A split's regions
/// can differ from the hunks jj materializes for the merge, which follow
/// jj's own order of the terms. Where the reading of the merge
/// does not rebuild what jj merged, this fails with a
/// [`crate::merge_contributions::ContributionError`] rather than give a
/// partial answer.
pub async fn merge_commit_trees_with_contributions(
    repo: &dyn Repo,
    commits: &[(Commit, MemberToken)],
    reference: &[(Commit, MemberToken)],
    bases: &[Commit],
    paths: &[RepoPathBuf],
) -> BackendResult<MergeContributions> {
    let store = repo.store();
    let entering =
        merge_contributions::entering_origins(repo, commits, reference, bases, paths).await?;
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
    let merged = Box::pin(fold_commits(
        store,
        repo.index(),
        &fold,
        commit_ids.clone(),
        true,
    ))
    .await?;
    merge_contributions::contributions(store, merged.tree, merged.held, paths, &call).await
}

/// Merges `commits` without attempting to resolve file conflicts in the
/// result.
///
/// The merge bases of `commits` are still merged and resolved, which writes
/// trees and files to the store, and a virtual merge base can be written to the
/// store as a file (see [`crate::virtual_base::virtual_merge_base`]). Only the
/// outer merge is left unresolved.
pub async fn merge_commit_trees_no_resolve(
    repo: &dyn Repo,
    commits: &[Commit],
) -> BackendResult<MergedTree> {
    if let [commit] = commits {
        Ok(commit.tree())
    } else {
        merge_commit_trees_no_resolve_without_repo(repo.store(), repo.index(), commits).await
    }
}

/// Merges `commits` without attempting to resolve file conflicts in the
/// result.
///
/// Like [`merge_commit_trees_no_resolve`], this still merges, resolves and
/// writes the merge bases of `commits`, and can write a virtual merge base.
#[instrument(skip(index))]
pub async fn merge_commit_trees_no_resolve_without_repo(
    store: &Arc<Store>,
    index: &dyn Index,
    commits: &[Commit],
) -> BackendResult<MergedTree> {
    merge_trees_of_commits(store, index, commits, false).await
}

/// The merge of the trees of `parents`, as [`merge_commit_trees`] gives it,
/// and, where they are two or more, the same merge left unresolved, which it
/// is the resolution of (see `MergedTree::merge_with_unresolved`).
async fn merge_parents(
    repo: &dyn Repo,
    parents: &[Commit],
) -> BackendResult<(MergedTree, Option<MergedTree>)> {
    if parents.len() < 2 {
        return Ok((merge_commit_trees(repo, parents).await?, None));
    }
    let unresolved = merge_commit_trees_no_resolve(repo, parents).await?;
    let resolved = unresolved.clone().resolve().await?;
    Ok((resolved, Some(unresolved)))
}

/// A tree of a merge, with its label and the unresolved merge that it is the
/// resolution of, if any (see `MergedTree::merge_with_unresolved`).
type MergeInput = (MergedTree, String, Option<MergedTree>);

/// The two trees of the merge that rebases a commit from `old_parents` onto
/// `new_parents` before the commit's own tree: the new parents' merge, then
/// the old parents' merge, each with its label and its unresolved merge, so
/// that where the merge replaces a virtual merge base, the parents' merges
/// enter as their terms (see [`merge_parents`]).
async fn rebase_parent_terms(
    repo: &dyn Repo,
    old_parents: &[Commit],
    new_parents: &[Commit],
) -> BackendResult<(MergeInput, MergeInput)> {
    let ((old_base, old_unresolved), (new_base, new_unresolved)) = try_join!(
        merge_parents(repo, old_parents),
        merge_parents(repo, new_parents)
    )?;
    let new_label = format!(
        "{} (rebase destination)",
        conflict_label_for_commits(new_parents)
    );
    let old_label = format!(
        "{} (parents of rebased revision)",
        conflict_label_for_commits(old_parents)
    );
    Ok((
        (new_base, new_label, new_unresolved),
        (old_base, old_label, old_unresolved),
    ))
}

/// A source of a squash, with its selected changes.
struct SourceCommit<'a> {
    commit: &'a CommitWithSelection,
    /// The selected changes: the merge of the commit's parents and the
    /// selected tree, each with its label.
    diff: Diff<(MergedTree, String)>,
    /// Whether the squash abandons the commit; otherwise it rewrites the
    /// commit without the selected changes.
    abandon: bool,
}

/// The tree of `destination` once `sources` are squashed into it, where it
/// descends from at least one of them that merges three or more commits
/// (`merge_sources`). `rewrites` holds each commit that the squash rewrote
/// before this, with the commit that it became: the sources that it did not
/// abandon, and their descendants, `destination` among them, which became
/// `rewritten_destination`.
///
/// jj squashes into a descendant in two merges: the rebase of each
/// descendant takes the selected changes out of it, and the selected changes
/// are then made to the rebased destination. Each merge resolves what it can
/// before the next starts, and a source that merges three or more commits
/// makes its changes against the merge of its parents, which can be a
/// conflict: resolved apart, the two merges can leave a value that no commit
/// held, such as a merge base's own base.
///
/// So the tree is also built in one merge. Its terms are `destination`'s own
/// tree, the change that the squash's rebase made to it, and the selected
/// changes. The change of the rebase is found from `destination` up, through
/// whatever commits the squash rebased: a commit whose parents the squash
/// abandoned got those commits' own parents in their place, so the merge of
/// its parents changed from the old ones' to those; and a commit of which
/// one parent was rebased, or rewritten, changed as that parent did, which
/// is followed in turn. (Where two or more parents were rebased, the merges
/// of the parents before and after are the terms, the rebased parents as
/// they are.) The merge of the parents of a source that merges three or more
/// commits is one term wherever it comes up, with a virtual merge base at
/// each path where it is a conflict of files (see [`with_virtual_bases`]):
/// the selected changes are made against it, as the merge of two commits
/// whose merge bases disagree is made against theirs, and the terms that
/// take the changes out and put them back cancel.
///
/// The one merge decides the paths where it has a virtual merge base to work
/// with: where the parents of such a source hold a conflict of files (each
/// term a file or absent), and where it replaced a virtual merge base with
/// the terms that it stands for. Every other path keeps the value that jj's
/// two merges give.
async fn squash_into_descendant(
    repo: &dyn Repo,
    destination: &Commit,
    rewritten_destination: &Commit,
    destination_label: String,
    sources: &[SourceCommit<'_>],
    merge_sources: &HashSet<CommitId>,
    rewrites: &[(Commit, Commit)],
) -> BackendResult<MergedTree> {
    let two_merges = MergedTree::merge(Merge::from_diffs(
        (rewritten_destination.tree(), destination_label.clone()),
        sources.iter().map(|source| source.diff.clone()),
    ))
    .await?;
    let destination_tree = destination.tree();
    // The selected changes of each source as terms, and, for each source that
    // merges three or more commits, the ids of its parents with the term
    // that their merge is.
    let mut changes: Vec<Diff<MergeInput>> = vec![];
    let mut merged_parents: Vec<(&[CommitId], MergeInput)> = vec![];
    let mut paths = vec![];
    for source in sources {
        let (parent_tree, parent_label) = source.diff.before.clone();
        let (selected_tree, selected_label) = source.diff.after.clone();
        let parent_term = if merge_sources.contains(source.commit.commit.id()) {
            let (parent_tree, based) =
                with_virtual_bases(parent_tree, &selected_tree, &destination_tree).await?;
            paths.extend(based);
            let parent_term = (parent_tree, parent_label, None);
            merged_parents.push((source.commit.commit.parent_ids(), parent_term.clone()));
            parent_term
        } else {
            (parent_tree, parent_label, None)
        };
        changes.push(Diff::new(
            parent_term,
            (selected_tree, selected_label, None),
        ));
    }
    // The merge of `commits` as a term: `term`, or the term of a source's
    // parents if they are `commits`.
    let parents_term = |commits: &[Commit], term: MergeInput| {
        let merged = merged_parents
            .iter()
            .find(|(ids, _)| commits.iter().map(|commit| commit.id()).eq(*ids));
        merged.map_or(term, |(_, term)| term.clone())
    };
    // The commit that each rewritten commit was at first, and the one that
    // each commit became at last.
    let was: HashMap<&CommitId, &Commit> =
        rewrites.iter().map(|(old, new)| (new.id(), old)).collect();
    let became: HashMap<&CommitId, &Commit> =
        rewrites.iter().map(|(old, new)| (old.id(), new)).collect();
    // The changes that the squash's rebase made to the destination's tree,
    // from the destination up.
    let mut rebase_changes: Vec<Diff<MergeInput>> = vec![];
    let mut commit = destination.clone();
    loop {
        let kept_source = sources
            .iter()
            .position(|source| !source.abandon && source.commit.commit.id() == commit.id());
        if let Some(source) = kept_source {
            // The squash took the selected changes out of the source.
            rebase_changes.push(changes[source].clone().invert());
        }
        let rebased = followed(&commit, &became).clone();
        if rebased.id() == commit.id() {
            break;
        }
        let (old_parents, new_parents) = try_join!(commit.parents(), rebased.parents())?;
        let were = new_parents
            .iter()
            .map(|parent| followed(parent, &was).clone())
            .collect_vec();
        if !were.iter().ids().eq(old_parents.iter().ids()) {
            // Parents that the squash abandoned gave way to their own.
            let (after, before) = rebase_parent_terms(repo, &old_parents, &were).await?;
            rebase_changes.push(Diff::new(before, parents_term(&were, after)));
        }
        let mut changed = iter::zip(&were, &new_parents).filter(|(was, now)| was.id() != now.id());
        match (changed.next(), changed.next()) {
            (None, _) => break,
            (Some((was, _)), None) => commit = was.clone(),
            (Some(_), Some(_)) => {
                let (after, before) = rebase_parent_terms(repo, &were, &new_parents).await?;
                rebase_changes.push(Diff::new(parents_term(&were, before), after));
                break;
            }
        }
    }
    // The destination's rebased tree as terms, the outermost change of the
    // rebase first, as a rebase puts its new parents first: each change's
    // new side, then its old side, then the next change, and the
    // destination's own tree last.
    let mut terms = vec![(destination_tree, destination_label, None)];
    for change in rebase_changes {
        terms.extend([change.before, change.after]);
    }
    let mut terms = terms.into_iter().rev();
    let first = terms.next().expect("the destination's tree");
    let rebase = terms
        .tuples()
        .map(|(before, after)| Diff::new(before, after));
    let merge = Merge::from_diffs(first, rebase.chain(changes));
    let (one_merge, replaced) = MergedTree::merge_replacing(merge, &[], true).await?;
    paths.extend(replaced);
    with_values_at(two_merges, &one_merge, &paths).await
}

/// The commit that `commit` leads to through `links`, which give, by a
/// commit's id, the commit that it was, or the one that it became.
fn followed<'a>(mut commit: &'a Commit, links: &HashMap<&CommitId, &'a Commit>) -> &'a Commit {
    while let Some(&next) = links.get(commit.id()) {
        commit = next;
    }
    commit
}

/// `tree`, the merge of the parents of a commit that merges three or more
/// commits, with a virtual merge base in place of each conflict of files
/// (see [`virtual_base::virtual_merge_base`]), and the paths of those: the
/// tree against which the commit's changes are merged into `side2` where
/// `side1` is the commit's selected tree, as the merge of two commits is
/// made against the merge of their merge bases. Its marker lines are no line
/// of a side of `side1` or of `side2` there; a base of theirs can be the
/// same virtual merge base.
async fn with_virtual_bases(
    tree: MergedTree,
    side1: &MergedTree,
    side2: &MergedTree,
) -> BackendResult<(MergedTree, Vec<RepoPathBuf>)> {
    let sides = |value: MergedTreeValue| {
        let absent = iter::repeat_n(None, value.removes().len());
        Merge::from_removes_adds(absent, value.adds().cloned())
    };
    let mut bases = vec![];
    if tree.store().supports_object_recovery() {
        let mut inputs = vec![];
        for (path, value) in tree.conflicts() {
            let value = value?;
            if value.to_file_merge().is_none() {
                continue;
            }
            let (value1, value2) = try_join!(side1.path_value(&path), side2.path_value(&path))?;
            inputs.push((path, value, sides(value1), sides(value2)));
        }
        virtual_base::prefetch_virtual_bases(
            tree.store(),
            inputs
                .iter()
                .map(|(path, base, side1, side2)| (path.as_ref(), base, side1, side2)),
        )
        .await?;
        for (path, value, side1_value, side2_value) in inputs {
            let base = virtual_base::virtual_merge_base(
                tree.store(),
                &path,
                &value,
                tree.labels(),
                &side1_value,
                &side2_value,
            )
            .await?;
            bases.push((path, base));
        }
    } else {
        for (path, value) in tree.conflicts() {
            let value = value?;
            if value.to_file_merge().is_none() {
                continue;
            }
            let (value1, value2) = try_join!(side1.path_value(&path), side2.path_value(&path))?;
            let base = virtual_base::virtual_merge_base(
                tree.store(),
                &path,
                &value,
                tree.labels(),
                &sides(value1),
                &sides(value2),
            )
            .await?;
            bases.push((path, base));
        }
    }
    if bases.is_empty() {
        return Ok((tree, vec![]));
    }
    let paths = bases.iter().map(|(path, _)| path.clone()).collect();
    let mut builder = MergedTreeBuilder::new(tree);
    for (path, base) in bases {
        builder.set_or_remove(path, Merge::normal(base));
    }
    Ok((builder.write_tree().await?, paths))
}

/// `tree` with the values that `merged` holds at `paths` written over its own,
/// resolved where they resolve. Where one of those values is a conflict, its
/// first term takes the place of `tree`'s first, and its other terms go
/// after `tree`'s own, each with `merged`'s label for it, so that `tree`'s
/// conflicts at other paths keep their labels.
async fn with_values_at(
    tree: MergedTree,
    merged: &MergedTree,
    paths: &[RepoPathBuf],
) -> BackendResult<MergedTree> {
    if paths.is_empty() {
        return Ok(tree);
    }
    let mut values = vec![];
    for path in paths {
        values.push((path.clone(), merged.path_value(path).await?));
    }
    if values.iter().all(|(_, value)| value.is_resolved()) {
        let mut builder = MergedTreeBuilder::new(tree);
        for (path, value) in values {
            builder.set_or_remove(path, value);
        }
        return builder.write_tree().await;
    }
    let store = tree.store().clone();
    let own_sides = tree.tree_ids().num_sides();
    let num_sides = own_sides + merged.tree_ids().num_sides() - 1;
    let mut tree_ids = tree.tree_ids().clone();
    tree_ids.pad_to(num_sides, store.empty_tree_id());
    let own_labels = tree.labels_by_term("");
    let merged_labels = merged.labels_by_term("");
    let labels = own_labels
        .iter()
        .chain(&merged_labels.as_slice()[1..])
        .map(|&label| label.to_owned())
        .collect_vec();
    let labels = ConflictLabels::from_merge(Merge::from_vec(labels));
    let mut builder = MergedTreeBuilder::new(MergedTree::new(store, tree_ids, labels));
    for (path, value) in values {
        let value = match value.into_resolved() {
            Ok(resolved) => Merge::resolved(resolved),
            Err(conflict) => {
                let (first, others) = conflict.as_slice().split_first().expect("a term");
                let absent = iter::repeat_n(None, 2 * (own_sides - 1));
                let terms = iter::once(first.clone())
                    .chain(absent)
                    .chain(others.iter().cloned());
                Merge::from_vec(terms.collect_vec())
            }
        };
        builder.set_or_remove(path, value);
    }
    builder.write_tree().await
}

/// The merge of the trees of `commits`, resolved if `resolve` is set.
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
        if self.started.swap(true, Ordering::Relaxed) {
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

/// Restore matching paths from the source into the destination.
pub async fn restore_tree(
    source: &MergedTree,
    destination: &MergedTree,
    source_label: String,
    destination_label: String,
    matcher: &dyn Matcher,
) -> BackendResult<MergedTree> {
    if matcher.visit(RepoPath::root()) == Visit::AllRecursively {
        // Optimization for a common case
        return Ok(source.clone());
    }
    let mut diff_stream = source.diff_stream(destination, matcher);
    let mut paths = Vec::new();
    while let Some(entry) = diff_stream.next().await {
        // TODO: We should be able to not traverse deeper in the diff if the matcher
        // matches an entire subtree.
        paths.push(entry.path);
    }
    let matcher = FilesMatcher::new(paths);

    let select_matching =
        async |tree: &MergedTree, labels: ConflictLabels| -> BackendResult<MergedTree> {
            let empty_tree_ids = Merge::repeated(
                tree.store().empty_tree_id().clone(),
                tree.tree_ids().num_sides(),
            );
            let labeled_empty_tree = MergedTree::new(tree.store().clone(), empty_tree_ids, labels);
            let mut builder = MergedTreeBuilder::new(labeled_empty_tree);
            for (path, value) in tree.entries_matching(&matcher) {
                // TODO: if https://github.com/jj-vcs/jj/issues/4152 is implemented, we will need
                // to expand resolved conflicts into `Merge::repeated(value, num_sides)`.
                builder.set_or_remove(path, value?);
            }
            builder.write_tree().await
        };

    const RESTORE_BASE_LABEL: &str = "base files for restore";

    // To avoid confusion between the destination tree and the base tree, we add a
    // prefix to the conflict labels of the base tree.
    let base_labels = ConflictLabels::from_merge(destination.labels().as_merge().map(|label| {
        if label.is_empty() || label.starts_with(RESTORE_BASE_LABEL) {
            label.clone()
        } else {
            format!("{RESTORE_BASE_LABEL} (from {label})")
        }
    }));

    // Merging the trees this way ensures that when restoring a conflicted file into
    // a conflicted commit, we preserve the labels of both commits even if the
    // commits had different conflict labels. The labels we add here for
    // non-conflicted trees will generally not be visible to users since they will
    // always be removed during simplification when materializing any individual
    // file. However, they could be useful in the future if we add a command which
    // shows the labels for all the sides of a conflicted commit, and they are also
    // useful for debugging.
    // TODO: using a merge is required for retaining conflict labels when restoring
    // from/into conflicted trees, but maybe we could optimize the case where both
    // trees are already resolved.
    MergedTree::merge(Merge::from_vec(vec![
        (
            destination.clone(),
            format!("{destination_label} (restore destination)"),
        ),
        (
            select_matching(destination, base_labels).await?,
            format!("{RESTORE_BASE_LABEL} (from {destination_label})"),
        ),
        (
            select_matching(source, source.labels().clone()).await?,
            format!("restored files (from {source_label})"),
        ),
    ]))
    .await
}

pub async fn rebase_commit(
    mut_repo: &mut MutableRepo,
    old_commit: Commit,
    new_parents: Vec<CommitId>,
) -> BackendResult<Commit> {
    let rewriter = CommitRewriter::new(mut_repo, old_commit, new_parents);
    let builder = rewriter.rebase().await?;
    builder.write().await
}

/// Helps rewrite a commit.
pub struct CommitRewriter<'repo> {
    mut_repo: &'repo mut MutableRepo,
    old_commit: Commit,
    new_parents: Vec<CommitId>,
}

impl<'repo> CommitRewriter<'repo> {
    /// Create a new instance.
    pub fn new(
        mut_repo: &'repo mut MutableRepo,
        old_commit: Commit,
        new_parents: Vec<CommitId>,
    ) -> Self {
        Self {
            mut_repo,
            old_commit,
            new_parents,
        }
    }

    /// Returns the `MutableRepo`.
    pub fn repo_mut(&mut self) -> &mut MutableRepo {
        self.mut_repo
    }

    /// The commit we're rewriting.
    pub fn old_commit(&self) -> &Commit {
        &self.old_commit
    }

    /// Get the old commit's intended new parents.
    pub fn new_parents(&self) -> &[CommitId] {
        &self.new_parents
    }

    /// Set the old commit's intended new parents.
    pub fn set_new_parents(&mut self, new_parents: Vec<CommitId>) {
        self.new_parents = new_parents;
    }

    /// Set the old commit's intended new parents to be the rewritten versions
    /// of the given parents.
    pub fn set_new_rewritten_parents(&mut self, unrewritten_parents: &[CommitId]) {
        self.new_parents = self.mut_repo.new_parents(unrewritten_parents);
    }

    /// Update the intended new parents by replacing any occurrence of
    /// `old_parent` by `new_parents`.
    pub fn replace_parent<'a>(
        &mut self,
        old_parent: &CommitId,
        new_parents: impl IntoIterator<Item = &'a CommitId>,
    ) {
        if let Some(i) = self.new_parents.iter().position(|p| p == old_parent) {
            self.new_parents
                .splice(i..i + 1, new_parents.into_iter().cloned());
            let mut unique = HashSet::new();
            self.new_parents.retain(|p| unique.insert(p.clone()));
        }
    }

    /// Checks if the intended new parents are different from the old commit's
    /// parents.
    pub fn parents_changed(&self) -> bool {
        self.new_parents != self.old_commit.parent_ids()
    }

    /// If a merge commit would end up with one parent being an ancestor of the
    /// other, then filter out the ancestor.
    pub async fn simplify_ancestor_merge(&mut self) -> IndexResult<()> {
        let head_set: HashSet<_> = self
            .mut_repo
            .index()
            .heads(&mut self.new_parents.iter())
            .await?
            .into_iter()
            .collect();
        self.new_parents.retain(|parent| head_set.contains(parent));
        Ok(())
    }

    /// Records the old commit as abandoned with the new parents.
    ///
    /// This is equivalent to `reparent(settings).abandon()`, but is cheaper.
    pub fn abandon(self) {
        let old_commit_id = self.old_commit.id().clone();
        let new_parents = self.new_parents;
        self.mut_repo
            .record_abandoned_commit_with_parents(old_commit_id, new_parents);
    }

    /// Rebase the old commit onto the new parents. Returns a `CommitBuilder`
    /// for the new commit. Returns `None` if the commit was abandoned.
    pub async fn rebase_with_empty_behavior(
        self,
        empty: EmptyBehavior,
    ) -> BackendResult<Option<CommitBuilder<'repo>>> {
        let old_parents_fut = self.old_commit.parents();
        let new_parents_fut = try_join_all(
            self.new_parents
                .iter()
                .map(|new_parent_id| self.mut_repo.store().get_commit_async(new_parent_id)),
        );
        let (old_parents, new_parents) = try_join!(old_parents_fut, new_parents_fut)?;
        let old_parent_trees = old_parents
            .iter()
            .map(|parent| parent.tree_ids().clone())
            .collect_vec();
        let new_parent_trees = new_parents
            .iter()
            .map(|parent| parent.tree_ids().clone())
            .collect_vec();

        let (was_empty, new_tree) = if new_parent_trees == old_parent_trees {
            (
                // Optimization: was_empty is only used for newly empty, but when the
                // parents haven't changed it can't be newly empty.
                true,
                // Optimization: Skip merging.
                self.old_commit.tree(),
            )
        } else {
            // We wouldn't need to resolve merge conflicts here if the
            // same-change rule is "keep". See 9d4a97381f30 "rewrite: don't
            // resolve intermediate parent tree when rebasing" for details.
            let (new_base, old_base) =
                rebase_parent_terms(self.mut_repo, &old_parents, &new_parents).await?;
            let was_empty = old_base.0.tree_ids() == self.old_commit.tree_ids();
            let old_tree = (
                self.old_commit.tree(),
                format!("{} (rebased revision)", self.old_commit.conflict_label()),
                None,
            );
            let merge = Merge::from_diffs(new_base, [Diff::new(old_base, old_tree)]);
            (was_empty, MergedTree::merge_with_unresolved(merge).await?)
        };
        // Ensure we don't abandon commits with multiple parents (merge commits), even
        // if they're empty.
        if let [parent] = &new_parents[..] {
            let should_abandon = match empty {
                EmptyBehavior::Keep => false,
                EmptyBehavior::AbandonNewlyEmpty => {
                    parent.tree_ids() == new_tree.tree_ids() && !was_empty
                }
                EmptyBehavior::AbandonAllEmpty => parent.tree_ids() == new_tree.tree_ids(),
            };
            if should_abandon {
                self.abandon();
                return Ok(None);
            }
        }

        let builder = self
            .mut_repo
            .rewrite_commit(&self.old_commit)
            .set_parents(self.new_parents)
            .set_tree(new_tree);
        Ok(Some(builder))
    }

    /// Rebase the old commit onto the new parents. Returns a `CommitBuilder`
    /// for the new commit.
    pub async fn rebase(self) -> BackendResult<CommitBuilder<'repo>> {
        let builder = self.rebase_with_empty_behavior(EmptyBehavior::Keep).await?;
        Ok(builder.unwrap())
    }

    /// Rewrite the old commit onto the new parents without changing its
    /// contents. Returns a `CommitBuilder` for the new commit.
    pub fn reparent(self) -> CommitBuilder<'repo> {
        self.mut_repo
            .rewrite_commit(&self.old_commit)
            .set_parents(self.new_parents)
    }
}

#[derive(Debug)]
pub enum RebasedCommit {
    Rewritten(Commit),
    Abandoned { parent_id: CommitId },
}

pub async fn rebase_commit_with_options(
    mut rewriter: CommitRewriter<'_>,
    options: &RebaseOptions,
) -> BackendResult<RebasedCommit> {
    // If specified, don't create commit where one parent is an ancestor of another.
    if options.simplify_ancestor_merge {
        rewriter
            .simplify_ancestor_merge()
            .await
            // TODO: indexing error shouldn't be a "BackendError"
            .map_err(|err| BackendError::Other(err.into()))?;
    }

    let single_parent = match &rewriter.new_parents[..] {
        [parent_id] => Some(parent_id.clone()),
        _ => None,
    };
    let new_parents_len = rewriter.new_parents.len();
    if let Some(builder) = rewriter.rebase_with_empty_behavior(options.empty).await? {
        let new_commit = builder.write().await?;
        Ok(RebasedCommit::Rewritten(new_commit))
    } else {
        assert_eq!(new_parents_len, 1);
        Ok(RebasedCommit::Abandoned {
            parent_id: single_parent.unwrap(),
        })
    }
}

/// Moves changes from `sources` to the `destination` parent, returns new tree.
// TODO: pass conflict labels as argument to provide more specific information
pub async fn rebase_to_dest_parent(
    repo: &dyn Repo,
    sources: &[Commit],
    destination: &Commit,
) -> BackendResult<MergedTree> {
    if let [source] = sources
        && source.parent_ids() == destination.parent_ids()
    {
        return Ok(source.tree());
    }

    let diffs: Vec<_> = try_join_all(sources.iter().map(async |source| -> BackendResult<_> {
        Ok(Diff::new(
            (
                source.parent_tree(repo).await?,
                format!(
                    "{} (original parents)",
                    source.parents_conflict_label().await?
                ),
            ),
            (
                source.tree(),
                format!("{} (original revision)", source.conflict_label()),
            ),
        ))
    }))
    .await?;
    MergedTree::merge(Merge::from_diffs(
        (
            destination.parent_tree(repo).await?,
            format!(
                "{} (new parents)",
                destination.parents_conflict_label().await?
            ),
        ),
        diffs,
    ))
    .await
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum EmptyBehavior {
    /// Always keep empty commits
    #[default]
    Keep,
    /// Skips commits that would be empty after the rebase, but that were not
    /// originally empty.
    /// Will never skip merge commits with multiple non-empty parents.
    AbandonNewlyEmpty,
    /// Skips all empty commits, including ones that were empty before the
    /// rebase.
    /// Will never skip merge commits with multiple non-empty parents.
    AbandonAllEmpty,
}

/// Controls the configuration of a rebase.
// If we wanted to add a flag similar to `git rebase --ignore-date`, then this
// makes it much easier by ensuring that the only changes required are to
// change the RebaseOptions construction in the CLI, and changing the
// rebase_commit function to actually use the flag, and ensure we don't need to
// plumb it in.
#[derive(Clone, Debug, Default)]
pub struct RebaseOptions {
    pub empty: EmptyBehavior,
    pub rewrite_refs: RewriteRefsOptions,
    /// If a merge commit would end up with one parent being an ancestor of the
    /// other, then filter out the ancestor.
    pub simplify_ancestor_merge: bool,
}

/// Configuration for [`MutableRepo::update_rewritten_references()`].
#[derive(Clone, Debug, Default)]
pub struct RewriteRefsOptions {
    /// Whether or not delete bookmarks pointing to the abandoned commits.
    ///
    /// If false, bookmarks will be moved to the parents of the abandoned
    /// commit.
    pub delete_abandoned_bookmarks: bool,
}

#[derive(Debug)]
pub struct MoveCommitsStats {
    /// The number of commits in the target set which were rebased.
    pub num_rebased_targets: u32,
    /// The number of descendant commits which were rebased.
    pub num_rebased_descendants: u32,
    /// The number of commits for which rebase was skipped, due to the commit
    /// already being in place.
    pub num_skipped_rebases: u32,
    /// The number of commits which were abandoned due to being empty.
    pub num_abandoned_empty: u32,
    /// The rebased commits
    pub rebased_commits: HashMap<CommitId, RebasedCommit>,
}

/// Target and destination commits to be rebased by [`move_commits()`].
#[derive(Clone, Debug)]
pub struct MoveCommitsLocation {
    pub new_parent_ids: Vec<CommitId>,
    pub new_child_ids: Vec<CommitId>,
    pub target: MoveCommitsTarget,
}

#[derive(Clone, Debug)]
pub enum MoveCommitsTarget {
    /// The commits to be moved. Commits should be mutable and in reverse
    /// topological order.
    Commits(Vec<CommitId>),
    /// The root commits to be moved, along with all their descendants.
    Roots(Vec<CommitId>),
}

#[derive(Clone, Debug)]
pub struct ComputedMoveCommits {
    target_commit_ids: IndexSet<CommitId>,
    descendants: Vec<Commit>,
    commit_new_parents_map: HashMap<CommitId, Vec<CommitId>>,
    to_abandon: HashSet<CommitId>,
}

impl ComputedMoveCommits {
    fn empty() -> Self {
        Self {
            target_commit_ids: IndexSet::new(),
            descendants: vec![],
            commit_new_parents_map: HashMap::new(),
            to_abandon: HashSet::new(),
        }
    }

    /// Records a set of commits to abandon while rebasing.
    ///
    /// Abandoning these commits while rebasing ensures that their descendants
    /// are still rebased properly. [`MutableRepo::record_abandoned_commit`] is
    /// similar, but it can lead to issues when abandoning a target commit
    /// before the rebase.
    pub fn record_to_abandon(&mut self, commit_ids: impl IntoIterator<Item = CommitId>) {
        self.to_abandon.extend(commit_ids);
    }

    pub async fn apply(
        self,
        mut_repo: &mut MutableRepo,
        options: &RebaseOptions,
    ) -> BackendResult<MoveCommitsStats> {
        apply_move_commits(mut_repo, self, options).await
    }
}

/// Moves `loc.target` commits from their current location to a new location in
/// the graph.
///
/// Commits in `target` are rebased onto the new parents given by
/// `new_parent_ids`, while the `new_child_ids` commits are rebased onto the
/// heads of the commits in `targets`. This assumes that commits in `target` and
/// `new_child_ids` can be rewritten, and there will be no cycles in the
/// resulting graph. Commits in `target` should be in reverse topological order.
pub async fn move_commits(
    mut_repo: &mut MutableRepo,
    loc: &MoveCommitsLocation,
    options: &RebaseOptions,
) -> BackendResult<MoveCommitsStats> {
    compute_move_commits(mut_repo, loc)
        .await?
        .apply(mut_repo, options)
        .await
}

pub async fn compute_move_commits(
    repo: &MutableRepo,
    loc: &MoveCommitsLocation,
) -> BackendResult<ComputedMoveCommits> {
    let target_commit_ids: IndexSet<CommitId>;
    let connected_target_commits: Vec<Commit>;
    let connected_target_commits_internal_parents: HashMap<CommitId, IndexSet<CommitId>>;
    let target_roots: HashSet<CommitId>;

    match &loc.target {
        MoveCommitsTarget::Commits(commit_ids) => {
            if commit_ids.is_empty() {
                return Ok(ComputedMoveCommits::empty());
            }

            target_commit_ids = commit_ids.iter().cloned().collect();

            connected_target_commits = RevsetExpression::commits(commit_ids.clone())
                .connected()
                .evaluate(repo)
                .map_err(|err| err.into_backend_error())?
                .stream()
                .commits(repo.store())
                .try_collect()
                .await
                .map_err(|err| err.into_backend_error())?;
            connected_target_commits_internal_parents =
                compute_internal_parents_within(&target_commit_ids, &connected_target_commits);

            target_roots = connected_target_commits_internal_parents
                .iter()
                .filter(|&(commit_id, parents)| {
                    target_commit_ids.contains(commit_id) && parents.is_empty()
                })
                .map(|(commit_id, _)| commit_id.clone())
                .collect();
        }
        MoveCommitsTarget::Roots(root_ids) => {
            if root_ids.is_empty() {
                return Ok(ComputedMoveCommits::empty());
            }

            target_commit_ids = RevsetExpression::commits(root_ids.clone())
                .descendants()
                .evaluate(repo)
                .map_err(|err| err.into_backend_error())?
                .stream()
                .try_collect()
                .await
                .map_err(|err| err.into_backend_error())?;

            connected_target_commits = try_join_all(
                target_commit_ids
                    .iter()
                    .map(|id| repo.store().get_commit_async(id)),
            )
            .await?;
            // We don't have to compute the internal parents for the connected target set,
            // since the connected target set is the same as the target set.
            connected_target_commits_internal_parents = HashMap::new();
            target_roots = root_ids.iter().cloned().collect();
        }
    }

    // If a commit outside the target set has a commit in the target set as a
    // parent, then - after the transformation - it should have that commit's
    // ancestors which are not in the target set as parents.
    let mut target_commits_external_parents: HashMap<CommitId, IndexSet<CommitId>> = HashMap::new();
    for id in target_commit_ids.iter().rev() {
        let commit = repo.store().get_commit_async(id).await?;
        let mut new_parents = IndexSet::new();
        for old_parent in commit.parent_ids() {
            if let Some(parents) = target_commits_external_parents.get(old_parent) {
                new_parents.extend(parents.iter().cloned());
            } else {
                new_parents.insert(old_parent.clone());
            }
        }
        target_commits_external_parents.insert(commit.id().clone(), new_parents);
    }

    // If the new parents include a commit in the target set, replace it with the
    // commit's ancestors which are outside the set.
    // e.g. `jj rebase -r A --before A`
    let new_parent_ids: Vec<_> = loc
        .new_parent_ids
        .iter()
        .flat_map(|parent_id| {
            if let Some(parent_ids) = target_commits_external_parents.get(parent_id) {
                parent_ids.iter().cloned().collect_vec()
            } else {
                vec![parent_id.clone()]
            }
        })
        .collect();

    // If the new children include a commit in the target set, replace it with the
    // commit's descendants which are outside the set.
    // e.g. `jj rebase -r A --after A`
    let new_children: Vec<_> = if loc
        .new_child_ids
        .iter()
        .any(|id| target_commit_ids.contains(id))
    {
        let target_commits_descendants: Vec<_> =
            RevsetExpression::commits(target_commit_ids.iter().cloned().collect_vec())
                .union(
                    &RevsetExpression::commits(target_commit_ids.iter().cloned().collect_vec())
                        .children(),
                )
                .evaluate(repo)
                .map_err(|err| err.into_backend_error())?
                .stream()
                .commits(repo.store())
                .try_collect()
                .await
                .map_err(|err| err.into_backend_error())?;

        // For all commits in the target set, compute its transitive descendant commits
        // which are outside of the target set by up to 1 generation.
        let mut target_commit_external_descendants: HashMap<CommitId, IndexSet<Commit>> =
            HashMap::new();
        // Iterate through all descendants of the target set, going through children
        // before parents.
        for commit in &target_commits_descendants {
            if !target_commit_external_descendants.contains_key(commit.id()) {
                let children = if target_commit_ids.contains(commit.id()) {
                    IndexSet::new()
                } else {
                    IndexSet::from([commit.clone()])
                };
                target_commit_external_descendants.insert(commit.id().clone(), children);
            }

            let children = target_commit_external_descendants
                .get(commit.id())
                .unwrap()
                .iter()
                .cloned()
                .collect_vec();
            for parent_id in commit.parent_ids() {
                if target_commit_ids.contains(parent_id) {
                    if let Some(target_children) =
                        target_commit_external_descendants.get_mut(parent_id)
                    {
                        target_children.extend(children.iter().cloned());
                    } else {
                        target_commit_external_descendants
                            .insert(parent_id.clone(), children.iter().cloned().collect());
                    }
                }
            }
        }

        let mut new_children = Vec::new();
        for id in &loc.new_child_ids {
            if let Some(children) = target_commit_external_descendants.get(id) {
                new_children.extend(children.iter().cloned());
            } else {
                new_children.push(repo.store().get_commit_async(id).await?);
            }
        }
        new_children
    } else {
        try_join_all(
            loc.new_child_ids
                .iter()
                .map(|id| repo.store().get_commit_async(id)),
        )
        .await?
    };

    // Compute the parents of the new children, which will include the heads of the
    // target set.
    let new_children_parents: HashMap<_, _> = if !new_children.is_empty() {
        // Compute the heads of the target set, which will be used as the parents of
        // `new_children`.
        let target_heads = compute_commits_heads(&target_commit_ids, &connected_target_commits);

        new_children
            .iter()
            .map(|child_commit| {
                let mut new_child_parent_ids = IndexSet::new();
                for old_child_parent_id in child_commit.parent_ids() {
                    // Replace target commits with their parents outside the target set.
                    let old_child_parent_ids = if let Some(parents) =
                        target_commits_external_parents.get(old_child_parent_id)
                    {
                        parents.iter().collect_vec()
                    } else {
                        vec![old_child_parent_id]
                    };

                    // If the original parents of the new children are the new parents of the
                    // `target_heads`, replace them with the target heads since we are "inserting"
                    // the target commits in between the new parents and the new children.
                    for id in old_child_parent_ids {
                        if new_parent_ids.contains(id) {
                            new_child_parent_ids.extend(target_heads.clone());
                        } else {
                            new_child_parent_ids.insert(id.clone());
                        }
                    }
                }

                // If not already present, add `target_heads` as parents of the new child
                // commit.
                new_child_parent_ids.extend(target_heads.clone());

                (
                    child_commit.id().clone(),
                    new_child_parent_ids.into_iter().collect_vec(),
                )
            })
            .collect()
    } else {
        HashMap::new()
    };

    // Compute the set of commits to visit, which includes the target commits, the
    // new children commits (if any), and their descendants.
    let mut roots = target_roots.iter().cloned().collect_vec();
    roots.extend(new_children.iter().ids().cloned());

    let descendants = repo
        .find_descendants_for_rebase(roots.clone(), &RevsetExpression::none())
        .await?;
    let commit_new_parents_entries =
        try_join_all(descendants.iter().map(async |commit| -> BackendResult<_> {
            let commit_id = commit.id();
            let new_parent_ids =
                if let Some(new_child_parents) = new_children_parents.get(commit_id) {
                    // New child of the rebased target commits.
                    new_child_parents.clone()
                } else if target_commit_ids.contains(commit_id) {
                    // Commit is in the target set.
                    if target_roots.contains(commit_id) {
                        // If the commit is a root of the target set, it should be rebased onto the
                        // new destination.
                        new_parent_ids.clone()
                    } else {
                        // Otherwise:
                        // 1. Keep parents which are within the target set.
                        // 2. Replace parents which are outside the target set but are part of the
                        //    connected target set with their ancestor commits which are in the
                        //    target set.
                        // 3. Keep other parents outside the target set if they are not descendants
                        //    of the new children of the target set.
                        let mut new_parents = vec![];
                        for parent_id in commit.parent_ids() {
                            if target_commit_ids.contains(parent_id) {
                                new_parents.push(parent_id.clone());
                            } else if let Some(parents) =
                                connected_target_commits_internal_parents.get(parent_id)
                            {
                                new_parents.extend(parents.iter().cloned());
                            } else if !fallible_any(&new_children, async |child| {
                                repo.index().is_ancestor(child.id(), parent_id).await
                            })
                            .await
                            // TODO: indexing error shouldn't be a "BackendError"
                            .map_err(|err| BackendError::Other(err.into()))?
                            {
                                new_parents.push(parent_id.clone());
                            }
                        }
                        new_parents
                    }
                } else if commit
                    .parent_ids()
                    .iter()
                    .any(|id| target_commits_external_parents.contains_key(id))
                {
                    // Commits outside the target set should have references to commits inside the
                    // set replaced.
                    let mut new_parents = vec![];
                    for parent in commit.parent_ids() {
                        if let Some(parents) = target_commits_external_parents.get(parent) {
                            new_parents.extend(parents.iter().cloned());
                        } else {
                            new_parents.push(parent.clone());
                        }
                    }
                    new_parents
                } else {
                    commit.parent_ids().iter().cloned().collect_vec()
                };
            Ok((commit.id().clone(), new_parent_ids))
        }))
        .await?;
    let commit_new_parents_map = commit_new_parents_entries.into_iter().collect();

    Ok(ComputedMoveCommits {
        target_commit_ids,
        descendants,
        commit_new_parents_map,
        to_abandon: HashSet::new(),
    })
}

async fn apply_move_commits(
    mut_repo: &mut MutableRepo,
    commits: ComputedMoveCommits,
    options: &RebaseOptions,
) -> BackendResult<MoveCommitsStats> {
    let mut num_rebased_targets = 0;
    let mut num_rebased_descendants = 0;
    let mut num_skipped_rebases = 0;
    let mut num_abandoned_empty = 0;

    // Always keep empty commits and don't simplify merges when rebasing
    // descendants.
    let rebase_descendant_options = &RebaseOptions {
        empty: EmptyBehavior::Keep,
        rewrite_refs: options.rewrite_refs.clone(),
        simplify_ancestor_merge: false,
    };

    let mut rebased_commits: HashMap<CommitId, RebasedCommit> = HashMap::new();
    mut_repo
        .transform_commits(
            commits.descendants,
            &commits.commit_new_parents_map,
            &options.rewrite_refs,
            async |rewriter| {
                let old_commit_id = rewriter.old_commit().id().clone();
                if commits.to_abandon.contains(&old_commit_id) {
                    rewriter.abandon();
                } else if rewriter.parents_changed() {
                    let is_target_commit = commits.target_commit_ids.contains(&old_commit_id);
                    let rebased_commit = rebase_commit_with_options(
                        rewriter,
                        if is_target_commit {
                            options
                        } else {
                            rebase_descendant_options
                        },
                    )
                    .await?;
                    if let RebasedCommit::Abandoned { .. } = rebased_commit {
                        num_abandoned_empty += 1;
                    } else if is_target_commit {
                        num_rebased_targets += 1;
                    } else {
                        num_rebased_descendants += 1;
                    }
                    rebased_commits.insert(old_commit_id, rebased_commit);
                } else {
                    num_skipped_rebases += 1;
                }

                Ok(())
            },
        )
        .await?;

    Ok(MoveCommitsStats {
        num_rebased_targets,
        num_rebased_descendants,
        num_skipped_rebases,
        num_abandoned_empty,
        rebased_commits,
    })
}

#[derive(Debug, Default)]
pub struct DuplicateCommitsStats {
    /// Map of original commit ID to newly duplicated commit.
    pub duplicated_commits: IndexMap<CommitId, Commit>,
    /// The number of descendant commits which were rebased onto the duplicated
    /// commits.
    pub num_rebased: u32,
}

/// Duplicates the given `target_commit_ids` onto a new location in the graph.
///
/// The roots of `target_commit_ids` are duplicated on top of the new
/// `parent_commit_ids`, whilst other commits in `target_commit_ids` are
/// duplicated on top of the newly duplicated commits in the target set. If
/// `children_commit_ids` is not empty, the `children_commit_ids` will be
/// rebased onto the heads of the duplicated target commits.
///
/// If `target_descriptions` is not empty, it will be consulted to retrieve the
/// new descriptions of the target commits, falling back to the original if the
/// map does not contain an entry for a given commit.
///
/// This assumes that commits in `children_commit_ids` can be rewritten. There
/// should also be no cycles in the resulting graph, i.e. `children_commit_ids`
/// should not be ancestors of `parent_commit_ids`. Commits in
/// `target_commit_ids` should be in reverse topological order (children before
/// parents).
pub async fn duplicate_commits(
    mut_repo: &mut MutableRepo,
    target_commit_ids: &[CommitId],
    target_descriptions: &HashMap<CommitId, String>,
    parent_commit_ids: &[CommitId],
    children_commit_ids: &[CommitId],
) -> BackendResult<DuplicateCommitsStats> {
    if target_commit_ids.is_empty() {
        return Ok(DuplicateCommitsStats::default());
    }

    let mut duplicated_old_to_new: IndexMap<CommitId, Commit> = IndexMap::new();
    let mut num_rebased = 0;

    let target_commit_ids: IndexSet<_> = target_commit_ids.iter().cloned().collect();

    let connected_target_commits: Vec<_> =
        RevsetExpression::commits(target_commit_ids.iter().cloned().collect_vec())
            .connected()
            .evaluate(mut_repo)
            .map_err(|err| err.into_backend_error())?
            .stream()
            .commits(mut_repo.store())
            .try_collect()
            .await
            .map_err(|err| err.into_backend_error())?;

    // Commits in the target set should only have other commits in the set as
    // parents, except the roots of the set, which persist their original
    // parents.
    // If a commit in the target set has a parent which is not in the set, but has
    // an ancestor which is in the set, then the commit will have that ancestor
    // as a parent instead.
    let target_commits_internal_parents = {
        let mut target_commits_internal_parents =
            compute_internal_parents_within(&target_commit_ids, &connected_target_commits);
        target_commits_internal_parents.retain(|id, _| target_commit_ids.contains(id));
        target_commits_internal_parents
    };

    // Compute the roots of `target_commits`.
    let target_root_ids: HashSet<_> = target_commits_internal_parents
        .iter()
        .filter(|(_, parents)| parents.is_empty())
        .map(|(commit_id, _)| commit_id.clone())
        .collect();

    // Compute the heads of the target set, which will be used as the parents of
    // the children commits.
    let target_head_ids = if !children_commit_ids.is_empty() {
        compute_commits_heads(&target_commit_ids, &connected_target_commits)
    } else {
        vec![]
    };

    // Topological order ensures that any parents of the original commit are
    // either not in `target_commits` or were already duplicated.
    for original_commit_id in target_commit_ids.iter().rev() {
        let original_commit = mut_repo
            .store()
            .get_commit_async(original_commit_id)
            .await?;
        let new_parent_ids = if target_root_ids.contains(original_commit_id) {
            parent_commit_ids.to_vec()
        } else {
            target_commits_internal_parents
                .get(original_commit_id)
                .unwrap()
                .iter()
                // Replace parent IDs with their new IDs if they were duplicated.
                .map(|id| {
                    duplicated_old_to_new
                        .get(id)
                        .map_or(id, |commit| commit.id())
                        .clone()
                })
                .collect()
        };
        let mut new_commit_builder = CommitRewriter::new(mut_repo, original_commit, new_parent_ids)
            .rebase()
            .await?
            .clear_rewrite_source()
            .generate_new_change_id();
        if let Some(desc) = target_descriptions.get(original_commit_id) {
            new_commit_builder = new_commit_builder.set_description(desc);
        }
        duplicated_old_to_new.insert(
            original_commit_id.clone(),
            new_commit_builder.write().await?,
        );
    }

    // Replace the original commit IDs in `target_head_ids` with the duplicated
    // commit IDs.
    let target_head_ids = target_head_ids
        .into_iter()
        .map(|commit_id| {
            duplicated_old_to_new
                .get(&commit_id)
                .map_or(commit_id, |commit| commit.id().clone())
        })
        .collect_vec();

    // Rebase new children onto the target heads.
    let children_commit_ids_set: HashSet<CommitId> = children_commit_ids.iter().cloned().collect();
    mut_repo
        .transform_descendants(children_commit_ids.to_vec(), async |mut rewriter| {
            if children_commit_ids_set.contains(rewriter.old_commit().id()) {
                let mut child_new_parent_ids = IndexSet::new();
                for old_parent_id in rewriter.old_commit().parent_ids() {
                    // If the original parents of the new children are the new parents of
                    // `target_head_ids`, replace them with `target_head_ids` since we are
                    // "inserting" the target commits in between the new parents and the new
                    // children.
                    if parent_commit_ids.contains(old_parent_id) {
                        child_new_parent_ids.extend(target_head_ids.clone());
                    } else {
                        child_new_parent_ids.insert(old_parent_id.clone());
                    }
                }
                // If not already present, add `target_head_ids` as parents of the new child
                // commit.
                child_new_parent_ids.extend(target_head_ids.clone());
                rewriter.set_new_parents(child_new_parent_ids.into_iter().collect());
            }
            num_rebased += 1;
            rewriter.rebase().await?.write().await?;
            Ok(())
        })
        .await?;

    Ok(DuplicateCommitsStats {
        duplicated_commits: duplicated_old_to_new,
        num_rebased,
    })
}

/// Duplicates the given `target_commits` onto their original parents or other
/// duplicated commits.
///
/// Commits in `target_commits` should be in reverse topological order (children
/// before parents).
///
/// If `target_descriptions` is not empty, it will be consulted to retrieve the
/// new descriptions of the target commits, falling back to the original if
/// the map does not contain an entry for a given commit.
pub async fn duplicate_commits_onto_parents(
    mut_repo: &mut MutableRepo,
    target_commits: &[CommitId],
    target_descriptions: &HashMap<CommitId, String>,
) -> BackendResult<DuplicateCommitsStats> {
    if target_commits.is_empty() {
        return Ok(DuplicateCommitsStats::default());
    }

    let mut duplicated_old_to_new: IndexMap<CommitId, Commit> = IndexMap::new();

    // Topological order ensures that any parents of the original commit are
    // either not in `target_commits` or were already duplicated.
    for original_commit_id in target_commits.iter().rev() {
        let original_commit = mut_repo
            .store()
            .get_commit_async(original_commit_id)
            .await?;
        let new_parent_ids = original_commit
            .parent_ids()
            .iter()
            .map(|id| {
                duplicated_old_to_new
                    .get(id)
                    .map_or(id, |commit| commit.id())
                    .clone()
            })
            .collect();
        let mut new_commit_builder = mut_repo
            .rewrite_commit(&original_commit)
            .clear_rewrite_source()
            .generate_new_change_id()
            .set_parents(new_parent_ids);
        if let Some(desc) = target_descriptions.get(original_commit_id) {
            new_commit_builder = new_commit_builder.set_description(desc);
        }
        duplicated_old_to_new.insert(
            original_commit_id.clone(),
            new_commit_builder.write().await?,
        );
    }

    Ok(DuplicateCommitsStats {
        duplicated_commits: duplicated_old_to_new,
        num_rebased: 0,
    })
}

/// Computes the internal parents of all commits in a connected commit graph,
/// allowing only commits in the target set as parents.
///
/// The parents of each commit are identical to the ones found using a preorder
/// DFS of the node's ancestors, starting from the node itself, and avoiding
/// traversing an edge if the parent is in the target set. `graph_commits`
/// should be in reverse topological order.
fn compute_internal_parents_within(
    target_commit_ids: &IndexSet<CommitId>,
    graph_commits: &[Commit],
) -> HashMap<CommitId, IndexSet<CommitId>> {
    let mut internal_parents: HashMap<CommitId, IndexSet<CommitId>> = HashMap::new();
    for commit in graph_commits.iter().rev() {
        // The roots of the set will not have any parents found in `internal_parents`,
        // and will be stored as an empty vector.
        let mut new_parents = IndexSet::new();
        for old_parent in commit.parent_ids() {
            if target_commit_ids.contains(old_parent) {
                new_parents.insert(old_parent.clone());
            } else if let Some(parents) = internal_parents.get(old_parent) {
                new_parents.extend(parents.iter().cloned());
            }
        }
        internal_parents.insert(commit.id().clone(), new_parents);
    }
    internal_parents
}

/// Computes the heads of commits in the target set, given the list of
/// `target_commit_ids` and a connected graph of commits.
///
/// `connected_target_commits` should be in reverse topological order (children
/// before parents).
fn compute_commits_heads(
    target_commit_ids: &IndexSet<CommitId>,
    connected_target_commits: &[Commit],
) -> Vec<CommitId> {
    let mut target_head_ids: HashSet<CommitId> = HashSet::new();
    for commit in connected_target_commits.iter().rev() {
        target_head_ids.insert(commit.id().clone());
        for old_parent in commit.parent_ids() {
            target_head_ids.remove(old_parent);
        }
    }
    connected_target_commits
        .iter()
        .rev()
        .filter(|commit| {
            target_head_ids.contains(commit.id()) && target_commit_ids.contains(commit.id())
        })
        .map(|commit| commit.id().clone())
        .collect_vec()
}

#[derive(Debug)]
pub struct CommitWithSelection {
    pub commit: Commit,
    pub selected_tree: MergedTree,
    pub parent_tree: MergedTree,
}

impl CommitWithSelection {
    /// Returns true if the selection contains all changes in the commit.
    pub fn is_full_selection(&self) -> bool {
        self.selected_tree.tree_ids() == self.commit.tree_ids()
    }

    /// Returns true if the selection matches the parent tree (contains no
    /// changes from the commit).
    ///
    /// Both `is_full_selection()` and `is_empty_selection()`
    /// can be true if the commit is itself empty.
    pub fn is_empty_selection(&self) -> bool {
        self.selected_tree.tree_ids() == self.parent_tree.tree_ids()
    }

    /// Returns a diff of labeled trees which represents the selected changes.
    /// This can be used with `MergedTree::merge` and `Merge::from_diffs` to
    /// apply the selected changes to a tree.
    pub async fn diff_with_labels(
        &self,
        parent_tree_label: &str,
        selected_tree_label: &str,
        full_selection_label: &str,
    ) -> BackendResult<Diff<(MergedTree, String)>> {
        let parent_tree_label = format!(
            "{} ({parent_tree_label})",
            self.commit.parents_conflict_label().await?
        );

        let commit_label = self.commit.conflict_label();
        let selected_tree_label = if self.is_full_selection() {
            format!("{commit_label} ({full_selection_label})")
        } else {
            format!("{selected_tree_label} (from {commit_label})")
        };

        Ok(Diff::new(
            (self.parent_tree.clone(), parent_tree_label),
            (self.selected_tree.clone(), selected_tree_label),
        ))
    }
}

/// Resulting commit builder and stats to be returned by [`squash_commits()`].
#[must_use]
pub struct SquashedCommit<'repo> {
    /// New destination commit will be created by this builder.
    pub commit_builder: CommitBuilder<'repo>,
    /// List of abandoned source commits.
    pub abandoned_commits: Vec<Commit>,
}

/// Squash `sources` into `destination` and return a [`SquashedCommit`] for the
/// resulting commit. Caller is responsible for setting the description and
/// finishing the commit.
pub async fn squash_commits<'repo>(
    repo: &'repo mut MutableRepo,
    sources: &[CommitWithSelection],
    destination: &Commit,
    keep_emptied: bool,
) -> BackendResult<Option<SquashedCommit<'repo>>> {
    let mut source_commits = vec![];
    for source in sources {
        let abandon = !keep_emptied && source.is_full_selection();
        if !abandon && source.is_empty_selection() {
            // Nothing selected from this commit. If it's abandoned (i.e. already empty), we
            // still include it so `jj squash` can be used for abandoning an empty commit in
            // the middle of a stack.
            continue;
        }

        // TODO: Do we want to optimize the case of moving to the parent commit (`jj
        // squash -r`)? The source tree will be unchanged in that case.
        source_commits.push(SourceCommit {
            commit: source,
            diff: source
                .diff_with_labels(
                    "parents of squashed revision",
                    "selected changes for squash",
                    "squashed revision",
                )
                .await?,
            abandon,
        });
    }

    if source_commits.is_empty() {
        return Ok(None);
    }

    // Whether the destination descends from a source, and the sources it
    // descends from that merge three or more commits, from one lookup of each
    // source's ancestry.
    let mut into_descendant = false;
    let mut merge_sources = HashSet::new();
    for source in sources {
        let is_ancestor = repo
            .index()
            .is_ancestor(source.commit.id(), destination.id())
            .await
            // TODO: indexing error shouldn't be a "BackendError"
            .map_err(|err| BackendError::Other(err.into()))?;
        into_descendant |= is_ancestor;
        if is_ancestor && source.commit.parent_ids().len() > 2 {
            merge_sources.insert(source.commit.id().clone());
        }
    }
    // Each commit that the squash rewrites, the sources that it keeps and
    // the commits that it rebases, with the commit that it becomes: only the
    // squash into a descendant of such a source reads them.
    let records_rewrites = !merge_sources.is_empty();
    let mut rewrites = vec![];
    let mut abandoned_commits = vec![];
    for source in &source_commits {
        if source.abandon {
            repo.record_abandoned_commit(&source.commit.commit);
            abandoned_commits.push(source.commit.commit.clone());
        } else {
            let source_tree = source.commit.commit.tree();
            // Apply the reverse of the selected changes onto the source
            let new_source_tree = MergedTree::merge(Merge::from_diffs(
                (source_tree, source.commit.commit.conflict_label()),
                [source.diff.clone().invert()],
            ))
            .await?;
            let new_source = repo
                .rewrite_commit(&source.commit.commit)
                .set_tree(new_source_tree)
                .write()
                .await?;
            if records_rewrites {
                rewrites.push((source.commit.commit.clone(), new_source));
            }
        }
    }

    let mut rewritten_destination = destination.clone();
    if into_descendant {
        // If we're moving changes to a descendant, first rebase descendants onto the
        // rewritten sources. Otherwise it will likely already have the content
        // changes we're moving, so applying them will have no effect and the
        // changes will disappear.
        let immutable = RevsetExpression::none();
        let options = RebaseOptions::default();
        repo.rebase_descendants_with_options(&immutable, &options, |old_commit, rebased_commit| {
            if records_rewrites && let RebasedCommit::Rewritten(commit) = &rebased_commit {
                rewrites.push((old_commit.clone(), commit.clone()));
            }
            if old_commit.id() != destination.id() {
                return;
            }
            rewritten_destination = match rebased_commit {
                RebasedCommit::Rewritten(commit) => commit,
                RebasedCommit::Abandoned { .. } => panic!("all commits should be kept"),
            };
        })
        .await?;
    }
    let mut predecessors = vec![destination.id().clone()];
    predecessors.extend(
        source_commits
            .iter()
            .map(|source| source.commit.commit.id().clone()),
    );
    let destination_label = format!("{} (squash destination)", destination.conflict_label());
    let destination_tree = if merge_sources.is_empty() {
        // Apply the selected changes onto the destination
        MergedTree::merge(Merge::from_diffs(
            (rewritten_destination.tree(), destination_label),
            source_commits.into_iter().map(|source| source.diff),
        ))
        .await?
    } else {
        // The destination descends from a source that merges three or more
        // commits: the rebase and the selected changes are also one merge.
        squash_into_descendant(
            repo,
            destination,
            &rewritten_destination,
            destination_label,
            &source_commits,
            &merge_sources,
            &rewrites,
        )
        .await?
    };

    let commit_builder = repo
        .rewrite_commit(&rewritten_destination)
        .set_tree(destination_tree)
        .set_predecessors(predecessors);
    Ok(Some(SquashedCommit {
        commit_builder,
        abandoned_commits,
    }))
}

/// Find divergent commits from the target that are already present with
/// identical contents in the destination. These commits should be able to be
/// safely abandoned.
pub async fn find_duplicate_divergent_commits(
    repo: &dyn Repo,
    new_parent_ids: &[CommitId],
    target: &MoveCommitsTarget,
) -> BackendResult<Vec<Commit>> {
    let target_commits: Vec<Commit> = match target {
        MoveCommitsTarget::Commits(commit_ids) => {
            try_join_all(
                commit_ids
                    .iter()
                    .map(|commit_id| repo.store().get_commit_async(commit_id)),
            )
            .await?
        }
        MoveCommitsTarget::Roots(root_ids) => RevsetExpression::commits(root_ids.clone())
            .descendants()
            .evaluate(repo)
            .map_err(|err| err.into_backend_error())?
            .stream()
            .commits(repo.store())
            .try_collect()
            .await
            .map_err(|err| err.into_backend_error())?,
    };
    let target_commit_ids: HashSet<&CommitId> = target_commits.iter().map(Commit::id).collect();

    // For each divergent change being rebased, we want to find all of the other
    // commits with the same change ID which are not being rebased.
    let divergent_changes: Vec<_> = futures::stream::iter(&target_commits)
        .map(async |target_commit| -> BackendResult<_> {
            let mut ancestor_candidates = repo
                .resolve_change_id(target_commit.change_id())
                .await
                // TODO: indexing error shouldn't be a "BackendError"
                .map_err(|err| BackendError::Other(err.into()))?
                .and_then(ResolvedChangeTargets::into_visible)
                .unwrap_or_default();
            ancestor_candidates.retain(|commit_id| !target_commit_ids.contains(commit_id));
            Ok((target_commit, ancestor_candidates))
        })
        .buffered(repo.store().concurrency())
        .try_filter(|(_, candidates)| ready(!candidates.is_empty()))
        .try_collect()
        .await?;
    if divergent_changes.is_empty() {
        return Ok(Vec::new());
    }

    let target_root_ids = match target {
        MoveCommitsTarget::Commits(commit_ids) => commit_ids,
        MoveCommitsTarget::Roots(root_ids) => root_ids,
    };

    // We only care about divergent changes which are new ancestors of the rebased
    // commits, not ones which were already ancestors of the rebased commits.
    let is_new_ancestor = RevsetExpression::commits(target_root_ids.clone())
        .range(&RevsetExpression::commits(new_parent_ids.to_owned()))
        .evaluate(repo)
        .map_err(|err| err.into_backend_error())?
        .containing_fn();

    let mut duplicate_divergent = Vec::new();
    // Checking every pair of commits between these two sets could be expensive if
    // there are several commits with the same change ID. However, it should be
    // uncommon to have more than a couple commits with the same change ID being
    // rebased at the same time, so it should be good enough in practice.
    for (target_commit, ancestor_candidates) in divergent_changes {
        for ancestor_candidate_id in ancestor_candidates {
            if !is_new_ancestor(&ancestor_candidate_id)
                .await
                .map_err(|err| err.into_backend_error())?
            {
                continue;
            }

            let ancestor_candidate = repo
                .store()
                .get_commit_async(&ancestor_candidate_id)
                .await?;
            let new_tree =
                rebase_to_dest_parent(repo, slice::from_ref(target_commit), &ancestor_candidate)
                    .await?;
            // Check whether the rebased commit would have the same tree as the existing
            // commit if they had the same parents. If so, we can skip this rebased commit.
            if new_tree.tree_ids() == ancestor_candidate.tree_ids() {
                duplicate_divergent.push(target_commit.clone());
                break;
            }
        }
    }
    Ok(duplicate_divergent)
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
