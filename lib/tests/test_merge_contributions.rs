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

//! Which members contribute each side of the conflicts of a merge of many
//! commits, as [`merge_commit_trees_with_contributions`] reports them.
//!
//! Each case builds its history commit by commit, as `jj new <parents>`
//! followed by file writes makes it, and forces the order of the commit ids
//! where the merge's fold order matters: a commit is written again with
//! another description until its id sorts where the case needs it. Each case
//! asserts the exact origins of every side, never only their number, and every
//! call checks that the merge it returns is the one [`merge_commit_trees`]
//! gives, by tree ids and labels.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;

use futures::StreamExt as _;
use itertools::Itertools as _;
use jj_lib::backend::CommitId;
use jj_lib::backend::CopyId;
use jj_lib::backend::TreeValue;
use jj_lib::commit::Commit;
use jj_lib::config::ConfigLayer;
use jj_lib::config::ConfigSource;
use jj_lib::conflict_labels::ConflictLabels;
use jj_lib::merge::Merge;
use jj_lib::merge_contributions::CanonicalVirtualBase;
use jj_lib::merge_contributions::ConflictRegion;
use jj_lib::merge_contributions::MemberToken;
use jj_lib::merge_contributions::MergeContributions;
use jj_lib::merge_contributions::PathContributions;
use jj_lib::merge_contributions::RegionContent;
use jj_lib::merge_contributions::RegionSide;
use jj_lib::merge_contributions::Split;
use jj_lib::merge_contributions::VirtualBaseSpan;
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId as _;
use jj_lib::repo::Repo as _;
use jj_lib::rewrite::merge_commit_trees;
use jj_lib::rewrite::merge_commit_trees_no_resolve;
use jj_lib::rewrite::merge_commit_trees_with_contributions;
use jj_lib::settings::UserSettings;
use jj_lib::store::Store;
use jj_lib::transaction::Transaction;
use jj_lib::virtual_base::virtual_base_terms;
use pollster::FutureExt as _;
use testutils::CommitBuilderExt as _;
use testutils::PaddedTreeBuilder;
use testutils::TestRepo;
use testutils::TestResult;
use testutils::repo_path;
use testutils::repo_path_buf;

/// What a commit writes at a path.
#[derive(Clone, Copy, Debug)]
enum W {
    /// A regular file with this content.
    Text(&'static str),
    /// An executable regular file with this content.
    Exec(&'static str),
    /// A symlink to this target.
    Link(&'static str),
    /// Nothing: the path is removed.
    Gone,
}

/// A test repository with one open transaction, in which a case builds its
/// history.
struct Case {
    tx: Transaction,
    _test_repo: TestRepo,
}

impl Case {
    fn new() -> Self {
        Self::with_settings(&testutils::user_settings())
    }

    fn with_settings(settings: &UserSettings) -> Self {
        let test_repo = TestRepo::init_with_settings(settings);
        let tx = test_repo.repo.start_transaction();
        Self {
            tx,
            _test_repo: test_repo,
        }
    }

    fn store(&self) -> &Arc<Store> {
        self.tx.repo().store()
    }

    fn root(&self) -> Commit {
        self.store().root_commit().block_on()
    }

    /// The value that `write` writes at `path`.
    fn value(&self, path: &str, write: W) -> Option<TreeValue> {
        let file = |content: &str, executable: bool| {
            let id = self
                .store()
                .write_file(repo_path(path), &mut content.as_bytes())
                .block_on()
                .unwrap();
            Some(TreeValue::File {
                id,
                executable,
                copy_id: CopyId::placeholder(),
            })
        };
        match write {
            W::Text(content) => file(content, false),
            W::Exec(content) => file(content, true),
            W::Link(target) => {
                let id = self
                    .store()
                    .write_symlink(repo_path(path), target)
                    .block_on()
                    .unwrap();
                Some(TreeValue::Symlink(id))
            }
            W::Gone => None,
        }
    }

    /// A commit made as `jj new <parents>`, then `writes`.
    fn commit(
        &mut self,
        name: &str,
        parents: &[&Commit],
        writes: &[(&str, W)],
    ) -> TestResult<Commit> {
        self.commit_where(name, parents, writes, |_| true)
    }

    /// A commit made as [`Self::commit`] makes it, written again with another
    /// description until `accept` takes its id.
    fn commit_where(
        &mut self,
        name: &str,
        parents: &[&Commit],
        writes: &[(&str, W)],
        accept: impl Fn(&CommitId) -> bool,
    ) -> TestResult<Commit> {
        let parent_commits = parents.iter().map(|&commit| commit.clone()).collect_vec();
        let base = merge_commit_trees(self.tx.repo(), &parent_commits).block_on()?;
        let mut builder = PaddedTreeBuilder::new(base);
        for (path, write) in writes {
            builder.set_or_remove_merge(
                repo_path_buf(*path),
                Merge::resolved(self.value(path, *write)),
            );
        }
        let tree = builder.write_tree().block_on()?;
        let parent_ids = parents
            .iter()
            .map(|commit| commit.id().clone())
            .collect_vec();
        for attempt in 0.. {
            let commit = self
                .tx
                .repo_mut()
                .new_commit(parent_ids.clone(), tree.clone())
                .set_description(format!("{name} {attempt}"))
                .write_unwrap();
            if accept(commit.id()) {
                return Ok(commit);
            }
        }
        unreachable!()
    }

    /// The merge of `commits`, each with its member's token, with what each
    /// member contributed at `paths`. Checks that the merge is the one
    /// `merge_commit_trees` gives.
    fn contributions(
        &self,
        commits: &[(&Commit, usize)],
        reference: &[(&Commit, usize)],
        bases: &[&Commit],
        paths: &[&str],
    ) -> TestResult<MergeContributions> {
        let tokened = |commits: &[(&Commit, usize)]| {
            commits
                .iter()
                .map(|(commit, token)| ((*commit).clone(), MemberToken(*token)))
                .collect_vec()
        };
        let bases = bases.iter().map(|&commit| commit.clone()).collect_vec();
        let paths = paths.iter().map(|path| repo_path_buf(*path)).collect_vec();
        let result = merge_commit_trees_with_contributions(
            self.tx.repo(),
            &tokened(commits),
            &tokened(reference),
            &bases,
            &paths,
        )
        .block_on()?;
        let plain = commits
            .iter()
            .map(|(commit, _)| (*commit).clone())
            .collect_vec();
        let merged = merge_commit_trees(self.tx.repo(), &plain).block_on()?;
        assert_eq!(result.tree.tree_ids(), merged.tree_ids());
        assert_eq!(result.tree.labels(), merged.labels());
        assert_eq!(
            result
                .paths
                .iter()
                .map(|(path, _)| path.clone())
                .collect_vec(),
            paths,
            "one answer per requested path, in the order asked"
        );
        Ok(result)
    }

    /// What [`Self::contributions`] reports at the one path `path`.
    fn at(
        &self,
        commits: &[(&Commit, usize)],
        reference: &[(&Commit, usize)],
        bases: &[&Commit],
        path: &str,
    ) -> TestResult<PathContributions> {
        let mut result = self.contributions(commits, reference, bases, &[path])?;
        Ok(result.paths.pop().unwrap().1)
    }
}

/// Accepts an id above each of `commits`' ids.
fn after(commits: &[&Commit]) -> impl Fn(&CommitId) -> bool {
    let ids = commits
        .iter()
        .map(|commit| commit.id().clone())
        .collect_vec();
    move |id| ids.iter().all(|other| id > other)
}

/// Accepts an id below each of `commits`' ids.
fn before(commits: &[&Commit]) -> impl Fn(&CommitId) -> bool {
    let ids = commits
        .iter()
        .map(|commit| commit.id().clone())
        .collect_vec();
    move |id| ids.iter().all(|other| id < other)
}

fn tokens(tokens: &[usize]) -> Vec<MemberToken> {
    tokens.iter().map(|&token| MemberToken(token)).collect()
}

fn runs(runs: &[(Range<usize>, &[usize])]) -> Vec<(Range<usize>, Vec<MemberToken>)> {
    runs.iter()
        .map(|(range, members)| (range.clone(), tokens(members)))
        .collect()
}

fn points(points: &[(usize, &[usize])]) -> Vec<(usize, Vec<MemberToken>)> {
    points
        .iter()
        .map(|(offset, members)| (*offset, tokens(members)))
        .collect()
}

/// A side of a text region.
fn side(
    content: &str,
    bytes: &[(Range<usize>, &[usize])],
    deletions: &[(usize, &[usize])],
) -> RegionSide {
    RegionSide {
        content: RegionContent::Text(content.into()),
        kind: vec![],
        bytes: runs(bytes),
        deletions: points(deletions),
    }
}

/// A side of a whole-value region.
fn value_side(
    value: Option<TreeValue>,
    kind: &[usize],
    bytes: &[(Range<usize>, &[usize])],
    deletions: &[(usize, &[usize])],
) -> RegionSide {
    RegionSide {
        content: RegionContent::Value(value),
        kind: tokens(kind),
        bytes: runs(bytes),
        deletions: points(deletions),
    }
}

fn region(bases: &[&str], sides: Vec<RegionSide>) -> ConflictRegion {
    ConflictRegion {
        bases: bases
            .iter()
            .map(|base| RegionContent::Text((*base).into()))
            .collect(),
        sides,
    }
}

/// A text conflict with one base, `base`: one split, with that base first.
fn text(executable: bool, base: &str, regions: Vec<ConflictRegion>) -> PathContributions {
    text_on(executable, RegionContent::Text(base.into()), regions)
}

/// A text conflict with one base, whose content is `base`.
fn text_on(
    executable: bool,
    base: RegionContent,
    regions: Vec<ConflictRegion>,
) -> PathContributions {
    texts(executable, vec![split(base, regions)])
}

/// A text conflict with several splits.
fn texts(executable: bool, splits: Vec<Split>) -> PathContributions {
    PathContributions::Text { executable, splits }
}

/// A split of a text conflict, with `first_base` first.
fn split(first_base: RegionContent, regions: Vec<ConflictRegion>) -> Split {
    Split {
        first_base: Some(first_base),
        regions,
    }
}

/// The regions of `found`, a text conflict with one base, in its one split.
fn only_split(found: &PathContributions) -> &[ConflictRegion] {
    let PathContributions::Text { splits, .. } = found else {
        panic!("expected a text conflict, got {found:?}");
    };
    let [split] = &splits[..] else {
        panic!("expected one split, got {splits:?}");
    };
    &split.regions
}

/// The id of `value`, a file. A region sorts the files it names by their ids
/// (all files here have the same executable bit and copy id).
fn file_id(value: Option<&TreeValue>) -> String {
    let Some(TreeValue::File { id, .. }) = value else {
        panic!("expected a file, got {value:?}");
    };
    id.hex()
}

/// `values`, files, in the order a region sorts them.
fn by_file_id(values: Vec<Option<TreeValue>>) -> Vec<Option<TreeValue>> {
    values
        .into_iter()
        .sorted_by_key(|value| file_id(value.as_ref()))
        .collect()
}

/// User settings with `merge.hunk-level` set to `word`.
fn word_settings() -> TestResult<UserSettings> {
    let mut config = testutils::base_user_config();
    let mut layer = ConfigLayer::empty(ConfigSource::User);
    layer.set_value("merge.hunk-level", "word")?;
    config.add_layer(layer);
    Ok(testutils::user_settings_from_config(config))
}

/// The mixed-base fixture: B0 has `x`, B1 `y`; A, from B0, and P and Q, from
/// B1, write `a`; D, from B1, goes back to `x` and sorts last.
struct MixedBase {
    case: Case,
    b0: Commit,
    b1: Commit,
    a: Commit,
    p: Commit,
    q: Commit,
}

const A: usize = 1;
const P: usize = 2;
const Q: usize = 3;
const D: usize = 4;
const M: usize = 5;
const N: usize = 6;
const X: usize = 7;
const D2: usize = 8;

fn mixed_base() -> TestResult<MixedBase> {
    let mut case = Case::new();
    let root = case.root();
    let b0 = case.commit("B0", &[&root], &[("f", W::Text("x\n"))])?;
    let b1 = case.commit("B1", &[&b0], &[("f", W::Text("y\n"))])?;
    let a = case.commit("A", &[&b0], &[("f", W::Text("a\n"))])?;
    let p = case.commit("P", &[&b1], &[("f", W::Text("a\n"))])?;
    let q = case.commit("Q", &[&b1], &[("f", W::Text("a\n"))])?;
    Ok(MixedBase {
        case,
        b0,
        b1,
        a,
        p,
        q,
    })
}

/// The region of the mixed-base fixture, where D's side is `x` with `d`'s
/// tokens.
fn mixed_base_region(d: &[usize]) -> PathContributions {
    text(
        false,
        "y\n",
        vec![region(
            &["y\n"],
            vec![
                side("a\n", &[(0..1, &[A, P, Q]), (1..2, &[])], &[]),
                side("x\n", &[(0..1, d), (1..2, &[])], &[]),
            ],
        )],
    )
}

#[test]
fn mixed_base_counts_each_member_that_wrote_a_side() -> TestResult {
    let MixedBase {
        mut case,
        b1,
        a,
        p,
        q,
        ..
    } = mixed_base()?;
    let d = case.commit_where("D", &[&b1], &[("f", W::Text("x\n"))], after(&[&a, &p, &q]))?;
    let found = case.at(&[(&a, A), (&p, P), (&q, Q), (&d, D)], &[], &[], "f")?;
    assert_eq!(found, mixed_base_region(&[D]));
    Ok(())
}

#[test]
fn a_member_that_changes_another_file_adds_nothing_before_or_after_d() -> TestResult {
    for m_after_d in [false, true] {
        let MixedBase {
            mut case,
            b0,
            b1,
            a,
            p,
            q,
        } = mixed_base()?;
        let (d, m) = if m_after_d {
            let d =
                case.commit_where("D", &[&b1], &[("f", W::Text("x\n"))], after(&[&a, &p, &q]))?;
            let m = case.commit_where("M", &[&b0], &[("g", W::Text("m\n"))], after(&[&d]))?;
            (d, m)
        } else {
            let m =
                case.commit_where("M", &[&b0], &[("g", W::Text("m\n"))], before(&[&a, &p, &q]))?;
            let d =
                case.commit_where("D", &[&b1], &[("f", W::Text("x\n"))], after(&[&a, &p, &q]))?;
            (d, m)
        };
        let found = case.at(
            &[(&a, A), (&p, P), (&q, Q), (&d, D), (&m, M)],
            &[],
            &[],
            "f",
        )?;
        assert_eq!(found, mixed_base_region(&[D]), "M after D: {m_after_d}");
    }
    Ok(())
}

#[test]
fn two_reverts_both_count_whatever_the_place_of_m() -> TestResult {
    for m_after_d in [false, true] {
        let MixedBase {
            mut case,
            b0,
            b1,
            a,
            p,
            q,
        } = mixed_base()?;
        let d = case.commit_where("D", &[&b1], &[("f", W::Text("x\n"))], after(&[&a, &p, &q]))?;
        let d2 = case.commit_where("D2", &[&b1], &[("f", W::Text("x\n"))], after(&[&d]))?;
        let m = if m_after_d {
            case.commit_where("M", &[&b0], &[("g", W::Text("m\n"))], after(&[&d2]))?
        } else {
            case.commit_where("M", &[&b0], &[("g", W::Text("m\n"))], before(&[&a, &p, &q]))?
        };
        let found = case.at(
            &[(&a, A), (&p, P), (&q, Q), (&d, D), (&d2, D2), (&m, M)],
            &[],
            &[],
            "f",
        )?;
        assert_eq!(found, mixed_base_region(&[D, D2]), "M after D: {m_after_d}");
    }
    Ok(())
}

/// Gap 1: T1 has `4` and `5`, T2 changes `4` to `4'`; A, from T1, changes
/// `5` to `5a`, and D, from T2, to `5d`. M, from T1, and X, from T2, change
/// other files. The fold order is M, X, A, D.
#[test]
fn a_trunk_change_is_credited_to_nobody_whoever_else_is_merged() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("4\n5\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("4'\n5\n"))])?;
    let m = case.commit("M", &[&t1], &[("g", W::Text("m\n"))])?;
    let x = case.commit_where("X", &[&t2], &[("x", W::Text("x\n"))], after(&[&m]))?;
    let a = case.commit_where("A", &[&t1], &[("f", W::Text("4\n5a\n"))], after(&[&x]))?;
    let d = case.commit_where("D", &[&t2], &[("f", W::Text("4'\n5d\n"))], after(&[&a]))?;
    let region_with_d = |d_runs: &[(Range<usize>, &[usize])]| {
        text(
            false,
            "4\n5\n",
            vec![region(
                &["4\n5\n"],
                vec![
                    side("4\n5a\n", &[(0..2, &[]), (2..4, &[A]), (4..5, &[])], &[]),
                    side("4'\n5d\n", d_runs, &[]),
                ],
            )],
        )
    };
    let on_t2: &[(Range<usize>, &[usize])] = &[(0..3, &[]), (3..5, &[D]), (5..6, &[])];
    let with_x = case.at(&[(&m, M), (&x, X), (&a, A), (&d, D)], &[], &[], "f")?;
    assert_eq!(with_x, region_with_d(on_t2));
    let x_as_reference = case.at(&[(&m, M), (&a, A), (&d, D)], &[(&x, X)], &[], "f")?;
    assert_eq!(x_as_reference, region_with_d(on_t2));
    let trunk_as_base = case.at(&[(&m, M), (&a, A), (&d, D)], &[], &[&t2], "f")?;
    assert_eq!(trunk_as_base, region_with_d(on_t2));
    // Without X, nothing else D's history shares holds T2, so D is measured
    // against T1 and is credited with `'` too.
    let without_x = case.at(&[(&m, M), (&a, A), (&d, D)], &[], &[], "f")?;
    let on_t1: &[(Range<usize>, &[usize])] = &[
        (0..1, &[]),
        (1..2, &[D]),
        (2..3, &[]),
        (3..5, &[D]),
        (5..6, &[]),
    ];
    assert_eq!(without_x, region_with_d(on_t1));
    Ok(())
}

/// T2 advances `f` from `x` to `a`; A, from T1, writes `a`; D and X, on T2,
/// change other files; F, from T1, writes `d` and sorts last.
#[test]
fn a_reference_commit_keeps_a_trunk_change_off_a_member() -> TestResult {
    const F: usize = 9;
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("x\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("a\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("a\n"))])?;
    let d = case.commit("D", &[&t2], &[("d", W::Text("d\n"))])?;
    let x = case.commit("X", &[&t2], &[("x", W::Text("x\n"))])?;
    let f = case.commit_where("F", &[&t1], &[("f", W::Text("d\n"))], after(&[&a, &d]))?;
    let with_a = |a_side: &[usize]| {
        text(
            false,
            "x\n",
            vec![region(
                &["x\n"],
                vec![
                    side("a\n", &[(0..1, a_side), (1..2, &[])], &[]),
                    side("d\n", &[(0..1, &[F]), (1..2, &[])], &[]),
                ],
            )],
        )
    };
    let x_as_reference = case.at(&[(&a, A), (&d, D), (&f, F)], &[(&x, X)], &[], "f")?;
    assert_eq!(x_as_reference, with_a(&[A]));
    let x_merged = case.at(&[(&a, A), (&d, D), (&x, X), (&f, F)], &[], &[], "f")?;
    assert_eq!(x_merged, with_a(&[A]));
    let trunk_as_base = case.at(&[(&a, A), (&d, D), (&f, F)], &[], &[&t2], "f")?;
    assert_eq!(trunk_as_base, with_a(&[A]));
    // Without X, D shares only T1 with the others, and its `a` is its own.
    let alone = case.at(&[(&a, A), (&d, D), (&f, F)], &[], &[], "f")?;
    assert_eq!(alone, with_a(&[A, D]));
    Ok(())
}

/// T has `one`, `mid` and `two`; A keeps `mid`, P deletes `one`, and D changes
/// `two` to `dside`.
#[test]
fn an_empty_side_counts_its_deletion_in_both_orders() -> TestResult {
    for p_last in [true, false] {
        let mut case = Case::new();
        let root = case.root();
        let t = case.commit("T", &[&root], &[("f", W::Text("one\nmid\ntwo\n"))])?;
        let a = case.commit("A", &[&t], &[("f", W::Text("mid\n"))])?;
        let d = case.commit("D", &[&t], &[("f", W::Text("one\nmid\ndside\n"))])?;
        let p = if p_last {
            case.commit_where(
                "P",
                &[&t],
                &[("f", W::Text("mid\ntwo\n"))],
                after(&[&a, &d]),
            )?
        } else {
            case.commit_where(
                "P",
                &[&t],
                &[("f", W::Text("mid\ntwo\n"))],
                before(&[&a, &d]),
            )?
        };
        let expected = text(
            false,
            "one\nmid\ntwo\n",
            vec![region(
                &["two\n"],
                vec![
                    side("", &[], &[(0, &[A])]),
                    side("dside\n", &[(0..5, &[D]), (5..6, &[])], &[]),
                ],
            )],
        );
        let found = case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?;
        assert_eq!(found, expected, "P last: {p_last}");
        let without_p = case.at(&[(&a, A), (&d, D)], &[], &[], "f")?;
        assert_eq!(without_p, expected, "P last: {p_last}");
    }
    Ok(())
}

/// Base `one\ntwo\n`: A and P delete `two`, D changes both lines and sorts
/// last.
#[test]
fn a_deletion_at_the_edge_of_a_region_counts() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("one\ntwo\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("one\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("one\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t],
        &[("f", W::Text("uno\ndos\n"))],
        after(&[&a, &p]),
    )?;
    let with = |deleters: &[usize]| {
        text(
            false,
            "one\ntwo\n",
            vec![region(
                &["one\ntwo\n"],
                vec![
                    side("one\n", &[(0..4, &[])], &[(4, deleters)]),
                    side(
                        "uno\ndos\n",
                        &[(0..3, &[D]), (3..4, &[]), (4..7, &[D]), (7..8, &[])],
                        &[],
                    ),
                ],
            )],
        )
    };
    assert_eq!(
        case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?,
        with(&[A, P])
    );
    assert_eq!(
        case.at(&[(&a, A), (&d, D)], &[(&p, P)], &[], "f")?,
        with(&[A])
    );
    Ok(())
}

/// A and P delete `one` and change `three` to `trois`; D changes `three` to
/// `drei`. The deletion of `one` merges cleanly, outside the region.
#[test]
fn a_duplicate_deletion_in_a_clean_hunk_is_in_no_region() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("one\nsep\nthree\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("sep\ntrois\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("sep\ntrois\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t],
        &[("f", W::Text("one\nsep\ndrei\n"))],
        after(&[&a, &p]),
    )?;
    let found = case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "one\nsep\nthree\n",
        vec![region(
            &["three\n"],
            vec![
                side("drei\n", &[(0..4, &[D]), (4..5, &[])], &[]),
                side("trois\n", &[(0..5, &[A, P]), (5..6, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// T1 `one\nmid\nlast\n`; A and P delete `one`; the trunk T2 has `c\nlast\n`;
/// X, from T2, writes `mid` again; D, from T2, writes `d` and sorts last. No
/// base of the region holds `one`.
#[test]
fn a_deletion_of_a_line_no_base_holds_does_not_count() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("one\nmid\nlast\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("c\nlast\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("mid\nlast\n"))])?;
    let p = case.commit("P", &[&t1], &[("f", W::Text("mid\nlast\n"))])?;
    let x = case.commit("X", &[&t2], &[("f", W::Text("mid\nlast\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t2],
        &[("f", W::Text("d\nlast\n"))],
        after(&[&a, &p, &x]),
    )?;
    let found = case.at(&[(&a, A), (&p, P), (&x, X), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "c\nlast\n",
        vec![region(
            &["c\n"],
            vec![
                side("d\n", &[(0..1, &[D]), (1..2, &[])], &[]),
                side("mid\n", &[(0..3, &[X]), (3..4, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// T1 `one\nnext\n`; A and P delete `one`; the trunk T2 has `z` there; X,
/// from T2, deletes `z`; D replaces `z` and the next line. Only X deleted
/// what the region's base holds.
#[test]
fn a_deletion_counts_only_against_the_text_the_base_deletes() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("one\nnext\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("z\nnext\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("next\n"))])?;
    let p = case.commit("P", &[&t1], &[("f", W::Text("next\n"))])?;
    let x = case.commit("X", &[&t2], &[("f", W::Text("next\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t2],
        &[("f", W::Text("y\nnxt\n"))],
        after(&[&a, &p, &x]),
    )?;
    let found = case.at(&[(&a, A), (&p, P), (&x, X), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "z\nnext\n",
        vec![region(
            &["z\nnext\n"],
            vec![
                side("next\n", &[(0..5, &[])], &[(0, &[X])]),
                side(
                    "y\nnxt\n",
                    &[(0..1, &[D]), (1..2, &[]), (2..5, &[D]), (5..6, &[])],
                    &[],
                ),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// T `one\nkeep\n`; P, the trunk, appends `plus`, and Q removes `f`; A, a
/// merge of P and Q, deletes `one`; D, on P, writes `other` for `one`. With P
/// alone as the trunk, A is measured against P, and its deletion of `one` is
/// new. With P and Q as the trunk, A is measured against their merge, where
/// one side holds no `f` at all: the deletion is not one against every side
/// of that base, so it is credited to nobody.
#[test]
fn a_side_of_the_own_base_without_the_file_keeps_a_deletion_uncredited() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("one\nkeep\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("one\nkeep\nplus\n"))])?;
    let q = case.commit("Q", &[&t], &[("f", W::Gone)])?;
    let a = case.commit("A", &[&p, &q], &[("f", W::Text("keep\nplus\n"))])?;
    let d = case.commit("D", &[&p], &[("f", W::Text("other\nkeep\nplus\n"))])?;
    let with = |deleters: &[usize]| {
        text(
            false,
            "one\nkeep\nplus\n",
            vec![region(
                &["one\n"],
                vec![
                    side("", &[], &[(0, deleters)]),
                    side("other\n", &[(0..5, &[D]), (5..6, &[])], &[]),
                ],
            )],
        )
    };
    let without_deleters = text(
        false,
        "one\nkeep\nplus\n",
        vec![region(
            &["one\n"],
            vec![
                side("", &[], &[]),
                side("other\n", &[(0..5, &[D]), (5..6, &[])], &[]),
            ],
        )],
    );
    assert_eq!(case.at(&[(&a, A), (&d, D)], &[], &[&p], "f")?, with(&[A]));
    assert_eq!(
        case.at(&[(&a, A), (&d, D)], &[], &[&p, &q], "f")?,
        without_deleters
    );
    Ok(())
}

/// The region of a deletion of the line that the base `base` holds, where D,
/// the other side, writes `d_line`, a one-letter line.
fn deleted_line_region(base: &str, d_line: &str, deleters: &[usize]) -> PathContributions {
    text(
        false,
        &format!("{base}last\n"),
        vec![region(
            &[base],
            vec![
                side("", &[], &[(0, deleters)]),
                side(d_line, &[(0..1, &[D]), (1..2, &[])], &[]),
            ],
        )],
    )
}

/// T1 `x\ny\nlast\n`; A and P delete `x` and `y`; the trunk T2 deletes `x`;
/// X, on T2, deletes `y`; D, on T2, writes `z` for `y` and sorts last. A
/// block deletion counts for the lines of it that the base deletes there.
#[test]
fn a_block_deletion_counts_for_the_lines_the_base_deletes() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("x\ny\nlast\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("y\nlast\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("last\n"))])?;
    let p = case.commit("P", &[&t1], &[("f", W::Text("last\n"))])?;
    let x = case.commit("X", &[&t2], &[("f", W::Text("last\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t2],
        &[("f", W::Text("z\nlast\n"))],
        after(&[&a, &p, &x]),
    )?;
    let found = case.at(&[(&a, A), (&p, P), (&x, X), (&d, D)], &[], &[], "f")?;
    assert_eq!(found, deleted_line_region("y\n", "z\n", &[A, P, X]));
    let without_p = case.at(&[(&a, A), (&x, X), (&d, D)], &[(&p, P)], &[], "f")?;
    assert_eq!(without_p, deleted_line_region("y\n", "z\n", &[A, X]));
    Ok(())
}

/// T1 `one\nmid\nlast\n`; A and P delete `one` and `mid`; the trunk T2 writes
/// `c` for both, and T3 writes a new line `one` for `c`; X, on T3, deletes it;
/// D, on T3, writes `d` there and sorts last. Deletions of equal text at one
/// offset are one change, whichever commit wrote the line they deleted.
#[test]
fn deletions_of_equal_text_count_together() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("one\nmid\nlast\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("c\nlast\n"))])?;
    let t3 = case.commit("T3", &[&t2], &[("f", W::Text("one\nlast\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("last\n"))])?;
    let p = case.commit("P", &[&t1], &[("f", W::Text("last\n"))])?;
    let x = case.commit("X", &[&t3], &[("f", W::Text("last\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t3],
        &[("f", W::Text("d\nlast\n"))],
        after(&[&a, &p, &x]),
    )?;
    let found = case.at(&[(&a, A), (&p, P), (&x, X), (&d, D)], &[], &[], "f")?;
    assert_eq!(found, deleted_line_region("one\n", "d\n", &[A, P, X]));
    let without_p = case.at(&[(&a, A), (&x, X), (&d, D)], &[(&p, P)], &[], "f")?;
    assert_eq!(without_p, deleted_line_region("one\n", "d\n", &[A, X]));
    Ok(())
}

/// T1 `yellow amber\nlast\n`; A and P delete the first line; T2 truncates it
/// to `amber`; X, on T2, deletes that line; D, on T2, writes `green` there
/// and sorts last. A deleted line counts where it overlaps the base's deleted
/// line by a word.
#[test]
fn a_deleted_line_counts_where_it_shares_a_word_with_the_base() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("yellow amber\nlast\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("amber\nlast\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("last\n"))])?;
    let p = case.commit("P", &[&t1], &[("f", W::Text("last\n"))])?;
    let x = case.commit("X", &[&t2], &[("f", W::Text("last\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t2],
        &[("f", W::Text("green\nlast\n"))],
        after(&[&a, &p, &x]),
    )?;
    let with = |deleters: &[usize]| {
        text(
            false,
            "amber\nlast\n",
            vec![region(
                &["amber\n"],
                vec![
                    side("", &[], &[(0, deleters)]),
                    side("green\n", &[(0..5, &[D]), (5..6, &[])], &[]),
                ],
            )],
        )
    };
    let found = case.at(&[(&a, A), (&p, P), (&x, X), (&d, D)], &[], &[], "f")?;
    assert_eq!(found, with(&[A, P, X]));
    let without_p = case.at(&[(&a, A), (&x, X), (&d, D)], &[(&p, P)], &[], "f")?;
    assert_eq!(without_p, with(&[A, X]));
    Ok(())
}

/// T `red yellow blue\n`; A and P delete `yellow `; D writes `green` there and
/// sorts last.
#[test]
fn a_deleted_word_counts_at_its_offset() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("red yellow blue\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("red blue\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("red blue\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t],
        &[("f", W::Text("red green blue\n"))],
        after(&[&a, &p]),
    )?;
    let with = |deleters: &[usize]| {
        text(
            false,
            "red yellow blue\n",
            vec![region(
                &["red yellow blue\n"],
                vec![
                    side("red blue\n", &[(0..9, &[])], &[(4, deleters)]),
                    side(
                        "red green blue\n",
                        &[(0..4, &[]), (4..9, &[D]), (9..15, &[])],
                        &[],
                    ),
                ],
            )],
        )
    };
    assert_eq!(
        case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?,
        with(&[A, P])
    );
    assert_eq!(
        case.at(&[(&a, A), (&d, D)], &[(&p, P)], &[], "f")?,
        with(&[A])
    );
    Ok(())
}

/// T1 `red yellow amber blue\n`; A and P delete `yellow amber `; the trunk T2
/// deletes `yellow `; X, on T2, deletes `amber `; D, on T2, writes `green` for
/// `amber` and sorts last. Each deleted word is its own unit.
#[test]
fn deleted_words_count_word_by_word() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("red yellow amber blue\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("red amber blue\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("red blue\n"))])?;
    let p = case.commit("P", &[&t1], &[("f", W::Text("red blue\n"))])?;
    let x = case.commit("X", &[&t2], &[("f", W::Text("red blue\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t2],
        &[("f", W::Text("red green blue\n"))],
        after(&[&a, &p, &x]),
    )?;
    let with = |deleters: &[usize]| {
        text(
            false,
            "red amber blue\n",
            vec![region(
                &["red amber blue\n"],
                vec![
                    side("red blue\n", &[(0..9, &[])], &[(4, deleters)]),
                    side(
                        "red green blue\n",
                        &[(0..4, &[]), (4..9, &[D]), (9..15, &[])],
                        &[],
                    ),
                ],
            )],
        )
    };
    let found = case.at(&[(&a, A), (&p, P), (&x, X), (&d, D)], &[], &[], "f")?;
    assert_eq!(found, with(&[A, P, X]));
    let without_p = case.at(&[(&a, A), (&x, X), (&d, D)], &[(&p, P)], &[], "f")?;
    assert_eq!(without_p, with(&[A, X]));
    Ok(())
}

/// Base `a   b`: A and P reduce the three spaces to one; D changes `b` to
/// `c` and sorts last. jj's word diff deletes two space tokens at offset 2,
/// which the code records there as units of ` ` (the module's unit test
/// `deleted_spaces_are_recorded_as_one_unit_per_space`); a deletion of white
/// space only counts against the white space the base deletes there.
#[test]
fn deleted_spaces_count_against_deleted_spaces() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("a   b\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("a b\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("a b\n"))])?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("a   c\n"))], after(&[&a, &p]))?;
    let with = |deleters: &[usize]| {
        text(
            false,
            "a   b\n",
            vec![region(
                &["a   b\n"],
                vec![
                    side("a   c\n", &[(0..4, &[]), (4..5, &[D]), (5..6, &[])], &[]),
                    side("a b\n", &[(0..4, &[])], &[(2, deleters)]),
                ],
            )],
        )
    };
    assert_eq!(
        case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?,
        with(&[A, P])
    );
    assert_eq!(
        case.at(&[(&a, A), (&d, D)], &[(&p, P)], &[], "f")?,
        with(&[A])
    );
    Ok(())
}

/// Base `a, b c`: A and P delete the comma; D changes `c` to `d` and sorts
/// last. The comma is one token of jj's word diff and is not white space, so
/// its deletion counts as a deleted word does.
#[test]
fn a_deleted_comma_counts_as_a_token() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("a, b c\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("a b c\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("a b c\n"))])?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("a, b d\n"))], after(&[&a, &p]))?;
    let with = |deleters: &[usize]| {
        text(
            false,
            "a, b c\n",
            vec![region(
                &["a, b c\n"],
                vec![
                    side("a b c\n", &[(0..6, &[])], &[(1, deleters)]),
                    side("a, b d\n", &[(0..5, &[]), (5..6, &[D]), (6..7, &[])], &[]),
                ],
            )],
        )
    };
    assert_eq!(
        case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?,
        with(&[A, P])
    );
    assert_eq!(
        case.at(&[(&a, A), (&d, D)], &[(&p, P)], &[], "f")?,
        with(&[A])
    );
    Ok(())
}

/// The stacked history: B1 `y\nm\nz\n`; P and Q, from B1, write `a` for `y`;
/// N, a child of P, writes `z2` for `z`; D, from B1, writes `x` for `y`.
struct Stack {
    case: Case,
    b1: Commit,
    p: Commit,
}

fn stack() -> TestResult<Stack> {
    let mut case = Case::new();
    let root = case.root();
    let b1 = case.commit("B1", &[&root], &[("f", W::Text("y\nm\nz\n"))])?;
    let p = case.commit("P", &[&b1], &[("f", W::Text("a\nm\nz\n"))])?;
    Ok(Stack { case, b1, p })
}

fn stacked_region(a_side: &[usize]) -> PathContributions {
    text(
        false,
        "y\nm\nz\n",
        vec![region(
            &["y\n"],
            vec![
                side("a\n", &[(0..1, a_side), (1..2, &[])], &[]),
                side("x\n", &[(0..1, &[D]), (1..2, &[])], &[]),
            ],
        )],
    )
}

#[test]
fn a_stacked_member_carries_its_parent_members_line_in_every_order() -> TestResult {
    let n_value = W::Text("a\nm\nz2\n");
    let q_value = W::Text("a\nm\nz\n");
    let d_value = W::Text("x\nm\nz\n");
    for order in ["N,P,Q,D", "P,N,Q,D", "P,Q,N,D"] {
        let Stack { mut case, b1, p } = stack()?;
        let (n, q) = match order {
            "N,P,Q,D" => {
                let n = case.commit_where("N", &[&p], &[("f", n_value)], before(&[&p]))?;
                let q = case.commit_where("Q", &[&b1], &[("f", q_value)], after(&[&p, &n]))?;
                (n, q)
            }
            "P,N,Q,D" => {
                let n = case.commit_where("N", &[&p], &[("f", n_value)], after(&[&p]))?;
                let q = case.commit_where("Q", &[&b1], &[("f", q_value)], after(&[&n]))?;
                (n, q)
            }
            _ => {
                let q = case.commit_where("Q", &[&b1], &[("f", q_value)], after(&[&p]))?;
                let n = case.commit_where("N", &[&p], &[("f", n_value)], after(&[&q]))?;
                (n, q)
            }
        };
        let d = case.commit_where("D", &[&b1], &[("f", d_value)], after(&[&p, &n, &q]))?;
        let found = case.at(&[(&p, P), (&n, N), (&q, Q), (&d, D)], &[], &[], "f")?;
        assert_eq!(found, stacked_region(&[P, Q]), "order {order}");
        let without_q = case.at(&[(&p, P), (&n, N), (&d, D)], &[(&q, Q)], &[], "f")?;
        assert_eq!(without_q, stacked_region(&[P]), "order {order}");
    }
    Ok(())
}

/// P advances to P2, a child of P that adds another file, while N stays on
/// P; P and P2 are one member.
#[test]
fn an_advanced_member_keeps_its_token_on_what_its_old_tip_wrote() -> TestResult {
    let Stack { mut case, b1, p } = stack()?;
    let n = case.commit("N", &[&p], &[("f", W::Text("a\nm\nz2\n"))])?;
    let p2 = case.commit("P2", &[&p], &[("p2", W::Text("p2\n"))])?;
    let q = case.commit("Q", &[&b1], &[("f", W::Text("a\nm\nz\n"))])?;
    let d = case.commit_where(
        "D",
        &[&b1],
        &[("f", W::Text("x\nm\nz\n"))],
        after(&[&p2, &n, &q]),
    )?;
    let found = case.at(&[(&p2, P), (&n, N), (&q, Q), (&d, D)], &[(&p, P)], &[], "f")?;
    assert_eq!(found, stacked_region(&[P, Q]));
    Ok(())
}

/// P is dropped and N, its child, kept; then the same with two kept
/// children, N and N2.
#[test]
fn a_dropped_member_still_counts_once_through_its_kept_children() -> TestResult {
    const N2: usize = 10;
    let Stack { mut case, b1, p } = stack()?;
    let n = case.commit("N", &[&p], &[("f", W::Text("a\nm\nz2\n"))])?;
    let n2 = case.commit("N2", &[&p], &[("n2", W::Text("n2\n"))])?;
    let n1 = case.commit("N1", &[&p], &[("n1", W::Text("n1\n"))])?;
    let q = case.commit("Q", &[&b1], &[("f", W::Text("a\nm\nz\n"))])?;
    let d = case.commit_where(
        "D",
        &[&b1],
        &[("f", W::Text("x\nm\nz\n"))],
        after(&[&n, &n1, &n2, &q]),
    )?;
    let one_child = case.at(&[(&n, N), (&q, Q), (&d, D)], &[(&p, P)], &[], "f")?;
    assert_eq!(one_child, stacked_region(&[P, Q]));
    let two_children = case.at(
        &[(&n1, N), (&n2, N2), (&q, Q), (&d, D)],
        &[(&p, P)],
        &[],
        "f",
    )?;
    assert_eq!(two_children, stacked_region(&[P, Q]));
    Ok(())
}

/// T has `x`; P and A write `a`; D writes `d` and sorts last. P has landed:
/// the trunk T2 descends from it. A landed member is still a member.
#[test]
fn a_landed_member_is_still_credited() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("a\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("a\n"))])?;
    let t2 = case.commit("T2", &[&p], &[("t", W::Text("t\n"))])?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("d\n"))], after(&[&p, &a]))?;
    let with = |a_side: &[usize]| {
        text(
            false,
            "x\n",
            vec![region(
                &["x\n"],
                vec![
                    side("a\n", &[(0..1, a_side), (1..2, &[])], &[]),
                    side("d\n", &[(0..1, &[D]), (1..2, &[])], &[]),
                ],
            )],
        )
    };
    let with_p = case.at(&[(&p, P), (&a, A), (&d, D)], &[], &[&t2], "f")?;
    assert_eq!(with_p, with(&[A, P]));
    let p_dropped = case.at(&[(&a, A), (&d, D)], &[(&p, P)], &[&t2], "f")?;
    assert_eq!(p_dropped, with(&[A]));
    Ok(())
}

/// T1 has `x`; member P changes another file and lands; the trunk T2, a
/// child of P, writes `a`; member X, on T2, changes another file; A, on T1,
/// writes `a`; D, on T1, writes `d` and sorts last. The trunk's own change is
/// credited to nobody.
#[test]
fn the_trunks_change_after_a_landing_is_credited_to_nobody() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("x\n"))])?;
    let p = case.commit("P", &[&t1], &[("p", W::Text("p\n"))])?;
    let t2 = case.commit("T2", &[&p], &[("f", W::Text("a\n"))])?;
    let x = case.commit("X", &[&t2], &[("x", W::Text("x\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("a\n"))])?;
    let d = case.commit_where("D", &[&t1], &[("f", W::Text("d\n"))], after(&[&p, &x, &a]))?;
    let expected = text(
        false,
        "x\n",
        vec![region(
            &["x\n"],
            vec![
                side("a\n", &[(0..1, &[A]), (1..2, &[])], &[]),
                side("d\n", &[(0..1, &[D]), (1..2, &[])], &[]),
            ],
        )],
    );
    let with_x = case.at(&[(&p, P), (&x, X), (&a, A), (&d, D)], &[], &[&t2], "f")?;
    assert_eq!(with_x, expected);
    let without_x = case.at(&[(&p, P), (&a, A), (&d, D)], &[], &[&t2], "f")?;
    assert_eq!(without_x, expected);
    Ok(())
}

/// T has `t` at `f` and `h`. A0 writes `a` at both; B0 writes `g` and `b` at
/// `h`. A1 and B1 both merge A0 and B0: A1 writes `a1` at `f` and keeps A0's
/// `a` at `h`, B1 writes `b1` at `f` and keeps B0's `b` at `h`. A1 is the new
/// tip of A0's member and B1 of B0's, so each call names the other's tips as
/// reference. Both calls end. At `h` both merges conflict, and the two calls
/// give each side the same origins: the new tips' merge runs against the
/// merge of A0 and B0, which does not resolve there, so its base is a virtual
/// base. At `f` the old tips' merge resolves: B0 leaves `f` as T has it, so
/// A0's change merges cleanly.
#[test]
fn tips_that_merge_each_others_old_tips_end() -> TestResult {
    const B: usize = 11;
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit(
        "T",
        &[&root],
        &[("f", W::Text("t\n")), ("h", W::Text("t\n"))],
    )?;
    let a0 = case.commit("A0", &[&t], &[("f", W::Text("a\n")), ("h", W::Text("a\n"))])?;
    let b0 = case.commit("B0", &[&t], &[("g", W::Text("g\n")), ("h", W::Text("b\n"))])?;
    let a1 = case.commit(
        "A1",
        &[&a0, &b0],
        &[("f", W::Text("a1\n")), ("h", W::Text("a\n"))],
    )?;
    let b1 = case.commit(
        "B1",
        &[&a0, &b0],
        &[("f", W::Text("b1\n")), ("h", W::Text("b\n"))],
    )?;
    let h_sides = || {
        vec![
            side("a\n", &[(0..1, &[A]), (1..2, &[])], &[]),
            side("b\n", &[(0..1, &[B]), (1..2, &[])], &[]),
        ]
    };
    let value = |content: &'static str| case.value("h", W::Text(content));
    let new = case.contributions(
        &[(&a1, A), (&b1, B)],
        &[(&a0, A), (&b0, B)],
        &[],
        &["f", "h"],
    )?;
    let new_f = text(
        false,
        "a\n",
        vec![region(
            &["a\n"],
            vec![
                side("a1\n", &[(0..2, &[A]), (2..3, &[])], &[]),
                side("b1\n", &[(0..2, &[B]), (2..3, &[])], &[]),
            ],
        )],
    );
    let virtual_base = CanonicalVirtualBase {
        adds: by_file_id(vec![value("a\n"), value("b\n")]),
        removes: vec![value("t\n")],
        spans: vec![VirtualBaseSpan::Block(
            [(value("a\n"), "a\n".into()), (value("b\n"), "b\n".into())]
                .into_iter()
                .sorted_by_key(|(value, _)| file_id(value.as_ref()))
                .collect(),
        )],
    };
    let new_h = text_on(
        false,
        RegionContent::VirtualBase(virtual_base.clone()),
        vec![ConflictRegion {
            bases: vec![RegionContent::VirtualBase(virtual_base)],
            sides: h_sides(),
        }],
    );
    assert_eq!(
        new.paths,
        vec![(repo_path_buf("f"), new_f), (repo_path_buf("h"), new_h)]
    );
    let old = case.contributions(
        &[(&a0, A), (&b0, B)],
        &[(&a1, A), (&b1, B)],
        &[],
        &["f", "h"],
    )?;
    let old_h = text(false, "t\n", vec![region(&["t\n"], h_sides())]);
    assert_eq!(
        old.paths,
        vec![
            (repo_path_buf("f"), PathContributions::Resolved),
            (repo_path_buf("h"), old_h)
        ]
    );
    Ok(())
}

/// The adjacent-trunk history: T1 `c\nl2\nmid\nz\n`, T2 changes `z` to `zA`;
/// A, on T1, and P and Q, on T2, write `a` for `c`; D, on T2, writes `d`
/// there and sorts last; M changes another file.
#[test]
fn a_region_next_to_a_trunk_change_holds_each_member_once() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t1 = case.commit("T1", &[&root], &[("f", W::Text("c\nl2\nmid\nz\n"))])?;
    let t2 = case.commit("T2", &[&t1], &[("f", W::Text("c\nl2\nmid\nzA\n"))])?;
    let m = case.commit("M", &[&t1], &[("m", W::Text("m\n"))])?;
    let a = case.commit("A", &[&t1], &[("f", W::Text("a\nl2\nmid\nz\n"))])?;
    let p = case.commit("P", &[&t2], &[("f", W::Text("a\nl2\nmid\nzA\n"))])?;
    let q = case.commit("Q", &[&t2], &[("f", W::Text("a\nl2\nmid\nzA\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t2],
        &[("f", W::Text("d\nl2\nmid\nzA\n"))],
        after(&[&m, &a, &p, &q]),
    )?;
    let found = case.at(
        &[(&m, M), (&a, A), (&p, P), (&q, Q), (&d, D)],
        &[],
        &[],
        "f",
    )?;
    let expected = text(
        false,
        "c\nl2\nmid\nzA\n",
        vec![region(
            &["c\n"],
            vec![
                side("a\n", &[(0..1, &[A, P, Q]), (1..2, &[])], &[]),
                side("d\n", &[(0..1, &[D]), (1..2, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// Base `f` a file; P and Q make it a symlink to the same target; D changes
/// the file and sorts last.
#[test]
fn a_symlink_side_is_a_whole_value() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Link("t"))])?;
    let q = case.commit("Q", &[&t], &[("f", W::Link("t"))])?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("d\n"))], after(&[&p, &q]))?;
    let found = case.at(&[(&p, P), (&q, Q), (&d, D)], &[], &[], "f")?;
    let expected = PathContributions::Whole(ConflictRegion {
        bases: vec![RegionContent::Value(case.value("f", W::Text("x\n")))],
        sides: vec![
            value_side(
                case.value("f", W::Text("d\n")),
                &[],
                &[(0..1, &[D]), (1..2, &[])],
                &[],
            ),
            value_side(case.value("f", W::Link("t")), &[P, Q], &[], &[]),
        ],
    });
    assert_eq!(found, expected);
    Ok(())
}

/// Base `f` the file `x`; A and P make it executable and change nothing else;
/// D makes it a symlink and sorts last. The side that changed only the
/// executable bit is a whole value whose kind A and P are credited with; its
/// bytes are the base's.
#[test]
fn an_executable_only_change_is_credited_in_its_kind() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Exec("x\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Exec("x\n"))])?;
    let d = case.commit_where("D", &[&t], &[("f", W::Link("t"))], after(&[&a, &p]))?;
    let with = |kind: &[usize]| {
        PathContributions::Whole(ConflictRegion {
            bases: vec![RegionContent::Value(case.value("f", W::Text("x\n")))],
            sides: vec![
                value_side(case.value("f", W::Exec("x\n")), kind, &[(0..2, &[])], &[]),
                value_side(case.value("f", W::Link("t")), &[D], &[], &[]),
            ],
        })
    };
    assert_eq!(
        case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?,
        with(&[A, P])
    );
    assert_eq!(
        case.at(&[(&a, A), (&d, D)], &[(&p, P)], &[], "f")?,
        with(&[A])
    );
    Ok(())
}

/// T `one\ntwo\nthree\n`. A writes `TWO`; P writes the same and makes `f`
/// executable; N, a child of A, adds `four`; D writes `2` and sorts last.
/// The order is A, P, N, D. The step that merges N runs against V = A: the
/// values differ in the executable bit, so nothing cancels between values,
/// but A's file id cancels V's and jj resolves the file ids to N's. The
/// cancellation passes A and P's credit on `TWO` to N's file before that
/// trivial resolution.
#[test]
fn a_file_id_cancellation_passes_origins_before_the_ids_resolve() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("one\ntwo\nthree\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("one\nTWO\nthree\n"))])?;
    let p = case.commit_where(
        "P",
        &[&t],
        &[("f", W::Exec("one\nTWO\nthree\n"))],
        after(&[&a]),
    )?;
    let n = case.commit_where(
        "N",
        &[&a],
        &[("f", W::Text("one\nTWO\nthree\nfour\n"))],
        after(&[&p]),
    )?;
    let d = case.commit_where(
        "D",
        &[&t],
        &[("f", W::Text("one\n2\nthree\n"))],
        after(&[&n]),
    )?;
    let found = case.at(&[(&a, A), (&p, P), (&n, N), (&d, D)], &[], &[], "f")?;
    assert_eq!(found, two_region());
    // The control: without N, the file ids cancel at the end, where the
    // regions are read.
    let found = case.at(&[(&a, A), (&p, P), (&d, D)], &[(&n, N)], &[], "f")?;
    assert_eq!(found, two_region());
    Ok(())
}

/// The region of [`a_file_id_cancellation_passes_origins_before_the_ids_resolve`].
fn two_region() -> PathContributions {
    text(
        true,
        "one\ntwo\nthree\n",
        vec![region(
            &["two\n"],
            vec![
                side("2\n", &[(0..1, &[D]), (1..2, &[])], &[]),
                side("TWO\n", &[(0..3, &[A, P]), (3..4, &[])], &[]),
            ],
        )],
    )
}

#[test]
fn a_deletion_against_a_modification_is_a_whole_value() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Gone)])?;
    let d = case.commit("D", &[&t], &[("f", W::Text("d\n"))])?;
    let found = case.at(&[(&a, A), (&d, D)], &[], &[], "f")?;
    let expected = PathContributions::Whole(ConflictRegion {
        bases: vec![RegionContent::Value(case.value("f", W::Text("x\n")))],
        sides: vec![
            value_side(None, &[A], &[], &[]),
            value_side(
                case.value("f", W::Text("d\n")),
                &[],
                &[(0..1, &[D]), (1..2, &[])],
                &[],
            ),
        ],
    });
    assert_eq!(found, expected);
    Ok(())
}

/// A makes `f` executable and writes `a`; D writes `d`. The contents conflict
/// as text, and the executable bit that jj resolves is reported.
#[test]
fn a_text_conflict_reports_the_resolved_executable_bit() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Exec("a\n"))])?;
    let d = case.commit("D", &[&t], &[("f", W::Text("d\n"))])?;
    let expected = text(
        true,
        "x\n",
        vec![region(
            &["x\n"],
            vec![
                side("a\n", &[(0..1, &[A]), (1..2, &[])], &[]),
                side("d\n", &[(0..1, &[D]), (1..2, &[])], &[]),
            ],
        )],
    );
    assert_eq!(case.at(&[(&a, A), (&d, D)], &[], &[], "f")?, expected);
    Ok(())
}

/// A and B both make `f` executable with other text: in either order of the
/// merge, the executable bit and the regions are the same.
#[test]
fn the_order_of_two_executable_sides_changes_nothing() -> TestResult {
    const B: usize = 11;
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Exec("a\n"))])?;
    let b = case.commit("B", &[&t], &[("f", W::Exec("b\n"))])?;
    let expected = text(
        true,
        "x\n",
        vec![region(
            &["x\n"],
            vec![
                side("a\n", &[(0..1, &[A]), (1..2, &[])], &[]),
                side("b\n", &[(0..1, &[B]), (1..2, &[])], &[]),
            ],
        )],
    );
    assert_eq!(case.at(&[(&a, A), (&b, B)], &[], &[], "f")?, expected);
    assert_eq!(case.at(&[(&b, B), (&a, A)], &[], &[], "f")?, expected);
    Ok(())
}

/// Base `f` a symlink to `old`; A and P make it an empty regular file; D
/// points the symlink at `new` and sorts last.
#[test]
fn an_empty_file_that_replaces_a_symlink_is_credited_in_its_kind() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Link("old"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text(""))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text(""))])?;
    let d = case.commit_where("D", &[&t], &[("f", W::Link("new"))], after(&[&a, &p]))?;
    let with = |kind: &[usize]| {
        PathContributions::Whole(ConflictRegion {
            bases: vec![RegionContent::Value(case.value("f", W::Link("old")))],
            sides: vec![
                value_side(case.value("f", W::Text("")), kind, &[], &[]),
                value_side(case.value("f", W::Link("new")), &[D], &[], &[]),
            ],
        })
    };
    assert_eq!(
        case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?,
        with(&[A, P])
    );
    assert_eq!(
        case.at(&[(&a, A), (&d, D)], &[(&p, P)], &[], "f")?,
        with(&[A])
    );
    Ok(())
}

/// P and Q make `f` executable; N, on P, keeps it executable and writes `a`;
/// D makes `f` a symlink and sorts last. The fold order is P, Q, N, D.
#[test]
fn the_kind_slot_passes_between_values_of_one_kind() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Exec("x\n"))])?;
    let q = case.commit_where("Q", &[&t], &[("f", W::Exec("x\n"))], after(&[&p]))?;
    let n = case.commit_where("N", &[&p], &[("f", W::Exec("a\n"))], after(&[&q]))?;
    let d = case.commit_where("D", &[&t], &[("f", W::Link("s"))], after(&[&n]))?;
    let with = |kind: &[usize]| {
        PathContributions::Whole(ConflictRegion {
            bases: vec![RegionContent::Value(case.value("f", W::Text("x\n")))],
            sides: vec![
                value_side(
                    case.value("f", W::Exec("a\n")),
                    kind,
                    &[(0..1, &[N]), (1..2, &[])],
                    &[],
                ),
                value_side(case.value("f", W::Link("s")), &[D], &[], &[]),
            ],
        })
    };
    let found = case.at(&[(&p, P), (&q, Q), (&n, N), (&d, D)], &[], &[], "f")?;
    assert_eq!(found, with(&[P, Q]));
    let without_q = case.at(&[(&p, P), (&n, N), (&d, D)], &[(&q, Q)], &[], "f")?;
    assert_eq!(without_q, with(&[P]));
    Ok(())
}

/// merge_rule's Parent1 shortcut: m is a conflicted merge of a and b, and p2,
/// a child of o, takes `f` from m, so both parents hold the same conflict
/// over a resolved base (`test_merge_rules`' `case_same_conflict_in_both_parents`).
#[test]
fn two_parents_holding_the_same_conflict_both_count() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let o = case.commit("o", &[&root], &[("f", W::Text("o\n"))])?;
    let a = case.commit("a", &[&o], &[("f", W::Text("a\n"))])?;
    let b = case.commit("b", &[&o], &[("f", W::Text("b\n"))])?;
    let m = case.commit("m", &[&a, &b], &[])?;
    let m_value = m.tree().path_value(repo_path("f")).block_on()?;
    assert!(!m_value.is_resolved());
    let p2_tree = {
        let mut builder = PaddedTreeBuilder::new(o.tree());
        let mut value = m_value.clone();
        value.pad_to(m.tree().tree_ids().num_sides(), &None);
        builder.set_or_remove_merge(repo_path_buf("f"), value);
        builder.write_tree().block_on()?
    };
    let p2 = case
        .tx
        .repo_mut()
        .new_commit(vec![o.id().clone()], p2_tree)
        .set_description("p2")
        .write_unwrap();
    const PM: usize = 12;
    const P2: usize = 13;
    let found = case.at(&[(&m, PM), (&p2, P2)], &[], &[], "f")?;
    let expected = text(
        false,
        "o\n",
        vec![region(
            &["o\n"],
            vec![
                side("a\n", &[(0..1, &[PM, P2]), (1..2, &[])], &[]),
                side("b\n", &[(0..1, &[PM, P2]), (1..2, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// m is a conflicted merge of a and b; r, from o, writes `c`. The conflicted
/// parent's adds enter with its token.
#[test]
fn a_conflicted_parent_enters_with_its_adds() -> TestResult {
    const R: usize = 14;
    let mut case = Case::new();
    let root = case.root();
    let o = case.commit("o", &[&root], &[("f", W::Text("o\n"))])?;
    let a = case.commit("a", &[&o], &[("f", W::Text("a\n"))])?;
    let b = case.commit("b", &[&o], &[("f", W::Text("b\n"))])?;
    let m = case.commit("m", &[&a, &b], &[])?;
    let r = case.commit("r", &[&o], &[("f", W::Text("c\n"))])?;
    let found = case.at(&[(&m, M), (&r, R)], &[], &[], "f")?;
    let expected = text(
        false,
        "o\n",
        vec![region(
            &["o\n"],
            vec![
                side("a\n", &[(0..1, &[M]), (1..2, &[])], &[]),
                side("b\n", &[(0..1, &[M]), (1..2, &[])], &[]),
                side("c\n", &[(0..1, &[R]), (1..2, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// The contents of `f` at o, at A (`x`) and at B (`y`) in a K4 history.
struct K4Contents {
    o: &'static str,
    x: &'static str,
    y: &'static str,
}

const K4_TEXT: K4Contents = K4Contents {
    o: "o\n",
    x: "x\n",
    y: "y\n",
};

const K4_BINARY: K4Contents = K4Contents {
    o: "o\0bin\n",
    x: "x\0bin\n",
    y: "y\0bin\n",
};

/// K4: A sets `f` to `x` and B to `y`; P1 and P2, two merges of A and B, keep
/// `x` and `y`. V, the merge of A and B, does not resolve, so jj merges P1
/// and P2 against VB, or M for binary files. `a_first` says whether A's id
/// sorts before B's, which orders V's terms; `label` is A's description.
fn k4(contents: &K4Contents, a_first: bool, label: &str) -> TestResult<(Case, PathContributions)> {
    const P1: usize = 15;
    const P2: usize = 16;
    let mut case = Case::new();
    let root = case.root();
    let o = case.commit("o", &[&root], &[("f", W::Text(contents.o))])?;
    let b = case.commit("B", &[&o], &[("f", W::Text(contents.y))])?;
    let a = if a_first {
        case.commit_where(label, &[&o], &[("f", W::Text(contents.x))], before(&[&b]))?
    } else {
        case.commit_where(label, &[&o], &[("f", W::Text(contents.x))], after(&[&b]))?
    };
    let p1 = case.commit("P1", &[&a, &b], &[("f", W::Text(contents.x))])?;
    let p2 = case.commit("P2", &[&a, &b], &[("f", W::Text(contents.y))])?;
    let found = case.at(&[(&p1, P1), (&p2, P2)], &[], &[], "f")?;
    Ok((case, found))
}

/// The canonical virtual base of a region of `found`, its one base, read in
/// its one split.
fn virtual_base_of(found: &PathContributions) -> CanonicalVirtualBase {
    let regions = only_split(found);
    let [region] = regions else {
        panic!("expected one region, got {regions:?}");
    };
    let [RegionContent::VirtualBase(base)] = &region.bases[..] else {
        panic!("expected a virtual base, got {:?}", region.bases);
    };
    base.clone()
}

#[test]
fn a_virtual_base_reads_without_labels_or_base_order() -> TestResult {
    let (case, found) = k4(&K4_TEXT, true, "A")?;
    let value = |content: &'static str| case.value("f", W::Text(content));
    let base = virtual_base_of(&found);
    let adds: HashSet<_> = base.adds.iter().cloned().collect();
    assert_eq!(adds, HashSet::from([value("x\n"), value("y\n")]));
    assert_eq!(base.removes, vec![value("o\n")]);
    let [VirtualBaseSpan::Block(payloads)] = &base.spans[..] else {
        panic!("expected one block and no text, got {:?}", base.spans);
    };
    let expected_payloads = base
        .adds
        .iter()
        .map(|add| {
            let payload = if *add == value("x\n") { "x\n" } else { "y\n" };
            (add.clone(), payload.into())
        })
        .collect_vec();
    assert_eq!(payloads, &expected_payloads);
    let PathContributions::Text { executable, .. } = &found else {
        unreachable!()
    };
    assert!(!executable);
    assert_eq!(
        only_split(&found)[0].sides,
        vec![
            side("x\n", &[(0..2, &[])], &[]),
            side("y\n", &[(0..2, &[])], &[])
        ]
    );
    let (_, relabeled) = k4(&K4_TEXT, true, "A, reworded")?;
    assert_eq!(relabeled, found);
    let (_, reordered) = k4(&K4_TEXT, false, "A")?;
    assert_eq!(reordered, found);
    Ok(())
}

#[test]
fn a_marker_base_reads_as_its_named_terms() -> TestResult {
    let (case, found) = k4(&K4_BINARY, true, "A")?;
    let value = |content: &'static str| case.value("f", W::Text(content));
    let base = virtual_base_of(&found);
    let adds: HashSet<_> = base.adds.iter().cloned().collect();
    assert_eq!(adds, HashSet::from([value("x\0bin\n"), value("y\0bin\n")]));
    assert_eq!(base.removes, vec![value("o\0bin\n")]);
    assert_eq!(base.spans, vec![]);
    let (_, relabeled) = k4(&K4_BINARY, true, "A, reworded")?;
    assert_eq!(relabeled, found);
    let (_, reordered) = k4(&K4_BINARY, false, "A")?;
    assert_eq!(reordered, found);
    Ok(())
}

/// A criss-cross two deep: A writes `x` and B `y`; P1 and P2 merge A and B
/// and keep `x` and `y`, so their merge, V, does not resolve at `f` and holds
/// VB, the virtual base of A and B, as its base there; X and Y merge P1 and
/// P2 and write `x2` and `y2`. The step that merges X and Y runs against V.
/// Every path where V does not resolve takes jj's rule (merge_rule's
/// `override_paths`), and the expansion of virtual bases skips those paths
/// (merged_tree's `inverted_bases`), so the step merges against a new virtual
/// base that names V's terms, VB among them, and expands no virtual base. Were
/// VB expanded, the step would merge `x2` and `y2` against `o`, the base of
/// A and B. Counting the step's terms cannot tell the two apart: a step that
/// expanded VB here still has no more terms than X, V and Y. The contribution
/// fold gives a term that an expansion would bring no origins, and has no
/// case for one.
#[test]
fn a_step_never_expands_a_virtual_base_of_v() -> TestResult {
    const Y: usize = 17;
    let mut case = Case::new();
    let root = case.root();
    let o = case.commit("o", &[&root], &[("f", W::Text("o\n"))])?;
    let a = case.commit("A", &[&o], &[("f", W::Text("x\n"))])?;
    let b = case.commit("B", &[&o], &[("f", W::Text("y\n"))])?;
    let p1 = case.commit("P1", &[&a, &b], &[("f", W::Text("x\n"))])?;
    let p2 = case.commit("P2", &[&a, &b], &[("f", W::Text("y\n"))])?;
    let x = case.commit("X", &[&p1, &p2], &[("f", W::Text("x2\n"))])?;
    let y = case.commit("Y", &[&p1, &p2], &[("f", W::Text("y2\n"))])?;
    let value = |content: &'static str| case.value("f", W::Text(content));
    let v = merge_commit_trees(case.tx.repo(), &[p1, p2]).block_on()?;
    let v_terms = v.path_value(repo_path("f")).block_on()?;
    let [Some(vb)] = &v_terms.removes().collect_vec()[..] else {
        panic!("expected V to conflict at f over one base, got {v_terms:?}");
    };
    let TreeValue::File { id, .. } = vb else {
        panic!("expected V's base at f to be a file, got {vb:?}");
    };
    let vb_content = testutils::read_file(case.store(), repo_path("f"), id);
    assert!(
        virtual_base_terms(&vb_content).is_some(),
        "V's base at f is VB"
    );
    let found = case.contributions(&[(&x, X), (&y, Y)], &[], &[], &["f"])?;
    let virtual_base = CanonicalVirtualBase {
        adds: by_file_id(vec![value("x\n"), value("y\n")]),
        removes: vec![Some(vb.clone())],
        spans: vec![VirtualBaseSpan::Block(
            [(value("x\n"), "x\n".into()), (value("y\n"), "y\n".into())]
                .into_iter()
                .sorted_by_key(|(value, _)| file_id(value.as_ref()))
                .collect(),
        )],
    };
    let expected = text_on(
        false,
        RegionContent::VirtualBase(virtual_base.clone()),
        vec![ConflictRegion {
            bases: vec![RegionContent::VirtualBase(virtual_base)],
            sides: vec![
                side("x2\n", &[(0..2, &[X]), (2..3, &[])], &[]),
                side("y2\n", &[(0..2, &[Y]), (2..3, &[])], &[]),
            ],
        }],
    );
    assert_eq!(found.paths, vec![(repo_path_buf("f"), expected)]);
    Ok(())
}

/// Word level: A and B change different words of one line, which merge by
/// word; D rewrites the line and sorts last.
#[test]
fn a_word_merged_line_holds_each_member_where_it_wrote() -> TestResult {
    const B: usize = 11;
    let mut case = Case::with_settings(&word_settings()?);
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("alpha beta gamma\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("ALPHA beta gamma\n"))])?;
    let b = case.commit_where(
        "B",
        &[&t],
        &[("f", W::Text("alpha beta GAMMA\n"))],
        after(&[&a]),
    )?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("delta\n"))], after(&[&b]))?;
    let found = case.at(&[(&a, A), (&b, B), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "alpha beta gamma\n",
        vec![region(
            &["alpha beta gamma\n"],
            vec![
                side(
                    "ALPHA beta GAMMA\n",
                    &[(0..5, &[A]), (5..11, &[]), (11..16, &[B]), (16..17, &[])],
                    &[],
                ),
                side("delta\n", &[(0..5, &[D]), (5..6, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// Word level: A and B change different lines of one block that merges by
/// word; D rewrites both lines and sorts last.
#[test]
fn a_word_merged_block_holds_each_member_where_it_wrote() -> TestResult {
    const B: usize = 11;
    let mut case = Case::with_settings(&word_settings()?);
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("one\ntwo\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("ONE\ntwo\n"))])?;
    let b = case.commit_where("B", &[&t], &[("f", W::Text("one\nTWO\n"))], after(&[&a]))?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("uno\ndos\n"))], after(&[&b]))?;
    let found = case.at(&[(&a, A), (&b, B), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "one\ntwo\n",
        vec![region(
            &["one\ntwo\n"],
            vec![
                side(
                    "ONE\nTWO\n",
                    &[(0..3, &[A]), (3..4, &[]), (4..7, &[B]), (7..8, &[])],
                    &[],
                ),
                side(
                    "uno\ndos\n",
                    &[(0..3, &[D]), (3..4, &[]), (4..7, &[D]), (7..8, &[])],
                    &[],
                ),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// Word level: A deletes `yellow `, B changes `blue`, and the two merge by
/// word, `mid` between them being a word all three hold; D rewrites the line
/// and sorts last.
#[test]
fn a_word_merge_keeps_a_deleted_word() -> TestResult {
    const B: usize = 11;
    let mut case = Case::with_settings(&word_settings()?);
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("red yellow mid blue\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("red mid blue\n"))])?;
    let b = case.commit_where(
        "B",
        &[&t],
        &[("f", W::Text("red yellow mid BLUE\n"))],
        after(&[&a]),
    )?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("green\n"))], after(&[&b]))?;
    let found = case.at(&[(&a, A), (&b, B), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "red yellow mid blue\n",
        vec![region(
            &["red yellow mid blue\n"],
            vec![
                side("green\n", &[(0..5, &[D]), (5..6, &[])], &[]),
                side(
                    "red mid BLUE\n",
                    &[(0..8, &[]), (8..12, &[B]), (12..13, &[])],
                    &[(4, &[A])],
                ),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// Word level: P writes `B`, Q writes `B` and `C`, and their merge holds `B`
/// for both; N, on P, writes `A`. The merge of that with N against P, where
/// `B` is a matching word whose inputs hold different origins, takes their
/// union. D rewrites the line and sorts last.
#[test]
fn a_matching_word_takes_the_union_of_its_inputs() -> TestResult {
    let mut case = Case::with_settings(&word_settings()?);
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("a b c\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("a B c\n"))])?;
    let q = case.commit_where("Q", &[&t], &[("f", W::Text("a B C\n"))], after(&[&p]))?;
    let n = case.commit_where("N", &[&p], &[("f", W::Text("A B c\n"))], after(&[&q]))?;
    let d = case.commit_where("D", &[&t], &[("f", W::Text("delta\n"))], after(&[&n]))?;
    let found = case.at(&[(&p, P), (&q, Q), (&n, N), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "a b c\n",
        vec![region(
            &["a b c\n"],
            vec![
                side(
                    "A B C\n",
                    &[
                        (0..1, &[N]),
                        (1..2, &[]),
                        (2..3, &[P, Q]),
                        (3..4, &[]),
                        (4..5, &[Q]),
                        (5..6, &[]),
                    ],
                    &[],
                ),
                side("delta\n", &[(0..5, &[D]), (5..6, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// T has three equal lines, `sep` and `end`; A and P delete one of the equal
/// lines and change `end`; D changes `end` too and sorts last. The deletion of
/// a repeated line merges cleanly and is in no region.
#[test]
fn repeated_text_outside_the_region_is_in_no_region() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("x\nx\nx\nsep\nend\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("x\nx\nsep\nEND\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("x\nx\nsep\nEND\n"))])?;
    let d = case.commit_where(
        "D",
        &[&t],
        &[("f", W::Text("x\nx\nx\nsep\nfin\n"))],
        after(&[&a, &p]),
    )?;
    let found = case.at(&[(&a, A), (&p, P), (&d, D)], &[], &[], "f")?;
    let expected = text(
        false,
        "x\nx\nx\nsep\nend\n",
        vec![region(
            &["end\n"],
            vec![
                side("END\n", &[(0..3, &[A, P]), (3..4, &[])], &[]),
                side("fin\n", &[(0..3, &[D]), (3..4, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

#[test]
fn a_second_call_gives_the_same_answer() -> TestResult {
    let MixedBase {
        mut case,
        b1,
        a,
        p,
        q,
        ..
    } = mixed_base()?;
    let d = case.commit_where("D", &[&b1], &[("f", W::Text("x\n"))], after(&[&a, &p, &q]))?;
    let commits = [(&a, A), (&p, P), (&q, Q), (&d, D)];
    let first = case.at(&commits, &[], &[], "f")?;
    let second = case.at(&commits, &[], &[], "f")?;
    assert_eq!(first, second);
    assert_eq!(first, mixed_base_region(&[D]));
    Ok(())
}

#[test]
fn a_path_that_merges_cleanly_or_that_no_commit_has_is_resolved() -> TestResult {
    let MixedBase {
        mut case,
        b0,
        b1,
        a,
        p,
        q,
    } = mixed_base()?;
    let d = case.commit_where("D", &[&b1], &[("f", W::Text("x\n"))], after(&[&a, &p, &q]))?;
    let m = case.commit_where("M", &[&b0], &[("g", W::Text("m\n"))], after(&[&d]))?;
    let result = case.contributions(
        &[(&a, A), (&p, P), (&q, Q), (&d, D), (&m, M)],
        &[],
        &[],
        &["g", "nothing/here", "f"],
    )?;
    let expected = vec![
        (repo_path_buf("g"), PathContributions::Resolved),
        (repo_path_buf("nothing/here"), PathContributions::Resolved),
        (repo_path_buf("f"), mixed_base_region(&[D])),
    ];
    assert_eq!(result.paths, expected);
    Ok(())
}

/// T `anchor\ngone\n`; A empties `f`, and N, a child of A, writes `anchor`
/// again; P, on T, keeps `anchor` and deletes `gone`; D, on T, writes
/// `other`. A's empty file has one offset, its start and its end, so A's
/// deletion of `gone` there is at the end of N's `anchor` too, where the
/// region's base deletes `gone`: it counts, as P's does in the control.
#[test]
fn a_deletion_at_the_end_carries_through_an_emptied_file() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("anchor\ngone\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text(""))])?;
    let n = case.commit("N", &[&a], &[("f", W::Text("anchor\n"))])?;
    let p = case.commit("P", &[&t], &[("f", W::Text("anchor\n"))])?;
    let d = case.commit("D", &[&t], &[("f", W::Text("other\n"))])?;
    // The region's base, and its side `anchor`.
    let anchor_side = |found: PathContributions| {
        let regions = only_split(&found);
        let [region] = regions else {
            panic!("expected one region, got {regions:?}");
        };
        let anchor = region
            .sides
            .iter()
            .find(|side| side.content == RegionContent::Text("anchor\n".into()))
            .cloned();
        (region.bases.clone(), anchor)
    };
    let base = vec![RegionContent::Text("anchor\ngone\n".into())];
    assert_eq!(
        anchor_side(case.at(&[(&p, P), (&d, D)], &[], &[&t], "f")?),
        (
            base.clone(),
            Some(side("anchor\n", &[(0..7, &[])], &[(7, &[P])]))
        )
    );
    assert_eq!(
        anchor_side(case.at(&[(&n, N), (&d, D)], &[(&a, A)], &[&t], "f")?),
        (base, Some(side("anchor\n", &[(0..7, &[N])], &[(7, &[A])])))
    );
    Ok(())
}

/// T `new\nx\n`; A empties `f`, and N, a child of A, writes `new` again; D,
/// on T, writes `y` for `x`. A's deletion of `x` at the one offset of its
/// empty file reaches the end of N's `new`, where the region's base `x` is
/// deleted.
#[test]
fn an_empty_texts_end_deletion_reaches_the_end() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("new\nx\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text(""))])?;
    let n = case.commit("N", &[&a], &[("f", W::Text("new\n"))])?;
    let d = case.commit("D", &[&t], &[("f", W::Text("new\ny\n"))])?;
    let found = case.at(&[(&n, N), (&d, D)], &[(&a, A)], &[], "f")?;
    let expected = text(
        false,
        "new\nx\n",
        vec![region(
            &["x\n"],
            vec![
                side("", &[], &[(0, &[A])]),
                side("y\n", &[(0..1, &[D]), (1..2, &[])], &[]),
            ],
        )],
    );
    assert_eq!(found, expected);
    Ok(())
}

/// T `one\nkeep\nlast\n`; A changes `one` and B changes `last`, which merge.
/// S, a merge of A and B, stores their merge unresolved, so its tree holds a
/// conflict at `f` whose hunks all merge. Asked about S alone, the call keeps
/// S's tree and reports the whole file as one region: jj holds a conflict
/// there, so the terms it is in conflict over are the answer.
#[test]
fn a_stored_conflict_whose_hunks_all_merge_is_one_region() -> TestResult {
    const B: usize = 11;
    const S: usize = 12;
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("one\nkeep\nlast\n"))])?;
    let a = case.commit("A", &[&t], &[("f", W::Text("left\nkeep\nlast\n"))])?;
    let b = case.commit("B", &[&t], &[("f", W::Text("one\nkeep\nright\n"))])?;
    let tree = merge_commit_trees_no_resolve(case.tx.repo(), &[a.clone(), b.clone()]).block_on()?;
    assert_eq!(
        tree.conflicts()
            .map(|(path, _)| path)
            .collect::<Vec<_>>()
            .block_on(),
        vec![repo_path_buf("f")]
    );
    assert_eq!(
        case.at(&[(&a, A), (&b, B)], &[], &[&t], "f")?,
        PathContributions::Resolved
    );
    let s = case
        .tx
        .repo_mut()
        .new_commit(vec![a.id().clone(), b.id().clone()], tree.clone())
        .set_description("S")
        .write_unwrap();
    let found = case.contributions(&[(&s, S)], &[], &[&t], &["f"])?;
    assert_eq!(found.tree.tree_ids(), tree.tree_ids());
    // S is the only member, so it holds what A and B wrote.
    let whole_file = region(
        &["one\nkeep\nlast\n"],
        vec![
            side("left\nkeep\nlast\n", &[(0..4, &[S]), (4..15, &[])], &[]),
            side(
                "one\nkeep\nright\n",
                &[(0..9, &[]), (9..14, &[S]), (14..15, &[])],
                &[],
            ),
        ],
    );
    assert_eq!(
        found.paths,
        vec![(
            repo_path_buf("f"),
            text(false, "one\nkeep\nlast\n", vec![whole_file])
        )]
    );
    Ok(())
}

/// A stored conflict of five terms, with two distinct bases. With the base
/// `a b` first its text merges, so the whole file is one region over the
/// terms, not an empty answer (the review of
/// <https://github.com/sjawhar/jj/pull/20> built this case). With the base
/// `a c b` first, as jj's own order of these terms has it, one hunk stays a
/// conflict, and that split reports it.
#[test]
fn a_stored_conflict_reads_differently_under_each_first_base() -> TestResult {
    const S: usize = 12;
    let mut case = Case::new();
    let root = case.root();
    let contents = [
        "a\na\nc\nb\nb\nb\n",
        "a\nc\nb\n",
        "c\na\nb\nc\nc\n",
        "a\nb\n",
        "c\na\nc\nb\n",
    ];
    let trees = contents
        .iter()
        .enumerate()
        .map(|(term, content)| {
            let commit =
                case.commit(&format!("term{term}"), &[&root], &[("f", W::Text(content))])?;
            Ok(commit
                .tree()
                .tree_ids()
                .as_resolved()
                .expect("one tree")
                .clone())
        })
        .collect::<TestResult<Vec<_>>>()?;
    let tree = MergedTree::new(
        case.store().clone(),
        Merge::from_vec(trees),
        ConflictLabels::unlabeled(),
    );
    let stored = case
        .tx
        .repo_mut()
        .new_commit(vec![root.id().clone()], tree.clone())
        .set_description("S")
        .write_unwrap();
    let found = case.contributions(&[(&stored, S)], &[], &[], &["f"])?;
    assert_eq!(found.tree.tree_ids(), tree.tree_ids());
    let whole = |text: &'static str| side(text, &[(0..text.len(), &[S])], &[]);
    let expected = texts(
        false,
        vec![
            split(
                RegionContent::Text("a\nb\n".into()),
                vec![region(
                    &["a\nb\n", "a\nc\nb\n"],
                    vec![
                        whole("a\na\nc\nb\nb\nb\n"),
                        whole("c\na\nb\nc\nc\n"),
                        whole("c\na\nc\nb\n"),
                    ],
                )],
            ),
            split(
                RegionContent::Text("a\nc\nb\n".into()),
                vec![region(&[""], vec![whole("b\nb\n"), whole("c\nc\n")])],
            ),
        ],
    );
    assert_eq!(found.paths, vec![(repo_path_buf("f"), expected)]);
    Ok(())
}

/// T has `d/x`; A changes it; N, a new member, makes `d` a file. `d/x` is
/// decided by the conflict at `d`.
#[test]
fn a_path_below_a_file_directory_conflict_names_the_conflict() -> TestResult {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("d/x", W::Text("x\n"))])?;
    let a = case.commit("A", &[&t], &[("d/x", W::Text("a\n"))])?;
    let n = case.commit("N", &[&t], &[("d/x", W::Gone), ("d", W::Text("n\n"))])?;
    let found = case.at(&[(&a, A), (&n, N)], &[], &[], "d/x")?;
    assert_eq!(found, PathContributions::InsideConflict(repo_path_buf("d")));
    Ok(())
}

/// A commit made as `jj new <parents>`, then a write of `content`, a text
/// made at run time, at `f`.
fn commit_with_text(
    case: &mut Case,
    name: &str,
    parents: &[&Commit],
    content: &str,
) -> TestResult<Commit> {
    let parent_commits = parents.iter().map(|&commit| commit.clone()).collect_vec();
    let base = merge_commit_trees(case.tx.repo(), &parent_commits).block_on()?;
    let id = case
        .store()
        .write_file(repo_path("f"), &mut content.as_bytes())
        .block_on()?;
    let mut builder = PaddedTreeBuilder::new(base);
    builder.set_or_remove_merge(
        repo_path_buf("f"),
        Merge::resolved(Some(TreeValue::File {
            id,
            executable: false,
            copy_id: CopyId::placeholder(),
        })),
    );
    let tree = builder.write_tree().block_on()?;
    let parent_ids = parents
        .iter()
        .map(|commit| commit.id().clone())
        .collect_vec();
    Ok(case
        .tx
        .repo_mut()
        .new_commit(parent_ids, tree)
        .set_description(name)
        .write_unwrap())
}

/// How the call's time grows with the file, beside the plain merge's: P
/// changes every even line of an `n`-line file, N, a child of P, every odd
/// line, and D the first line, so N enters against origins and along an
/// alignment that both change at every line. Run with `--ignored
/// --nocapture` to read the times.
#[test]
#[ignore = "a benchmark"]
fn bench_contributions_as_the_file_grows() -> TestResult {
    for n in [16_000_usize, 32_000, 64_000] {
        let mut case = Case::new();
        let root = case.root();
        let lines = |line: &dyn Fn(usize) -> String| (0..n).map(line).collect::<String>();
        let t_text = lines(&|i| format!("l{i}\n"));
        let p_text = lines(&|i| format!("{}{i}\n", if i % 2 == 0 { "p" } else { "l" }));
        let n_text = lines(&|i| format!("{}{i}\n", if i % 2 == 0 { "p" } else { "n" }));
        let d_text = lines(&|i| format!("{}{i}\n", if i == 0 { "d" } else { "l" }));
        let t = commit_with_text(&mut case, "T", &[&root], &t_text)?;
        let p = commit_with_text(&mut case, "P", &[&t], &p_text)?;
        let n_commit = commit_with_text(&mut case, "N", &[&p], &n_text)?;
        let d = commit_with_text(&mut case, "D", &[&t], &d_text)?;
        let start = std::time::Instant::now();
        merge_commit_trees(case.tx.repo(), &[n_commit.clone(), d.clone()]).block_on()?;
        let plain = start.elapsed();
        let start = std::time::Instant::now();
        merge_commit_trees_with_contributions(
            case.tx.repo(),
            &[(n_commit, MemberToken(N)), (d, MemberToken(D))],
            &[(p, MemberToken(P))],
            &[],
            &[repo_path_buf("f")],
        )
        .block_on()?;
        let contributions = start.elapsed();
        eprintln!("{n} lines: plain merge {plain:?}, contributions {contributions:?}");
    }
    Ok(())
}

/// Lines `lineNN`, one for each of `numbers`, as knives' kept-resolution
/// fixture writes them.
fn numbered_lines(numbers: impl IntoIterator<Item = u32>) -> String {
    use std::fmt::Write as _;

    numbers
        .into_iter()
        .fold(String::new(), |mut lines, number| {
            writeln!(lines, "line{number:02}").expect("write to a string");
            lines
        })
}

/// knives' kept-resolution history: T has `line01 line02`; R, on T, a longer
/// file; B and C, on R, change it; G, on T, keeps `line01`; Z, on T, holds
/// the same `f` as T. The merge of G, B, C and Z holds the same terms as the
/// merge of B, C and G with Z as a reference, so both give the same answer.
/// Where Z's id sorts last, jj folds Z last, its `+T -T` cancels, and the
/// terms it keeps are left in another order than the three-commit merge's:
/// before the regions were read in a canonical order, the two answers
/// differed in four of the 24 orders of the ids (bgcz, cgbz, gbcz, gcbz).
///
/// Each of the 24 orders is tried twice: once where the members write only
/// `f`, so that Z's tree is T's tree and the pair cancels at the tree, and
/// once where each member also writes a file of its own, as knives' own
/// fixture does, so that the pair cancels at `f`.
///
/// Two orders are compared only where their merges hold the same terms:
/// jj's merge of the four commits itself depends on the order, so in some
/// orders it resolves B's and C's lines into one side and in others it does
/// not. The orders are grouped by that multiset, and each group gives one
/// answer.
#[test]
fn the_same_terms_in_any_fold_order_give_the_same_regions() -> TestResult {
    const B: usize = 11;
    const C: usize = 12;
    const G: usize = 13;
    const Z: usize = 14;
    let names = ['b', 'c', 'g', 'z'];
    let mut answers = vec![];
    let orders = names.into_iter().permutations(names.len());
    for (own_files, order) in [false, true].into_iter().cartesian_product(orders) {
        let mut case = Case::new();
        let root = case.root();
        let t = commit_with_text(&mut case, "T", &[&root], &numbered_lines([1, 2]))?;
        let r_text = numbered_lines((3..=28).chain([2, 1]).chain(29..=39));
        let r = commit_with_text(&mut case, "R", &[&t], &r_text)?;
        let b_text = numbered_lines([3].into_iter().chain(10..=28).chain([2, 1]).chain(29..=32));
        let c_text = numbered_lines((3..=11).chain([21, 22, 2, 1]).chain(32..=39));
        // A member whose case gives it a file of its own writes it in a
        // child commit, so the member's `f` is the text given here.
        let member = |case: &mut Case, name: &str, parents: &[&Commit], text: &str| {
            let commit = commit_with_text(case, name, parents, text)?;
            if !own_files {
                return Ok(commit);
            }
            let path = format!("{}.txt", name.to_lowercase());
            case.commit(name, &[&commit], &[(path.as_str(), W::Text("own\n"))])
        };
        let first = [
            member(&mut case, "B", &[&r], &b_text)?,
            member(&mut case, "C", &[&r], &c_text)?,
            member(&mut case, "G", &[&t], &numbered_lines([1]))?,
            member(&mut case, "Z", &[&t], &numbered_lines([1, 2]))?,
        ];
        // The same commits, written again with other descriptions until
        // their ids sort in `order`.
        let mut attempt = 0;
        let [b, c, g, z] = loop {
            let commits = first.clone().map(|commit| {
                case.tx
                    .repo_mut()
                    .new_commit(commit.parent_ids().to_vec(), commit.tree())
                    .set_description(format!("{} {attempt}", commit.description()))
                    .write_unwrap()
            });
            let sorted = names
                .iter()
                .zip(&commits)
                .sorted_by_key(|(_, commit)| commit.id())
                .map(|(name, _)| *name)
                .collect_vec();
            if sorted == order {
                break commits;
            }
            attempt += 1;
        };
        let old = case.contributions(&[(&g, G), (&b, B), (&c, C), (&z, Z)], &[], &[&t], &["f"])?;
        let new = case.contributions(&[(&b, B), (&c, C), (&g, G)], &[(&z, Z)], &[&t], &["f"])?;
        assert!(
            matches!(old.paths[..], [(_, PathContributions::Text { .. })]),
            "expected a text conflict in order {order:?}, got {:?}",
            old.paths
        );
        // The terms of each merge, as a multiset: jj's merge of the four
        // commits depends on the order, so the answers of two orders are
        // comparable only where the terms are the same.
        let terms = |tree: &MergedTree| -> TestResult<(Vec<String>, Vec<String>)> {
            let value = tree.path_value(repo_path("f")).block_on()?.simplify();
            let text = |term: &Option<TreeValue>| {
                let Some(TreeValue::File { id, .. }) = term else {
                    panic!("expected a file, got {term:?}");
                };
                String::from_utf8(testutils::read_file(case.store(), repo_path("f"), id))
                    .expect("a text file")
            };
            let sorted = |terms: Vec<String>| terms.into_iter().sorted().collect_vec();
            Ok((
                sorted(value.removes().map(text).collect()),
                sorted(value.adds().map(text).collect()),
            ))
        };
        let (old_terms, new_terms) = (terms(&old.tree)?, terms(&new.tree)?);
        let shape = if own_files { "own files" } else { "f only" };
        let label = format!("{} ({shape})", order.iter().collect::<String>());
        assert_eq!(
            old_terms, new_terms,
            "the two merges hold different terms in {label}"
        );
        answers.push((label, old_terms, old.paths, new.paths));
    }
    let differing = answers
        .iter()
        .filter(|(_, _, old, new)| old != new)
        .map(|(label, _, _, _)| label.clone())
        .collect_vec();
    assert_eq!(
        differing,
        Vec::<String>::new(),
        "orders whose two merges give different answers; the first: {:?}",
        answers.iter().find(|(_, _, old, new)| old != new)
    );
    // Every order whose merge holds the same terms gives the same answer.
    for (terms, group) in answers
        .iter()
        .into_group_map_by(|(_, terms, _, _)| terms.clone())
    {
        let (first_label, _, first, _) = group[0];
        let differing = group
            .iter()
            .filter(|(_, _, old, _)| *old != *first)
            .map(|(label, _, _, _)| label.clone())
            .collect_vec();
        assert_eq!(
            differing,
            Vec::<String>::new(),
            "orders that differ from {first_label}, whose terms they share: {terms:?}"
        );
    }
    Ok(())
}

/// The history of Finding A in the review of knives#229: T
/// `base2 SEP a m`; R, on T, `base2 SEP m p`; B and C, on R, write
/// `b2 SEP p m` and `c2 SEP m`; G, on T, writes `base2 SEP a m p`. The ids
/// sort B, C, G. jj's merge of B, C and G conflicts above `SEP` (H2) and below
/// it (H1) where R is its first base, and only above it where T is.
struct FindingA {
    case: Case,
    t: Commit,
    b: Commit,
    c: Commit,
    g: Commit,
}

fn finding_a() -> TestResult<FindingA> {
    let mut case = Case::new();
    let root = case.root();
    let t = case.commit("T", &[&root], &[("f", W::Text("base2\nSEP\na\nm\n"))])?;
    let r = case.commit("R", &[&t], &[("f", W::Text("base2\nSEP\nm\np\n"))])?;
    let b = case.commit("B", &[&r], &[("f", W::Text("b2\nSEP\np\nm\n"))])?;
    let c = case.commit_where("C", &[&r], &[("f", W::Text("c2\nSEP\nm\n"))], after(&[&b]))?;
    let g = case.commit_where(
        "G",
        &[&t],
        &[("f", W::Text("base2\nSEP\na\nm\np\n"))],
        after(&[&c]),
    )?;
    Ok(FindingA { case, t, b, c, g })
}

const FB: usize = 21;
const FC: usize = 22;
const FG: usize = 23;

/// The conflict above `SEP`, which every first base shows.
fn finding_a_h2() -> ConflictRegion {
    region(
        &["base2\n"],
        vec![
            side("b2\n", &[(0..2, &[FB]), (2..3, &[])], &[]),
            side("c2\n", &[(0..2, &[FC]), (2..3, &[])], &[]),
        ],
    )
}

/// The answer for the merge of B, C and G: with T first only H2, with R first
/// H2 and H1, where G's `p`, C's deletion of `p` and B's move of `m` show.
fn finding_a_answer() -> PathContributions {
    texts(
        false,
        vec![
            split(
                RegionContent::Text("base2\nSEP\na\nm\n".into()),
                vec![finding_a_h2()],
            ),
            split(
                RegionContent::Text("base2\nSEP\nm\np\n".into()),
                vec![
                    finding_a_h2(),
                    region(
                        &["a\nm\n", "m\np\n"],
                        vec![
                            side("a\nm\np\n", &[(0..4, &[]), (4..6, &[FG])], &[]),
                            side("m\n", &[(0..2, &[])], &[(2, &[FC])]),
                            side("p\nm\n", &[(0..2, &[]), (2..4, &[FB])], &[(0, &[FB])]),
                        ],
                    ),
                ],
            ),
        ],
    )
}

/// The first split of `found`, a text conflict: the one with the smallest
/// base first.
fn first_split(found: &PathContributions) -> &Split {
    let PathContributions::Text { splits, .. } = found else {
        panic!("expected a text conflict, got {found:?}");
    };
    &splits[0]
}

/// B advances in place to a commit that changes only H1, the hunk below
/// `SEP` that jj shows where R is the first base and that the split with T
/// first resolves. The old and the new merge differ there, so their answers
/// differ, once where H1 stays a conflict and once where it resolves, though
/// their splits with T first are equal.
#[test]
fn a_change_in_a_hunk_only_one_first_base_shows_changes_the_answer() -> TestResult {
    let mut equal = vec![];
    for advanced in ["b2\nSEP\np\nv\nm\n", "b2\nSEP\nq\nm\n"] {
        let FindingA {
            mut case,
            t,
            b,
            c,
            g,
        } = finding_a()?;
        let b2 = case.commit_where("B2", &[&b], &[("f", W::Text(advanced))], before(&[&c]))?;
        let old = case.at(&[(&b, FB), (&c, FC), (&g, FG)], &[(&b2, FB)], &[&t], "f")?;
        let new = case.at(&[(&b2, FB), (&c, FC), (&g, FG)], &[(&b, FB)], &[&t], "f")?;
        assert_eq!(old, finding_a_answer());
        assert_eq!(
            first_split(&old),
            first_split(&new),
            "B advanced to {advanced:?}"
        );
        if old == new {
            equal.push(advanced);
        }
    }
    assert_eq!(
        equal,
        Vec::<&str>::new(),
        "B advanced to these, the answers are equal"
    );
    Ok(())
}

/// C advances in place to a commit that adds `p` back below `SEP`: H1 gains
/// a side, while the text below `SEP` with T first is `p m` before and after,
/// so the splits with T first are equal and the answers are not.
#[test]
fn a_side_a_hunk_gains_under_one_first_base_changes_the_answer() -> TestResult {
    let FindingA {
        mut case,
        t,
        b,
        c,
        g,
    } = finding_a()?;
    let (b_id, g_id) = (b.id().clone(), g.id().clone());
    let c2 = case.commit_where(
        "C2",
        &[&c],
        &[("f", W::Text("c2\nSEP\np\nm\n"))],
        move |id| b_id < *id && *id < g_id,
    )?;
    let old = case.at(&[(&b, FB), (&c, FC), (&g, FG)], &[(&c2, FC)], &[&t], "f")?;
    let new = case.at(&[(&b, FB), (&c2, FC), (&g, FG)], &[(&c, FC)], &[&t], "f")?;
    assert_eq!(old, finding_a_answer());
    assert_eq!(first_split(&old), first_split(&new));
    assert_ne!(old, new);
    Ok(())
}

/// The control: dropping G leaves the merge of B and C, whose one base is R,
/// so the answers differ.
#[test]
fn dropping_a_member_of_finding_a_changes_the_answer() -> TestResult {
    let FindingA { case, t, b, c, g } = finding_a()?;
    let old = case.at(&[(&b, FB), (&c, FC), (&g, FG)], &[], &[&t], "f")?;
    let new = case.at(&[(&b, FB), (&c, FC)], &[(&g, FG)], &[&t], "f")?;
    assert_eq!(old, finding_a_answer());
    let h1 = region(
        &["m\np\n"],
        vec![
            side("m\n", &[(0..2, &[])], &[(2, &[FC])]),
            side("p\nm\n", &[(0..2, &[]), (2..4, &[FB])], &[(0, &[FB])]),
        ],
    );
    assert_eq!(
        new,
        text(false, "base2\nSEP\nm\np\n", vec![finding_a_h2(), h1])
    );
    assert_ne!(old, new);
    Ok(())
}

/// A virtual base of `base`, written as jj writes one for a merge whose sides
/// do not resolve, with `label` the label of its first side.
fn virtual_base_value(
    case: &Case,
    base: &Merge<Option<TreeValue>>,
    label: &str,
) -> TestResult<(TreeValue, Vec<u8>)> {
    let labels = ConflictLabels::from_vec(vec![label.into(), "O".into(), "B".into()]);
    let unlike = Merge::resolved(case.value("f", W::Text("unlike\n")));
    let value = jj_lib::virtual_base::virtual_merge_base(
        case.store(),
        repo_path("f"),
        base,
        &labels,
        &unlike,
        &unlike,
    )
    .block_on()?;
    let TreeValue::File { id, .. } = &value else {
        panic!("expected a file, got {value:?}");
    };
    let content = testutils::read_file(case.store(), repo_path("f"), id);
    assert!(virtual_base_terms(&content).is_some(), "a virtual base");
    Ok((value, content))
}

/// The answer at `f` for a commit that stores the conflict `terms` there.
fn stored_answer(
    case: &mut Case,
    terms: Merge<Option<TreeValue>>,
) -> TestResult<PathContributions> {
    const S: usize = 12;
    let root = case.root();
    let mut tree_ids = vec![];
    for term in terms {
        let mut builder = PaddedTreeBuilder::new(root.tree());
        builder.set_or_remove_merge(repo_path_buf("f"), Merge::resolved(term));
        let tree = builder.write_tree().block_on()?;
        tree_ids.push(tree.tree_ids().as_resolved().expect("one tree").clone());
    }
    let tree = MergedTree::new(
        case.store().clone(),
        Merge::from_vec(tree_ids),
        ConflictLabels::unlabeled(),
    );
    let stored = case
        .tx
        .repo_mut()
        .new_commit(vec![root.id().clone()], tree)
        .set_description("S")
        .write_unwrap();
    case.at(&[(&stored, S)], &[], &[], "f")
}

/// Two virtual bases of one merge whose labels differ, one whose bytes sort
/// before those of `other` and one whose bytes sort after them.
fn relabelled_pair(
    case: &Case,
    base: &Merge<Option<TreeValue>>,
    other: &[u8],
) -> TestResult<(TreeValue, TreeValue)> {
    let (mut below, mut above) = (None, None);
    for variant in 0..64 {
        let (value, content) = virtual_base_value(case, base, &format!("X variant {variant}"))?;
        if content.as_slice() < other {
            below.get_or_insert(value);
        } else {
            above.get_or_insert(value);
        }
        if let (Some(below), Some(above)) = (&below, &above) {
            return Ok((below.clone(), above.clone()));
        }
    }
    panic!("no label of 64 sorts on each side of the other virtual base");
}

/// A virtual base X of the merge `x − o + y`, under two labels whose bytes
/// sort before and after those of P, a virtual base of `p − o + q`.
struct Relabelled {
    case: Case,
    below: TreeValue,
    above: TreeValue,
    fixed: TreeValue,
}

fn relabelled() -> TestResult<Relabelled> {
    let case = Case::new();
    let [o, x, y, p, q] = [
        "w\nsep\no\n",
        "w\nsep\nx\n",
        "w\nsep\ny\n",
        "w\nsep\np\n",
        "w\nsep\nq\n",
    ]
    .map(|text| case.value("f", W::Text(text)));
    let (fixed, fixed_content) =
        virtual_base_value(&case, &Merge::from_vec(vec![p, o.clone(), q]), "P")?;
    let (below, above) = relabelled_pair(&case, &Merge::from_vec(vec![x, o, y]), &fixed_content)?;
    Ok(Relabelled {
        case,
        below,
        above,
        fixed,
    })
}

/// X and P are the two bases. A relabel of X moves its bytes before or after
/// P's, but not its identity, so the splits keep their order (the review of
/// <https://github.com/sjawhar/jj/pull/21> found them reversed).
#[test]
fn a_relabelled_virtual_base_keeps_the_order_of_the_splits() -> TestResult {
    let Relabelled {
        mut case,
        below,
        above,
        fixed,
    } = relabelled()?;
    let sides = ["side1\n", "side2\n", "side3\n"].map(|text| case.value("f", W::Text(text)));
    let two_bases = |x: &TreeValue| {
        Merge::from_removes_adds([Some(x.clone()), Some(fixed.clone())], sides.clone())
    };
    let first = stored_answer(&mut case, two_bases(&below))?;
    let second = stored_answer(&mut case, two_bases(&above))?;
    assert_eq!(first, second);
    Ok(())
}

/// A plain base and X and P. Read with the plain base first, equal
/// fragments of X and P cancel in a hunk; the one that survives must not
/// depend on X's label (the review of
/// <https://github.com/sjawhar/jj/pull/21> found it swapped).
#[test]
fn a_relabelled_virtual_base_keeps_the_base_that_survives_a_hunk() -> TestResult {
    let Relabelled {
        mut case,
        below,
        above,
        fixed,
    } = relabelled()?;
    let plain = case.value("f", W::Text("k\nsep\nplain\n"));
    let adds = [
        "w\nsep\ns1\n",
        "a\nsep\ns2\n",
        "b\nsep\ns3\n",
        "c\nsep\ns4\n",
    ]
    .map(|text| case.value("f", W::Text(text)));
    let three_bases = |x: &TreeValue| {
        Merge::from_removes_adds(
            [plain.clone(), Some(x.clone()), Some(fixed.clone())],
            adds.clone(),
        )
    };
    let first = stored_answer(&mut case, three_bases(&below))?;
    let second = stored_answer(&mut case, three_bases(&above))?;
    let plain_split = |found: &PathContributions| {
        let PathContributions::Text { splits, .. } = found else {
            panic!("expected a text conflict, got {found:?}");
        };
        splits
            .iter()
            .find(|split| split.first_base == Some(RegionContent::Text("k\nsep\nplain\n".into())))
            .cloned()
            .expect("a split with the plain base first")
    };
    assert_eq!(plain_split(&first), plain_split(&second));
    assert_eq!(first, second);
    Ok(())
}

#[test]
fn a_marker_base_label_is_not_a_conflict_boundary() -> TestResult {
    let mut case = Case::new();
    let names = Merge::from_vec(
        ["left", "base", "right"]
            .map(|t| case.value("f", W::Link(t)))
            .to_vec(),
    );
    let (before, serialized) = virtual_base_value(&case, &names, "X")?;
    let (after, _) = virtual_base_value(&case, &names, "Y")?;
    let serialized = std::str::from_utf8(&serialized)?;
    let payload = serialized
        .lines()
        .find(|line| line.starts_with("symlink:") && line.ends_with("@X"))
        .expect("labeled payload");
    let sides = [format!("a\n{payload}\nb\n"), format!("c\n{payload}\nd\n")].map(|text| {
        let id = case
            .store()
            .write_file(repo_path("f"), &mut text.as_bytes())
            .block_on()
            .unwrap();
        Some(TreeValue::File {
            id,
            executable: false,
            copy_id: CopyId::placeholder(),
        })
    });
    let read = |case: &mut Case, base| {
        stored_answer(case, Merge::from_removes_adds([Some(base)], sides.clone()))
    };
    assert_eq!(read(&mut case, before)?, read(&mut case, after)?);
    Ok(())
}

#[test]
fn a_quoted_virtual_base_label_does_not_resolve_a_region() -> TestResult {
    let mut case = Case::new();
    let terms = Merge::from_vec(
        [
            "x\nSEP\nbase-tail\n",
            "o\nSEP\nbase-tail\n",
            "y\nSEP\nbase-tail\n",
        ]
        .map(|text| case.value("f", W::Text(text)))
        .to_vec(),
    );
    let (before, bytes) = virtual_base_value(&case, &terms, "X")?;
    let (after, _) = virtual_base_value(&case, &terms, "Y")?;
    let bytes = std::str::from_utf8(&bytes)?;
    let (block, tail) = bytes.split_once("SEP\n").expect("base has separator");
    assert_eq!(tail, "base-tail\n");
    let quoted = format!("{block}SEP\nleft-tail\n");
    let id = case
        .store()
        .write_file(repo_path("f"), &mut quoted.as_bytes())
        .block_on()?;
    let sides = [
        Some(TreeValue::File {
            id,
            executable: false,
            copy_id: CopyId::placeholder(),
        }),
        case.value("f", W::Text("other\nSEP\nright-tail\n")),
    ];
    let read = |case: &mut Case, base| {
        stored_answer(case, Merge::from_removes_adds([Some(base)], sides.clone()))
    };
    assert_eq!(read(&mut case, before)?, read(&mut case, after)?);
    Ok(())
}

/// Three tips of one criss-cross, P, Q and R, each a merge of A and B: their
/// merge holds two virtual bases that name the same terms and differ only in
/// their salt, because each later step of the fold writes the virtual base
/// again with a new salt. jj splits the conflict alike against both, so the
/// answer holds that split once.
#[test]
fn a_split_read_alike_under_two_salted_virtual_bases_is_one() -> TestResult {
    const Q: usize = 12;
    const R: usize = 13;
    let mut case = Case::new();
    let root = case.root();
    let o = case.commit("O", &[&root], &[("f", W::Text("o\n"))])?;
    let a = case.commit("A", &[&o], &[("f", W::Text("x\n"))])?;
    let b = case.commit("B", &[&o], &[("f", W::Text("y\n"))])?;
    let p = case.commit("P", &[&a, &b], &[("f", W::Text("p\n"))])?;
    let q = case.commit_where("Q", &[&a, &b], &[("f", W::Text("q\n"))], after(&[&p]))?;
    let r = case.commit_where("R", &[&a, &b], &[("f", W::Text("r\n"))], after(&[&q]))?;
    let found = case.contributions(&[(&p, P), (&q, Q), (&r, R)], &[], &[&o], &["f"])?;
    let terms = found.tree.path_value(repo_path("f")).block_on()?.simplify();
    let bases = terms
        .removes()
        .map(|term| {
            let Some(TreeValue::File { id, .. }) = term else {
                panic!("expected a file, got {term:?}");
            };
            testutils::read_file(case.store(), repo_path("f"), id)
        })
        .collect_vec();
    assert_eq!(bases.len(), 2);
    assert_ne!(bases[0], bases[1]);
    assert!(bases.iter().all(|base| virtual_base_terms(base).is_some()));
    let PathContributions::Text { splits, .. } = &found.paths[0].1 else {
        panic!("expected a text conflict, got {:?}", found.paths);
    };
    let [split] = &splits[..] else {
        panic!("expected one split, got {splits:?}");
    };
    assert!(matches!(
        split.first_base,
        Some(RegionContent::VirtualBase(_))
    ));
    Ok(())
}

/// Two virtual bases that name the same terms, `x − o + y` and `y − o + x`,
/// read alike, but their blocks hold the sides in another order, and jj
/// splits the conflict of `x`, `x y` and `x p` over them differently: one
/// region against one first, two against the other (the review of
/// <https://github.com/sjawhar/jj/pull/21> found the case). Both splits are
/// kept, under one `first_base`.
#[test]
fn two_splits_can_share_a_first_base() -> TestResult {
    let mut case = Case::new();
    let [o, x, y] = ["o\n", "x\n", "y\n"].map(|text| case.value("f", W::Text(text)));
    let (xy, _) = virtual_base_value(
        &case,
        &Merge::from_vec(vec![x.clone(), o.clone(), y.clone()]),
        "X",
    )?;
    let (yx, _) = virtual_base_value(&case, &Merge::from_vec(vec![y, o, x]), "Y")?;
    let sides = ["x\n", "x\ny\n", "x\np\n"].map(|text| case.value("f", W::Text(text)));
    let found = stored_answer(
        &mut case,
        Merge::from_removes_adds([Some(xy), Some(yx)], sides),
    )?;
    let PathContributions::Text { splits, .. } = &found else {
        panic!("expected a text conflict, got {found:?}");
    };
    let [one, other] = &splits[..] else {
        panic!("expected two splits, got {splits:?}");
    };
    assert_eq!(one.first_base, other.first_base);
    assert!(matches!(
        one.first_base,
        Some(RegionContent::VirtualBase(_))
    ));
    assert_eq!(
        [one.regions.len(), other.regions.len()]
            .into_iter()
            .sorted()
            .collect_vec(),
        vec![1, 2],
        "{splits:#?}"
    );
    Ok(())
}
