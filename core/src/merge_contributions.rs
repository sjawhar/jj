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
//! commits, read from the merge itself, one step at a time
//! ([`crate::commit::merge_commit_trees_with_contributions`]).
//!
//! The caller gives every commit it names a [`MemberToken`]. Every value at a
//! path carries origins: a set of tokens for its kind (absent, a regular file
//! with its executable bit, or, for anything else, the whole value), and, for
//! a file, a set of tokens for each byte and deletion points: at a byte
//! offset, entries that each name one deleted unit (a line, or a word token
//! inside a replaced line) with the tokens that deleted it there.
//!
//! - **Alignment.** One primitive maps a text `u` onto a text `w`: jj's line
//!   diff, then jj's word diff inside each block of lines that `w` replaces.
//!   A byte of `w` in a matching line or word aligns with the byte of `u` it
//!   equals; every other byte of `w` is new. A block of lines that `w`
//!   replaces by nothing is a deletion at that offset of `w`, one unit for
//!   each line, and a run of words that `w` replaces by nothing inside a
//!   replaced block is a deletion at its offset, one unit for each word token.
//!   Origins carried along an alignment keep what `u` held at each aligned
//!   byte, the deletion entries that `u` held at each offset whose
//!   neighboring bytes are aligned and adjacent in both texts, and those at
//!   the start and at the end of `u`, which stay at the start and at the end.
//! - **Entering.** Each commit Y is measured against its own base: jj's merge
//!   of the heads of Y's proper ancestors that the base commits, or a member
//!   commit that does not descend from Y, also hold. Y's value, aligned from
//!   that base, keeps what the base holds where it is aligned, and its new
//!   bytes and deletions take Y's tokens if Y is a member commit, else none.
//!   The base holds what its heads hold, by the same rule.
//! - **Steps.** At each step of the fold, `Ok = merge(Ok-1, Vk, Ck)`, the
//!   origins flow through the step's formal sum, the flattened terms of the
//!   three trees: the adds of `Ok-1` hold what the fold holds for their
//!   values, the adds of `Ck` their entering origins, and the adds of `Vk`
//!   nothing. Where an add cancels against an equal remove, its origins pass
//!   to the add of the change that remove starts, along their alignment.
//!   jj's own terms of the step take the origins of their values. Where jj
//!   resolves the path by merging contents, the resolved text takes, hunk by
//!   hunk of jj's own merge (and word hunk by word hunk where jj merged a hunk
//!   by word), the union of what the adds that hold the resolved text there
//!   hold.
//! - **Regions.** At the end, the final merge's terms are read once with
//!   each distinct base first, the other bases by their identity and the
//!   adds by their content. Diff alignment, equality and deletion counts
//!   ignore annotations in a virtual base. In each split, each hunk that
//!   does not resolve is a region, and the whole
//!   file is one region where none is left: its bases and sides are the texts
//!   that survive the hunk's own simplification, each side with the union of
//!   what every add with that text there holds, and with the deletions that
//!   the region's bases have it make counted where the deleted units overlap.
//!
//! Each resolved step checks jj's value against its terms: a value jj takes
//! as it is must be the one its terms resolve to; a file jj merges must be
//! the text rebuilt from jj's own hunks; a directory jj merges entry by entry
//! is only checked to come from terms that are all directories or absent and
//! to be a tree or absent, a guard on types that does not rebuild the
//! directory or check its tree id. A mismatch is an error
//! ([`ContributionError`]), never a partial answer. The regions read jj's own
//! hunks of the final terms, which tile each term by construction: the
//! partition check there only refuses a range out of order or outside its
//! term before the term is sliced.

use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::hash::Hash;
use std::iter::zip;
use std::ops::Range;
use std::sync::Arc;

use bstr::BStr;
use bstr::BString;
use futures::future::try_join_all;
use futures::try_join;
use itertools::Itertools as _;
use thiserror::Error;

use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::backend::CommitId;
use crate::backend::FileId;
use crate::backend::MergedTreeValue;
use crate::backend::MergedTreeValueExt as _;
use crate::backend::TreeValue;
use crate::commit::Commit;
use crate::commit::merge_commit_trees;
use crate::diff::CompareBytesExactly;
use crate::diff::ContentDiff;
use crate::diff::DiffHunkKind;
use crate::diff::find_line_ranges;
use crate::diff::find_word_ranges;
use crate::files;
use crate::files::MergeOptions;
use crate::files::RangedMergeHunk;
use crate::index::Index;
use crate::merge::Merge;
use crate::merge::SameChange;
use crate::merged_tree::MergedTree;
use crate::object_id::ObjectId as _;
use crate::repo_path::RepoPath;
use crate::repo_path::RepoPathBuf;
use crate::store::Store;
use crate::virtual_base;
use crate::virtual_base::VirtualBasePart;
use crate::virtual_base::VirtualBaseParts;

/// The member a commit belongs to, as the caller names it: the commits of one
/// member, such as two tips of one branch, contribute as one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemberToken(pub usize);

/// A merge of commits, with what each member contributes at the paths asked
/// for.
#[derive(Clone, Debug)]
pub struct MergeContributions {
    /// The merge, as [`crate::commit::merge_commit_trees`] gives it.
    pub tree: MergedTree,
    /// One answer for each path asked for, in the order asked.
    pub paths: Vec<(RepoPathBuf, PathContributions)>,
}

/// What the members contribute at a path of a merge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathContributions {
    /// The merge resolves the path.
    Resolved,
    /// An ancestor of the path is a conflict between a directory and something
    /// else, which decides everything below it: the merge holds no value of
    /// its own at the path, so the conflict at the ancestor is the one to read.
    InsideConflict(RepoPathBuf),
    /// The path is a conflict of regular files whose contents jj merges as
    /// text: the executable bit that jj resolves for it, and one reading of
    /// the conflict for each base it can be split by.
    Text {
        /// The executable bit jj resolves for the file.
        executable: bool,
        /// One split for each distinct base of the conflict, sorted by their
        /// first bases' identities (texts by their bytes, before virtual
        /// bases by their reading) and then by their regions, so that the
        /// same terms give the same list (see [`Split`]); one split with no
        /// base where the conflict's file terms keep none. Never empty.
        splits: Vec<Split>,
    },
    /// The path is a conflict whose values jj does not merge as text: one
    /// region of whole values.
    Whole(ConflictRegion),
}

/// A region of a conflict: its distinct bases and sides, each sorted (texts by
/// their bytes, values by kind, id, executable bit and copy id).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictRegion {
    /// The distinct contents of the removes that survive the region's own
    /// simplification, sorted.
    pub bases: Vec<RegionContent>,
    /// The distinct contents of the adds that survive the region's own
    /// simplification, sorted.
    pub sides: Vec<RegionSide>,
}

/// The content of a base or a side of a region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionContent {
    /// The text of a region of a text conflict.
    Text(BString),
    /// A whole value.
    Value(Option<TreeValue>),
    /// A virtual merge base, read without its labels, salt and hashes.
    VirtualBase(CanonicalVirtualBase),
}

/// A virtual merge base, VB or M ([`crate::virtual_base`]), read without what
/// a reword of a merge base or a reorder of the merge bases' ids changes: the
/// labels of its terms, the salt and hashes of its marker lines, and the
/// order of its terms. Values sort by kind (absent, file, symlink, tree,
/// submodule), then by id, executable bit and copy id.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalVirtualBase {
    /// The adds of V that it names, sorted.
    pub adds: Vec<Option<TreeValue>>,
    /// The removes of V that it names, sorted.
    pub removes: Vec<Option<TreeValue>>,
    /// For VB, in file order, its text outside its blocks and its blocks;
    /// empty for M, whose blocks only name V's terms.
    pub spans: Vec<VirtualBaseSpan>,
}

/// A span of VB.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum VirtualBaseSpan {
    /// Text outside the blocks, as it is.
    Text(BString),
    /// A block: each side of V's text there, with the add of V it stands for,
    /// sorted by that add.
    Block(Vec<(Option<TreeValue>, BString)>),
}

/// A side of a region, with what the members contributed to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionSide {
    /// The side's text or value.
    pub content: RegionContent,
    /// The members credited with the side's kind: absent, a regular file with
    /// its executable bit, or the whole value. Reported for the sides of a
    /// whole-value region; empty for the sides of a text region.
    pub kind: Vec<MemberToken>,
    /// The members credited with each byte of the side's text, as runs that
    /// cover the text; none for a value that is not a file.
    pub bytes: Vec<(Range<usize>, Vec<MemberToken>)>,
    /// The members credited, at an offset of the side's text, with deleting
    /// there text of the region's bases, where they deleted it; only offsets
    /// with members are listed.
    pub deletions: Vec<(usize, Vec<MemberToken>)>,
}

/// The contribution fold read jj's merge in a way that does not rebuild it:
/// it does not explain jj's merge, so it gives no answer.
#[derive(Debug, Error)]
#[error("The contribution fold does not explain jj's merge of {commits} at {path}: {mismatch}")]
pub struct ContributionError {
    commits: String,
    path: String,
    mismatch: Mismatch,
}

/// How the contribution fold's reading of jj's merge differs from it.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
enum Mismatch {
    #[error("the text rebuilt from jj's hunks differs from the text jj resolved")]
    ResolvedText,
    #[error("jj resolved the path, but a hunk of its merge does not resolve")]
    UnresolvedHunk,
    #[error("jj resolved the path to a value its terms do not merge to")]
    ResolvedValue,
    #[error("the hunks of jj's merge do not rebuild a term of it")]
    Partition,
}

/// The call that a contribution fold answers, which its errors name.
pub(crate) struct Call<'a> {
    commits: &'a [CommitId],
}

impl<'a> Call<'a> {
    pub(crate) fn new(commits: &'a [CommitId]) -> Self {
        Self { commits }
    }

    fn error(&self, path: &RepoPath, mismatch: Mismatch) -> BackendError {
        BackendError::Other(Box::new(ContributionError {
            commits: self.commits.iter().map(|id| id.hex()).join(", "),
            path: path.as_internal_file_string().to_owned(),
            mismatch,
        }))
    }

    /// The error for a step of the fold that is not the next step of the
    /// list of commits it merges.
    pub(crate) fn out_of_order(&self) -> BackendError {
        BackendError::Other(
            format!(
                "The contribution fold of {} took a step out of the commits' order",
                self.commits.iter().map(|id| id.hex()).join(", ")
            )
            .into(),
        )
    }
}

type Tokens = BTreeSet<MemberToken>;

/// Runs of a value over bytes: each run's end offset and value, covering the
/// bytes from 0, with adjacent runs of different values.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Runs<T>(Vec<(usize, T)>);

impl<T: Clone + Eq> Runs<T> {
    fn new() -> Self {
        Self(vec![])
    }

    fn uniform(len: usize, value: T) -> Self {
        let mut runs = Self::new();
        runs.push(len, value);
        runs
    }

    fn len(&self) -> usize {
        self.0.last().map_or(0, |(end, _)| *end)
    }

    fn push(&mut self, len: usize, value: T) {
        if len == 0 {
            return;
        }
        let end = self.len() + len;
        match self.0.last_mut() {
            Some((last_end, last)) if *last == value => *last_end = end,
            _ => self.0.push((end, value)),
        }
    }

    fn iter(&self) -> impl Iterator<Item = (Range<usize>, &T)> {
        let mut start = 0;
        self.0.iter().map(move |(end, value)| {
            let range = start..*end;
            start = *end;
            (range, value)
        })
    }

    fn slice(&self, range: Range<usize>) -> Self {
        let mut sliced = Self::new();
        // The first run that ends after the range starts, and where it starts.
        let first = self.0.partition_point(|(end, _)| *end <= range.start);
        let mut start = first.checked_sub(1).map_or(0, |before| self.0[before].0);
        for (end, value) in &self.0[first..] {
            if start >= range.end {
                break;
            }
            let (from, to) = (start.max(range.start), (*end).min(range.end));
            if from < to {
                sliced.push(to - from, value.clone());
            }
            start = *end;
        }
        sliced
    }

    fn append(&mut self, other: &Self) {
        for (run, value) in other.iter() {
            self.push(run.len(), value.clone());
        }
    }

    fn map<R: Clone + Eq>(&self, f: impl Fn(&T) -> R) -> Runs<R> {
        let mut mapped = Runs::new();
        for (run, value) in self.iter() {
            mapped.push(run.len(), f(value));
        }
        mapped
    }

    /// The runs of `f` of the values of `self` and `other`, byte by byte;
    /// both cover the same bytes.
    fn zip_with<U: Clone + Eq, R: Clone + Eq>(
        &self,
        other: &Runs<U>,
        f: impl Fn(&T, &U) -> R,
    ) -> Runs<R> {
        debug_assert_eq!(self.len(), other.len());
        let mut zipped = Runs::new();
        let (mut i, mut j, mut start) = (0, 0, 0);
        while let (Some((end_a, a)), Some((end_b, b))) = (self.0.get(i), other.0.get(j)) {
            let end = (*end_a).min(*end_b);
            zipped.push(end - start, f(a, b));
            start = end;
            if *end_a == end {
                i += 1;
            }
            if *end_b == end {
                j += 1;
            }
        }
        zipped
    }
}

/// The deletion entries at an offset: each deleted unit's text, with the
/// tokens that deleted it there.
type Deletions = BTreeMap<BString, Tokens>;

/// Adds the entries of `from` to the entries at `offset` of `points`.
fn add_deletions(points: &mut BTreeMap<usize, Deletions>, offset: usize, from: &Deletions) {
    if from.is_empty() {
        return;
    }
    let entries = points.entry(offset).or_default();
    for (unit, tokens) in from {
        entries.entry(unit.clone()).or_default().extend(tokens);
    }
}

/// The origins of a file's text: tokens for each byte, and deletion points.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TextOrigins {
    bytes: Runs<Tokens>,
    deletions: BTreeMap<usize, Deletions>,
}

impl TextOrigins {
    /// No origins, for a text of `len` bytes.
    fn new(len: usize) -> Self {
        Self {
            bytes: Runs::uniform(len, Tokens::new()),
            deletions: BTreeMap::new(),
        }
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }

    /// The origins of the bytes of `range`, with the deletion points at its
    /// edges.
    fn slice(&self, range: Range<usize>) -> Self {
        let deletions = self
            .deletions
            .range(range.start..=range.end)
            .map(|(offset, entries)| (offset - range.start, entries.clone()))
            .collect();
        Self {
            bytes: self.bytes.slice(range),
            deletions,
        }
    }

    /// Appends `other`; the offset where they join takes the entries of both.
    fn append(&mut self, other: &Self) {
        let offset = self.len();
        self.bytes.append(&other.bytes);
        for (point, entries) in &other.deletions {
            add_deletions(&mut self.deletions, point + offset, entries);
        }
    }

    /// The union, byte by byte and entry by entry, with the origins of the
    /// same text.
    fn union_with(&mut self, other: &Self) {
        self.bytes = self
            .bytes
            .zip_with(&other.bytes, |a, b| a.union(b).copied().collect());
        for (point, entries) in &other.deletions {
            add_deletions(&mut self.deletions, *point, entries);
        }
    }
}

/// The origins of a value: its kind's tokens, and, for a file, its text's.
/// No text origins stands for none at any byte.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Origins {
    kind: Tokens,
    text: Option<TextOrigins>,
}

impl Origins {
    fn union_with(&mut self, other: &Self) {
        self.kind.extend(&other.kind);
        match (&mut self.text, &other.text) {
            (Some(mine), Some(theirs)) => mine.union_with(theirs),
            (mine @ None, Some(theirs)) => *mine = Some(theirs.clone()),
            (_, None) => {}
        }
    }
}

/// The origins of the values at a path, by value.
pub(crate) type PathOrigins = HashMap<Option<TreeValue>, Origins>;

/// Adds `origins` to what `key` holds, and says whether that grew.
fn add_origins<K: Eq + Hash>(map: &mut HashMap<K, Origins>, key: K, origins: &Origins) -> bool {
    let held = map.entry(key).or_default();
    let before = held.clone();
    held.union_with(origins);
    *held != before
}

/// The kind of a value, for its type slot: absent, a regular file with its
/// executable bit, or any other value as a whole.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Absent,
    File { executable: bool },
    Other(TreeValue),
}

fn kind_of(value: Option<&TreeValue>) -> Kind {
    match value {
        None => Kind::Absent,
        Some(TreeValue::File { executable, .. }) => Kind::File {
            executable: *executable,
        },
        Some(other) => Kind::Other(other.clone()),
    }
}

/// The contents of the files at one path, read once each.
#[derive(Default)]
struct Texts(HashMap<FileId, Arc<Vec<u8>>>);

impl Texts {
    async fn load<'a>(
        &mut self,
        store: &Store,
        path: &RepoPath,
        values: impl IntoIterator<Item = &'a Option<TreeValue>>,
    ) -> BackendResult<()> {
        for value in values {
            if let Some(TreeValue::File { id, .. }) = value
                && !self.0.contains_key(id)
            {
                let content = store.read_file_content(path, id).await?;
                self.0.insert(id.clone(), content);
            }
        }
        Ok(())
    }

    /// The content of `value` if it is a file; its content was loaded.
    fn of(&self, value: Option<&TreeValue>) -> Option<&[u8]> {
        match value {
            Some(TreeValue::File { id, .. }) => Some(self.id(id)),
            _ => None,
        }
    }

    /// The content of the file `id`, which was loaded.
    fn id(&self, id: &FileId) -> &[u8] {
        &self.0[id]
    }
}

fn shift(range: Range<usize>, by: usize) -> Range<usize> {
    range.start + by..range.end + by
}

/// The word tokens of `text` as jj's word diff splits it: words, and each
/// other byte on its own.
fn word_tokens(text: &[u8]) -> Vec<Range<usize>> {
    let mut tokens = vec![];
    let mut position = 0;
    for word in find_word_ranges(text) {
        tokens.extend((position..word.start).map(|byte| byte..byte + 1));
        position = word.end;
        tokens.push(word);
    }
    tokens.extend((position..text.len()).map(|byte| byte..byte + 1));
    tokens
}

/// How a text `w` takes its bytes from a text `u` (see the module's
/// documentation).
struct Alignment {
    /// Runs of `w`'s bytes, in order and covering `w`: each with the offset
    /// of `u` it is aligned with, or none for new bytes.
    pieces: Vec<(Range<usize>, Option<usize>)>,
    /// The deletions in `w`: the offset of each, and the range in `u` of the
    /// unit it deletes, one for each unit; none in an alignment that only
    /// carries origins ([`carrying`]).
    deletions: Vec<(usize, Range<usize>)>,
    u_len: usize,
    w_len: usize,
}

fn align(u: &[u8], w: &[u8]) -> Alignment {
    align_units(u, w, true)
}

/// The alignment of `u` onto `w` that only carries origins: without the
/// deleted units, which carrying never reads, so that what cancellation keeps
/// for each change holds no list of them.
fn carrying(u: &[u8], w: &[u8]) -> Alignment {
    align_units(u, w, false)
}

/// The alignment of `u` onto `w`, with its deleted units where `units` is set.
fn align_units(u: &[u8], w: &[u8], units: bool) -> Alignment {
    let mut alignment = Alignment {
        pieces: vec![],
        deletions: vec![],
        u_len: u.len(),
        w_len: w.len(),
    };
    let lines = ContentDiff::by_line([u, w]);
    for hunk in lines.hunk_ranges() {
        let (in_u, in_w) = (hunk.ranges[0].clone(), hunk.ranges[1].clone());
        match hunk.kind {
            DiffHunkKind::Matching => alignment.piece(in_w, Some(in_u.start)),
            DiffHunkKind::Different if in_w.is_empty() => {
                if units {
                    for line in find_line_ranges(&u[in_u.clone()]) {
                        alignment
                            .deletions
                            .push((in_w.start, shift(line, in_u.start)));
                    }
                }
            }
            DiffHunkKind::Different if in_u.is_empty() => alignment.piece(in_w, None),
            DiffHunkKind::Different => {
                let words = ContentDiff::by_word([&u[in_u.clone()], &w[in_w.clone()]]);
                for word in words.hunk_ranges() {
                    let word_u = shift(word.ranges[0].clone(), in_u.start);
                    let word_w = shift(word.ranges[1].clone(), in_w.start);
                    match word.kind {
                        DiffHunkKind::Matching => alignment.piece(word_w, Some(word_u.start)),
                        DiffHunkKind::Different if word_w.is_empty() => {
                            if units {
                                for token in word_tokens(&u[word_u.clone()]) {
                                    alignment
                                        .deletions
                                        .push((word_w.start, shift(token, word_u.start)));
                                }
                            }
                        }
                        DiffHunkKind::Different => alignment.piece(word_w, None),
                    }
                }
            }
        }
    }
    alignment
}

impl Alignment {
    /// Appends a run of `w`'s bytes, aligned from `u` at `from` or new, joined
    /// with the run before where the two follow each other in both texts.
    fn piece(&mut self, range: Range<usize>, from: Option<usize>) {
        if range.is_empty() {
            return;
        }
        if let Some((last, last_from)) = self.pieces.last_mut()
            && last.end == range.start
        {
            match (last_from, from) {
                (None, None) => {
                    last.end = range.end;
                    return;
                }
                (Some(last_from), Some(from)) if *last_from + last.len() == from => {
                    last.end = range.end;
                    return;
                }
                _ => {}
            }
        }
        self.pieces.push((range, from));
    }

    /// `w`'s bytes, each with what `u` held at the byte it is aligned with,
    /// or none where it is new.
    fn carry_bytes(&self, from: &Runs<Tokens>) -> Runs<Option<Tokens>> {
        let mut runs = Runs::new();
        for (range, start) in &self.pieces {
            match start {
                Some(start) => runs.append(
                    &from
                        .slice(*start..*start + range.len())
                        .map(|tokens| Some(tokens.clone())),
                ),
                None => runs.push(range.len(), None),
            }
        }
        runs
    }

    /// The deletion entries of `u` that the alignment carries to `w`: those
    /// at an offset inside a run of aligned bytes, which follow each other in
    /// both texts, and those at the start and at the end of `u`, which go to
    /// the start and to the end of `w`.
    fn carry_points(&self, from: &BTreeMap<usize, Deletions>) -> BTreeMap<usize, Deletions> {
        let mut carried = BTreeMap::new();
        if let Some(entries) = from.get(&0) {
            add_deletions(&mut carried, 0, entries);
        }
        // An empty `u`'s one offset is its end too; where `w` is empty as well,
        // both go to the same offset, once.
        if (self.u_len > 0 || self.w_len > 0)
            && let Some(entries) = from.get(&self.u_len)
        {
            add_deletions(&mut carried, self.w_len, entries);
        }
        for (in_w, u_start) in &self.pieces {
            let Some(u_start) = *u_start else { continue };
            for (offset, entries) in from.range(u_start + 1..u_start + in_w.len()) {
                add_deletions(&mut carried, in_w.start + offset - u_start, entries);
            }
        }
        carried
    }

    /// The origins of `u`'s text carried to `w`: none on new bytes.
    fn carry(&self, from: &TextOrigins) -> TextOrigins {
        TextOrigins {
            bytes: self
                .carry_bytes(&from.bytes)
                .map(|tokens| tokens.clone().unwrap_or_default()),
            deletions: self.carry_points(&from.deletions),
        }
    }
}

/// How origins pass from one value to another: the type slot where both are
/// of one kind, and the text's origins, along the two texts' alignment, where
/// both are files.
struct ValuePass {
    same_kind: bool,
    alignment: Option<Alignment>,
}

impl ValuePass {
    fn new(texts: &Texts, from: Option<&TreeValue>, to: Option<&TreeValue>) -> Self {
        Self {
            same_kind: kind_of(from) == kind_of(to),
            alignment: texts
                .of(from)
                .zip(texts.of(to))
                .map(|(u, w)| carrying(u, w)),
        }
    }

    /// What `origins`, the origins of the first value, pass to the second.
    fn pass(&self, origins: &Origins) -> Origins {
        Origins {
            kind: if self.same_kind {
                origins.kind.clone()
            } else {
                Tokens::new()
            },
            text: self
                .alignment
                .as_ref()
                .zip(origins.text.as_ref())
                .map(|(alignment, text)| alignment.carry(text)),
        }
    }
}

/// Rule 3, cancellation: in `terms`, adds and removes alternating, each remove
/// and the add after it are one change. Where an add of a value cancels
/// against an equal remove, the value's origins pass to the add of the change
/// of every remove of that value, until nothing grows: by `pass`, with what
/// `prepare` gives for the change's two values, once for each change. A value
/// passes its origins on again only after they grew.
fn transfer<K: Clone + Eq + Hash, P>(
    terms: &[K],
    origins: &mut HashMap<K, Origins>,
    prepare: impl Fn(&K, &K) -> P,
    pass: impl Fn(&P, &Origins) -> Origins,
) {
    let adds: HashSet<&K> = terms.iter().step_by(2).collect();
    // The changes from each value that an add of it cancels, by that value.
    let mut changes: HashMap<&K, Vec<(&K, OnceCell<P>)>> = HashMap::new();
    let mut seen = HashSet::new();
    for (remove, add) in terms.iter().skip(1).tuples() {
        if remove != add && adds.contains(remove) && seen.insert((remove, add)) {
            changes
                .entry(remove)
                .or_default()
                .push((add, OnceCell::new()));
        }
    }
    let mut queue: VecDeque<&K> = changes
        .keys()
        .copied()
        .filter(|value| origins.contains_key(*value))
        .collect();
    let mut queued: HashSet<&K> = queue.iter().copied().collect();
    while let Some(value) = queue.pop_front() {
        queued.remove(&value);
        let source = origins[value].clone();
        for &(add, ref prepared) in &changes[&value] {
            let passed = pass(prepared.get_or_init(|| prepare(value, add)), &source);
            if add_origins(origins, add.clone(), &passed)
                && changes.contains_key(add)
                && queued.insert(add)
            {
                queue.push_back(add);
            }
        }
    }
}

/// [`transfer`] at the value level.
fn transfer_values(terms: &MergedTreeValue, origins: &mut PathOrigins, texts: &Texts) {
    transfer(
        terms.as_slice(),
        origins,
        |from, to| ValuePass::new(texts, from.as_ref(), to.as_ref()),
        ValuePass::pass,
    );
}

/// [`transfer`] at the file-id level.
fn transfer_files(terms: &Merge<FileId>, origins: &mut HashMap<FileId, Origins>, texts: &Texts) {
    transfer(
        terms.as_slice(),
        origins,
        |from, to| carrying(texts.id(from), texts.id(to)),
        |alignment, held| Origins {
            kind: Tokens::new(),
            text: held.text.as_ref().map(|text| alignment.carry(text)),
        },
    );
}

/// The file ids, the resolved executable bit and the origins of each file id
/// of `terms`, already simplified, if jj merges their contents: every term is
/// a file whose executable bits and copy ids resolve (`tree_merge.rs`'s
/// `file_merge`). The origins of a file id are the union over the adds that
/// hold it.
fn file_merge(
    terms: &MergedTreeValue,
    origins: &PathOrigins,
) -> Option<(Merge<FileId>, bool, HashMap<FileId, Origins>)> {
    let ids = terms
        .try_map(|term| match term {
            Some(TreeValue::File { id, .. }) => Ok(id.clone()),
            _ => Err(()),
        })
        .ok()?;
    let executable = terms
        .map(|term| match term {
            Some(TreeValue::File { executable, .. }) => *executable,
            _ => false,
        })
        .resolve_trivial(SameChange::Accept)
        .copied()?;
    terms
        .map(|term| term.as_ref().and_then(TreeValue::copy_id))
        .resolve_trivial(SameChange::Accept)?;
    let mut by_id = HashMap::new();
    for (add, id) in zip(terms.adds(), ids.adds()) {
        if let Some(held) = origins.get(add) {
            let text = Origins {
                kind: Tokens::new(),
                text: held.text.clone(),
            };
            add_origins(&mut by_id, id.clone(), &text);
        }
    }
    Some((ids, executable, by_id))
}

/// The origins of each add of `terms`' text, from `origins` by file id, or
/// none.
fn add_texts<'a>(
    terms: &Merge<FileId>,
    origins: &'a HashMap<FileId, Origins>,
) -> Vec<Option<&'a TextOrigins>> {
    terms
        .adds()
        .map(|id| origins.get(id).and_then(|held| held.text.as_ref()))
        .collect()
}

/// The origins of the bytes of `range` of an add's text, with `held` its
/// origins if any.
fn slice_of(held: Option<&TextOrigins>, range: Range<usize>) -> TextOrigins {
    match held {
        Some(held) => held.slice(range),
        None => TextOrigins::new(range.len()),
    }
}

/// The union of `parts`, the origins of one text of `len` bytes.
fn union_of(len: usize, parts: impl IntoIterator<Item = TextOrigins>) -> TextOrigins {
    let mut union = TextOrigins::new(len);
    for part in parts {
        union.union_with(&part);
    }
    union
}

/// Checks that the hunks of jj's merge of `contents` rebuild each of its
/// terms: each hunk has a range for each term, and each term's ranges, each
/// inside it and in order, follow each other from its start to its end.
fn check_partition(contents: &Merge<&[u8]>, hunks: &[RangedMergeHunk]) -> Result<(), Mismatch> {
    let num_terms = contents.as_slice().len();
    if hunks
        .iter()
        .any(|hunk| hunk.ranges.as_slice().len() != num_terms)
    {
        return Err(Mismatch::Partition);
    }
    for (term, content) in contents.iter().enumerate() {
        let mut end = 0;
        for hunk in hunks {
            let range = &hunk.ranges.as_slice()[term];
            if range.start != end || range.end < range.start || range.end > content.len() {
                return Err(Mismatch::Partition);
            }
            end = range.end;
        }
        if end != content.len() {
            return Err(Mismatch::Partition);
        }
    }
    Ok(())
}

/// Checks that the text rebuilt from jj's hunks is the text jj resolved.
fn check_rebuilt(rebuilt: &[u8], resolved: &[u8]) -> Result<(), Mismatch> {
    if rebuilt == resolved {
        Ok(())
    } else {
        Err(Mismatch::ResolvedText)
    }
}

/// The text and the origins of the hunk `texts` that jj merges word by word:
/// each word hunk of jj's word diff of its removes then its adds takes the
/// union of what each add whose text there is the merged word's holds.
fn project_words(
    texts: &Merge<&[u8]>,
    adds: &[TextOrigins],
    same_change: SameChange,
) -> Result<(BString, TextOrigins), Mismatch> {
    let num_removes = texts.removes().len();
    let diff = ContentDiff::by_word(texts.removes().chain(texts.adds()).copied());
    let mut text = BString::default();
    let mut origins = TextOrigins::new(0);
    for (hunk, ranges) in zip(diff.hunks(), diff.hunk_ranges()) {
        let words = Merge::from_removes_adds(
            hunk.contents[..num_removes].iter().copied(),
            hunk.contents[num_removes..].iter().copied(),
        );
        let word: &BStr = match hunk.kind {
            DiffHunkKind::Matching => hunk.contents[0],
            DiffHunkKind::Different => words
                .resolve_trivial(same_change)
                .copied()
                .ok_or(Mismatch::UnresolvedHunk)?,
        };
        let holders = words
            .adds()
            .enumerate()
            .filter(|(_, add)| **add == word)
            .map(|(index, _)| adds[index].slice(ranges.ranges[num_removes + index].clone()));
        origins.append(&union_of(word.len(), holders));
        text.extend_from_slice(word);
    }
    Ok((text, origins))
}

/// The resolved text of jj's merge of `contents` and its origins, rule 4:
/// each hunk that resolves by line to a text takes, byte by byte and offset
/// by offset, the union of what each add whose text there is that text
/// holds; a hunk that jj resolves by word is projected through its word
/// hunks.
fn project_resolved(
    contents: &Merge<&[u8]>,
    adds: &[Option<&TextOrigins>],
    hunks: &[RangedMergeHunk],
    options: &MergeOptions,
) -> Result<(BString, TextOrigins), Mismatch> {
    let mut rebuilt = BString::default();
    let mut projected = TextOrigins::new(0);
    for hunk in hunks {
        let resolved = hunk.resolved.as_ref().ok_or(Mismatch::UnresolvedHunk)?;
        let texts = Merge::from_vec(
            zip(contents.iter(), hunk.ranges.iter())
                .map(|(content, range)| &content[range.clone()])
                .collect_vec(),
        );
        let add_slices = zip(adds, hunk.ranges.adds())
            .map(|(held, range)| slice_of(*held, range.clone()))
            .collect_vec();
        let by_line = if hunk.matching {
            Some(*texts.first())
        } else {
            texts.resolve_trivial(options.same_change).copied()
        };
        let segment = match by_line {
            Some(text) if text == resolved.as_slice() => union_of(
                text.len(),
                zip(texts.adds(), &add_slices)
                    .filter(|(add, _)| **add == text)
                    .map(|(_, held)| held.clone()),
            ),
            _ => {
                let (text, segment) = project_words(&texts, &add_slices, options.same_change)?;
                check_rebuilt(&text, resolved)?;
                segment
            }
        };
        rebuilt.extend_from_slice(resolved);
        projected.append(&segment);
    }
    Ok((rebuilt, projected))
}

/// The origins of `resolved`, the value jj resolves the step's terms `terms`
/// to at a path, where `origins` holds what each value of the step's formal
/// sum holds (rule 4).
fn resolved_origins(
    options: &MergeOptions,
    terms: &MergedTreeValue,
    resolved: Option<&TreeValue>,
    mut origins: PathOrigins,
    texts: &Texts,
) -> Result<Origins, Mismatch> {
    transfer_values(terms, &mut origins, texts);
    let simplified = terms.simplify();
    let kind = kind_of(resolved);
    let kind_slot: Tokens = simplified
        .adds()
        .filter(|add| kind_of(add.as_ref()) == kind)
        .filter_map(|add| origins.get(add))
        .flat_map(|held| held.kind.iter().copied())
        .collect();
    if let Some(trivial) = terms.resolve_trivial(options.same_change) {
        if trivial.as_ref() != resolved {
            return Err(Mismatch::ResolvedValue);
        }
        return Ok(Origins {
            kind: kind_slot,
            text: origins.get(trivial).and_then(|held| held.text.clone()),
        });
    }
    let all_files = simplified
        .iter()
        .all(|term| matches!(term, Some(TreeValue::File { .. })));
    if !all_files {
        // A directory that jj merged entry by entry, which it does only where
        // every term is a directory or absent: a value no term holds, a tree,
        // or nothing where every entry of it went away. Only its type is
        // checked; the directory is not rebuilt.
        let all_trees = simplified
            .iter()
            .all(|term| matches!(term, None | Some(TreeValue::Tree(_))));
        if !all_trees || !matches!(resolved, None | Some(TreeValue::Tree(_))) {
            return Err(Mismatch::ResolvedValue);
        }
        return Ok(Origins {
            kind: kind_slot,
            text: None,
        });
    }
    let (ids, _, mut by_id) = file_merge(&simplified, &origins).ok_or(Mismatch::ResolvedValue)?;
    let Some(TreeValue::File {
        id: resolved_id, ..
    }) = resolved
    else {
        return Err(Mismatch::ResolvedValue);
    };
    transfer_files(&ids, &mut by_id, texts);
    if let Some(id) = ids.resolve_trivial(options.same_change) {
        if id != resolved_id {
            return Err(Mismatch::ResolvedValue);
        }
        return Ok(Origins {
            kind: kind_slot,
            text: by_id.get(id).and_then(|held| held.text.clone()),
        });
    }
    let ids = ids.simplify();
    let contents = ids.map(|id| texts.id(id));
    let hunks = files::split_ranged_hunks(&contents, options);
    check_partition(&contents, &hunks)?;
    let (rebuilt, text) = project_resolved(&contents, &add_texts(&ids, &by_id), &hunks, options)?;
    check_rebuilt(&rebuilt, texts.id(resolved_id))?;
    Ok(Origins {
        kind: kind_slot,
        text: Some(text),
    })
}

/// The role of a term of a step's formal sum.
#[derive(Clone, Copy)]
enum Role {
    /// A term of the merge of the commits before.
    Merged,
    /// A term of V.
    Base,
    /// A term of the commit merged in.
    Next,
}

/// The trees a step of the fold reads: `merged`, the merge of the commits so
/// far; `base`, V; `next`, the commit merged in; and jj's merge of them,
/// `unresolved` before jj resolves it and `resolved` after.
pub(crate) struct StepTrees<'a> {
    pub(crate) merged: &'a MergedTree,
    pub(crate) base: &'a MergedTree,
    pub(crate) next: &'a MergedTree,
    pub(crate) unresolved: &'a MergedTree,
    pub(crate) resolved: &'a MergedTree,
}

/// What the fold holds at each of `paths` after a step, from `held`, what it
/// held before, and `entering`, the origins of the commit merged in (rules 2
/// to 5).
pub(crate) async fn step(
    store: &Store,
    trees: &StepTrees<'_>,
    paths: &[RepoPathBuf],
    held: &[PathOrigins],
    entering: &[PathOrigins],
    call: &Call<'_>,
) -> BackendResult<Vec<PathOrigins>> {
    let mut next = Vec::with_capacity(paths.len());
    for ((path, held), entering) in zip(zip(paths, held), entering) {
        let (merged, base, next_terms, unresolved, resolved) = try_join!(
            trees.merged.term_values(path),
            trees.base.term_values(path),
            trees.next.term_values(path),
            trees.unresolved.term_values(path),
            trees.resolved.term_values(path),
        )?;
        let roles = Merge::from_vec(vec![
            merged.map(|_| Role::Merged),
            base.map(|_| Role::Base),
            next_terms.map(|_| Role::Next),
        ])
        .flatten();
        let formal = Merge::from_vec(vec![merged, base, next_terms]).flatten();
        let mut texts = Texts::default();
        texts
            .load(
                store,
                path,
                formal.iter().chain(&unresolved).chain(&resolved),
            )
            .await?;
        let mut origins = PathOrigins::new();
        for (value, role) in zip(formal.adds(), roles.adds()) {
            let source = match role {
                Role::Merged => held.get(value),
                Role::Next => entering.get(value),
                Role::Base => None,
            };
            if let Some(source) = source {
                add_origins(&mut origins, value.clone(), source);
            }
        }
        transfer_values(&formal, &mut origins, &texts);
        let after = if resolved.iter().all_equal() {
            let value = resolved.first().clone();
            let held = resolved_origins(
                store.merge_options(),
                &unresolved,
                value.as_ref(),
                origins,
                &texts,
            )
            .map_err(|mismatch| call.error(path, mismatch))?;
            PathOrigins::from([(value, held)])
        } else {
            resolved
                .adds()
                .unique()
                .filter_map(|value| Some((value.clone(), origins.get(value)?.clone())))
                .collect()
        };
        next.push(after);
    }
    Ok(next)
}

/// The origins of `value`, a value of a commit at a path, entering from its
/// own base, whose adds and their origins are `base_adds`; `own` are the
/// commit's tokens (rule 1).
fn enter(
    value: Option<&TreeValue>,
    base_adds: &[(&Option<TreeValue>, Option<&Origins>)],
    own: &Tokens,
    texts: &Texts,
) -> Origins {
    let kind = kind_of(value);
    let same_kind = base_adds
        .iter()
        .filter(|(add, _)| kind_of(add.as_ref()) == kind)
        .collect_vec();
    let kind_slot = if same_kind.is_empty() {
        own.clone()
    } else {
        same_kind
            .iter()
            .filter_map(|(_, held)| *held)
            .flat_map(|held| held.kind.iter().copied())
            .collect()
    };
    let text = texts.of(value).map(|w| {
        let files = base_adds
            .iter()
            .filter_map(|(add, held)| {
                Some((
                    texts.of(add.as_ref())?,
                    held.and_then(|held| held.text.as_ref()),
                ))
            })
            .collect_vec();
        // An add that holds no file deletes no text, so no deletion is new
        // against it.
        let every_add_a_file = files.len() == base_adds.len();
        let mut aligned: Option<Runs<Option<Tokens>>> = None;
        let mut deletions = BTreeMap::new();
        let mut new_deletions: Option<BTreeMap<usize, BTreeSet<BString>>> = None;
        for (u, held) in files {
            let alignment = align(u, w);
            let held = held.cloned().unwrap_or_else(|| TextOrigins::new(u.len()));
            let bytes = alignment.carry_bytes(&held.bytes);
            aligned = Some(match aligned {
                None => bytes,
                Some(before) => before.zip_with(&bytes, |a, b| match (a, b) {
                    (Some(a), Some(b)) => Some(a.union(b).copied().collect()),
                    (Some(tokens), None) | (None, Some(tokens)) => Some(tokens.clone()),
                    (None, None) => None,
                }),
            });
            for (offset, entries) in alignment.carry_points(&held.deletions) {
                add_deletions(&mut deletions, offset, &entries);
            }
            let mut here: BTreeMap<usize, BTreeSet<BString>> = BTreeMap::new();
            for (offset, unit) in &alignment.deletions {
                here.entry(*offset)
                    .or_default()
                    .insert(u[unit.clone()].into());
            }
            // A deletion is new only where it is a deletion against every add.
            new_deletions = Some(match new_deletions {
                None => here,
                Some(before) => before
                    .into_iter()
                    .filter_map(|(offset, mut units)| {
                        units.extend(here.get(&offset)?.iter().cloned());
                        Some((offset, units))
                    })
                    .collect(),
            });
        }
        let bytes = match aligned {
            Some(aligned) => aligned.map(|tokens| tokens.clone().unwrap_or_else(|| own.clone())),
            None => Runs::uniform(w.len(), own.clone()),
        };
        if !own.is_empty() && every_add_a_file {
            for (offset, units) in new_deletions.unwrap_or_default() {
                let entries = units.into_iter().map(|unit| (unit, own.clone())).collect();
                add_deletions(&mut deletions, offset, &entries);
            }
        }
        TextOrigins { bytes, deletions }
    });
    Origins {
        kind: kind_slot,
        text,
    }
}

/// The origins of the commits that rule 1 reaches, by commit and path.
struct Blame<'a> {
    store: &'a Arc<Store>,
    index: &'a dyn Index,
    /// The occurrence and reference commits, each with its tokens.
    members: HashMap<CommitId, Tokens>,
    bases: Vec<CommitId>,
    paths: &'a [RepoPathBuf],
    held: HashMap<CommitId, Vec<PathOrigins>>,
}

impl Blame<'_> {
    /// The heads of the commits that `id`'s own base merges, or none where
    /// `id` holds nothing: it is no member commit and descends from none.
    async fn own_base_heads(&self, id: &CommitId) -> BackendResult<Option<Vec<CommitId>>> {
        let index = self.index;
        let index_error = |err: crate::index::IndexError| BackendError::Other(err.into());
        if !self.members.contains_key(id) {
            let mut descends = false;
            for member in self.members.keys() {
                if index.is_ancestor(member, id).await.map_err(index_error)? {
                    descends = true;
                    break;
                }
            }
            if !descends {
                return Ok(None);
            }
        }
        let mut shared = self.bases.clone();
        for member in self.members.keys() {
            if !index.is_ancestor(id, member).await.map_err(index_error)? {
                shared.push(member.clone());
            }
        }
        let commit = self.store.get_commit_async(id).await?;
        let parents = commit.parent_ids();
        let mut heads = if shared.is_empty() || parents.is_empty() {
            vec![]
        } else {
            index
                .common_ancestors(parents, &shared)
                .await
                .map_err(index_error)?
        };
        heads.sort_unstable();
        heads.dedup();
        Ok(Some(heads))
    }

    /// The origins of `id` at each path, and of every commit they depend on.
    /// The heads of a commit's own base are its proper ancestors, so the walk
    /// follows ancestry down and ends.
    async fn origins(&mut self, id: &CommitId) -> BackendResult<Vec<PathOrigins>> {
        let mut stack = vec![id.clone()];
        let mut plans: HashMap<CommitId, Option<Vec<CommitId>>> = HashMap::new();
        while let Some(next) = stack.last().cloned() {
            if self.held.contains_key(&next) {
                stack.pop();
                continue;
            }
            let plan = match plans.get(&next) {
                Some(plan) => plan.clone(),
                None => {
                    let plan = self.own_base_heads(&next).await?;
                    plans.insert(next.clone(), plan.clone());
                    plan
                }
            };
            let held = match plan {
                None => vec![PathOrigins::new(); self.paths.len()],
                Some(heads) => {
                    let missing = heads
                        .iter()
                        .filter(|head| !self.held.contains_key(*head))
                        .cloned()
                        .collect_vec();
                    if !missing.is_empty() {
                        stack.extend(missing);
                        continue;
                    }
                    self.blame(&next, &heads).await?
                }
            };
            self.held.insert(next, held);
            stack.pop();
        }
        Ok(self.held[id].clone())
    }

    /// The origins of `id` at each path, against the merge of `heads`, whose
    /// origins are known.
    async fn blame(&self, id: &CommitId, heads: &[CommitId]) -> BackendResult<Vec<PathOrigins>> {
        let store = self.store;
        let commit = store.get_commit_async(id).await?;
        let head_commits: Vec<Commit> =
            try_join_all(heads.iter().map(|head| store.get_commit_async(head))).await?;
        let base = if head_commits.is_empty() {
            store.empty_merged_tree()
        } else {
            merge_commit_trees(store, self.index, &head_commits).await?
        };
        let own = self.members.get(id).cloned().unwrap_or_default();
        let mut held = Vec::with_capacity(self.paths.len());
        for (index, path) in self.paths.iter().enumerate() {
            let own_terms = commit.tree().term_values(path).await?.simplify();
            let base_terms = base.term_values(path).await?.simplify();
            let mut head_terms = Vec::with_capacity(heads.len());
            for head in &head_commits {
                head_terms.push(head.tree().term_values(path).await?.simplify());
            }
            let mut texts = Texts::default();
            texts
                .load(
                    store,
                    path,
                    own_terms
                        .iter()
                        .chain(&base_terms)
                        .chain(head_terms.iter().flatten()),
                )
                .await?;
            let mut base_origins = PathOrigins::new();
            for add in base_terms.adds().unique() {
                let mut origins = Origins::default();
                for (head, terms) in zip(heads, &head_terms) {
                    let head_held = &self.held[head][index];
                    for head_add in terms.adds().unique() {
                        if let Some(source) = head_held.get(head_add) {
                            let passed = ValuePass::new(&texts, head_add.as_ref(), add.as_ref())
                                .pass(source);
                            origins.union_with(&passed);
                        }
                    }
                }
                base_origins.insert(add.clone(), origins);
            }
            let base_adds = base_terms
                .adds()
                .unique()
                .map(|add| (add, base_origins.get(add)))
                .collect_vec();
            let origins = own_terms
                .adds()
                .unique()
                .map(|add| (add.clone(), enter(add.as_ref(), &base_adds, &own, &texts)))
                .collect();
            held.push(origins);
        }
        Ok(held)
    }
}

/// The entering origins of each of `commits` at each of `paths`, rule 1,
/// where `reference` names the other member commits and `bases` the history
/// no member contributed.
pub(crate) async fn entering_origins(
    store: &Arc<Store>,
    index: &dyn Index,
    commits: &[(Commit, MemberToken)],
    reference: &[(Commit, MemberToken)],
    bases: &[Commit],
    paths: &[RepoPathBuf],
) -> BackendResult<HashMap<CommitId, Vec<PathOrigins>>> {
    let mut members: HashMap<CommitId, Tokens> = HashMap::new();
    for (commit, token) in commits.iter().chain(reference) {
        members
            .entry(commit.id().clone())
            .or_default()
            .insert(*token);
    }
    let mut blame = Blame {
        store,
        index,
        members,
        bases: bases.iter().map(|commit| commit.id().clone()).collect(),
        paths,
        held: HashMap::new(),
    };
    let mut entering = HashMap::new();
    for (commit, _) in commits {
        let origins = blame.origins(commit.id()).await?;
        entering.insert(commit.id().clone(), origins);
    }
    Ok(entering)
}

/// Appends `bytes` to `key` with their length first.
fn push_bytes(key: &mut Vec<u8>, bytes: &[u8]) {
    key.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
    key.extend_from_slice(bytes);
}

/// The key that values sort by: kind (absent, file, symlink, tree,
/// submodule), then id, executable bit and copy id.
fn value_key(value: Option<&TreeValue>) -> Vec<u8> {
    let mut key = vec![];
    match value {
        None => key.push(0),
        Some(TreeValue::File {
            id,
            executable,
            copy_id,
        }) => {
            key.push(1);
            push_bytes(&mut key, id.as_bytes());
            key.push(u8::from(*executable));
            push_bytes(&mut key, copy_id.as_bytes());
        }
        Some(TreeValue::Symlink(id)) => {
            key.push(2);
            push_bytes(&mut key, id.as_bytes());
        }
        Some(TreeValue::Tree(id)) => {
            key.push(3);
            push_bytes(&mut key, id.as_bytes());
        }
        Some(TreeValue::GitSubmodule(id)) => {
            key.push(4);
            push_bytes(&mut key, id.as_bytes());
        }
    }
    key
}

impl RegionContent {
    /// The key that region contents sort by: texts by their bytes, before
    /// values, before virtual bases.
    fn sort_key(&self) -> Vec<u8> {
        let mut key = vec![];
        match self {
            Self::Text(text) => {
                key.push(0);
                key.extend_from_slice(text);
            }
            Self::Value(value) => {
                key.push(1);
                key.extend(value_key(value.as_ref()));
            }
            Self::VirtualBase(base) => {
                key.push(2);
                for value in base.adds.iter().chain(&base.removes) {
                    push_bytes(&mut key, &value_key(value.as_ref()));
                }
                for span in &base.spans {
                    match span {
                        VirtualBaseSpan::Text(text) => push_bytes(&mut key, text),
                        VirtualBaseSpan::Block(sides) => {
                            for (term, side) in sides {
                                push_bytes(&mut key, &value_key(term.as_ref()));
                                push_bytes(&mut key, side);
                            }
                        }
                    }
                }
            }
        }
        key
    }
}

/// The typed virtual base, without its labels, salt, hashes or term order.
fn canonical_virtual_base(parts: &VirtualBaseParts<'_>) -> CanonicalVirtualBase {
    let sorted = |values: Vec<Option<TreeValue>>| {
        values
            .into_iter()
            .sorted_by_cached_key(|value| value_key(value.as_ref()))
            .collect_vec()
    };
    let adds = sorted(parts.terms.adds().cloned().collect());
    let removes = sorted(parts.terms.removes().cloned().collect());
    let spans = if parts.marker_file {
        vec![]
    } else {
        parts
            .parts
            .iter()
            .map(|part| match part {
                VirtualBasePart::Text(text) => VirtualBaseSpan::Text((*text).into()),
                VirtualBasePart::Block(sides) => VirtualBaseSpan::Block(
                    zip(parts.terms.adds(), sides)
                        .map(|(term, side)| (term.clone(), BString::from(*side)))
                        .sorted_by_cached_key(|(term, side)| {
                            (value_key(term.as_ref()), side.clone())
                        })
                        .collect(),
                ),
            })
            .collect()
    };
    CanonicalVirtualBase {
        adds,
        removes,
        spans,
    }
}

/// Whether `unit`, a unit an add deleted, overlaps `deleted`, the text a base
/// of a region deletes at the same offset: aligned onto it, it shares a byte
/// that is not white space, or both are white space only and share a byte.
fn overlaps(unit: &[u8], deleted: &[u8]) -> bool {
    let white = |text: &[u8]| text.iter().all(u8::is_ascii_whitespace);
    let alignment = align(unit, deleted);
    let mut shared = alignment
        .pieces
        .iter()
        .filter(|(_, from)| from.is_some())
        .flat_map(|(range, _)| &deleted[range.clone()]);
    if white(unit) && white(deleted) {
        shared.next().is_some()
    } else {
        shared.any(|byte| !byte.is_ascii_whitespace())
    }
}

/// The deletion points of a side whose text is `text` and whose origins are
/// `origins`, against the texts `bases` of its region: at each offset where
/// a base, aligned onto the side, deletes units, the tokens of the entries
/// there whose unit overlaps what that base deletes there (rule 6).
fn counted_deletions(
    text: &[u8],
    origins: &TextOrigins,
    bases: &[&[u8]],
) -> Vec<(usize, Vec<MemberToken>)> {
    let mut counted: BTreeMap<usize, Tokens> = BTreeMap::new();
    for base in bases {
        let alignment = align(base, text);
        let deleted = alignment
            .deletions
            .iter()
            .into_group_map_by(|(offset, _)| *offset);
        for (offset, units) in deleted {
            let Some(entries) = origins.deletions.get(&offset) else {
                continue;
            };
            let deleted_text = units
                .iter()
                .flat_map(|(_, unit)| &base[unit.clone()])
                .copied()
                .collect_vec();
            for (unit, tokens) in entries {
                if overlaps(unit, &deleted_text) {
                    counted.entry(offset).or_default().extend(tokens);
                }
            }
        }
    }
    counted
        .into_iter()
        .filter(|(_, tokens)| !tokens.is_empty())
        .map(|(offset, tokens)| (offset, tokens.into_iter().collect()))
        .collect()
}

/// A side whose content is `content`, its text `text` (empty for a value that
/// is not a file), its text's origins `origins` if it is a file, and its type
/// slot `kind`.
fn region_side(
    content: RegionContent,
    text: &[u8],
    origins: Option<&TextOrigins>,
    bases: &[&[u8]],
    kind: &Tokens,
) -> RegionSide {
    let (bytes, deletions) = match origins {
        Some(origins) => (
            origins
                .bytes
                .iter()
                .map(|(range, tokens)| (range, tokens.iter().copied().collect()))
                .collect(),
            counted_deletions(text, origins, bases),
        ),
        None => (vec![], vec![]),
    };
    RegionSide {
        content,
        kind: kind.iter().copied().collect(),
        bytes,
        deletions,
    }
}

/// Sorts `contents` by [`RegionContent::sort_key`] and drops repeats.
fn sorted_distinct(contents: Vec<RegionContent>) -> Vec<RegionContent> {
    contents
        .into_iter()
        .sorted_by_cached_key(RegionContent::sort_key)
        .dedup()
        .collect()
}

/// One reading of a text conflict: the hunks of its terms with one base
/// first.
///
/// jj splits a conflict into hunks by diffing every other term against the
/// first base (`files::split_ranged_hunks`, over `ContentDiff`, which
/// intersects the unchanged ranges by their position in that base), so which
/// base comes first decides the split, and the order of the other terms does
/// not. A hunk that one base shows as a conflict can merge under another,
/// so the answer reads each distinct base first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    /// The base read first: its whole content, or its reading as a virtual
    /// base. None only where the conflict's file terms keep no base.
    /// This is metadata for reconstructing a split, not part of the
    /// conflict's identity: it includes text outside its unresolved regions.
    ///
    /// Two splits can read one `first_base`: two virtual bases that name the
    /// same terms but differ in their labels, salt or the order of their
    /// blocks' sides read alike, and jj can split the conflict differently
    /// against each. Compare the splits as a whole, never one per base.
    pub first_base: Option<RegionContent>,
    /// The regions of this split that do not merge, in file order; where the
    /// terms merge as text although jj keeps the path in conflict, the whole
    /// file is one region. The other terms are read in a canonical order: the
    /// other bases by their identity (texts by their bytes, before virtual
    /// bases by their reading), so that a relabelled virtual base never
    /// changes which of two equal fragments survives a hunk, and the sides by
    /// their content. Serialized virtual-base annotations do not anchor an
    /// alignment. The same terms then give the same regions whatever order
    /// the fold left them in. These regions can differ from the hunks jj
    /// materializes for [`MergeContributions::tree`], which use the stored
    /// terms in jj's own order: a reader writing at those hunks must make its
    /// own partition.
    pub regions: Vec<ConflictRegion>,
}

/// A base of a text conflict: its file, and its identity, its content or its
/// reading as a virtual base.
struct TextBase<'a> {
    id: &'a FileId,
    identity: RegionContent,
    /// The key the bases sort by: their identities, then their bytes.
    key: (Vec<u8>, &'a [u8]),
    annotations: Vec<Range<usize>>,
}

/// The key that splits sort by: their first bases' identities, then their
/// regions, each base and side in order with what each side holds.
fn split_key(split: &Split) -> (Vec<u8>, Vec<u8>) {
    let number = |key: &mut Vec<u8>, number: usize| push_bytes(key, &(number as u64).to_be_bytes());
    let tokens = |key: &mut Vec<u8>, tokens: &[MemberToken]| {
        number(key, tokens.len());
        for token in tokens {
            number(key, token.0);
        }
    };
    let mut regions = vec![];
    for region in &split.regions {
        number(&mut regions, region.bases.len());
        for base in &region.bases {
            push_bytes(&mut regions, &base.sort_key());
        }
        number(&mut regions, region.sides.len());
        for side in &region.sides {
            push_bytes(&mut regions, &side.content.sort_key());
            tokens(&mut regions, &side.kind);
            number(&mut regions, side.bytes.len());
            for (range, held) in &side.bytes {
                number(&mut regions, range.start);
                number(&mut regions, range.end);
                tokens(&mut regions, held);
            }
            number(&mut regions, side.deletions.len());
            for (offset, held) in &side.deletions {
                number(&mut regions, *offset);
                tokens(&mut regions, held);
            }
        }
    }
    let first_base = split
        .first_base
        .as_ref()
        .map_or_else(Vec::new, RegionContent::sort_key);
    (first_base, regions)
}

/// The splits of a text conflict whose simplified file terms are `ids`: one
/// for each distinct base, and one with no base where the terms keep none
/// (see [`Split`]). They are sorted by [`split_key`], and a split read twice,
/// under two bases that read alike, is kept once.
fn text_splits(
    ids: &Merge<FileId>,
    by_id: &HashMap<FileId, Origins>,
    texts: &Texts,
    options: &MergeOptions,
) -> Result<Vec<Split>, Mismatch> {
    // Each base is read once for all the splits.
    let readings: HashMap<&FileId, Option<VirtualBaseParts<'_>>> = ids
        .removes()
        .unique()
        .map(|id| (id, virtual_base::virtual_base_parts(texts.id(id))))
        .collect();
    let bases = ids
        .removes()
        .map(|id| {
            let identity = match &readings[id] {
                Some(parts) => RegionContent::VirtualBase(canonical_virtual_base(parts)),
                None => RegionContent::Text(texts.id(id).into()),
            };
            let key = (identity.sort_key(), texts.id(id));
            let annotations = readings[id]
                .as_ref()
                .map_or_else(Vec::new, |parts| parts.annotation_ranges.clone());
            TextBase {
                id,
                identity,
                key,
                annotations,
            }
        })
        .sorted_by(|one, other| one.key.cmp(&other.key))
        .collect_vec();
    let adds = ids.adds().sorted_by_key(|id| texts.id(id)).collect_vec();
    let origins = adds
        .iter()
        .map(|id| by_id.get(*id).and_then(|held| held.text.as_ref()))
        .collect_vec();
    let firsts = bases
        .iter()
        .enumerate()
        .dedup_by(|(_, one), (_, other)| texts.id(one.id) == texts.id(other.id))
        .map(|(at, _)| Some(at))
        .collect_vec();
    let firsts = if firsts.is_empty() {
        vec![None]
    } else {
        firsts
    };
    let mut splits = firsts
        .into_iter()
        .map(|first| {
            // The base read first, then the others in their order.
            let order = first
                .into_iter()
                .chain((0..bases.len()).filter(|at| Some(*at) != first))
                .map(|at| &bases[at])
                .collect_vec();
            let contents = Merge::from_removes_adds(
                order.iter().map(|base| texts.id(base.id)),
                adds.iter().map(|id| texts.id(id)),
            );
            let hunks = contribution_hunks(&contents, &order, options);
            let regions = text_regions(&contents, &origins, &order, &hunks, options.same_change)?;
            Ok(Split {
                first_base: first.map(|at| bases[at].identity.clone()),
                regions,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    splits.sort_by_cached_key(split_key);
    splits.dedup();
    Ok(splits)
}

/// Partition the original bytes, but never match a virtual base's serialized
/// annotations against a line of text. In a marker-only base the term names
/// are annotations too, even if a file happens to quote one.
fn contribution_hunks(
    contents: &Merge<&[u8]>,
    bases: &[&TextBase<'_>],
    options: &MergeOptions,
) -> Vec<RangedMergeHunk> {
    if bases.iter().all(|base| base.annotations.is_empty()) {
        return files::split_ranged_hunks(contents, options);
    }
    let mut inputs = contents
        .removes()
        .chain(contents.adds())
        .map(|text| BStr::new(*text));
    let first = inputs
        .next()
        .expect("a merge with an annotated base has inputs");
    let mut lines = contents
        .removes()
        .zip(bases)
        .map(|(text, base)| {
            let mut annotations = base.annotations.iter().peekable();
            let mut lines = find_line_ranges(text);
            lines.retain(|line| {
                while annotations
                    .next_if(|range| range.end <= line.start)
                    .is_some()
                {}
                !annotations
                    .peek()
                    .is_some_and(|range| range.start < line.end)
            });
            lines
        })
        .chain(contents.adds().map(|text| find_line_ranges(text)));
    let first_lines = lines
        .next()
        .expect("an annotated base has a line partition");
    let diff = ContentDiff::with_inputs_and_token_ranges(
        first,
        inputs.collect(),
        &first_lines,
        &lines.collect_vec(),
        CompareBytesExactly,
    );
    files::ranged_hunks_from_diff(&diff, bases.len(), options)
}

/// The virtual-base annotations intersecting a hunk.
fn annotations_in<'a>(
    base: &'a TextBase<'_>,
    range: Range<usize>,
) -> impl Iterator<Item = &'a Range<usize>> {
    let first = base
        .annotations
        .partition_point(|annotation| annotation.end <= range.start);
    base.annotations[first..]
        .iter()
        .take_while(move |annotation| annotation.start < range.end)
}

/// A hunk's original file slice and, on the remove side, its base.
#[derive(Clone)]
struct HunkTerm<'a, 'b> {
    content: &'a [u8],
    range: &'b Range<usize>,
    base: Option<&'b TextBase<'a>>,
}

impl<'a> HunkTerm<'a, '_> {
    fn bytes(&self) -> &'a [u8] {
        &self.content[self.range.clone()]
    }

    fn equality_key(&self) -> (Option<&CanonicalVirtualBase>, std::borrow::Cow<'a, [u8]>) {
        if let Some(base) = self.base
            && let RegionContent::VirtualBase(identity) = &base.identity
            && annotations_in(base, self.range.clone()).next().is_some()
        {
            // A literal quotation is still a real edit, not a side equal
            // to the synthetic base.
            return (Some(identity), self.deletion_text());
        }
        (None, self.bytes().into())
    }

    fn deletion_text(&self) -> std::borrow::Cow<'a, [u8]> {
        let Some(base) = self.base else {
            return self.bytes().into();
        };
        let mut annotations = annotations_in(base, self.range.clone()).peekable();
        if annotations.peek().is_none() {
            return self.bytes().into();
        }
        let mut out = vec![];
        let mut start = self.range.start;
        for annotation in annotations {
            out.extend_from_slice(&self.content[start..annotation.start.max(start)]);
            start = annotation.end.min(self.range.end);
        }
        out.extend_from_slice(&self.content[start..self.range.end]);
        out.into()
    }
}

/// The regions of a split, or the whole file if the stored conflict has no
/// unresolved region in this reading.
fn text_regions(
    contents: &Merge<&[u8]>,
    adds: &[Option<&TextOrigins>],
    bases: &[&TextBase<'_>],
    hunks: &[RangedMergeHunk],
    same_change: SameChange,
) -> Result<Vec<ConflictRegion>, Mismatch> {
    check_partition(contents, hunks)?;
    let read = |ranges: &Merge<Range<usize>>, resolved: bool, whole: bool| {
        let annotated = zip(bases, ranges.removes())
            .any(|(base, range)| annotations_in(base, range.clone()).next().is_some());
        if !whole && resolved && !annotated {
            return None;
        }
        let terms = Merge::from_vec(
            zip(contents.iter(), ranges.iter())
                .enumerate()
                .map(|(term, (content, range))| HunkTerm {
                    content,
                    range,
                    base: if term % 2 == 1 {
                        bases.get(term / 2).copied()
                    } else {
                        None
                    },
                })
                .collect_vec(),
        );
        let keyed = terms.map(HunkTerm::equality_key);
        if !whole && annotated && keyed.resolve_trivial(same_change).is_some() {
            return None;
        }
        let paired = Merge::from_vec(zip(terms.iter(), keyed.iter()).collect_vec());
        let surviving = paired.simplify_by(|(_, key)| *key);
        let base_texts = surviving
            .removes()
            .map(|(_, (_, text))| text.as_ref())
            .unique()
            .collect_vec();
        let bases = sorted_distinct(
            surviving
                .removes()
                .map(|(term, _)| match term.base.map(|base| &base.identity) {
                    Some(RegionContent::VirtualBase(base)) => {
                        RegionContent::VirtualBase(base.clone())
                    }
                    _ => RegionContent::Text(term.bytes().into()),
                })
                .collect(),
        );
        let sides = surviving
            .adds()
            .map(|(term, _)| term.bytes())
            .unique()
            .sorted()
            .map(|side| {
                let holders = zip(terms.adds(), adds)
                    .filter(|(term, _)| term.bytes() == side)
                    .map(|(term, held)| slice_of(*held, term.range.clone()));
                let origins = union_of(side.len(), holders);
                region_side(
                    RegionContent::Text(side.into()),
                    side,
                    Some(&origins),
                    &base_texts,
                    &Tokens::new(),
                )
            })
            .collect();
        Some(ConflictRegion { bases, sides })
    };
    let mut regions = hunks
        .iter()
        .filter_map(|hunk| read(&hunk.ranges, hunk.resolved.is_some(), false))
        .collect_vec();
    if regions.is_empty() {
        regions.extend(read(&contents.map(|content| 0..content.len()), false, true));
    }
    Ok(regions)
}

/// What the members contribute at `path` of `tree`, the merge, where `held`
/// holds the fold's origins of the path's values (rule 6).
async fn path_contributions(
    store: &Store,
    tree: &MergedTree,
    path: &RepoPath,
    held: &PathOrigins,
    call: &Call<'_>,
) -> BackendResult<PathContributions> {
    let same_change = store.merge_options().same_change;
    // A conflict between a directory and something else at an ancestor
    // decides everything below it; the highest one is the one jj reports.
    let ancestors = path
        .ancestors()
        .skip(1)
        .filter(|ancestor| !ancestor.is_root());
    for ancestor in ancestors.collect_vec().into_iter().rev() {
        let terms = tree.term_values(ancestor).await?;
        if terms.resolve_trivial(same_change).is_some() || terms.is_tree() {
            continue;
        }
        if terms
            .iter()
            .any(|term| matches!(term, Some(TreeValue::Tree(_))))
        {
            return Ok(PathContributions::InsideConflict(ancestor.to_owned()));
        }
    }
    let terms = tree.term_values(path).await?;
    if terms.resolve_trivial(same_change).is_some() {
        return Ok(PathContributions::Resolved);
    }
    let mut texts = Texts::default();
    texts.load(store, path, &terms).await?;
    let mut origins = held.clone();
    transfer_values(&terms, &mut origins, &texts);
    let simplified = terms.simplify();
    if let Some((ids, executable, mut by_id)) = file_merge(&simplified, &origins) {
        transfer_files(&ids, &mut by_id, &texts);
        let ids = ids.simplify();
        let splits = text_splits(&ids, &by_id, &texts, store.merge_options())
            .map_err(|mismatch| call.error(path, mismatch))?;
        return Ok(PathContributions::Text { executable, splits });
    }
    let content_of = |value: &Option<TreeValue>| match texts.of(value.as_ref()) {
        Some(content) => match virtual_base::virtual_base_parts(content) {
            Some(parts) => RegionContent::VirtualBase(canonical_virtual_base(&parts)),
            None => RegionContent::Value(value.clone()),
        },
        None => RegionContent::Value(value.clone()),
    };
    let bases = sorted_distinct(simplified.removes().map(content_of).collect());
    let base_texts = simplified
        .removes()
        .filter_map(|remove| texts.of(remove.as_ref()))
        .unique()
        .collect_vec();
    let no_origins = Origins::default();
    let sides = simplified
        .adds()
        .unique()
        .sorted_by_cached_key(|value| value_key(value.as_ref()))
        .map(|value| {
            let held = origins.get(value).unwrap_or(&no_origins);
            let text = texts.of(value.as_ref());
            let text_origins = text.map(|text| {
                held.text
                    .clone()
                    .unwrap_or_else(|| TextOrigins::new(text.len()))
            });
            region_side(
                RegionContent::Value(value.clone()),
                text.unwrap_or_default(),
                text_origins.as_ref(),
                &base_texts,
                &held.kind,
            )
        })
        .collect();
    Ok(PathContributions::Whole(ConflictRegion { bases, sides }))
}

/// What the members contribute at each of `paths` of `tree`, the merge, where
/// `held` holds the fold's origins of each path's values, if the fold merged
/// any commit.
pub(crate) async fn contributions(
    store: &Store,
    tree: MergedTree,
    held: Option<Vec<PathOrigins>>,
    paths: &[RepoPathBuf],
    call: &Call<'_>,
) -> BackendResult<MergeContributions> {
    let none = PathOrigins::new();
    let mut answers = Vec::with_capacity(paths.len());
    for (index, path) in paths.iter().enumerate() {
        let held = held.as_ref().map_or(&none, |held| &held[index]);
        let answer = path_contributions(store, &tree, path, held, call).await?;
        answers.push((path.clone(), answer));
    }
    Ok(MergeContributions {
        tree,
        paths: answers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CopyId;
    use crate::backend::SymlinkId;
    use crate::backend::TreeId;

    fn tokens(tokens: &[usize]) -> Tokens {
        tokens.iter().map(|&token| MemberToken(token)).collect()
    }

    fn runs(runs: &[(usize, &[usize])]) -> Runs<Tokens> {
        let mut built = Runs::new();
        for (len, members) in runs {
            built.push(*len, tokens(members));
        }
        built
    }

    #[test]
    fn runs_join_equal_neighbors() {
        let joined = runs(&[(2, &[1]), (3, &[1]), (1, &[])]);
        assert_eq!(joined.0, vec![(5, tokens(&[1])), (6, tokens(&[]))]);
        assert_eq!(
            joined.slice(1..6).0,
            vec![(4, tokens(&[1])), (5, tokens(&[]))]
        );
    }

    /// The slice of runs, which seeks its first run, gives for every range
    /// what a walk over every run gives.
    #[test]
    fn runs_slice_every_range_as_a_walk_over_every_run_does() {
        let built = runs(&[(2, &[1]), (1, &[]), (3, &[2]), (1, &[1, 2]), (2, &[])]);
        let walk = |range: Range<usize>| {
            let mut sliced = Runs::new();
            for (run, value) in built.iter() {
                let (start, end) = (run.start.max(range.start), run.end.min(range.end));
                if start < end {
                    sliced.push(end - start, value.clone());
                }
            }
            sliced
        };
        for start in 0..=built.len() {
            for end in start..=built.len() {
                assert_eq!(built.slice(start..end), walk(start..end), "{start}..{end}");
            }
        }
    }

    #[test]
    fn alignment_keeps_matching_bytes_and_marks_new_ones() {
        let alignment = align(b"x\nkeep\n", b"a\nkeep\n");
        assert_eq!(alignment.pieces, vec![(0..1, None), (1..7, Some(1))]);
        assert_eq!(alignment.deletions, vec![]);
    }

    #[test]
    fn alignment_deletes_lines_one_unit_each() {
        let alignment = align(b"one\ntwo\nthree\n", b"one\n");
        assert_eq!(alignment.pieces, vec![(0..4, Some(0))]);
        assert_eq!(alignment.deletions, vec![(4, 4..8), (4, 8..14)]);
    }

    #[test]
    fn alignment_deletes_words_one_token_each() {
        let alignment = align(b"red yellow blue\n", b"red blue\n");
        let units = alignment
            .deletions
            .iter()
            .map(|(offset, unit)| (*offset, &b"red yellow blue\n"[unit.clone()]))
            .collect_vec();
        assert_eq!(units, vec![(4, &b"yellow"[..]), (4, &b" "[..])]);
    }

    #[test]
    fn carried_deletions_need_adjacent_neighbors() {
        let mut from = TextOrigins::new(6);
        let entries = Deletions::from([(BString::from("gone\n"), tokens(&[1]))]);
        from.deletions.insert(2, entries.clone());
        // Kept between its neighbors.
        let kept = align(b"a\nb\nc\n", b"a\nb\nc\nd\n").carry(&from);
        assert_eq!(kept.deletions, BTreeMap::from([(2, entries.clone())]));
        // Lost where new text comes between them.
        let lost = align(b"a\nb\nc\n", b"a\nX\nb\nc\n").carry(&from);
        assert_eq!(lost.deletions, BTreeMap::new());
    }

    /// The start and the end of both texts keep their deletion points,
    /// whatever their first and last words become.
    #[test]
    fn carried_deletions_keep_the_start_and_the_end_of_both_texts() {
        let entries = Deletions::from([(BString::from("gone\n"), tokens(&[1]))]);
        let mut at_start = TextOrigins::new(7);
        at_start.deletions.insert(0, entries.clone());
        assert_eq!(
            align(b"a\nkeep\n", b"b\nkeep\n").carry(&at_start).deletions,
            BTreeMap::from([(0, entries.clone())])
        );
        let mut at_end = TextOrigins::new(6);
        at_end.deletions.insert(6, entries.clone());
        assert_eq!(
            align(b"keep\na", b"keep\nbc").carry(&at_end).deletions,
            BTreeMap::from([(7, entries)])
        );
    }

    /// An empty text's one offset is both its start and its end: its
    /// deletion points go to the start and to the end of the text it becomes,
    /// once where that text is empty too.
    #[test]
    fn carried_deletions_of_an_empty_text_go_to_both_ends() {
        let entries = Deletions::from([(BString::from("gone\n"), tokens(&[1]))]);
        let mut empty = TextOrigins::new(0);
        empty.deletions.insert(0, entries.clone());
        assert_eq!(
            align(b"", b"anchor\n").carry(&empty).deletions,
            BTreeMap::from([(0, entries.clone()), (7, entries.clone())])
        );
        assert_eq!(
            align(b"", b"").carry(&empty).deletions,
            BTreeMap::from([(0, entries)])
        );
    }

    /// The alignment that passes origins between two values, which
    /// cancellation keeps for each change, holds no deleted units: carrying
    /// origins never reads them.
    #[test]
    fn a_value_pass_keeps_no_deleted_units() {
        let (u, w) = (&b"one\ntwo\nthree\nfour\n"[..], &b"one\n"[..]);
        let (from, to) = (FileId::new(vec![1]), FileId::new(vec![2]));
        let texts = Texts(HashMap::from([
            (from.clone(), Arc::new(u.to_vec())),
            (to.clone(), Arc::new(w.to_vec())),
        ]));
        let file = |id: &FileId| TreeValue::File {
            id: id.clone(),
            executable: false,
            copy_id: CopyId::placeholder(),
        };
        let full = align(u, w);
        assert_eq!(full.deletions.len(), 3);
        let pass = ValuePass::new(&texts, Some(&file(&from)), Some(&file(&to)));
        let carrying = pass.alignment.unwrap();
        assert_eq!(carrying.pieces, full.pieces);
        assert_eq!(carrying.deletions, vec![]);
        assert_eq!(carrying.deletions.capacity(), 0);
    }

    #[test]
    fn cancellation_passes_origins_to_the_change_of_every_equal_remove() {
        let terms = ["x", "x", "y", "x", "z"].map(String::from);
        let mut origins: HashMap<String, Origins> = HashMap::from([(
            "x".to_owned(),
            Origins {
                kind: tokens(&[1]),
                text: None,
            },
        )]);
        transfer(&terms, &mut origins, |_, _| (), |(), held| held.clone());
        assert_eq!(origins["y"].kind, tokens(&[1]));
        assert_eq!(origins["z"].kind, tokens(&[1]));
    }

    /// Origins pass along a chain of changes, `0 - 0 + 1 - 1 + 2 ...`, listed
    /// in either order, in a number of comparisons of values that grows about
    /// as the chain does.
    #[test]
    fn cancellation_passes_along_a_chain_in_near_linear_comparisons() {
        use std::cell::Cell;

        thread_local! {
            static COMPARISONS: Cell<usize> = const { Cell::new(0) };
        }

        /// A value that counts, on this thread, the times it is compared.
        #[derive(Clone)]
        struct Key(usize);

        impl PartialEq for Key {
            fn eq(&self, other: &Self) -> bool {
                COMPARISONS.set(COMPARISONS.get() + 1);
                self.0 == other.0
            }
        }

        impl Eq for Key {}

        impl Hash for Key {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                self.0.hash(state);
            }
        }

        let comparisons = |num_changes: usize, reverse: bool| {
            let mut changes = (0..num_changes).collect_vec();
            if reverse {
                changes.reverse();
            }
            let terms = std::iter::once(Key(0))
                .chain(changes.into_iter().flat_map(|i| [Key(i), Key(i + 1)]))
                .collect_vec();
            let held = Origins {
                kind: tokens(&[1]),
                text: None,
            };
            let mut origins = HashMap::from([(Key(0), held)]);
            COMPARISONS.set(0);
            transfer(&terms, &mut origins, |_, _| (), |(), held| held.clone());
            let count = COMPARISONS.get();
            assert_eq!(origins[&Key(num_changes)].kind, tokens(&[1]));
            count
        };
        let forward = [comparisons(100, false), comparisons(200, false)];
        let reverse = [comparisons(100, true), comparisons(200, true)];
        eprintln!("comparisons for 100 and 200 changes: {forward:?} forward, {reverse:?} reverse");
        assert!(forward[1] < 3 * forward[0], "forward: {forward:?}");
        assert!(reverse[1] < 3 * reverse[0], "reverse: {reverse:?}");
    }

    #[test]
    fn overlap_needs_a_shared_word_or_shared_white_space() {
        assert!(overlaps(b"yellow amber\n", b"amber\n"));
        assert!(!overlaps(b"one\n", b"z\n"));
        assert!(overlaps(b" ", b"  "));
        assert!(!overlaps(b" ", b"amber "));
    }

    /// Member 1 reduces the three spaces of `a   b` to one. jj's word diff
    /// deletes two tokens ` ` at offset 2 of `a b`, one unit each, and the
    /// member enters with one entry there, for the text ` `, which both units
    /// share (`deleted_spaces_count_against_deleted_spaces`, in the
    /// integration tests, asserts what the deletion counts).
    #[test]
    fn deleted_spaces_are_recorded_as_one_unit_per_space() {
        let (base, side) = (&b"a   b\n"[..], &b"a b\n"[..]);
        let alignment = align(base, side);
        let units = alignment
            .deletions
            .iter()
            .map(|(offset, unit)| (*offset, &base[unit.clone()]))
            .collect_vec();
        assert_eq!(units, vec![(2, &b" "[..]), (2, &b" "[..])]);
        let (base_id, side_id) = (FileId::new(vec![1]), FileId::new(vec![2]));
        let texts = Texts(HashMap::from([
            (base_id.clone(), Arc::new(base.to_vec())),
            (side_id.clone(), Arc::new(side.to_vec())),
        ]));
        let file = |id: &FileId| {
            Some(TreeValue::File {
                id: id.clone(),
                executable: false,
                copy_id: CopyId::placeholder(),
            })
        };
        let base_value = file(&base_id);
        let entered = enter(
            file(&side_id).as_ref(),
            &[(&base_value, None)],
            &tokens(&[1]),
            &texts,
        );
        let text = entered.text.unwrap();
        assert_eq!(text.bytes, Runs::uniform(side.len(), tokens(&[])));
        let spaces = Deletions::from([(BString::from(" "), tokens(&[1]))]);
        assert_eq!(text.deletions, BTreeMap::from([(2, spaces)]));
    }

    fn ranged(ranges: &[Range<usize>], resolved: Option<&str>) -> RangedMergeHunk {
        RangedMergeHunk {
            ranges: Merge::from_vec(ranges.to_vec()),
            matching: false,
            resolved: resolved.map(BString::from),
        }
    }

    #[test]
    fn partition_check_fires_on_a_shifted_range() {
        let contents = Merge::from_vec(vec![&b"a\nb\n"[..], b"a\nc\n", b"a\nd\n"]);
        let good = [
            ranged(&[0..2, 0..2, 0..2], Some("a\n")),
            ranged(&[2..4, 2..4, 2..4], None),
        ];
        assert_eq!(check_partition(&contents, &good), Ok(()));
        let shifted = [
            ranged(&[0..2, 0..3, 0..2], Some("a\n")),
            ranged(&[2..4, 2..4, 2..4], None),
        ];
        let mismatch = check_partition(&contents, &shifted).unwrap_err();
        assert_eq!(
            mismatch.to_string(),
            "the hunks of jj's merge do not rebuild a term of it"
        );
    }

    #[test]
    fn partition_check_fires_on_a_range_out_of_bounds_reversed_or_extra() {
        let contents = Merge::from_vec(vec![&b"a\n"[..], b"b\n", b"c\n"]);
        let good = [
            ranged(&[0..1, 0..1, 0..1], None),
            ranged(&[1..2, 1..2, 1..2], None),
        ];
        assert_eq!(check_partition(&contents, &good), Ok(()));
        let past_end_then_reversed = [
            ranged(&[0..3, 0..1, 0..1], None),
            ranged(&[Range { start: 3, end: 2 }, 1..2, 1..2], None),
        ];
        assert_eq!(
            check_partition(&contents, &past_end_then_reversed),
            Err(Mismatch::Partition)
        );
        let extra_terms = [ranged(&[0..2, 0..2, 0..2, 0..2, 0..2], None)];
        assert_eq!(
            check_partition(&contents, &extra_terms),
            Err(Mismatch::Partition)
        );
    }

    #[test]
    fn rebuild_check_fires_on_another_text() {
        assert_eq!(check_rebuilt(b"a\n", b"a\n"), Ok(()));
        let mismatch = check_rebuilt(b"a\n", b"b\n").unwrap_err();
        assert_eq!(
            mismatch.to_string(),
            "the text rebuilt from jj's hunks differs from the text jj resolved"
        );
    }

    #[test]
    fn projection_fires_on_an_unresolved_hunk() {
        let contents = Merge::from_vec(vec![&b"a\n"[..], b"b\n", b"c\n"]);
        let hunks = [ranged(&[0..2, 0..2, 0..2], None)];
        let options = MergeOptions {
            hunk_level: files::FileMergeHunkLevel::Line,
            same_change: SameChange::Accept,
        };
        let mismatch = project_resolved(&contents, &[None, None], &hunks, &options).unwrap_err();
        assert_eq!(
            mismatch.to_string(),
            "jj resolved the path, but a hunk of its merge does not resolve"
        );
    }

    /// Where jj merges directory terms entry by entry, the value they resolve
    /// to must be a tree, or nothing where every entry went away; any other is
    /// a mismatch. The check is on the result's type only.
    #[test]
    fn directory_terms_resolve_only_to_a_tree_or_nothing() {
        let tree = |byte| TreeValue::Tree(TreeId::new(vec![byte]));
        let symlink = |byte| TreeValue::Symlink(SymlinkId::new(vec![byte]));
        let terms = Merge::from_vec(vec![Some(tree(1)), Some(tree(0)), Some(tree(2))]);
        let options = MergeOptions {
            hunk_level: files::FileMergeHunkLevel::Line,
            same_change: SameChange::Accept,
        };
        let resolve = |resolved: Option<&TreeValue>| {
            resolved_origins(
                &options,
                &terms,
                resolved,
                PathOrigins::new(),
                &Texts::default(),
            )
        };
        assert_eq!(resolve(Some(&symlink(3))), Err(Mismatch::ResolvedValue));
        let file = TreeValue::File {
            id: FileId::new(vec![5]),
            executable: false,
            copy_id: CopyId::placeholder(),
        };
        assert_eq!(resolve(Some(&file)), Err(Mismatch::ResolvedValue));
        assert!(resolve(Some(&tree(4))).is_ok());
        assert!(resolve(None).is_ok());
    }

    /// jj merges terms entry by entry only where each is a directory or
    /// absent; terms that mix a directory with a symlink give no directory,
    /// so a tree or nothing resolved from them is a mismatch.
    #[test]
    fn mixed_terms_resolve_to_no_tree_and_not_to_nothing() {
        let tree = |byte| TreeValue::Tree(TreeId::new(vec![byte]));
        let symlink = TreeValue::Symlink(SymlinkId::new(vec![2]));
        let terms = Merge::from_vec(vec![Some(tree(1)), Some(tree(0)), Some(symlink)]);
        let options = MergeOptions {
            hunk_level: files::FileMergeHunkLevel::Line,
            same_change: SameChange::Accept,
        };
        let resolve = |resolved: Option<&TreeValue>| {
            resolved_origins(
                &options,
                &terms,
                resolved,
                PathOrigins::new(),
                &Texts::default(),
            )
        };
        assert_eq!(resolve(Some(&tree(4))), Err(Mismatch::ResolvedValue));
        assert_eq!(resolve(None), Err(Mismatch::ResolvedValue));
    }

    /// One split for each distinct base, by the bases' contents, with a
    /// repeated base read once; and one split with no base where the file
    /// terms keep none.
    #[test]
    fn a_split_for_each_distinct_base_and_one_where_there_is_none() {
        let file = |byte: u8, text: &str| (FileId::new(vec![byte]), text.as_bytes().to_vec());
        let [a, b, c, d, zeta, alpha] = [
            file(1, "a\nm\n"),
            file(2, "b\nm\n"),
            file(3, "c\nm\n"),
            file(4, "d\nm\n"),
            file(5, "zeta\nm\n"),
            file(6, "alpha\nm\n"),
        ];
        let texts = Texts(
            [&a, &b, &c, &d, &zeta, &alpha]
                .into_iter()
                .map(|(id, text)| (id.clone(), Arc::new(text.clone())))
                .collect(),
        );
        let options = MergeOptions {
            hunk_level: files::FileMergeHunkLevel::Line,
            same_change: SameChange::Accept,
        };
        let ids = Merge::from_removes_adds(
            [zeta.0.clone(), alpha.0.clone(), zeta.0.clone()],
            [a.0.clone(), b.0.clone(), c.0.clone(), d.0.clone()],
        );
        let splits = text_splits(&ids, &HashMap::new(), &texts, &options).unwrap();
        let first_bases = splits
            .iter()
            .map(|split| split.first_base.clone())
            .collect_vec();
        assert_eq!(
            first_bases,
            vec![
                Some(RegionContent::Text("alpha\nm\n".into())),
                Some(RegionContent::Text("zeta\nm\n".into())),
            ]
        );
        let no_base = text_splits(
            &Merge::resolved(a.0.clone()),
            &HashMap::new(),
            &texts,
            &options,
        )
        .unwrap();
        let [
            Split {
                first_base: None,
                regions,
            },
        ] = &no_base[..]
        else {
            panic!("expected one split with no base, got {no_base:?}");
        };
        assert_eq!(regions[0].bases, vec![]);
        assert_eq!(
            regions[0]
                .sides
                .iter()
                .map(|side| &side.content)
                .collect_vec(),
            vec![&RegionContent::Text("a\nm\n".into())]
        );
    }

    /// A conflict whose one hunk resolves is still a conflict: the whole
    /// file is its region.
    #[test]
    fn a_conflict_whose_hunks_all_resolve_is_one_region() {
        let contents = Merge::from_vec(vec![&b"a\n"[..], b"c\n", b"b\n"]);
        let hunks = [ranged(&[0..2, 0..2, 0..2], Some("x\n"))];
        let regions = text_regions(&contents, &[None, None], &[], &hunks, SameChange::Accept)
            .expect("the whole file is one region");
        let [region] = &regions[..] else {
            panic!("expected one region, got {regions:?}");
        };
        assert_eq!(region.bases, vec![RegionContent::Text("c\n".into())]);
        assert_eq!(
            region
                .sides
                .iter()
                .map(|side| side.content.clone())
                .collect_vec(),
            vec![
                RegionContent::Text("a\n".into()),
                RegionContent::Text("b\n".into())
            ]
        );
    }

    #[test]
    fn an_error_names_the_commits_and_the_path() {
        let commits = [CommitId::from_hex("0123"), CommitId::from_hex("abcd")];
        let call = Call::new(&commits);
        let error = call.error(
            RepoPath::from_internal_string("dir/f").unwrap(),
            Mismatch::Partition,
        );
        assert_eq!(
            error.to_string(),
            "The contribution fold does not explain jj's merge of 0123, abcd at dir/f: the hunks \
             of jj's merge do not rebuild a term of it"
        );
    }
}
