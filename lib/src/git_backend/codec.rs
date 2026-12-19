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

//! git's encoding of jj's commits and trees, as functions of their contents
//! alone. A backend that keeps git's objects outside a git repository gives
//! each commit and tree the id that [`GitBackend`](super::GitBackend) gives it
//! by encoding and decoding through these functions, as `GitBackend` does.

use gix::bstr::BString;
use gix::objs::CommitRefIter;
use gix::objs::commit::signature_field_name;
use itertools::Itertools as _;
use smallvec::SmallVec;

use super::CHANGE_ID_COMMIT_HEADER;
use super::JJ_CONFLICT_LABELS_COMMIT_HEADER;
use super::JJ_CONFLICT_README_FILE_NAME;
use super::JJ_TREES_COMMIT_HEADER;
use super::extract_change_id_from_commit;
use super::extract_conflict_labels_from_commit;
use super::extract_root_tree_from_commit;
use super::signature_from_git;
use super::signature_to_git;
use super::synthetic_change_id_from_git_commit_id;
use super::to_git_object_id;
use super::to_invalid_utf8_err;
use super::to_read_object_err;
use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::backend::Commit;
use crate::backend::CommitId;
use crate::backend::CopyId;
use crate::backend::FileId;
use crate::backend::SecureSig;
use crate::backend::SymlinkId;
use crate::backend::Tree;
use crate::backend::TreeId;
use crate::backend::TreeValue;
use crate::merge::Merge;
use crate::object_id::ObjectId as _;
use crate::repo_path::RepoPathComponentBuf;

/// The content of the `JJ-CONFLICT-README` blob in every conflict tree that
/// [`encode_conflict_tree()`] makes. A writer stores this blob with the tree.
pub const CONFLICT_README: &str = r#"This commit was made by jj, https://jj-vcs.dev/.
The commit contains file conflicts, and therefore looks wrong when used with
plain Git or other tools that are unfamiliar with jj.

The .jjconflict-* directories represent the different inputs to the conflict.
For details, see
https://docs.jj-vcs.dev/latest/git-compatibility/#format-mapping-details

If you see this file in your working copy, it probably means that you used a
regular `git` command to check out a conflicted commit. Use `jj abandon` to
recover.
"#;

/// The hash kind of git ids as long as `id`.
fn hash_kind_of(id: &impl crate::object_id::ObjectId) -> BackendResult<gix::hash::Kind> {
    gix::ObjectId::try_from(id.as_bytes())
        .map(|id| id.kind())
        .map_err(|err| to_read_object_err(err, id))
}

/// Encodes `commit` as a git commit whose ids are of kind `object_hash`.
///
/// git stores no root commit: a parent that is the root commit (the null id
/// of `object_hash`) is left out, and is the only parent it can be.
/// `conflict_tree` is the tree that [`encode_conflict_tree()`] made for a
/// commit whose tree is not resolved; it is not read for a resolved one. A
/// store keeps that tree's README blob beside it, and keeps the empty tree
/// whenever the commit's tree or one of its conflict terms is the empty
/// tree, as [`GitBackend`](super::GitBackend) does.
/// `commit.secure_sig`, when set, is written as the signature header; a
/// signer signs the encoding of the commit without it.
pub fn encode_commit(
    commit: &Commit,
    object_hash: gix::hash::Kind,
    write_change_id_header: bool,
    conflict_tree: Option<&TreeId>,
) -> BackendResult<gix::objs::Commit> {
    let tree_ids = &commit.root_tree;
    let tree = match (tree_ids.as_resolved(), conflict_tree) {
        (Some(tree_id), _) | (None, Some(tree_id)) => to_git_object_id(object_hash, tree_id)?,
        (None, None) => {
            return Err(BackendError::Other(
                "A commit with a conflicted tree needs its conflict tree".into(),
            ));
        }
    };
    if commit.parents.is_empty() {
        return Err(BackendError::Other(
            "Cannot write a commit with no parents".into(),
        ));
    }
    let mut parents = SmallVec::new();
    for parent_id in &commit.parents {
        if parent_id.as_bytes() == object_hash.null().as_bytes() {
            // Git doesn't have a root commit, so if the parent is the root commit, we don't
            // add it to the list of parents to write in the Git commit. We also check that
            // there are no other parents since Git cannot represent a merge between a root
            // commit and another commit.
            if commit.parents.len() > 1 {
                return Err(BackendError::Unsupported(
                    "The Git backend does not support creating merge commits with the root commit \
                     as one of the parents."
                        .to_owned(),
                ));
            }
        } else {
            parents.push(to_git_object_id(object_hash, parent_id)?);
        }
    }
    let mut extra_headers: Vec<(BString, BString)> = vec![];
    if !commit.conflict_labels.is_resolved() {
        // Labels cannot contain '\n' since we use it as a separator in the header.
        assert!(
            commit
                .conflict_labels
                .iter()
                .all(|label| !label.contains('\n'))
        );
        let mut joined_with_newlines = commit.conflict_labels.iter().join("\n");
        joined_with_newlines.push('\n');
        extra_headers.push((
            JJ_CONFLICT_LABELS_COMMIT_HEADER.into(),
            joined_with_newlines.into(),
        ));
    }
    if !tree_ids.is_resolved() {
        let value = tree_ids.iter().map(|id| id.hex()).join(" ");
        extra_headers.push((JJ_TREES_COMMIT_HEADER.into(), value.into()));
    }
    if write_change_id_header {
        extra_headers.push((
            CHANGE_ID_COMMIT_HEADER.into(),
            commit.change_id.reverse_hex().into(),
        ));
    }
    if let Some(secure_sig) = &commit.secure_sig {
        extra_headers.push((
            signature_field_name(object_hash).into(),
            secure_sig.sig.clone().into(),
        ));
    }
    Ok(gix::objs::Commit {
        message: commit.description.clone().into(),
        tree,
        author: signature_to_git(&commit.author),
        committer: signature_to_git(&commit.committer),
        encoding: None,
        parents,
        extra_headers,
    })
}

/// Decodes the git commit `body` of commit `id`, as `GitBackend` reads it
/// before it applies its table of extra metadata: the root commit is the
/// parent of a commit that git stores with none, and the predecessors are
/// empty. A shallow commit's parents are dropped.
pub fn decode_commit(id: &CommitId, body: &[u8], is_shallow: bool) -> BackendResult<Commit> {
    let mut commit = decode_commit_without_root_parent(id, body, is_shallow)?;
    if commit.parents.is_empty() {
        let root_commit_id = hash_kind_of(id)?.null();
        commit
            .parents
            .push(CommitId::from_bytes(root_commit_id.as_bytes()));
    }
    Ok(commit)
}

pub(super) fn decode_commit_without_root_parent(
    id: &CommitId,
    body: &[u8],
    is_shallow: bool,
) -> BackendResult<Commit> {
    let object_hash = hash_kind_of(id)?;
    let decode_err = |err: gix::Exn<gix::error::Message>| to_read_object_err(err, id);
    let commit = gix::objs::CommitRef::from_bytes(body, object_hash)
        .map_err(|err| to_read_object_err(err, id))?;

    // If the git header has a change-id field, we attempt to convert that to a
    // valid JJ Change Id
    let change_id = extract_change_id_from_commit(&commit)
        .unwrap_or_else(|| synthetic_change_id_from_git_commit_id(id));

    // shallow commits don't have parents their parents actually fetched, so we
    // discard them here
    // TODO: This causes issues when a shallow repository is deepened/unshallowed
    let parents = if is_shallow {
        vec![]
    } else {
        commit
            .parents()
            .map(|oid| CommitId::from_bytes(oid.as_bytes()))
            .collect_vec()
    };
    // If the commit is a conflict, the conflict labels are stored in a commit
    // header separately from the trees.
    let conflict_labels = extract_conflict_labels_from_commit(&commit);
    // Conflicted commits written before we started using the `jj:trees` header
    // (~March 2024) may have the root trees stored in the extra metadata table
    // instead. For such commits, we'll update the root tree later when we read the
    // extra metadata.
    let root_tree = extract_root_tree_from_commit(&commit)
        .map_err(|()| to_read_object_err("Invalid jj:trees header", id))?;
    // Use lossy conversion as commit message with "mojibake" is still better than
    // nothing.
    // TODO: what should we do with commit.encoding?
    let description = String::from_utf8_lossy(commit.message).into_owned();
    let author = signature_from_git(commit.author().map_err(decode_err)?);
    let committer = signature_from_git(commit.committer().map_err(decode_err)?);

    // If the commit is signed, extract both the signature and the signed data
    // (which is the commit buffer with the gpgsig header omitted).
    // We have to re-parse the raw commit data because gix CommitRef does not give
    // us the sogned data, only the signature.
    // Ideally, we could use try_to_commit_ref_iter at the beginning of this
    // function and extract everything from that. For now, this works
    let secure_sig = commit
        .extra_headers
        .iter()
        .any(|(k, _)| *k == signature_field_name(object_hash))
        .then(|| CommitRefIter::signature(body, object_hash))
        .transpose()
        .map_err(decode_err)?
        .flatten()
        .map(|(sig, data)| SecureSig {
            data: data.to_bstring().into(),
            sig: sig.into_owned().into(),
        });

    Ok(Commit {
        parents,
        predecessors: vec![],
        // If this commit has associated extra metadata, we may reset this later.
        root_tree,
        conflict_labels,
        change_id,
        description,
        author,
        committer,
        secure_sig,
    })
}

/// Encodes `tree` as a git tree, with git's entry modes and in git's entry
/// order.
pub fn encode_tree(tree: &Tree) -> gix::objs::Tree {
    // Tree entries to be written must be sorted by Entry::filename(), which
    // is slightly different from the order of our backend::Tree.
    let entries = tree
        .entries()
        .map(|entry| {
            let filename = BString::from(entry.name().as_internal_str());
            let (mode, oid) = match entry.value() {
                TreeValue::File {
                    id,
                    executable: false,
                    copy_id: _, // TODO: Use the value
                } => (gix::object::tree::EntryKind::Blob, id.as_bytes()),
                TreeValue::File {
                    id,
                    executable: true,
                    copy_id: _, // TODO: Use the value
                } => (gix::object::tree::EntryKind::BlobExecutable, id.as_bytes()),
                TreeValue::Symlink(id) => (gix::object::tree::EntryKind::Link, id.as_bytes()),
                TreeValue::Tree(id) => (gix::object::tree::EntryKind::Tree, id.as_bytes()),
                TreeValue::GitSubmodule(id) => {
                    (gix::object::tree::EntryKind::Commit, id.as_bytes())
                }
            };
            gix::objs::tree::Entry {
                mode: mode.into(),
                filename,
                oid: gix::ObjectId::from_bytes_or_panic(oid),
            }
        })
        .sorted_unstable()
        .collect();
    gix::objs::Tree { entries }
}

/// Decodes the git tree `body` of tree `id` into jj's tree, with entries in
/// jj's order and every file's copy id the placeholder.
pub fn decode_tree(id: &TreeId, body: &[u8]) -> BackendResult<Tree> {
    let object_hash = hash_kind_of(id)?;
    let mut entries: Vec<_> = gix::objs::TreeRefIter::from_bytes(body, object_hash)
        .map(|entry| -> BackendResult<_> {
            let entry = entry.map_err(|err| to_read_object_err(err, id))?;
            let name = RepoPathComponentBuf::new(
                str::from_utf8(entry.filename).map_err(|err| to_invalid_utf8_err(err, id))?,
            )
            .unwrap();
            let value = match entry.mode.kind() {
                gix::object::tree::EntryKind::Tree => {
                    TreeValue::Tree(TreeId::from_bytes(entry.oid.as_bytes()))
                }
                gix::object::tree::EntryKind::Blob => TreeValue::File {
                    id: FileId::from_bytes(entry.oid.as_bytes()),
                    executable: false,
                    copy_id: CopyId::placeholder(),
                },
                gix::object::tree::EntryKind::BlobExecutable => TreeValue::File {
                    id: FileId::from_bytes(entry.oid.as_bytes()),
                    executable: true,
                    copy_id: CopyId::placeholder(),
                },
                gix::object::tree::EntryKind::Link => {
                    TreeValue::Symlink(SymlinkId::from_bytes(entry.oid.as_bytes()))
                }
                gix::object::tree::EntryKind::Commit => {
                    TreeValue::GitSubmodule(CommitId::from_bytes(entry.oid.as_bytes()))
                }
            };
            Ok((name, value))
        })
        .try_collect()?;
    // While Git tree entries are sorted, the rule is slightly different.
    // Directory names are sorted as if they had trailing "/".
    if !entries.is_sorted_by_key(|(name, _)| name) {
        entries.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    }
    Ok(Tree::from_sorted_entries(entries))
}

/// Encodes the git tree of a commit whose tree is the conflict `terms`: a
/// `.jjconflict-base-N` or `.jjconflict-side-N` subtree for each term, so the
/// terms are not garbage-collected, a `JJ-CONFLICT-README` blob holding
/// [`CONFLICT_README`], and the rest of the entries of the first term, whose
/// git tree `first_term_body` is. That last part keeps editors with git
/// support from showing every file as new.
pub fn encode_conflict_tree(
    terms: &Merge<TreeId>,
    first_term_body: &[u8],
) -> BackendResult<gix::objs::Tree> {
    let first_tree_id = terms.first();
    let object_hash = hash_kind_of(first_tree_id)?;
    // Tree entries to be written must be sorted by Entry::filename().
    let mut entries = itertools::chain(
        terms
            .removes()
            .enumerate()
            .map(|(i, tree_id)| (format!(".jjconflict-base-{i}"), tree_id)),
        terms
            .adds()
            .enumerate()
            .map(|(i, tree_id)| (format!(".jjconflict-side-{i}"), tree_id)),
    )
    .map(|(name, tree_id)| gix::objs::tree::Entry {
        mode: gix::object::tree::EntryKind::Tree.into(),
        filename: name.into(),
        oid: gix::ObjectId::from_bytes_or_panic(tree_id.as_bytes()),
    })
    .collect_vec();
    let readme_id = gix::objs::compute_hash(
        object_hash,
        gix::objs::Kind::Blob,
        CONFLICT_README.as_bytes(),
    )
    .map_err(|err| {
        BackendError::Other(format!("Failed to hash README for conflict tree: {err}").into())
    })?;
    entries.push(gix::objs::tree::Entry {
        mode: gix::object::tree::EntryKind::Blob.into(),
        filename: JJ_CONFLICT_README_FILE_NAME.into(),
        oid: readme_id,
    });
    for entry in gix::objs::TreeRefIter::from_bytes(first_term_body, object_hash) {
        let entry = entry.map_err(|err| to_read_object_err(err, first_tree_id))?;
        if !entry.filename.starts_with(b".jjconflict")
            && entry.filename != JJ_CONFLICT_README_FILE_NAME
        {
            entries.push(entry.into());
        }
    }
    entries.sort_unstable();
    Ok(gix::objs::Tree { entries })
}
