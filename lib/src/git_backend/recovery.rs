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

//! Promisor declarations, ordered recovery and fallible local object checks.
//!
//! Candidate state and diagnostics belong to one recovery request. The parent
//! module declares the backend-handle and recovery-lock fields and owns the
//! missing-read retry boundary. `recover_objects()` takes the lock.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use gix::bstr::BString;
use gix::bstr::ByteSlice as _;
use itertools::Itertools as _;
use thiserror::Error;

use super::GitBackend;
use super::not_found_err;
use super::to_read_object_err;
use super::validate_git_object_id;
use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::git::GitSubprocessOptions;
use crate::git_subprocess::CatFileClassification;
use crate::git_subprocess::GitSubprocessContext;
use crate::git_subprocess::parse_cat_file_classification;
use crate::object_id::ObjectId;
use crate::object_read::ObjectIdRef;
use crate::object_read::ObjectReadResults;
use crate::object_read::ObjectRequest;

struct RecoveryCandidate<'a> {
    id: ObjectIdRef<'a>,
    state: RecoveryState,
}

enum RecoveryState {
    Missing,
    Ready,
    NotFound,
    Failed(Arc<BackendError>),
}

#[derive(Debug, Error)]
#[error("Object recovery did not provide the requested object\n{0}")]
struct RecoveryDiagnostics(String);

/// A promisor declaration that Git reports once it needs its promisor remotes.
#[derive(Debug, Error)]
enum PromisorConfigError {
    #[error("Bad boolean config value '{value}' for 'remote.{remote}.promisor'")]
    InvalidBoolean {
        remote: BString,
        value: BString,
        source: gix::Error,
    },
    #[error("Failed to parse the configuration of remote {remote}")]
    Parse {
        remote: BString,
        source: gix::config::parse::Error,
    },
}

/// Fails each missing candidate with the configuration error.
///
/// Each failure keeps its own object context, and none reads as absent.
fn fail_missing(candidates: &mut [RecoveryCandidate<'_>], err: PromisorConfigError) {
    let err = Arc::new(err);
    for candidate in candidates {
        if matches!(candidate.state, RecoveryState::Missing) {
            candidate.state = RecoveryState::Failed(Arc::new(to_read_object_err(
                err.clone(),
                candidate.id.object_id(),
            )));
        }
    }
}

impl GitBackend {
    fn subprocess_context(&self) -> GitSubprocessContext {
        GitSubprocessContext::new(
            self.git_repo_path(),
            GitSubprocessOptions {
                executable_path: self.git_executable.clone(),
                environment: HashMap::new(),
            },
        )
    }

    fn recheck_candidates(&self, candidates: &mut [RecoveryCandidate<'_>]) {
        if !candidates
            .iter()
            .any(|candidate| matches!(candidate.state, RecoveryState::Missing))
        {
            return;
        }
        let mut repo = self.base_repo.to_thread_local();
        let mut refreshed = false;
        for candidate in candidates {
            if matches!(candidate.state, RecoveryState::Missing) {
                candidate.state = match object_available(&repo, candidate.id) {
                    Ok(true) => RecoveryState::Ready,
                    Ok(false) => {
                        if !refreshed {
                            // The first miss refreshed gix's pack snapshot for
                            // this pass; avoid rescanning `objects/pack` on
                            // each subsequent missing candidate.
                            repo.objects.refresh_never();
                            refreshed = true;
                        }
                        RecoveryState::Missing
                    }
                    Err(err) => RecoveryState::Failed(Arc::new(err)),
                };
            }
        }
    }

    /// One direct pass, including fallback between promisors. Even when a tree
    /// and its child blob were both requested, the blob must have its own fetch:
    /// Git's blob:none filter can omit it from a combined request.
    fn fetch_candidate_pass(
        &self,
        remotes: &[BString],
        candidates: &mut [RecoveryCandidate<'_>],
        selected: Option<&HashSet<usize>>,
        diagnostics: &mut Vec<String>,
    ) -> bool {
        let context = self.subprocess_context();
        let mut fetched = false;
        for remote in remotes {
            for trees in [true, false] {
                let ids: Vec<_> = candidates
                    .iter()
                    .enumerate()
                    .filter(|(index, candidate)| {
                        selected.is_none_or(|selected| selected.contains(index))
                            && matches!(candidate.state, RecoveryState::Missing)
                            && matches!(candidate.id, ObjectIdRef::Tree(_)) == trees
                    })
                    .map(|(_, candidate)| {
                        gix::ObjectId::from_bytes_or_panic(candidate.id.object_id().as_bytes())
                    })
                    .unique()
                    .collect();
                if ids.is_empty() {
                    continue;
                }
                fetched = true;
                let message = match context.fetch_objects(remote.as_bstr(), &ids) {
                    Ok(output) => format!(
                        "promisor {remote}: {}; {}",
                        output.status,
                        String::from_utf8_lossy(&output.stderr),
                    ),
                    Err(err) => format!("promisor {remote}: {err}"),
                };
                diagnostics.push(message);
                self.recheck_candidates(candidates);
            }
        }
        fetched
    }

    fn classify_candidate(
        &self,
        context: &GitSubprocessContext,
        id: ObjectIdRef<'_>,
        diagnostics: &mut Vec<String>,
    ) -> RecoveryState {
        // Local presence and errors win over the classifier.
        match object_available(self.read_repo(), id) {
            Ok(true) => return RecoveryState::Ready,
            Err(err) => return RecoveryState::Failed(Arc::new(err)),
            Ok(false) => {}
        }
        let oid = gix::ObjectId::from_bytes_or_panic(id.object_id().as_bytes());
        let outcome = context.classify_object(oid).and_then(|output| {
            diagnostics.push(format!(
                "cat-file {oid}: {}; {}",
                output.status,
                String::from_utf8_lossy(&output.stderr),
            ));
            parse_cat_file_classification(&output, oid, expected_object_kind(id))
        });
        match outcome {
            Ok(CatFileClassification::Missing) => RecoveryState::NotFound,
            Ok(CatFileClassification::Present) => match object_available(self.read_repo(), id) {
                Ok(true) => RecoveryState::Ready,
                Ok(false) => RecoveryState::Failed(Arc::new(to_read_object_err(
                    "Classified object disappeared",
                    id.object_id(),
                ))),
                Err(err) => RecoveryState::Failed(Arc::new(err)),
            },
            Ok(CatFileClassification::Unresolved) => RecoveryState::Missing,
            Err(err) => RecoveryState::Failed(Arc::new(to_read_object_err(err, id.object_id()))),
        }
    }

    pub(super) fn recover_objects(&self, request: &ObjectRequest<'_>) -> ObjectReadResults {
        if !self.declares_promisor {
            return ObjectReadResults::default();
        }
        let reads = || {
            request
                .required
                .iter()
                .chain(request.markers.iter().flatten())
        };
        let mut positions = HashMap::new();
        let mut candidates = Vec::new();
        for read in reads() {
            if let hash_map::Entry::Vacant(entry) = positions.entry(read.id) {
                entry.insert(candidates.len());
                candidates.push(RecoveryCandidate {
                    id: read.id,
                    state: RecoveryState::Missing,
                });
            }
        }
        let epoch = self.recovery_epoch.load(Ordering::Acquire);
        self.recheck_candidates(&mut candidates);
        let mut diagnostics = Vec::new();
        let mut remotes = Vec::new();
        if candidates
            .iter()
            .any(|c| matches!(c.state, RecoveryState::Missing))
        {
            // Like Git, read the promisor declarations only for a recovery
            // that needs them, so that an invalid value fails this recovery
            // and no read of a present object.
            match promisor_remotes(self.read_repo()) {
                // Valid declarations that register no remote recover nothing.
                // Each reader's own read reports its object absent, as in a
                // full clone.
                Ok(declared) if declared.is_empty() => return ObjectReadResults::default(),
                Ok(declared) => remotes = declared,
                Err(err) => fail_missing(&mut candidates, err),
            }
        }
        if !remotes.is_empty() {
            let _recovery = self.recovery.lock().unwrap();
            if self.recovery_epoch.load(Ordering::Acquire) != epoch {
                self.recheck_candidates(&mut candidates);
            }
            if self.fetch_candidate_pass(&remotes, &mut candidates, None, &mut diagnostics) {
                self.recovery_epoch.fetch_add(1, Ordering::Release);
            }
            let still_missing = candidates
                .iter()
                .filter(|c| matches!(c.state, RecoveryState::Missing))
                .count();
            let context = self.subprocess_context();
            let mut classified = HashSet::new();
            let mut retry = HashSet::new();
            for read in &request.required {
                let index = positions[&read.id];
                if matches!(candidates[index].state, RecoveryState::Missing) {
                    retry.insert(index);
                }
            }
            for marker in &request.markers {
                for read in marker {
                    let index = positions[&read.id];
                    let candidate = &mut candidates[index];
                    if matches!(candidate.state, RecoveryState::Missing) && classified.insert(index)
                    {
                        candidate.state =
                            self.classify_candidate(&context, candidate.id, &mut diagnostics);
                    }
                    if matches!(
                        candidate.state,
                        RecoveryState::NotFound | RecoveryState::Failed(_)
                    ) {
                        break;
                    }
                    if matches!(candidate.state, RecoveryState::Missing) {
                        retry.insert(index);
                    }
                }
            }
            retry.retain(|&index| matches!(candidates[index].state, RecoveryState::Missing));
            if !retry.is_empty()
                && retry.len() < still_missing
                && self.fetch_candidate_pass(
                    &remotes,
                    &mut candidates,
                    Some(&retry),
                    &mut diagnostics,
                )
            {
                self.recovery_epoch.fetch_add(1, Ordering::Release);
            }
        }
        let mut results = ObjectReadResults::default();
        let diagnostics = candidates
            .iter()
            .any(|candidate| matches!(candidate.state, RecoveryState::Missing))
            .then(|| Arc::new(RecoveryDiagnostics(diagnostics.join("\n"))));
        for read in reads() {
            match &candidates[positions[&read.id]].state {
                RecoveryState::Ready => {}
                RecoveryState::NotFound => {
                    results.record(*read, Err(not_found_err(read.id.object_id())));
                }
                RecoveryState::Failed(err) => {
                    results.record_shared(*read, err.clone());
                }
                RecoveryState::Missing => {
                    results.record(
                        *read,
                        Err(to_read_object_err(
                            diagnostics
                                .as_ref()
                                .expect("a missing object has diagnostics")
                                .clone(),
                            read.id.object_id(),
                        )),
                    );
                }
            }
        }
        results
    }
}

/// Whether the configuration declares a promisor remote.
///
/// It reads no value: Git reads `remote.<name>.promisor` as a boolean only when
/// it needs its promisor remotes, so an invalid value does not stop a command
/// that needs no recovery. It is true whenever `promisor_remotes()` can
/// register a remote, so both must read the same declarations.
pub(super) fn declares_promisor_remote(repo: &gix::Repository) -> bool {
    let snapshot = repo.config_snapshot();
    let config = snapshot.plumbing();
    config.sections().any(|section| {
        let header = section.header();
        header.name().eq_ignore_ascii_case(b"remote")
            && header.subsection_name().is_some()
            && (section.contains_value_name("promisor")
                || section.contains_value_name("partialclonefilter"))
    }) || partial_clone_extension_remote(config).is_some()
}

/// The remote that `extensions.partialclone` names, which Git counts as a
/// promisor remote.
fn partial_clone_extension_remote(config: &gix::config::File) -> Option<BString> {
    config
        .string("extensions.partialclone")
        .filter(|name| !name.is_empty())
}

/// Returns the promisor remotes in Git's order.
///
/// It reads their declarations as Git does once it needs them. Git registers a
/// remote at the first true promisor or filter declaration; later false
/// declarations do not unregister it. The extension's remote is last. Use
/// resolved config so includes and declaration order are retained. A promisor
/// value that is not a boolean is an error, as in Git.
fn promisor_remotes(repo: &gix::Repository) -> Result<Vec<BString>, PromisorConfigError> {
    use gix::config::parse::EventRef;

    let snapshot = repo.config_snapshot();
    let config = snapshot.plumbing();
    let mut remotes: Vec<BString> = Vec::new();
    for section in config.sections() {
        let header = section.header();
        if !header.name().eq_ignore_ascii_case(b"remote") {
            continue;
        }
        let Some(name) = header.subsection_name() else {
            continue;
        };
        let mut register = section.contains_value_name("partialclonefilter");
        if section.contains_value_name("promisor") {
            // Body's key/value iterator loses implicit-vs-empty booleans.
            // Inspect this section's syntax with the existing config parser.
            let bytes = section.to_bstring();
            let events =
                gix::config::parse::Events::from_bytes(&bytes, None).map_err(|source| {
                    PromisorConfigError::Parse {
                        remote: name.to_owned(),
                        source,
                    }
                })?;
            let mut promisor = false;
            let mut separator = false;
            let mut continued: Vec<u8> = Vec::new();
            for event in events.iter() {
                match event {
                    EventRef::SectionValueName(key) => {
                        promisor = key.eq_ignore_ascii_case(b"promisor");
                        separator = false;
                        continued.clear();
                    }
                    EventRef::KeyValueSeparator => separator = true,
                    EventRef::ValueNotDone(value) if promisor => {
                        continued.extend_from_slice(value);
                    }
                    EventRef::Value(value) | EventRef::ValueDone(value) if promisor => {
                        continued.extend_from_slice(value);
                        if separator {
                            let value = gix::config::value::normalize(&continued);
                            let flag =
                                gix::config::Boolean::try_from(&*value).map_err(|source| {
                                    PromisorConfigError::InvalidBoolean {
                                        remote: name.to_owned(),
                                        value: BString::from(&*value),
                                        source: source.into(),
                                    }
                                })?;
                            register |= bool::from(flag);
                        } else {
                            // A value name without `=` is true.
                            register = true;
                        }
                        continued.clear();
                    }
                    _ => {}
                }
            }
        }
        if register && !remotes.iter().any(|remote| remote.as_bstr() == name) {
            remotes.push(name.to_owned());
        }
    }
    if let Some(name) = partial_clone_extension_remote(config) {
        remotes.retain(|remote| remote != &name);
        remotes.push(name);
    }
    Ok(remotes)
}

fn expected_object_kind(id: ObjectIdRef<'_>) -> gix::objs::Kind {
    match id {
        ObjectIdRef::Tree(_) => gix::objs::Kind::Tree,
        ObjectIdRef::File(_) | ObjectIdRef::Symlink(_) => gix::objs::Kind::Blob,
    }
}

pub(super) fn validate_object_kind(
    kind: gix::objs::Kind,
    id: ObjectIdRef<'_>,
) -> BackendResult<()> {
    let expected = expected_object_kind(id);
    if kind == expected {
        Ok(())
    } else {
        Err(to_read_object_err(
            format!("Expected {expected}, found {kind}"),
            id.object_id(),
        ))
    }
}

pub(super) fn find_local_checked<T, E>(
    repo: &gix::Repository,
    id: &(impl ObjectId + ?Sized),
    mut lookup: impl FnMut() -> Result<Option<T>, E>,
) -> BackendResult<Option<T>>
where
    E: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    if let Some(value) = lookup().map_err(|err| to_read_object_err(err, id))? {
        return Ok(Some(value));
    }
    if verify_loose_object_access(repo, id)? {
        // An object could have arrived between the lookup and the fallible
        // loose-path check. Recheck without replacing any existing handle.
        return lookup().map_err(|err| to_read_object_err(err, id));
    }
    Ok(None)
}

fn object_available(repo: &gix::Repository, id: ObjectIdRef<'_>) -> BackendResult<bool> {
    let oid = validate_git_object_id(repo, id.object_id())?;
    let Some(header) = find_local_checked(repo, id.object_id(), || repo.try_find_header(oid))?
    else {
        return Ok(false);
    };
    validate_object_kind(header.kind(), id)?;
    Ok(true)
}

/// gix's loose `contains` uses is_file(), which suppresses EACCES. Before
/// treating a miss as absence, perform fallible checks in every object DB.
fn verify_loose_object_access(
    repo: &gix::Repository,
    id: &(impl ObjectId + ?Sized),
) -> BackendResult<bool> {
    let store = repo.objects.store_ref();
    let alternates = store
        .alternate_db_paths()
        .map_err(|err| to_read_object_err(err, id))?;
    let hex = id.hex();
    let mut found = false;
    for directory in std::iter::once(store.path()).chain(alternates.iter().map(PathBuf::as_path)) {
        let metadata = fs::metadata(directory).map_err(|err| to_read_object_err(err, id))?;
        if !metadata.is_dir() {
            return Err(to_read_object_err(
                format!(
                    "Object database is not a directory: {}",
                    directory.display()
                ),
                id,
            ));
        }
        let path = directory.join(&hex[..2]).join(&hex[2..]);
        match fs::File::open(&path) {
            Ok(file) => {
                if !file
                    .metadata()
                    .map_err(|err| to_read_object_err(err, id))?
                    .is_file()
                {
                    return Err(to_read_object_err(
                        format!("Loose object is not a file: {}", path.display()),
                        id,
                    ));
                }
                found = true;
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(to_read_object_err(err, id)),
        }
    }
    Ok(found)
}
