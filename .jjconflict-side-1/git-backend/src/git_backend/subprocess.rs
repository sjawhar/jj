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

//! The two Git subprocesses of partial-clone recovery: a fetch of objects by
//! ID from a promisor remote, and a local classification of one object.

use std::io;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::Child;
use std::process::Command;
use std::process::Output;
use std::process::Stdio;
use std::thread;

use gix::bstr::BStr;
use gix::bstr::ByteSlice as _;
use jj_local_util::subprocess_util::suppress_console_window;
use thiserror::Error;

/// Error from a Git subprocess of the recovery.
#[derive(Error, Debug)]
pub(super) enum RecoveryGitError {
    #[error("Could not execute the git process, found in the OS path '{path}'")]
    SpawnInPath {
        path: PathBuf,
        #[source]
        error: io::Error,
    },
    #[error("Could not execute git process at specified path '{path}'")]
    Spawn {
        path: PathBuf,
        #[source]
        error: io::Error,
    },
    #[error("Failed to wait for the git process")]
    Wait(#[source] io::Error),
    #[error("Git process failed: {0}")]
    External(String),
}

/// Runs Git commands against one repository.
pub(super) struct RecoveryGit {
    git_dir: PathBuf,
    executable_path: PathBuf,
}

impl RecoveryGit {
    pub(super) fn new(git_dir: impl Into<PathBuf>, executable_path: impl Into<PathBuf>) -> Self {
        Self {
            git_dir: git_dir.into(),
            executable_path: executable_path.into(),
        }
    }

    /// Creates the Git command, with the settings that jj-lib's other Git
    /// subprocesses use.
    fn create_command(&self) -> Command {
        let mut git_cmd = Command::new(&self.executable_path);
        suppress_console_window(&mut git_cmd);
        git_cmd
            // The macOS `fsmonitor--daemon` interferes with subprocesses
            // (https://github.com/jj-vcs/jj/issues/6440).
            .args(["-c", "core.fsmonitor=false"])
            // `submodule.recurse` would fetch submodules too (#7565).
            .args(["-c", "submodule.recurse=false"])
            .arg("--git-dir")
            .arg(&self.git_dir)
            // Disable translation so the output can be parsed.
            .env_remove("LC_ALL")
            .env_remove("LANGUAGE")
            .env("LC_MESSAGES", "C")
            .stdin(Stdio::null())
            .stderr(Stdio::piped());
        git_cmd
    }

    fn spawn_cmd(&self, mut git_cmd: Command) -> Result<Child, RecoveryGitError> {
        tracing::debug!(cmd = ?git_cmd, "spawning a git subprocess");
        git_cmd.spawn().map_err(|error| {
            if self.executable_path.is_absolute() {
                RecoveryGitError::Spawn {
                    path: self.executable_path.clone(),
                    error,
                }
            } else {
                RecoveryGitError::SpawnInPath {
                    path: self.executable_path.clone(),
                    error,
                }
            }
        })
    }

    /// Retrieves objects without updating refs or applying configured refmaps.
    /// Trees and blobs are sent separately by the caller, trees first.
    pub(super) fn fetch_objects(
        &self,
        remote: &BStr,
        ids: &[gix::ObjectId],
    ) -> Result<Output, RecoveryGitError> {
        let mut command = self.create_command();
        let remote = remote.to_os_str().map_err(|err| {
            RecoveryGitError::External(format!("Non-UTF-8 promisor remote name: {err}"))
        })?;
        command
            .args(["-c", "fetch.negotiationAlgorithm=noop", "fetch"])
            .arg(remote)
            .args([
                "--no-tags",
                "--no-write-fetch-head",
                "--recurse-submodules=no",
                "--filter=blob:none",
                "--refmap=",
                "--stdin",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        wait_with_object_ids(self.spawn_cmd(command)?, ids)
    }

    /// Asks Git's local promisor machinery about one missing content-derived
    /// ID. Transport refusal prevents Git's lazy fetch from changing refs.
    pub(super) fn classify_object(&self, id: gix::ObjectId) -> Result<Output, RecoveryGitError> {
        let mut command = self.create_command();
        command
            .args(["cat-file", "--batch-check"])
            .env("GIT_ALLOW_PROTOCOL", "")
            .env("GIT_NO_LAZY_FETCH", "0")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        wait_with_object_ids(self.spawn_cmd(command)?, &[id])
    }
}

/// The only classifications established by cat-file's stdout and exit status.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CatFileClassification {
    Missing,
    Present,
    Unresolved,
}

pub(super) fn parse_cat_file_classification(
    output: &Output,
    id: gix::ObjectId,
    kind: gix::objs::Kind,
) -> Result<CatFileClassification, RecoveryGitError> {
    if output.status.code() == Some(128) && output.stdout.is_empty() {
        return Ok(CatFileClassification::Unresolved);
    }
    if output.status.success() {
        if output.stdout == format!("{id} missing\n").as_bytes() {
            return Ok(CatFileClassification::Missing);
        }
        let prefix = format!("{id} {kind} ");
        if let Some(size) = output.stdout.strip_prefix(prefix.as_bytes())
            && let Some(size) = size.strip_suffix(b"\n")
            && size.iter().all(u8::is_ascii_digit)
            && size
                .to_str()
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .is_some()
        {
            return Ok(CatFileClassification::Present);
        }
    }
    Err(RecoveryGitError::External(format!(
        "Invalid cat-file classification for {id} ({kind}): {}; stdout: {:?}; stderr: {}",
        output.status,
        BStr::new(&output.stdout),
        BStr::new(&output.stderr),
    )))
}

/// Writes stdin while `wait_with_output()` collects the child's output.
///
/// An early rejection's BrokenPipe never replaces the child's failure status and
/// stderr.
fn wait_with_object_ids(
    mut child: Child,
    ids: &[gix::ObjectId],
) -> Result<Output, RecoveryGitError> {
    thread::scope(|scope| {
        let mut stdin = io::BufWriter::new(child.stdin.take().expect("stdin should be piped"));
        let writer = scope.spawn(move || -> io::Result<()> {
            for id in ids {
                writeln!(stdin, "{id}")?;
            }
            stdin.flush()
        });
        let output = child.wait_with_output().map_err(RecoveryGitError::Wait);
        let written = writer.join().expect("stdin writer should not panic");
        let output = output?;
        if let Err(error) = written
            && output.status.success()
        {
            return Err(RecoveryGitError::External(format!(
                "Failed to write object IDs: {error}; {}; stderr: {}",
                output.status,
                BStr::new(&output.stderr),
            )));
        }
        Ok(output)
    })
}

#[cfg(test)]
mod tests {
    use std::process::ExitStatus;

    use super::*;

    fn exit_status_from_code(code: u8) -> ExitStatus {
        #[cfg(unix)]
        use std::os::unix::process::ExitStatusExt as _; // i32
        #[cfg(windows)]
        use std::os::windows::process::ExitStatusExt as _; // u32
        #[cfg(unix)]
        let raw = i32::from(code) << 8;
        #[cfg(windows)]
        let raw = u32::from(code);
        ExitStatus::from_raw(raw)
    }

    #[test]
    fn test_parse_cat_file_classification() {
        // Captured with Git 2.47.3 by contrib/test-data/partial-clone/capture.py.
        // Exit statuses are retained alongside the stdout samples in samples.json.
        let absent = gix::ObjectId::from_hex(b"1234567890123456789012345678901234567890").unwrap();
        let blob = gix::ObjectId::from_hex(b"ff6e6b1a505523bd4c9af36bd9d70d136872b225").unwrap();
        let tree = gix::ObjectId::from_hex(b"c59c602e85ad94b5a21ab3f3c4d999891f122af8").unwrap();
        let output = |code, stdout: &[u8]| Output {
            status: exit_status_from_code(code),
            stdout: stdout.to_vec(),
            stderr: b"diagnostic text is not a classification".to_vec(),
        };
        for (id, kind, status, stdout, expected) in [
            (
                absent,
                gix::objs::Kind::Blob,
                0,
                b"1234567890123456789012345678901234567890 missing\n".as_slice(),
                CatFileClassification::Missing,
            ),
            (
                blob,
                gix::objs::Kind::Blob,
                0,
                b"ff6e6b1a505523bd4c9af36bd9d70d136872b225 blob 19\n".as_slice(),
                CatFileClassification::Present,
            ),
            (
                blob,
                gix::objs::Kind::Blob,
                128,
                b"".as_slice(),
                CatFileClassification::Unresolved,
            ),
            (
                tree,
                gix::objs::Kind::Tree,
                128,
                b"".as_slice(),
                CatFileClassification::Unresolved,
            ),
        ] {
            assert_eq!(
                parse_cat_file_classification(&output(status, stdout), id, kind).unwrap(),
                expected
            );
        }
        for (status, stdout) in [
            (1, format!("{absent} missing\n")),
            (128, format!("{absent} missing\n")),
            (0, String::new()),
            (0, format!("{absent} missing\nextra\n")),
            (0, format!("{blob} missing\n")),
            (0, format!("{absent} tree 19\n")),
            (0, format!("{absent} blob invalid\n")),
            (0, format!("{absent} blob 19 extra\n")),
            (0, format!("{absent} blob 19\n\n")),
            (0, format!("{absent} missing")),
            (0, format!("{absent} missing\r\n")),
        ] {
            assert!(
                parse_cat_file_classification(
                    &output(status, stdout.as_bytes()),
                    absent,
                    gix::objs::Kind::Blob,
                )
                .is_err(),
                "accepted {status}: {stdout:?}"
            );
        }
    }
}
