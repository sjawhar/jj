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

//! Real Git stores, deliberately cold after initialization. The tests exercise
//! scalar reads and batched, ordered recovery through the shared Backend/Store
//! API.

use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::Output;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::Barrier;

use futures::AsyncReadExt as _;
use futures::executor::block_on_stream;
use itertools::Itertools as _;
use jj_core::commit::merge_commit_trees_no_resolve as merge_commit_trees_no_resolve_without_repo;
use jj_lib::backend::Backend;
use jj_lib::backend::BackendError;
use jj_lib::backend::CommitId;
use jj_lib::backend::CopyId;
use jj_lib::backend::FileId;
use jj_lib::backend::MergedTreeValue;
use jj_lib::backend::MergedTreeValueExt as _;
use jj_lib::backend::SymlinkId;
use jj_lib::backend::TreeId;
use jj_lib::backend::TreeValue;
#[cfg(unix)]
use jj_lib::config::ConfigLayer;
#[cfg(unix)]
use jj_lib::config::ConfigSource;
use jj_lib::conflict_labels::ConflictLabels;
use jj_lib::conflicts::ConflictMarkerStyle;
use jj_lib::conflicts::ConflictMaterializeOptions;
use jj_lib::conflicts::choose_materialized_conflict_marker_len;
use jj_lib::conflicts::extract_as_single_hunk;
use jj_lib::conflicts::materialize_merge_result_to_bytes;
use jj_lib::conflicts::parse_conflict;
use jj_lib::conflicts::update_from_content;
use jj_lib::default_backend_factories::git_backend_settings;
use jj_lib::git;
use jj_lib::git::GitImportOptions;
use jj_lib::git_backend::GitBackend;
use jj_lib::merge::Merge;
use jj_lib::merged_tree::MergedTree;
use jj_lib::object_id::ObjectId as _;
use jj_lib::object_read::ObjectIdRef;
use jj_lib::object_read::ObjectRead;
use jj_lib::object_read::ObjectRequest;
use jj_lib::ref_name::WorkspaceName;
use jj_lib::repo::ReadonlyRepo;
use jj_lib::repo::Repo as _;
use jj_lib::repo_path::RepoPathBuf;
use jj_lib::rewrite::CommitWithSelection;
use jj_lib::rewrite::merge_commit_trees;
use jj_lib::rewrite::squash_commits;
use jj_lib::rewrite::steps_writing_trees;
use jj_lib::secret_backend::SecretBackend;
use jj_lib::settings::UserSettings;
use jj_lib::store::Store;
use jj_lib::virtual_base::holds_prepared_terms;
use jj_lib::virtual_base::holds_terms;
use jj_lib::virtual_base::virtual_base_terms;
use jj_lib::virtual_base::virtual_merge_base;
use jj_lib::workspace::Workspace;
use pollster::FutureExt as _;
use testutils::CommitBuilderExt as _;
use testutils::PaddedTreeBuilder;
use testutils::TestRepo;
use testutils::TestRepoBackend;
use testutils::TestResult;
use testutils::TestTreeBuilder;
use testutils::repo_path;
use testutils::repo_path_buf;
use testutils::repo_path_component;

const FILE_BYTES: &[u8] = b"first line\nunchanged middle\nlast line\n";
const LINK_TARGET: &str = "nested/old name";
const ROWS: [&str; 10] = [
    "ordinary-file",
    "symlink",
    "file-header",
    "root-tree",
    "nested-tree",
    "copy-root-and-subtree",
    "similarity-blob",
    "colocated-index",
    "conflict-tree-write",
    "virtual-base-term",
];

#[cfg(unix)]
const LOGGING_GIT_SHIM: &str = r#"#!/bin/sh
ev=$EVIDENCE
git_dir=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--git-dir" ]; then
    git_dir="$a"
    break
  fi
  prev="$a"
done
snapshot_refs() {
  if [ -n "$git_dir" ]; then
    GIT_NO_LAZY_FETCH=1 git --git-dir "$git_dir" for-each-ref \
      --format='%(refname) %(objectname)' >"$1.refs"
    if [ -f "$git_dir/FETCH_HEAD" ]; then
      cp "$git_dir/FETCH_HEAD" "$1.fetch_head"
    fi
  fi
}
case " $* " in
  *' fetch '*' --stdin '*)
    input="$ev/fetch-$$.stdin"
    cat >"$input"
    printf '%s\n' "$$" >>"$ev/fetch-order"
    snapshot_refs "$ev/fetch-$$.before"
    GIT_TRACE2_EVENT="$ev/fetch.trace2" git "$@" <"$input"
    rc=$?
    snapshot_refs "$ev/fetch-$$.after"
    exit "$rc"
    ;;
  *' cat-file --batch-check '*)
    input="$ev/classify-$$.stdin"
    cat >"$input"
    snapshot_refs "$ev/classify-$$.before"
    GIT_TRACE2_EVENT="$ev/fetch.trace2" \
      sh -c 'printf "%s\n" "$$" >"$1"; shift; exec git "$@"' _ "$ev/classify-$$.cpid" "$@" \
      <"$input"
    rc=$?
    snapshot_refs "$ev/classify-$$.after"
    cpid=$(cat "$ev/classify-$$.cpid")
    {
      printf 'pid=%s\n' "$$"
      printf 'child_pid=%s\n' "$cpid"
      printf 'status=%s\n' "$rc"
      printf 'allow_protocol=%s\n' "${GIT_ALLOW_PROTOCOL-__UNSET__}"
      printf 'no_lazy_fetch=%s\n' "${GIT_NO_LAZY_FETCH-__UNSET__}"
    } >"$ev/classify-$$.meta"
    printf '%s\n' "$$" >>"$ev/classify-order"
    exit "$rc"
    ;;
  *)
    exec env GIT_TRACE2_EVENT="$ev/fetch.trace2" git "$@"
    ;;
esac
"#;

#[cfg(unix)]
fn json_str_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":\"");
    let rest = line.split_once(&needle)?.1;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

#[cfg(unix)]
fn json_i32_field(line: &str, key: &str) -> Option<i32> {
    let needle = format!("\"{key}\":");
    let rest = line.split_once(&needle)?.1;
    let digits: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().ok()
}

#[cfg(unix)]
fn trace_sid_pid(sid: &str) -> Option<u32> {
    let last = sid.rsplit('/').next()?;
    let hex = last.rsplit_once("-P")?.1;
    u32::from_str_radix(hex, 16).ok()
}

#[cfg(unix)]
fn parse_kv_meta(text: &str) -> HashMap<String, String> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

#[cfg(unix)]
fn assert_process_refs_unchanged(evidence: &Path, kind: &str, pid: &str) {
    for suffix in ["refs", "fetch_head"] {
        let before = fs::read(evidence.join(format!("{kind}-{pid}.before.{suffix}"))).ok();
        let after = fs::read(evidence.join(format!("{kind}-{pid}.after.{suffix}"))).ok();
        assert_eq!(
            before,
            after,
            "{kind} pid {pid} mutated {suffix} in {}",
            evidence.display()
        );
    }
}

fn git_output(path: &Path, args: &[&str]) -> Output {
    Command::new("git")
        .arg("-C")
        .arg(path)
        .args(args)
        .env("GIT_NO_LAZY_FETCH", "1")
        .output()
        .unwrap()
}

fn git_ok(path: &Path, args: &[&str]) -> Vec<u8> {
    let output = git_output(path, args);
    assert!(
        output.status.success(),
        "git {args:?}: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn backend(repo: &ReadonlyRepo) -> &GitBackend {
    repo.store().backend_impl().unwrap()
}

fn read_bytes(backend: &dyn Backend, id: &FileId) -> TestResult<Vec<u8>> {
    let mut reader = backend.read_file(repo_path("f"), id).block_on()?;
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).block_on()?;
    Ok(bytes)
}

/// Returns the message of `error` and of each of its sources, one per line.
fn error_chain(error: &(dyn std::error::Error + 'static)) -> String {
    std::iter::successors(Some(error), |error| error.source()).join("\n")
}

fn file_value(id: &FileId) -> TreeValue {
    TreeValue::File {
        id: id.clone(),
        executable: false,
        copy_id: CopyId::placeholder(),
    }
}

struct Source {
    test_repo: TestRepo,
    b: CommitId,
    x: CommitId,
    b_tree: TreeId,
    x_tree: TreeId,
    nested: TreeId,
    f: FileId,
    link: SymlinkId,
    packs: Vec<(FileId, Vec<u8>)>,
    marker_tree: TreeId,
    left_tree: TreeId,
    right_tree: TreeId,
    marker_terms: Vec<FileId>,
}

impl Source {
    fn new() -> Self {
        let test_repo = TestRepo::init_with_backend(TestRepoBackend::Git);
        let store = test_repo.repo.store();
        let source_backend = backend(&test_repo.repo);
        let git_repo = source_backend.git_repo();
        let path = source_backend.git_repo_path();
        git_ok(path, &["config", "uploadpack.allowFilter", "true"]);
        git_repo
            .write_object(gix::objs::Tree {
                entries: Vec::new(),
            })
            .unwrap();
        let e = testutils::git::write_commit(
            &git_repo,
            "refs/heads/E",
            gix::ObjectId::from_bytes_or_panic(store.empty_tree_id().as_bytes()),
            "E",
            &[],
        );
        testutils::git::set_symbolic_reference(&git_repo, "HEAD", "refs/heads/E");
        let f = testutils::write_file(
            store,
            repo_path("f"),
            std::str::from_utf8(FILE_BYTES).unwrap(),
        );
        let packs: Vec<_> = (0..84)
            .map(|i| {
                let data = format!("distinct pack input {i:03}\n").into_bytes();
                let id = store
                    .write_file(repo_path("f"), &mut data.as_slice())
                    .block_on()
                    .unwrap();
                (id, data)
            })
            .collect();
        let marker_terms: Vec<_> = packs[..3].iter().map(|(id, _)| id.clone()).collect();
        let base = Merge::from_vec(
            marker_terms
                .iter()
                .map(|id| Some(file_value(id)))
                .collect::<Vec<_>>(),
        );
        let parent1 = Merge::normal(file_value(&packs[3].0));
        let parent2 = Merge::normal(file_value(&packs[4].0));
        let marker = virtual_merge_base(
            store,
            repo_path("f"),
            &base,
            &ConflictLabels::unlabeled(),
            &parent1,
            &parent2,
        )
        .block_on()
        .unwrap();
        let TreeValue::File { id: marker_id, .. } = marker else {
            panic!("virtual_merge_base did not write a file");
        };
        let marker_bytes = read_bytes(source_backend, &marker_id).unwrap();
        assert_eq!(virtual_base_terms(&marker_bytes), Some(base));
        let mut b = TestTreeBuilder::new(store.clone());
        let mut x = TestTreeBuilder::new(store.clone());
        for builder in [&mut b, &mut x] {
            builder.file(repo_path("f"), FILE_BYTES);
            builder
                .file(repo_path("run"), "#!/bin/sh\nprintf fixture\\n\n")
                .executable(true);
            builder.symlink(repo_path("link"), LINK_TARGET);
            builder.file(repo_path("marker"), &marker_bytes);
            builder.file(repo_path("private"), "secret\n");
            builder.file(repo_path("secret-path"), "private path, ordinary content\n");
            for (i, (_, bytes)) in packs.iter().enumerate() {
                builder.file(
                    &RepoPathBuf::from_internal_string(format!("packs/file-{i:03}")).unwrap(),
                    bytes,
                );
            }
        }
        let old_bytes = (0..30).fold(String::new(), |mut content, i| {
            writeln!(content, "similarity line {i:02}").unwrap();
            content
        });
        b.file(repo_path("nested/old name"), &old_bytes);
        x.file(
            repo_path("f"),
            b"X first line\nunchanged middle\nlast line\n",
        );
        x.file(
            repo_path("nested/new name"),
            old_bytes.replace("line 15", "edit 15"),
        );
        let b_tree = b.write_single_tree();
        let x_tree = x.write_single_tree();
        let b_id = testutils::git::write_commit(
            &git_repo,
            "refs/heads/B",
            gix::ObjectId::from_bytes_or_panic(b_tree.id().as_bytes()),
            "B",
            &[e],
        );
        let x_id = testutils::git::write_commit(
            &git_repo,
            "refs/heads/X",
            gix::ObjectId::from_bytes_or_panic(x_tree.id().as_bytes()),
            "X",
            &[b_id],
        );
        let mut term_trees = Vec::new();
        for (name, bytes) in [
            ("Marker", marker_bytes.as_slice()),
            ("Left", packs[3].1.as_slice()),
            ("Right", packs[4].1.as_slice()),
        ] {
            let mut builder = TestTreeBuilder::new(store.clone());
            builder.file(repo_path("f"), bytes);
            let tree = builder.write_single_tree();
            testutils::git::write_commit(
                &git_repo,
                &format!("refs/heads/{name}"),
                gix::ObjectId::from_bytes_or_panic(tree.id().as_bytes()),
                name,
                &[b_id],
            );
            term_trees.push(tree.id().clone());
        }
        let TreeValue::Tree(nested) = b_tree.data().value(repo_path_component("nested")).unwrap()
        else {
            panic!("fixture lost its nested tree");
        };
        let link = store
            .write_symlink(repo_path("link"), LINK_TARGET)
            .block_on()
            .unwrap();
        Self {
            b: CommitId::from_bytes(b_id.as_bytes()),
            x: CommitId::from_bytes(x_id.as_bytes()),
            b_tree: b_tree.id().clone(),
            x_tree: x_tree.id().clone(),
            nested: nested.clone(),
            f,
            link,
            packs,
            marker_tree: term_trees[0].clone(),
            left_tree: term_trees[1].clone(),
            right_tree: term_trees[2].clone(),
            marker_terms,
            test_repo,
        }
    }

    fn path(&self) -> &Path {
        backend(&self.test_repo.repo).git_repo_path()
    }

    fn cold(&self, filter: &str, name: &str) -> TestResult<Cold> {
        self.clone_repo(Some(filter), name)
    }

    fn clone_repo(&self, filter: Option<&str>, name: &str) -> TestResult<Cold> {
        let root = self.test_repo.env.root().join(name);
        let url = format!("file://{}", self.path().display());
        let mut command = Command::new("git");
        command.args(["clone", "--no-checkout"]);
        if let Some(filter) = filter {
            command.arg(format!("--filter={filter}"));
        }
        let output = command.arg(&url).arg(&root).output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        // Keep all separately fetched packs for the pack-growth assertion.
        git_ok(&root, &["config", "gc.auto", "0"]);
        git_ok(&root, &["config", "maintenance.auto", "false"]);
        // The parent Job can retain evidence beyond TestRepo's TempDir lifetime.
        // Keep a unique output directory for every clone, also under parallel tests.
        let evidence = if let Some(output) = std::env::var_os("JJ_PARTIAL_CLONE_EVIDENCE") {
            fs::create_dir_all(&output)?;
            tempfile::Builder::new()
                .prefix(&format!("{name}-"))
                .tempdir_in(output)?
                .keep()
        } else {
            root.clone()
        };
        let trace = evidence.join("fetch.trace2");
        let config = testutils::base_user_config();
        #[cfg(unix)]
        let config = {
            let mut config = config;
            use std::os::unix::fs::PermissionsExt as _;
            let shim = root.join("configured-git");
            let quote = |s: &str| format!("'{}'", s.replace('\'', "'\\''"));
            fs::write(
                &shim,
                LOGGING_GIT_SHIM.replace("$EVIDENCE", &quote(evidence.to_str().unwrap())),
            )?;
            fs::set_permissions(&shim, fs::Permissions::from_mode(0o755))?;
            let mut layer = ConfigLayer::empty(ConfigSource::User);
            layer.set_value("git.executable-path", shim.to_str().unwrap())?;
            config.add_layer(layer);
            config
        };
        let settings = testutils::user_settings_from_config(config);
        let (workspace, repo) = Workspace::init_external_git(
            &settings,
            &root,
            WorkspaceName::DEFAULT,
            &root.join(".git"),
        )
        .block_on()?;
        let mut tx = repo.start_transaction();
        git::import_refs(
            tx.repo_mut(),
            &GitImportOptions {
                abandon_unreachable_commits: false,
                record_synthetic_predecessors: false,
                remote_auto_track_bookmarks: HashMap::new(),
            },
        )
        .block_on()?;
        let repo = tx.commit("import cold Git commits").block_on()?;
        fs::write(
            evidence.join("cold.inventory"),
            git_ok(
                &root,
                &["rev-list", "--objects", "--missing=print", "--all"],
            ),
        )?;
        Ok(Cold {
            root,
            evidence,
            repo,
            workspace,
            settings,
            trace,
        })
    }

    fn virtual_merge(&self, store: &Arc<Store>) -> TestResult<MergedTree> {
        let tree = |id: &TreeId| MergedTree::resolved(store.clone(), id.clone());
        let conflicted = MergedTree::new(
            store.clone(),
            Merge::from_vec(vec![
                self.left_tree.clone(),
                self.marker_tree.clone(),
                self.right_tree.clone(),
            ]),
            ConflictLabels::unlabeled(),
        );
        Ok(MergedTree::merge(Merge::from_vec(vec![
            (tree(&self.b_tree), "destination".into()),
            (conflicted, "old parents".into()),
            (tree(&self.x_tree), "resolved child".into()),
        ]))
        .block_on()?)
    }

    fn add_outer_marker(&mut self) -> TestResult<Vec<FileId>> {
        let store = self.test_repo.repo.store();
        let inner_tree = store
            .get_tree(RepoPathBuf::root(), &self.marker_tree)
            .block_on()?;
        let Some(TreeValue::File { id: inner, .. }) =
            inner_tree.data().value(repo_path_component("f"))
        else {
            panic!("fixture lost its inner marker");
        };
        let frontier = vec![
            self.packs[5].0.clone(),
            inner.clone(),
            self.packs[6].0.clone(),
        ];
        let base = Merge::from_vec(
            frontier
                .iter()
                .map(|id| Some(file_value(id)))
                .collect::<Vec<_>>(),
        );
        let outer = virtual_merge_base(
            store,
            repo_path("f"),
            &base,
            &ConflictLabels::unlabeled(),
            &Merge::normal(file_value(&self.packs[3].0)),
            &Merge::normal(file_value(&self.packs[4].0)),
        )
        .block_on()?;
        let TreeValue::File { id, .. } = outer else {
            panic!("virtual_merge_base did not write an outer marker");
        };
        let bytes = read_bytes(backend(&self.test_repo.repo), &id)?;
        assert_eq!(virtual_base_terms(&bytes), Some(base));
        let mut builder = TestTreeBuilder::new(store.clone());
        builder.file(repo_path("f"), &bytes);
        let tree = builder.write_single_tree();
        testutils::git::write_commit(
            &backend(&self.test_repo.repo).git_repo(),
            "refs/heads/OuterMarker",
            gix::ObjectId::from_bytes_or_panic(tree.id().as_bytes()),
            "OuterMarker",
            &[gix::ObjectId::from_bytes_or_panic(self.b.as_bytes())],
        );
        self.marker_tree = tree.id().clone();
        Ok(frontier)
    }
}

struct Cold {
    root: PathBuf,
    evidence: PathBuf,
    repo: Arc<ReadonlyRepo>,
    workspace: Workspace,
    settings: UserSettings,
    trace: PathBuf,
}

impl Cold {
    fn backend(&self) -> &GitBackend {
        backend(&self.repo)
    }

    fn missing(&self, id: &impl jj_lib::object_id::ObjectId) {
        let output = git_output(&self.root, &["cat-file", "-e", &id.hex()]);
        writeln!(
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.evidence.join("cold-exact.inventory"))
                .unwrap(),
            "{}: {}; {}",
            id.hex(),
            output.status,
            String::from_utf8_lossy(&output.stderr),
        )
        .unwrap();
        assert!(
            !output.status.success(),
            "fixture unexpectedly warm for {}",
            id.hex()
        );
    }

    fn fetches(&self) -> usize {
        if !self.trace.exists() {
            return 0;
        }
        #[cfg(not(unix))]
        {
            0
        }
        #[cfg(unix)]
        {
            // Exclude only recorded classifiers' proven transport-blocked
            // children, matching contrib/partial-clone-check.py.
            for pid in fs::read_to_string(self.evidence.join("fetch-order"))
                .unwrap_or_default()
                .lines()
            {
                assert_process_refs_unchanged(&self.evidence, "fetch", pid);
            }
            let trace_text = fs::read_to_string(&self.trace).unwrap_or_default();
            let mut names: HashMap<&str, &str> = HashMap::new();
            let mut starts: HashMap<&str, &str> = HashMap::new();
            let mut exits: HashMap<&str, i32> = HashMap::new();
            let mut child_starts: Vec<&str> = Vec::new();
            for line in trace_text.lines() {
                let Some(event) = json_str_field(line, "event") else {
                    continue;
                };
                let Some(sid) = json_str_field(line, "sid") else {
                    continue;
                };
                match event {
                    "cmd_name" => {
                        if let Some(name) = json_str_field(line, "name") {
                            names.insert(sid, name);
                        }
                    }
                    "start" => {
                        starts.insert(sid, line);
                    }
                    "atexit" => {
                        if let Some(code) = json_i32_field(line, "code") {
                            exits.entry(sid).or_insert(code);
                        }
                    }
                    "exit" => {
                        if let Some(code) = json_i32_field(line, "code") {
                            exits.insert(sid, code);
                        }
                    }
                    "child_start" => {
                        child_starts.push(sid);
                    }
                    _ => {}
                }
            }
            let mut classifiers: HashMap<&str, i32> = HashMap::new();
            for pid in fs::read_to_string(self.evidence.join("classify-order"))
                .unwrap_or_default()
                .lines()
            {
                assert_process_refs_unchanged(&self.evidence, "classify", pid);
                let meta = parse_kv_meta(
                    &fs::read_to_string(self.evidence.join(format!("classify-{pid}.meta")))
                        .unwrap(),
                );
                if meta.get("allow_protocol").map(String::as_str) != Some("")
                    || meta.get("no_lazy_fetch").map(String::as_str) != Some("0")
                {
                    continue;
                }
                let Some(child_pid) = meta.get("child_pid").and_then(|s| s.parse::<u32>().ok())
                else {
                    continue;
                };
                let Some(status) = meta.get("status").and_then(|s| s.parse::<i32>().ok()) else {
                    continue;
                };
                for (&sid, &name) in &names {
                    let argv_ok = starts.get(sid).is_some_and(|line| {
                        line.contains("\"cat-file\"") && line.contains("\"--batch-check\"")
                    });
                    if name == "cat-file" && trace_sid_pid(sid) == Some(child_pid) && argv_ok {
                        classifiers.insert(sid, status);
                    }
                }
            }
            let mut fetch_sids: Vec<&str> = names
                .iter()
                .filter_map(|(&sid, &name)| (name == "fetch").then_some(sid))
                .collect();
            fetch_sids.sort_unstable();
            let mut retrievals = Vec::new();
            let mut excluded = Vec::new();
            for sid in fetch_sids {
                let ancestor = classifiers
                    .keys()
                    .copied()
                    .filter(|parent| {
                        sid.starts_with(parent) && sid.as_bytes().get(parent.len()) == Some(&b'/')
                    })
                    .max_by_key(|parent| parent.len());
                let fetch_exit = exits.get(sid).copied().unwrap_or(0);
                let has_child = child_starts.iter().any(|&child_sid| {
                    child_sid == sid
                        || (child_sid.starts_with(sid)
                            && child_sid.as_bytes().get(sid.len()) == Some(&b'/'))
                });
                if let Some(parent) = ancestor
                    && fetch_exit != 0
                    && !has_child
                {
                    excluded.push((sid, fetch_exit, parent, classifiers[parent]));
                } else {
                    retrievals.push(sid);
                }
            }
            let mut accounting = String::from("{\n  \"retrievals\": [\n");
            for (i, sid) in retrievals.iter().enumerate() {
                let comma = if i + 1 < retrievals.len() { "," } else { "" };
                writeln!(accounting, "    \"{sid}\"{comma}").unwrap();
            }
            accounting.push_str("  ],\n  \"excluded_classifier_fetches\": [\n");
            for (i, (fetch_sid, fetch_exit, classifier_sid, classifier_exit)) in
                excluded.iter().enumerate()
            {
                let comma = if i + 1 < excluded.len() { "," } else { "" };
                writeln!(
                    accounting,
                    "    {{\"fetch_sid\": \"{fetch_sid}\", \"fetch_exit\": {fetch_exit}, \
                     \"classifier_sid\": \"{classifier_sid}\", \"classifier_exit\": \
                     {classifier_exit}}}{comma}"
                )
                .unwrap();
            }
            accounting.push_str("  ]\n}\n");
            fs::write(self.evidence.join("fetch-accounting.json"), accounting).unwrap();
            retrievals.len()
        }
    }

    #[cfg(unix)]
    fn classified_ids(&self) -> Vec<String> {
        let mut ids = Vec::new();
        for pid in fs::read_to_string(self.evidence.join("classify-order"))
            .unwrap_or_default()
            .lines()
        {
            assert_process_refs_unchanged(&self.evidence, "classify", pid);
            let meta = parse_kv_meta(
                &fs::read_to_string(self.evidence.join(format!("classify-{pid}.meta"))).unwrap(),
            );
            assert_eq!(
                meta.get("allow_protocol").map(String::as_str),
                Some(""),
                "classifier ran without empty GIT_ALLOW_PROTOCOL: {meta:?}"
            );
            assert_eq!(
                meta.get("no_lazy_fetch").map(String::as_str),
                Some("0"),
                "classifier ran without GIT_NO_LAZY_FETCH=0: {meta:?}"
            );
            let stdin =
                fs::read_to_string(self.evidence.join(format!("classify-{pid}.stdin"))).unwrap();
            let lines: Vec<_> = stdin.lines().collect();
            assert_eq!(
                lines.len(),
                1,
                "classifier was not one process per ID: {stdin:?}"
            );
            ids.push(lines[0].to_owned());
        }
        ids
    }

    fn promisor_packs(&self) -> usize {
        fs::read_dir(self.root.join(".git/objects/pack"))
            .unwrap()
            .map(Result::unwrap)
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|ext| ext == "promisor")
            })
            .count()
    }

    #[cfg(unix)]
    fn fetch_sets(&self) -> Vec<Vec<String>> {
        fs::read_to_string(self.evidence.join("fetch-order"))
            .unwrap_or_default()
            .lines()
            .map(|pid| {
                let input = self.evidence.join(format!("fetch-{pid}.stdin"));
                let mut ids: Vec<_> = fs::read_to_string(input)
                    .unwrap()
                    .lines()
                    .map(str::to_owned)
                    .collect();
                assert!(
                    ids.iter()
                        .all(|id| id.len() == 40 && id.bytes().all(|b| b.is_ascii_hexdigit()))
                );
                ids.sort();
                assert!(
                    !ids.windows(2).any(|pair| pair[0] == pair[1]),
                    "duplicate batch OID"
                );
                ids
            })
            .collect()
    }

    fn hydrate_except(&self, required: &[FileId], excluded: &[FileId]) -> TestResult {
        // blob:none already supplied the metadata. Requesting commits and trees
        // too can filter out wanted blobs and force Git's connectivity fallback.
        let inventory = String::from_utf8(git_ok(
            &self.root,
            &["rev-list", "--objects", "--missing=print", "--all"],
        ))?;
        let missing: HashSet<_> = inventory
            .lines()
            .filter_map(|row| row.strip_prefix('?'))
            .collect();
        let mut ids: Vec<_> = required
            .iter()
            .filter(|id| !excluded.contains(id))
            .map(|id| id.hex())
            .filter(|id| missing.contains(id.as_str()))
            .collect();
        ids.sort();
        ids.dedup();
        assert!(
            !ids.is_empty(),
            "hydration fixture has no missing input blobs"
        );
        let mut child = Command::new("git")
            .arg("-C")
            .arg(&self.root)
            .args([
                "-c",
                "fetch.negotiationAlgorithm=noop",
                "fetch",
                "origin",
                "--no-tags",
                "--no-write-fetch-head",
                "--recurse-submodules=no",
                "--filter=blob:none",
                "--refmap=",
                "--stdin",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut input = child.stdin.take().unwrap();
        for id in &ids {
            writeln!(input, "{id}")?;
        }
        drop(input);
        let output = child.wait_with_output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for id in &ids {
            git_ok(&self.root, &["cat-file", "-e", id]);
        }
        for id in excluded {
            self.missing(id);
        }
        Ok(())
    }
}

fn copy_records(
    backend: &GitBackend,
    source: &Source,
) -> TestResult<Vec<(String, String, FileId)>> {
    let records = backend.get_copy_records(None, &source.b, &source.x)?;
    let mut result = Vec::new();
    // Propagate any stream error instead of ignoring it.
    for record in block_on_stream(records) {
        let record = record?;
        result.push((
            record.target.as_internal_file_string().to_owned(),
            record.source.as_internal_file_string().to_owned(),
            record.source_file,
        ));
    }
    result.sort();
    Ok(result)
}

fn inventory_row(row: &str) -> TestResult {
    let source = Source::new();
    let trees_cold = matches!(
        row,
        "root-tree"
            | "nested-tree"
            | "copy-root-and-subtree"
            | "colocated-index"
            | "conflict-tree-write"
    );
    let cold = source.cold(if trees_cold { "tree:0" } else { "blob:none" }, "cold")?;
    let warm = backend(&source.test_repo.repo);
    match row {
        "ordinary-file" => {
            cold.missing(&source.f);
            assert_eq!(read_bytes(cold.backend(), &source.f)?, FILE_BYTES);
        }
        "symlink" => {
            cold.missing(&source.link);
            assert_eq!(
                cold.backend()
                    .read_symlink(repo_path("link"), &source.link)
                    .block_on()?,
                LINK_TARGET
            );
        }
        "file-header" => {
            cold.missing(&source.f);
            assert_eq!(
                cold.backend()
                    .file_size(repo_path("f"), &source.f)
                    .block_on()?,
                Some(FILE_BYTES.len() as u64)
            );
        }
        "root-tree" => {
            cold.missing(&source.b_tree);
            assert_eq!(
                cold.backend()
                    .read_tree(repo_path(""), &source.b_tree)
                    .block_on()?,
                warm.read_tree(repo_path(""), &source.b_tree).block_on()?
            );
        }
        "nested-tree" => {
            cold.missing(&source.b_tree);
            cold.missing(&source.nested);
            let tree = MergedTree::resolved(cold.repo.store().clone(), source.b_tree.clone());
            let value = tree.path_value(repo_path("nested/old name")).block_on()?;
            assert_eq!(
                value,
                MergedTree::resolved(source.test_repo.repo.store().clone(), source.b_tree.clone())
                    .path_value(repo_path("nested/old name"))
                    .block_on()?
            );
            assert_eq!(
                cold.backend()
                    .read_tree(repo_path("nested"), &source.nested)
                    .block_on()?,
                warm.read_tree(repo_path("nested"), &source.nested)
                    .block_on()?
            );
        }
        "copy-root-and-subtree" | "similarity-blob" => {
            if trees_cold {
                cold.missing(&source.b_tree);
                cold.missing(&source.x_tree);
                cold.missing(&source.nested);
            } else {
                let value = MergedTree::resolved(
                    source.test_repo.repo.store().clone(),
                    source.b_tree.clone(),
                )
                .path_value(repo_path("nested/old name"))
                .block_on()?;
                let Some(TreeValue::File { id, .. }) = value.as_resolved().unwrap() else {
                    panic!("missing similarity source");
                };
                cold.missing(id);
            }
            let expected = copy_records(warm, &source)?;
            assert_eq!(
                expected.len(),
                1,
                "warm fixture did not detect a similarity rename"
            );
            assert_eq!(
                (&*expected[0].0, &*expected[0].1),
                ("nested/new name", "nested/old name")
            );
            assert_eq!(copy_records(cold.backend(), &source)?, expected);
        }
        "colocated-index" => {
            cold.missing(&source.b_tree);
            cold.missing(&source.f);
            let mut tx = cold.repo.start_transaction();
            let commit = tx
                .repo_mut()
                .new_commit(
                    vec![source.b.clone()],
                    MergedTree::resolved(cold.repo.store().clone(), source.b_tree.clone()),
                )
                .write_unwrap();
            git::reset_head(
                tx.repo_mut(),
                cold.workspace.workspace_name(),
                &cold.root,
                (None, &commit),
                &[RepoPathBuf::root()],
            )
            .block_on()?;
            let index = git_ok(&cold.root, &["ls-files", "--stage", "-z"]);
            let expected = git_ok(source.path(), &["ls-tree", "-rz", "B"]);
            let mut expected: Vec<_> = expected
                .split(|b| *b == 0)
                .filter(|row| !row.is_empty())
                .map(|row| {
                    let tab = row.iter().position(|b| *b == b'\t').unwrap();
                    let fields: Vec<_> = row[..tab].split(|b| *b == b' ').collect();
                    [fields[0], b" ", fields[2], b" 0\t", &row[tab + 1..]].concat()
                })
                .collect();
            let mut actual: Vec<_> = index
                .split(|b| *b == 0)
                .filter(|row| !row.is_empty())
                .map(|row| row.to_vec())
                .collect();
            expected.sort();
            actual.sort();
            assert_eq!(actual, expected, "index paths, modes, IDs or stages differ");
            cold.missing(&source.f);
        }
        "conflict-tree-write" => {
            cold.missing(&source.b_tree);
            let mut contents = warm.read_commit(&source.b).block_on()?;
            contents.root_tree = Merge::from_vec(vec![
                source.b_tree.clone(),
                source.left_tree.clone(),
                source.x_tree.clone(),
            ]);
            contents.conflict_labels = Merge::from_vec(vec!["B".into(), "base".into(), "X".into()]);
            contents.description = "cold conflict write".into();
            let (expected, _) = warm.write_commit(contents.clone(), None).block_on()?;
            let (actual, _) = cold.backend().write_commit(contents, None).block_on()?;
            assert_eq!(actual, expected, "stored conflict-tree terms differ");
            assert_eq!(
                cold.backend().read_commit(&actual).block_on()?.root_tree,
                warm.read_commit(&expected).block_on()?.root_tree
            );
        }
        "virtual-base-term" => {
            for id in &source.marker_terms {
                cold.missing(id);
            }
            let expected = source.virtual_merge(source.test_repo.repo.store())?;
            let actual = source.virtual_merge(cold.repo.store())?;
            assert_eq!(
                actual.path_value(repo_path("f")).block_on()?,
                expected.path_value(repo_path("f")).block_on()?
            );
            assert_eq!(actual.tree_ids(), expected.tree_ids());
            for id in &source.marker_terms {
                assert!(
                    git_output(&cold.root, &["cat-file", "-e", &id.hex()])
                        .status
                        .success(),
                    "virtual-base expansion did not retrieve named term {id}"
                );
            }
        }
        _ => unreachable!("unregistered inventory row {row}"),
    }
    Ok(())
}

#[test]
fn test_partial_clone_read_path_inventory() {
    fixture_rows(&ROWS, inventory_row);
}

#[test]
fn test_partial_clone_file_size_recovers() -> TestResult {
    inventory_row("file-header")
}

#[test]
fn test_partial_clone_existing_handles_see_fetched_pack() -> TestResult {
    let source = Source::new();
    let cold = source.cold("blob:none", "handles")?;
    cold.missing(&source.f);
    let backend = cold.backend();
    let handle = backend.git_repo();
    handle.find_commit(gix::ObjectId::from_bytes_or_panic(source.b.as_bytes()))?;
    let local = backend
        .write_file(repo_path("local"), &mut b"local warmup\n".as_slice())
        .block_on()?;
    assert_eq!(
        backend.file_size(repo_path("local"), &local).block_on()?,
        Some(13)
    );
    let ready = Barrier::new(2);
    let arrived = Barrier::new(2);
    std::thread::scope(|scope| -> TestResult {
        let thread = scope.spawn(|| -> TestResult {
            // Keep this exact thread, with its existing backend read handle.
            assert_eq!(read_bytes(backend, &local)?, b"local warmup\n");
            ready.wait();
            arrived.wait();
            assert_eq!(read_bytes(backend, &source.f)?, FILE_BYTES);
            assert_eq!(
                backend.file_size(repo_path("f"), &source.f).block_on()?,
                Some(FILE_BYTES.len() as u64)
            );
            Ok(())
        });
        ready.wait();
        let fetched = read_bytes(backend, &source.f);
        arrived.wait();
        fetched?;
        thread.join().unwrap()?;
        Ok(())
    })?;
    let object = handle
        .try_find_object(gix::ObjectId::from_bytes_or_panic(source.f.as_bytes()))?
        .expect("old shared handle did not discover fetched pack");
    assert_eq!(object.kind, gix::object::Kind::Blob);
    assert_eq!(object.data, FILE_BYTES);
    assert_eq!(read_bytes(backend, &source.f)?, FILE_BYTES);
    #[cfg(unix)]
    assert_eq!(
        cold.fetches(),
        1,
        "an old handle fetched the same object twice"
    );
    Ok(())
}

#[test]
fn test_partial_clone_invalid_ids_do_not_fetch() -> TestResult {
    let source = Source::new();
    let cold = source.cold("blob:none", "invalid")?;
    let bad = FileId::new(vec![0xab; 3]);
    let Err(error) = cold.backend().read_file(repo_path("f"), &bad).block_on() else {
        panic!("wrong-length ID was accepted");
    };
    assert!(matches!(error, BackendError::InvalidHashLength { .. }));
    assert!(error.to_string().contains(&bad.hex()));
    let wrong_kind = FileId::from_bytes(source.b.as_bytes());
    let Err(error) = cold
        .backend()
        .read_file(repo_path("f"), &wrong_kind)
        .block_on()
    else {
        panic!("commit object was read as file contents");
    };
    assert!(error.to_string().contains(&wrong_kind.hex()));
    let error = cold
        .backend()
        .file_size(repo_path("f"), &wrong_kind)
        .block_on()
        .unwrap_err();
    assert!(error.to_string().contains(&wrong_kind.hex()));
    assert_eq!(cold.fetches(), 0, "invalid IDs must fail without recovery");
    Ok(())
}

#[test]
fn test_partial_clone_invalid_promisor_value_keeps_full_clone_readable() -> TestResult {
    let source = Source::new();
    let full = source.clone_repo(None, "invalid-promisor-value")?;
    // Git reads promisor configuration only when it needs a promisor: in this
    // full clone, `git log` still exits 0, and only a fetch reports the bad
    // boolean.
    git_ok(&full.root, &["config", "remote.origin.promisor", "maybe"]);
    git_ok(
        &full.root,
        &["log", "-1", "--format=%H", "refs/remotes/origin/X"],
    );
    let loaded = GitBackend::load(
        &git_backend_settings(&full.settings)?,
        &full.workspace.repo_path().join("store"),
    )?;
    assert_eq!(read_bytes(&loaded, &source.f)?, FILE_BYTES);
    Ok(())
}

#[test]
fn test_partial_clone_invalid_promisor_value_fails_on_recovery_only() -> TestResult {
    let source = Source::new();
    let cold = source.cold("blob:none", "invalid-promisor-recovery")?;
    cold.missing(&source.f);
    // In a partial clone too, Git reads this value only when it needs a
    // promisor: `git log` still exits 0, and only a lazy read of a missing
    // blob reports the bad boolean.
    git_ok(&cold.root, &["config", "remote.origin.promisor", "maybe"]);
    git_ok(
        &cold.root,
        &["log", "-1", "--format=%H", "refs/remotes/origin/X"],
    );
    // A backend reads the configuration when it opens. Open a new one, so
    // that it reads the invalid value.
    let loaded = GitBackend::load(
        &git_backend_settings(&cold.settings)?,
        &cold.workspace.repo_path().join("store"),
    )?;
    assert!(loaded.supports_object_recovery());

    // Reads of present objects, and preparations that are empty or that the
    // repository already satisfies, need no recovery.
    let warm = backend(&source.test_repo.repo);
    assert_eq!(
        loaded.read_tree(repo_path(""), &source.b_tree).block_on()?,
        warm.read_tree(repo_path(""), &source.b_tree).block_on()?
    );
    let local = loaded
        .write_file(repo_path("local"), &mut b"local blob\n".as_slice())
        .block_on()?;
    assert_eq!(read_bytes(&loaded, &local)?, b"local blob\n");
    let empty = ObjectRequest::default();
    loaded
        .prefetch_objects(&empty)
        .block_on()
        .check_required(&empty)?;
    let present = ObjectRequest {
        required: vec![
            ObjectRead {
                path: repo_path(""),
                id: ObjectIdRef::Tree(&source.b_tree),
            },
            request_file(&local),
        ],
        markers: Vec::new(),
    };
    loaded
        .prefetch_objects(&present)
        .block_on()
        .check_required(&present)?;

    // A recovery reads the declarations. It fails with the configuration
    // error and the blob's ID and type, and starts no fetch. The promised blob
    // never reads as absent.
    let missing = ObjectRequest {
        required: vec![request_file(&source.f)],
        markers: Vec::new(),
    };
    let prepared = loaded.prefetch_objects(&missing).block_on();
    let check_error = prepared.check(request_file(&source.f)).unwrap_err();
    let Err(read_error) = loaded.read_file(repo_path("f"), &source.f).block_on() else {
        panic!("a promised blob was read with an invalid promisor value");
    };
    let size_error = loaded
        .file_size(repo_path("f"), &source.f)
        .block_on()
        .unwrap_err();
    for error in [check_error, read_error, size_error] {
        let chain = error_chain(&error);
        assert!(
            matches!(error, BackendError::ReadObject { .. }),
            "the invalid value became another error: {chain}"
        );
        let message = error.to_string();
        assert!(
            message.contains(&source.f.hex()) && message.contains("file"),
            "lost the object ID or type: {chain}"
        );
        assert!(
            chain.contains("remote.origin.promisor") && chain.contains("maybe"),
            "lost the configuration error: {chain}"
        );
    }
    assert_eq!(
        cold.fetches(),
        0,
        "an invalid promisor value started a fetch"
    );
    cold.missing(&source.f);
    Ok(())
}

#[cfg(unix)]
#[test]
fn test_partial_clone_permission_errors_do_not_fetch() -> TestResult {
    use std::os::unix::fs::PermissionsExt as _;

    assert_ne!(
        Command::new("id").arg("-u").output()?.stdout,
        b"0\n",
        "permission fixture must run as a non-root user"
    );
    let source = Source::new();
    let cold = source.cold("blob:none", "permissions")?;
    // This locally written blob is loose and reachable in the source too.
    let mut contents = FILE_BYTES;
    let id = cold
        .backend()
        .write_file(repo_path("f"), &mut contents)
        .block_on()?;
    assert_eq!(id, source.f);
    let hex = id.hex();
    let object = cold
        .root
        .join(".git/objects")
        .join(&hex[..2])
        .join(&hex[2..]);
    assert!(
        object.is_file(),
        "permission fixture did not create a loose object"
    );
    struct Restore(PathBuf, fs::Permissions);
    impl Drop for Restore {
        fn drop(&mut self) {
            fs::set_permissions(&self.0, self.1.clone()).unwrap();
        }
    }
    for path in [object.clone(), object.parent().unwrap().to_owned()] {
        let restore = Restore(path.clone(), fs::metadata(&path)?.permissions());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o0))?;
        // A new backend/process-style handle must perform an actual disk lookup.
        let loaded = GitBackend::load(
            &git_backend_settings(&cold.settings)?,
            &cold.workspace.repo_path().join("store"),
        )?;
        let Err(error) = read_bytes(&loaded, &id) else {
            panic!("unreadable object was successfully read");
        };
        let message = format!("{error:?}");
        assert!(message.contains(&hex), "lost object context: {message}");
        assert!(
            message.to_lowercase().contains("permission"),
            "lost permission context: {message}"
        );
        assert_eq!(cold.fetches(), 0, "permission error attempted recovery");
        drop(restore);
    }
    Ok(())
}

#[test]
fn test_partial_clone_concurrent_misses() -> TestResult {
    let source = Source::new();
    let cold = source.cold("blob:none", "concurrent")?;
    let ids = [
        &source.packs[0],
        &source.packs[0],
        &source.packs[1],
        &source.packs[1],
    ];
    for (id, _) in ids {
        cold.missing(id);
    }
    let barrier = Barrier::new(ids.len());
    let packs_before = cold.promisor_packs();
    std::thread::scope(|scope| -> TestResult {
        let threads: Vec<_> = ids
            .into_iter()
            .map(|(id, bytes)| {
                let barrier = &barrier;
                let backend = cold.backend();
                scope.spawn(move || -> TestResult {
                    barrier.wait();
                    assert_eq!(read_bytes(backend, id)?, *bytes);
                    Ok(())
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap()?;
        }
        Ok(())
    })?;
    assert_eq!(
        cold.promisor_packs() - packs_before,
        2,
        "same-ID readers wrote duplicate packs"
    );
    #[cfg(unix)]
    assert_eq!(
        cold.fetches(),
        2,
        "serialized presence re-check did not deduplicate misses"
    );
    Ok(())
}

#[test]
fn test_partial_clone_pack_growth() -> TestResult {
    let source = Source::new();
    let cold = source.cold("blob:none", "packs")?;
    let backend = cold.backend();
    let early = backend.git_repo();
    early.find_commit(gix::ObjectId::from_bytes_or_panic(source.b.as_bytes()))?;
    let local = backend
        .write_file(repo_path("warmup"), &mut b"warmup\n".as_slice())
        .block_on()?;
    backend.file_size(repo_path("warmup"), &local).block_on()?;
    let before = cold.promisor_packs();
    for (id, bytes) in source.packs.iter().take(80) {
        cold.missing(id);
        assert_eq!(read_bytes(backend, id)?, *bytes);
        assert_eq!(
            backend.file_size(repo_path("f"), id).block_on()?,
            Some(bytes.len() as u64)
        );
        let object = early
            .try_find_object(gix::ObjectId::from_bytes_or_panic(id.as_bytes()))?
            .expect("early handle lost a fetched pack");
        assert_eq!(object.kind, gix::object::Kind::Blob);
        assert_eq!(object.data, *bytes);
    }
    assert!(
        cold.promisor_packs() >= before + 80,
        "fixture did not retain 80 new promisor packs"
    );
    std::thread::scope(|scope| -> TestResult {
        let readers: Vec<_> = source.packs[..80]
            .chunks(20)
            .map(|chunk| {
                scope.spawn(move || -> TestResult {
                    for (id, bytes) in chunk {
                        assert_eq!(read_bytes(backend, id)?, *bytes);
                        assert_eq!(
                            backend.file_size(repo_path("f"), id).block_on()?,
                            Some(bytes.len() as u64)
                        );
                    }
                    Ok(())
                })
            })
            .collect();
        for reader in readers {
            reader.join().unwrap()?;
        }
        Ok(())
    })?;
    #[cfg(unix)]
    assert_eq!(
        cold.fetches(),
        80,
        "old handles triggered additional recovery"
    );
    Ok(())
}

#[test]
fn test_partial_clone_secret_backend_preserves_access() -> TestResult {
    let source = Source::new();
    let cold = source.cold("blob:none", "secret")?;
    cold.missing(&source.f);
    SecretBackend::adopt_git_repo(&cold.root);
    let mut workspace = source
        .test_repo
        .env
        .load_workspace(&cold.settings, &cold.root)?;
    let repo = workspace
        .repo_loader()
        .load_at(cold.repo.operation())
        .block_on()?;
    let commit = repo.store().get_commit(&source.b)?;
    workspace
        .check_out(repo.op_id().clone(), None, &commit)
        .block_on()?;
    assert_eq!(fs::read(cold.root.join("f"))?, FILE_BYTES);
    assert!(
        !cold.root.join("private").exists(),
        "secret content was checked out"
    );
    assert!(
        !cold.root.join("secret-path").exists(),
        "denied path was checked out"
    );
    let source_store = source.test_repo.repo.store();
    let tree = MergedTree::resolved(source_store.clone(), source.b_tree.clone());
    let value = tree.path_value(repo_path("private")).block_on()?;
    let Some(TreeValue::File { id, .. }) = value.as_resolved().unwrap() else {
        panic!("missing denied-content fixture");
    };
    let before = cold.fetches();
    let result = repo
        .store()
        .backend()
        .read_file(repo_path("private"), id)
        .block_on();
    assert!(matches!(result, Err(BackendError::ReadAccessDenied { .. })));
    assert!(matches!(
        repo.store()
            .backend()
            .file_size(repo_path("private"), id)
            .block_on(),
        Err(BackendError::ReadAccessDenied { .. })
    ));
    assert_eq!(cold.fetches(), before, "denied content caused a fetch");
    cold.missing(id);

    // The shared prefetch request applies the same policy as scalar reads:
    // only the allowed cold blob reaches Git, and each denied read (by
    // content and by path) keeps its access error for the reader that
    // reaches it.
    let x_value = MergedTree::resolved(source_store.clone(), source.x_tree.clone())
        .path_value(repo_path("f"))
        .block_on()?;
    let Some(TreeValue::File { id: allowed, .. }) = x_value.as_resolved().unwrap() else {
        panic!("missing allowed cold fixture");
    };
    let path_value = tree.path_value(repo_path("secret-path")).block_on()?;
    let Some(TreeValue::File {
        id: path_denied, ..
    }) = path_value.as_resolved().unwrap()
    else {
        panic!("missing denied-path fixture");
    };
    assert_ne!(allowed, id);
    assert_ne!(allowed, path_denied);
    assert_ne!(id, path_denied);
    for cold_id in [allowed, id, path_denied] {
        cold.missing(cold_id);
    }
    let reads = [
        ObjectRead::file(repo_path("f"), allowed),
        ObjectRead::file(repo_path("private"), id),
        ObjectRead::file(repo_path("secret-path"), path_denied),
    ];
    let request = ObjectRequest {
        required: reads.to_vec(),
        markers: Vec::new(),
    };
    assert!(repo.store().supports_object_recovery());
    // The logging shim, and so the fetch record, exists only on Unix.
    #[cfg(unix)]
    let (sets_before, fetches_before) = (cold.fetch_sets(), cold.fetches());
    let outcomes = repo.store().prefetch_objects(&request).block_on();
    outcomes.check(reads[0])?;
    for read in &reads[1..] {
        let result = outcomes.check(*read);
        assert!(
            matches!(result, Err(BackendError::ReadAccessDenied { .. })),
            "denied prefetch read lost its access error: {result:?}"
        );
    }
    // A non-hydrating Git read shows the request itself delivered the allowed
    // bytes, before any scalar read could repair it.
    let x_bytes = b"X first line\nunchanged middle\nlast line\n";
    assert_eq!(
        git_ok(&cold.root, &["cat-file", "blob", &allowed.hex()]),
        x_bytes
    );
    cold.missing(id);
    cold.missing(path_denied);
    #[cfg(unix)]
    {
        assert_eq!(
            cold.fetches(),
            fetches_before + 1,
            "prefetch did not fetch the allowed blob exactly once"
        );
        let sets = cold.fetch_sets();
        assert_eq!(sets[..sets_before.len()], sets_before[..]);
        assert_eq!(
            sets[sets_before.len()..].to_vec(),
            vec![vec![allowed.hex()]],
            "a denied ID reached Git, or the allowed ID was not fetched alone"
        );
    }
    // Scalar readers still enforce access afterwards and fetch nothing.
    for (path, denied) in [
        (repo_path("private"), id),
        (repo_path("secret-path"), path_denied),
    ] {
        assert!(matches!(
            repo.store().backend().read_file(path, denied).block_on(),
            Err(BackendError::ReadAccessDenied { .. })
        ));
        assert!(matches!(
            repo.store().backend().file_size(path, denied).block_on(),
            Err(BackendError::ReadAccessDenied { .. })
        ));
    }
    assert_eq!(read_bytes(repo.store().backend(), allowed)?, x_bytes);
    #[cfg(unix)]
    assert_eq!(
        cold.fetches(),
        fetches_before + 1,
        "reads after the prefetch started another fetch"
    );
    cold.missing(id);
    cold.missing(path_denied);
    Ok(())
}

#[test]
fn test_partial_clone_virtual_base_frontiers() -> TestResult {
    let mut source = Source::new();
    let outer_frontier = source.add_outer_marker()?;
    let cold = source.cold("blob:none", "frontiers")?;
    for id in outer_frontier.iter().chain(&source.marker_terms) {
        cold.missing(id);
    }
    let expected = source.virtual_merge(source.test_repo.repo.store())?;
    let actual = source.virtual_merge(cold.repo.store())?;
    assert_eq!(actual.tree_ids(), expected.tree_ids());
    assert_eq!(
        actual.path_value(repo_path("f")).block_on()?,
        expected.path_value(repo_path("f")).block_on()?
    );
    #[cfg(unix)]
    {
        let batches = cold.fetch_sets();
        for frontier in [&outer_frontier, &source.marker_terms] {
            let mut expected: Vec<_> = frontier.iter().map(|id| id.hex()).collect();
            expected.sort();
            assert_eq!(
                batches.iter().filter(|batch| **batch == expected).count(),
                1,
                "known frontier must be fetched once, together: {expected:?}; actual {batches:?}"
            );
        }
        assert!(
            cold.fetches() <= 8,
            "nested frontier retrieval was not bounded"
        );
    }
    Ok(())
}

#[test]
fn test_partial_clone_virtual_base_fetch_failure_is_error() -> TestResult {
    let source = Source::new();
    let cold = source.cold("blob:none", "virtual-failure")?;
    let mut required = source.marker_terms.clone();
    for tree_id in [
        &source.b_tree,
        &source.x_tree,
        &source.marker_tree,
        &source.left_tree,
        &source.right_tree,
    ] {
        let tree = backend(&source.test_repo.repo)
            .read_tree(repo_path(""), tree_id)
            .block_on()?;
        let Some(TreeValue::File { id, .. }) = tree.value(repo_path_component("f")) else {
            panic!("virtual-base fixture lost its file input");
        };
        required.push(id.clone());
    }
    cold.hydrate_except(&required, &source.marker_terms)?;
    cold.missing(&source.packs[7].0);
    let absent = cold.root.join("absent-promisor");
    git_ok(
        &cold.root,
        &["remote", "set-url", "origin", absent.to_str().unwrap()],
    );
    let error = source.virtual_merge(cold.repo.store()).unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<BackendError>(),
            Some(BackendError::ReadObject { .. })
        ),
        "promised VB term became not-found/plain content: {error:?}"
    );
    let text = format!("{error:?}");
    assert!(
        source
            .marker_terms
            .iter()
            .any(|id| text.contains(&id.hex())),
        "lost missing term ID: {text}"
    );
    assert!(text.contains("fatal:"), "lost Git error: {text}");
    git_ok(
        &cold.root,
        &[
            "remote",
            "set-url",
            "origin",
            &format!("file://{}", source.path().display()),
        ],
    );
    let actual = source.virtual_merge(cold.repo.store())?;
    let expected = source.virtual_merge(source.test_repo.repo.store())?;
    assert_eq!(
        actual.tree_ids(),
        expected.tree_ids(),
        "same-process transport restoration failed"
    );
    Ok(())
}

fn fixture_tree(store: &Arc<Store>, entries: &[(RepoPathBuf, TreeValue)]) -> TestResult<TreeId> {
    let mut builder = PaddedTreeBuilder::new(store.empty_merged_tree());
    for (path, value) in entries {
        builder.set_or_remove(path.clone(), Some(value.clone()));
    }
    let tree = builder.write_tree().block_on()?;
    Ok(tree
        .into_tree_ids()
        .into_resolved()
        .expect("resolved values write one tree"))
}

fn fixture_commit(source: &Source, name: &str, tree: &TreeId, parents: &[CommitId]) -> CommitId {
    let parents: Vec<_> = parents
        .iter()
        .map(|id| gix::ObjectId::from_bytes_or_panic(id.as_bytes()))
        .collect();
    let id = testutils::git::write_commit(
        &backend(&source.test_repo.repo).git_repo(),
        &format!("refs/heads/{name}"),
        gix::ObjectId::from_bytes_or_panic(tree.as_bytes()),
        name,
        &parents,
    );
    CommitId::from_bytes(id.as_bytes())
}

fn fixture_file_id(value: &TreeValue) -> &FileId {
    let TreeValue::File { id, .. } = value else {
        panic!("expected a fixture file, got {value:?}");
    };
    id
}

fn fixture_marker(
    store: &Store,
    path: &jj_lib::repo_path::RepoPath,
    terms: &MergedTreeValue,
    left: &TreeValue,
    right: &TreeValue,
) -> TestResult<TreeValue> {
    let marker = virtual_merge_base(
        store,
        path,
        terms,
        &ConflictLabels::unlabeled(),
        &Merge::normal(left.clone()),
        &Merge::normal(right.clone()),
    )
    .block_on()?;
    let bytes = testutils::read_file(store, path, fixture_file_id(&marker));
    assert_eq!(
        virtual_base_terms(&bytes),
        Some(terms.clone()),
        "virtual_merge_base did not write the expected VB/M at {path:?}"
    );
    Ok(marker)
}

#[cfg(unix)]
fn assert_fixture_batches(cold: &Cold, rounds: &[Vec<FileId>]) {
    let expected: Vec<Vec<_>> = rounds
        .iter()
        .map(|round| {
            let mut ids: Vec<_> = round.iter().map(|id| id.hex()).collect();
            ids.sort();
            assert!(
                !ids.windows(2).any(|pair| pair[0] == pair[1]),
                "fixture reused an ID within a discovery round"
            );
            assert!(!ids.is_empty(), "empty expected discovery round");
            ids
        })
        .collect();
    let actual = cold.fetch_sets();
    assert_eq!(
        actual, expected,
        "out-of-order, incomplete, or per-path discovery frontier"
    );
    assert_eq!(
        cold.fetches(),
        rounds.len(),
        "retrieval bypassed the configured executable or started a lazy child"
    );
}

fn assert_fixture_tree_bytes(
    full: &Cold,
    cold: &Cold,
    expected: &MergedTree,
    actual: &MergedTree,
    paths: &[RepoPathBuf],
) -> TestResult {
    assert_eq!(actual.tree_ids_and_labels(), expected.tree_ids_and_labels());
    for path in paths {
        let expected_value = expected.path_value(path).block_on()?;
        let actual_value = actual.path_value(path).block_on()?;
        assert_eq!(
            actual_value, expected_value,
            "terms or modes differ at {path:?}"
        );
        for term in expected_value.iter().flatten() {
            let id = fixture_file_id(term);
            // Git's non-hydrating read proves the comparison did not repair an
            // incomplete operation after its batching assertions.
            assert_eq!(
                git_ok(&cold.root, &["cat-file", "blob", &id.hex()]),
                read_bytes(full.backend(), id)?,
                "term bytes differ at {path:?}"
            );
        }
    }
    Ok(())
}

fn fixture_rows(rows: &[&str], mut run: impl FnMut(&str) -> TestResult) {
    let mut failures = Vec::new();
    for &row in rows {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(row))) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => failures.push(format!("{row}: {error:?}")),
            Err(error) => {
                let text = error
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| error.downcast_ref::<&str>().copied())
                    .unwrap_or("non-string panic");
                failures.push(format!("{row}: {text}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

struct CrossPathFixture {
    source: Source,
    commits: HashMap<&'static str, CommitId>,
    paths: Vec<RepoPathBuf>,
    construction: HashMap<&'static str, Vec<FileId>>,
    expansion_paths: Vec<RepoPathBuf>,
    expansion_trees: Vec<TreeId>,
    expansion_rounds: Vec<Vec<FileId>>,
    expansion_outer: Vec<FileId>,
    expansion_leaves: Vec<Vec<FileId>>,
}

impl CrossPathFixture {
    fn new() -> TestResult<Self> {
        let source = Source::new();
        let store = source.test_repo.repo.store();
        let unrelated = (
            repo_path_buf("unrelated/untouched"),
            file_value(&source.packs[83].0),
        );
        let paths: Vec<_> = (0..4)
            .map(|i| repo_path_buf(format!("v/file-{i}")))
            .collect();
        let mut commits: HashMap<&'static str, CommitId> = HashMap::new();
        let mut construction = HashMap::new();
        // Like the existing CLI virtual-path histories, file/delete conflicts
        // keep V cold: no earlier file-content merge masks the construction
        // reads. Both deleting parents make the three-parent order immaterial.
        let history: [(&str, Option<&str>, &[&str]); 8] = [
            ("vbB", Some("base"), &[]),
            ("vbA", Some("left base"), &["vbB"]),
            ("vbC", None, &["vbB"]),
            ("vbT", None, &["vbB"]),
            ("vbX", Some("resolved X"), &["vbA", "vbC"]),
            ("vbY", Some("resolved Y"), &["vbC", "vbA"]),
            (
                "vbM",
                Some("three-parent resolution"),
                &["vbA", "vbC", "vbT"],
            ),
            ("vbD", Some("descendant destination"), &["vbM"]),
        ];
        for (name, text, parents) in history {
            let mut entries = vec![unrelated.clone()];
            let mut ids = Vec::new();
            if let Some(text) = text {
                for (i, path) in paths.iter().enumerate() {
                    let text = format!("{path:?} {text}\n");
                    let id = testutils::write_file(store, path, &text);
                    let mut value = file_value(&id);
                    if let TreeValue::File { executable, .. } = &mut value {
                        *executable = i.is_multiple_of(2);
                    }
                    entries.push((path.clone(), value));
                    ids.push(id);
                }
            }
            let tree = fixture_tree(store, &entries)?;
            let parents: Vec<_> = parents.iter().map(|name| commits[name].clone()).collect();
            commits.insert(name, fixture_commit(&source, name, &tree, &parents));
            construction.insert(name, ids);
        }

        let mut expansion_paths = Vec::new();
        let mut entries: [Vec<_>; 5] = std::array::from_fn(|_| vec![unrelated.clone()]);
        let mut carrier = vec![unrelated];
        let mut expansion_rounds: Vec<Vec<FileId>> = vec![vec![], vec![], vec![]];
        let mut expansion_outer = Vec::new();
        let mut expansion_leaves = Vec::new();
        for i in 0_usize..4 {
            let path = repo_path_buf(format!("w/file-{i}"));
            let value = |text: &str| {
                let id = testutils::write_file(store, &path, &format!("w/{i} {text}\n"));
                let mut value = file_value(&id);
                if let TreeValue::File { executable, .. } = &mut value {
                    *executable = i.is_multiple_of(2);
                }
                value
            };
            let own = ["destination", "old left", "old right", "child"].map(value);
            for (index, value) in [0, 1, 3, 4].into_iter().zip(&own) {
                expansion_outer.push(fixture_file_id(value).clone());
                entries[index].push((path.clone(), value.clone()));
            }
            let inner_terms = ["inner left", "inner base", "inner right"].map(value);
            let inner_base = Merge::from_vec(inner_terms.clone().map(Some).to_vec());
            let inner = fixture_marker(store, &path, &inner_base, &own[1], &own[2])?;
            let leaves = ["outer left", "outer right"].map(value);
            let outer_base = Merge::from_vec(vec![
                Some(leaves[0].clone()),
                Some(inner.clone()),
                Some(leaves[1].clone()),
            ]);
            let outer = fixture_marker(store, &path, &outer_base, &own[1], &own[2])?;
            expansion_rounds[0].push(fixture_file_id(&outer).clone());
            entries[2].push((path.clone(), outer));
            let frontier = [leaves[0].clone(), inner, leaves[1].clone()];
            let mut expected_leaves = Vec::new();
            for (round, values) in [(1, frontier.as_slice()), (2, inner_terms.as_slice())] {
                for (j, value) in values.iter().enumerate() {
                    let id = fixture_file_id(value).clone();
                    expansion_rounds[round].push(id.clone());
                    if round == 2 || j != 1 {
                        expected_leaves.push(id);
                    }
                    let carrier_path = repo_path_buf(format!("carrier/{i}/{round}/{j}"));
                    carrier.push((carrier_path, value.clone()));
                }
            }
            expansion_leaves.push(expected_leaves);
            expansion_paths.push(path);
        }
        let mut expansion_trees = Vec::new();
        for (i, entries) in entries.into_iter().enumerate() {
            let tree = fixture_tree(store, &entries)?;
            fixture_commit(&source, &format!("expand-{i}"), &tree, &[]);
            expansion_trees.push(tree);
        }
        let tree = fixture_tree(store, &carrier)?;
        fixture_commit(&source, "expand-carriers", &tree, &[]);
        Ok(Self {
            source,
            commits,
            paths,
            construction,
            expansion_paths,
            expansion_trees,
            expansion_rounds,
            expansion_outer,
            expansion_leaves,
        })
    }

    fn run(&self, repo: &Arc<ReadonlyRepo>, route: &str) -> TestResult<MergedTree> {
        let commit = |name: &str| repo.store().get_commit(&self.commits[name]);
        match route {
            "fold" => {
                let before = steps_writing_trees();
                let parents = [commit("vbX")?, commit("vbY")?];
                let tree = merge_commit_trees(repo.as_ref(), &parents).block_on()?;
                assert_eq!(steps_writing_trees(), before, "fixture left FoldedMerge");
                Ok(tree)
            }
            "rule-overrides" => {
                let before = steps_writing_trees();
                // resolve=false bypasses FoldedMerge for the outer step.
                let tree = merge_commit_trees_no_resolve_without_repo(
                    repo.store(),
                    repo.index(),
                    &[commit("vbX")?, commit("vbY")?],
                )
                .block_on()?;
                assert_eq!(
                    steps_writing_trees(),
                    before + 1,
                    "fixture did not use the rule"
                );
                Ok(tree)
            }
            "rewrite" => {
                let source = commit("vbM")?;
                let destination = commit("vbD")?;
                assert_eq!(source.parent_ids().len(), 3);
                assert_eq!(destination.parent_ids(), std::slice::from_ref(source.id()));
                let parent_tree = source.parent_tree(repo.index()).block_on()?;
                for path in &self.paths {
                    let value = parent_tree.path_value(path).block_on()?;
                    assert!(!value.is_resolved(), "empty with_virtual_bases selection");
                    assert!(value.to_file_id_merge().is_some());
                    assert!(value.adds().any(Option::is_none));
                }
                let selected_tree = source.tree();
                let selection = CommitWithSelection {
                    commit: source,
                    selected_tree,
                    parent_tree,
                };
                let mut tx = repo.start_transaction();
                let squashed = squash_commits(tx.repo_mut(), &[selection], &destination, false)
                    .block_on()?
                    .expect("merge-source squash selected no changes");
                Ok(squashed.commit_builder.tree())
            }
            "merge-replacing" => {
                let tree = |index: usize| {
                    MergedTree::resolved(repo.store().clone(), self.expansion_trees[index].clone())
                };
                let conflicted = MergedTree::new(
                    repo.store().clone(),
                    Merge::from_vec(vec![
                        self.expansion_trees[1].clone(),
                        self.expansion_trees[2].clone(),
                        self.expansion_trees[3].clone(),
                    ]),
                    ConflictLabels::unlabeled(),
                );
                Ok(MergedTree::merge(Merge::from_vec(vec![
                    (tree(0), "destination".into()),
                    (conflicted, "old parents".into()),
                    (tree(4), "child".into()),
                ]))
                .block_on()?)
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn test_partial_clone_virtual_base_cross_path_batching() -> TestResult {
    let fixture = CrossPathFixture::new()?;
    let full = fixture.source.clone_repo(None, "cross-full")?;
    fixture_rows(
        &["fold", "rule-overrides", "rewrite", "merge-replacing"],
        |route| {
            let cold = fixture
                .source
                .cold("blob:none", &format!("cross-{route}"))?;
            let rounds = match route {
                "fold" | "rule-overrides" => vec![
                    fixture.construction["vbX"]
                        .iter()
                        .chain(&fixture.construction["vbY"])
                        .cloned()
                        .collect(),
                ],
                "rewrite" => vec![
                    fixture.construction["vbM"]
                        .iter()
                        .chain(&fixture.construction["vbD"])
                        .cloned()
                        .collect(),
                ],
                "merge-replacing" => {
                    let excluded: Vec<_> =
                        fixture.expansion_rounds.iter().flatten().cloned().collect();
                    cold.hydrate_except(&fixture.expansion_outer, &excluded)?;
                    fixture.expansion_rounds.clone()
                }
                _ => unreachable!(),
            };
            for id in rounds.iter().flatten() {
                cold.missing(id);
            }
            cold.missing(&fixture.source.packs[83].0);
            let expected = fixture.run(&full.repo, route)?;
            let paths = if route == "merge-replacing" {
                for (path, ids) in fixture
                    .expansion_paths
                    .iter()
                    .zip(&fixture.expansion_leaves)
                {
                    let value = expected.path_value(path).block_on()?;
                    assert!(
                        !value.is_resolved(),
                        "nested expansion did not leave a conflict"
                    );
                    for id in ids {
                        assert!(
                            value
                                .iter()
                                .flatten()
                                .any(|term| fixture_file_id(term) == id),
                            "nested marker did not expand at {path:?}: {id}"
                        );
                    }
                }
                &fixture.expansion_paths
            } else {
                if route != "rewrite" {
                    for path in &fixture.paths {
                        let value = expected.path_value(path).block_on()?;
                        assert!(
                            value.removes().flatten().any(|term| {
                                let bytes =
                                    read_bytes(full.backend(), fixture_file_id(term)).unwrap();
                                virtual_base_terms(&bytes).is_some()
                            }),
                            "construction did not write a VB/M at {path:?}"
                        );
                    }
                }
                &fixture.paths
            };
            let actual = fixture.run(&cold.repo, route)?;
            #[cfg(unix)]
            assert_fixture_batches(&cold, &rounds);
            cold.missing(&fixture.source.packs[83].0);
            assert_fixture_tree_bytes(&full, &cold, &expected, &actual, paths)?;
            Ok(())
        },
    );
    Ok(())
}

struct SnapshotCase {
    name: &'static str,
    conflict: Merge<Option<FileId>>,
    terms: Vec<FileId>,
    absent: Option<FileId>,
}

fn snapshot_fixture() -> TestResult<(Source, Vec<SnapshotCase>)> {
    let source = Source::new();
    // Generate every marker with virtual_merge_base, then copy only its outer
    // contents and the promised terms. Dropping this repository removes the
    // absent terms; none is ever written into the source or either clone.
    let scratch = TestRepo::init_with_backend(TestRepoBackend::Git);
    let store = source.test_repo.repo.store();
    let scratch_store = scratch.repo.store();
    let mut carrier = Vec::new();
    let mut cases = Vec::new();
    for (name, absent_index) in [
        ("snapshot-reachable", None),
        ("snapshot-unpromised", Some(0)),
        ("snapshot-unavailable", Some(1)),
    ] {
        let text = |middle: &str| format!("{name} first\n{middle}\nthree\nfour\nfive\n");
        let term_texts = ["vb left", "vb base", "vb right"].map(text);
        let mut terms = Vec::new();
        for (i, text) in term_texts.iter().enumerate() {
            let id = testutils::write_file(scratch_store, repo_path("f"), text);
            if absent_index != Some(i) {
                assert_eq!(testutils::write_file(store, repo_path("f"), text), id);
                carrier.push((
                    repo_path_buf(format!("{name}/embedded-{i}")),
                    file_value(&id),
                ));
            }
            terms.push(id);
        }
        let left = text("outer left");
        let right = text("outer right");
        let left_id = testutils::write_file(scratch_store, repo_path("f"), &left);
        let right_id = testutils::write_file(scratch_store, repo_path("f"), &right);
        let values: Vec<_> = terms.iter().map(|id| Some(file_value(id))).collect();
        let base = Merge::from_vec(values);
        let marker = fixture_marker(
            scratch_store,
            repo_path("f"),
            &base,
            &file_value(&left_id),
            &file_value(&right_id),
        )?;
        let marker_id = fixture_file_id(&marker);
        let bytes = read_bytes(backend(&scratch.repo), marker_id)?;
        let copied = store
            .write_file(repo_path("f"), &mut bytes.as_slice())
            .block_on()?;
        assert_eq!(&copied, marker_id);
        assert_eq!(testutils::write_file(store, repo_path("f"), &left), left_id);
        assert_eq!(
            testutils::write_file(store, repo_path("f"), &right),
            right_id
        );
        for (label, id) in [
            ("left", &left_id),
            ("base", marker_id),
            ("right", &right_id),
        ] {
            carrier.push((repo_path_buf(format!("{name}/{label}")), file_value(id)));
        }
        cases.push(SnapshotCase {
            name,
            conflict: Merge::from_vec(vec![Some(left_id), Some(copied), Some(right_id)]),
            absent: absent_index.map(|index| terms[index].clone()),
            terms,
        });
    }
    let tree = fixture_tree(store, &carrier)?;
    fixture_commit(&source, "snapshot-carriers", &tree, &[]);
    for case in &cases {
        if let Some(id) = &case.absent {
            assert!(
                !git_output(source.path(), &["cat-file", "-e", &id.hex()])
                    .status
                    .success()
            );
        }
    }
    Ok((source, cases))
}

fn edited_snapshot(store: &Store, case: &SnapshotCase) -> TestResult<(Vec<u8>, usize)> {
    // Reuse the public extract/materialize/choose-length/update sequence from
    // test_conflicts and test_merge_rules::snapshot_in_turn.
    let contents = extract_as_single_hunk(&case.conflict, store, repo_path("f")).block_on()?;
    let marker_len = choose_materialized_conflict_marker_len(&contents);
    let options = ConflictMaterializeOptions {
        marker_style: ConflictMarkerStyle::Git,
        marker_len: Some(marker_len),
        merge: store.merge_options().clone(),
    };
    let original =
        materialize_merge_result_to_bytes(&contents, &ConflictLabels::unlabeled(), &options);
    let original = std::str::from_utf8(&original)?;
    let mut edited = String::new();
    let mut in_base = false;
    let mut base_edits = 0;
    let mut shared_edits = 0;
    for line in original.split_inclusive('\n') {
        if line.starts_with(&"|".repeat(marker_len)) {
            in_base = true;
        } else if line.starts_with(&"=".repeat(marker_len)) {
            in_base = false;
        }
        if in_base && line == "vb left\n" {
            edited.push_str("vb left edited\n");
            base_edits += 1;
        } else if line == "four\n" {
            // This resolved-hunk edit also rewrites V's actual named terms;
            // the kept conflict's base-hunk edit must not become plain VB text.
            edited.push_str("FOUR\n");
            shared_edits += 1;
        } else {
            edited.push_str(line);
        }
    }
    assert_eq!(base_edits, 1, "fixture did not edit a real base hunk");
    assert_eq!(
        shared_edits, 1,
        "fixture did not edit the shared resolved hunk"
    );
    assert_ne!(
        edited, original,
        "unchanged-content shortcut would bypass the test"
    );
    let hunks = parse_conflict(edited.as_bytes(), case.conflict.num_sides(), marker_len)
        .expect("fixture lost valid outer conflict markers");
    assert!(hunks.iter().any(|hunk| !hunk.is_resolved()));
    Ok((edited.into_bytes(), marker_len))
}

fn assert_snapshot_bytes(
    full: &Cold,
    cold: &Cold,
    expected: &Merge<Option<FileId>>,
    actual: &Merge<Option<FileId>>,
) -> TestResult {
    assert_eq!(
        actual, expected,
        "snapshot returned different conflict terms"
    );
    for id in expected.iter().flatten() {
        let bytes = read_bytes(full.backend(), id)?;
        assert_eq!(git_ok(&cold.root, &["cat-file", "blob", &id.hex()]), bytes);
        if let Some(named) = virtual_base_terms(&bytes) {
            for term in named.iter().flatten() {
                let id = fixture_file_id(term);
                assert_eq!(
                    git_ok(&cold.root, &["cat-file", "blob", &id.hex()]),
                    read_bytes(full.backend(), id)?,
                    "snapshot's rewritten embedded term bytes differ"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_partial_clone_virtual_base_snapshot_recovery() -> TestResult {
    let (source, cases) = snapshot_fixture()?;
    let full = source.clone_repo(None, "snapshot-full")?;
    fixture_rows(
        &[
            "snapshot-reachable",
            "snapshot-unpromised",
            "snapshot-unavailable",
        ],
        |name| {
            let case = cases.iter().find(|case| case.name == name).unwrap();
            let cold = source.cold("blob:none", name)?;
            let outer: Vec<_> = case.conflict.iter().flatten().cloned().collect();
            cold.hydrate_except(&outer, &case.terms)?;
            cold.missing(&source.packs[83].0);
            let (edited, marker_len) = edited_snapshot(full.repo.store(), case)?;
            let expected = update_from_content(
                &case.conflict,
                full.repo.store(),
                repo_path("f"),
                &edited,
                marker_len,
            )
            .block_on()?;
            assert!(
                !expected.is_resolved(),
                "full-clone reference lost the conflict"
            );
            let expected_base = expected.get_remove(0).unwrap().as_ref().unwrap();
            let expected_bytes = read_bytes(full.backend(), expected_base)?;
            if case.absent.is_none() {
                let rewritten = virtual_base_terms(&expected_bytes)
                    .expect("full-clone snapshot stopped writing a virtual base");
                assert_ne!(expected.get_remove(0), case.conflict.get_remove(0));
                assert_ne!(
                    rewritten.to_file_id_merge().unwrap(),
                    Merge::from_vec(case.terms.iter().cloned().map(Some).collect::<Vec<_>>()),
                    "full-clone snapshot did not rewrite V's actual terms"
                );
            } else {
                assert!(
                    virtual_base_terms(&expected_bytes).is_none(),
                    "reference did not fall back"
                );
            }
            if name == "snapshot-unavailable" {
                let absent = cold.root.join("absent-snapshot-promisor");
                git_ok(
                    &cold.root,
                    &["remote", "set-url", "origin", absent.to_str().unwrap()],
                );
            }
            // No merge, recognition call, or prepared request precedes this
            // direct public snapshot entry on the partial store.
            let actual = update_from_content(
                &case.conflict,
                cold.repo.store(),
                repo_path("f"),
                &edited,
                marker_len,
            )
            .block_on();
            if name == "snapshot-unavailable" {
                let error = actual.expect_err("earlier promised term became plain-file fallback");
                assert!(
                    matches!(error, BackendError::ReadObject { .. }),
                    "{error:?}"
                );
                let text = format!("{error:?}");
                assert!(
                    text.contains(&case.terms[0].hex()),
                    "lost earlier term ID: {text}"
                );
                assert!(text.contains("fatal:"), "lost Git transport error: {text}");
                #[cfg(unix)]
                assert_fixture_batches(&cold, &[case.terms.clone(), vec![case.terms[0].clone()]]);
            } else {
                let actual = actual?;
                #[cfg(unix)]
                assert_fixture_batches(&cold, std::slice::from_ref(&case.terms));
                assert_snapshot_bytes(&full, &cold, &expected, &actual)?;
            }
            cold.missing(&source.packs[83].0);
            Ok(())
        },
    );
    Ok(())
}

fn request_file(id: &FileId) -> ObjectRead<'_> {
    ObjectRead::file(repo_path("f"), id)
}

fn request_marker<'a>(required: &'a [FileId], terms: &'a MergedTreeValue) -> ObjectRequest<'a> {
    ObjectRequest {
        required: required.iter().map(request_file).collect(),
        markers: vec![ObjectRead::marker(repo_path("f"), terms)],
    }
}

fn request_ref_state(cold: &Cold, ids: &[FileId]) -> (Vec<u8>, Option<Vec<u8>>) {
    for (index, id) in ids.iter().enumerate() {
        git_ok(
            &cold.root,
            &[
                "config",
                "--add",
                "remote.origin.fetch",
                &format!("+{}:refs/partial-clone-test/oid-{index}", id.hex()),
            ],
        );
    }
    fs::write(
        cold.root.join(".git/FETCH_HEAD"),
        b"fixture FETCH_HEAD sentinel\n",
    )
    .unwrap();
    current_ref_state(cold)
}

fn current_ref_state(cold: &Cold) -> (Vec<u8>, Option<Vec<u8>>) {
    (
        git_ok(
            &cold.root,
            &["for-each-ref", "--format=%(refname) %(objectname)"],
        ),
        fs::read(cold.root.join(".git/FETCH_HEAD")).ok(),
    )
}

#[test]
fn test_partial_clone_mixed_batch_and_retry() -> TestResult {
    let source = Source::new();
    let full = source.clone_repo(None, "mixed-full")?;
    let absent = [
        FileId::from_hex("1234567890123456789012345678901234567890"),
        FileId::from_hex("2234567890123456789012345678901234567890"),
        FileId::from_hex("3234567890123456789012345678901234567890"),
    ];
    let promised: Vec<_> = source.packs[..3].iter().map(|(id, _)| id.clone()).collect();
    let terms = Merge::from_vec(
        absent
            .iter()
            .map(|id| Some(file_value(id)))
            .collect::<Vec<_>>(),
    );
    assert!(!holds_terms(full.repo.store(), repo_path("f"), &terms).block_on()?);

    // Git refuses the complete set. Only U1 is classified; U2/U3 are an
    // exclusive suffix, so the one reduced retry consists of P1/P2 exactly.
    let cold = source.cold("blob:none", "mixed-retry")?;
    let before = request_ref_state(&cold, &promised);
    for id in promised[..2].iter().chain(&absent) {
        cold.missing(id);
    }
    let request = request_marker(&promised[..2], &terms);
    let outcomes = cold.repo.store().prefetch_objects(&request).block_on();
    assert_eq!(current_ref_state(&cold), before);
    outcomes.check_required(&request)?;
    assert!(matches!(
        outcomes.check(request_file(&absent[0])),
        Err(BackendError::ObjectNotFound { .. })
    ));
    assert!(
        !holds_prepared_terms(cold.repo.store(), repo_path("f"), &terms, &outcomes).block_on()?
    );
    for (id, bytes) in &source.packs[..2] {
        assert_eq!(read_bytes(cold.backend(), id)?, *bytes);
    }
    #[cfg(unix)]
    {
        let mut first = promised[..2].to_vec();
        first.extend(absent.clone());
        assert_fixture_batches(&cold, &[first, promised[..2].to_vec()]);
        assert_eq!(cold.classified_ids(), vec![absent[0].hex()]);
    }
    assert_eq!(current_ref_state(&cold), before);

    // P3 is in a rejected marker's suffix, but its independent reader still
    // needs it. Membership, not the rejected marker, controls the retry.
    let shared = source.cold("blob:none", "mixed-shared")?;
    let shared_terms = Merge::from_vec(vec![
        Some(file_value(&absent[0])),
        Some(file_value(&promised[2])),
        Some(file_value(&absent[1])),
    ]);
    let before = request_ref_state(&shared, &promised);
    for id in promised.iter().chain(&absent[..2]) {
        shared.missing(id);
    }
    let request = request_marker(&promised, &shared_terms);
    let outcomes = shared.backend().prefetch_objects(&request).block_on();
    outcomes.check_required(&request)?;
    assert!(
        !holds_prepared_terms(
            shared.repo.store(),
            repo_path("f"),
            &shared_terms,
            &outcomes,
        )
        .block_on()?
    );
    assert!(!holds_terms(full.repo.store(), repo_path("f"), &shared_terms).block_on()?);
    for (id, bytes) in &source.packs[..3] {
        assert_eq!(read_bytes(shared.backend(), id)?, *bytes);
    }
    #[cfg(unix)]
    {
        let mut first = promised.clone();
        first.extend_from_slice(&absent[..2]);
        assert_fixture_batches(&shared, &[first, promised.clone()]);
        assert_eq!(shared.classified_ids(), vec![absent[0].hex()]);
    }
    assert_eq!(current_ref_state(&shared), before);

    // A later unavailable promised term cannot turn U1's false into an error.
    let suffix = source.cold("blob:none", "mixed-suffix-error")?;
    let before = request_ref_state(&suffix, &promised);
    git_ok(
        &suffix.root,
        &[
            "remote",
            "set-url",
            "origin",
            suffix.root.join("unavailable").to_str().unwrap(),
        ],
    );
    let request = request_marker(&[], &shared_terms);
    let outcomes = suffix.backend().prefetch_objects(&request).block_on();
    assert!(matches!(
        outcomes.check(request_file(&promised[2])),
        Err(BackendError::ReadObject { .. })
    ));
    assert!(
        !holds_prepared_terms(
            suffix.repo.store(),
            repo_path("f"),
            &shared_terms,
            &outcomes,
        )
        .block_on()?
    );
    #[cfg(unix)]
    {
        assert_fixture_batches(
            &suffix,
            &[vec![
                absent[0].clone(),
                promised[2].clone(),
                absent[1].clone(),
            ]],
        );
        assert_eq!(suffix.classified_ids(), vec![absent[0].hex()]);
    }
    assert_eq!(current_ref_state(&suffix), before);

    // An earlier unresolved promised term must remain an error even though a
    // later term is definitely absent. The reduced retry retains that prefix.
    let prefix = source.cold("blob:none", "mixed-prefix-error")?;
    let before = request_ref_state(&prefix, &promised);
    git_ok(
        &prefix.root,
        &[
            "remote",
            "set-url",
            "origin",
            prefix.root.join("unavailable").to_str().unwrap(),
        ],
    );
    let prefix_terms = Merge::from_vec(vec![
        Some(file_value(&promised[2])),
        Some(file_value(&absent[0])),
        Some(file_value(&absent[1])),
    ]);
    let request = request_marker(&[], &prefix_terms);
    let outcomes = prefix.backend().prefetch_objects(&request).block_on();
    let error = holds_prepared_terms(
        prefix.repo.store(),
        repo_path("f"),
        &prefix_terms,
        &outcomes,
    )
    .block_on()
    .unwrap_err();
    assert!(matches!(error, BackendError::ReadObject { .. }));
    let diagnostic = format!("{error:?}");
    assert!(
        diagnostic.contains(&promised[2].hex()) && diagnostic.contains("fatal:"),
        "{diagnostic}"
    );
    #[cfg(unix)]
    {
        assert_fixture_batches(
            &prefix,
            &[
                vec![promised[2].clone(), absent[0].clone(), absent[1].clone()],
                vec![promised[2].clone()],
            ],
        );
        assert_eq!(
            prefix.classified_ids(),
            vec![promised[2].hex(), absent[0].hex()]
        );
    }
    assert_eq!(current_ref_state(&prefix), before);
    // Same backend, fresh independent read: a prior failed request is not a
    // persistent failure memo. Restoring transport retrieves the real bytes.
    git_ok(
        &prefix.root,
        &[
            "remote",
            "set-url",
            "origin",
            &format!("file://{}", source.path().display()),
        ],
    );
    assert_eq!(
        read_bytes(prefix.backend(), &promised[2])?,
        source.packs[2].1
    );
    assert_eq!(current_ref_state(&prefix), before);
    #[cfg(unix)]
    assert_fixture_batches(
        &prefix,
        &[
            vec![promised[2].clone(), absent[0].clone(), absent[1].clone()],
            vec![promised[2].clone()],
            vec![promised[2].clone()],
        ],
    );

    // Wrong-kind failures retain full-clone ordering too, without a
    // classification or a second scalar recovery of the failed term.
    let wrong = FileId::from_bytes(source.b.as_bytes());
    for ids in [
        [&absent[0], &wrong, &absent[1]],
        [&wrong, &absent[0], &absent[1]],
    ] {
        let terms = Merge::from_vec(ids.map(|id| Some(file_value(id))).to_vec());
        let request = request_marker(&[], &terms);
        let outcomes = cold.backend().prefetch_objects(&request).block_on();
        let actual =
            holds_prepared_terms(cold.repo.store(), repo_path("f"), &terms, &outcomes).block_on();
        let expected = holds_terms(full.repo.store(), repo_path("f"), &terms).block_on();
        match (actual, expected) {
            (Ok(actual), Ok(expected)) => assert_eq!(actual, expected),
            (Err(actual), Err(expected)) => {
                assert!(matches!(actual, BackendError::ReadObject { .. }));
                assert!(matches!(expected, BackendError::ReadObject { .. }));
                assert!(actual.to_string().contains(&wrong.hex()));
            }
            (actual, expected) => panic!("ordered result differs: {actual:?} vs {expected:?}"),
        }
    }
    Ok(())
}

#[test]
fn test_partial_clone_tree_and_child_blob_request() -> TestResult {
    let source = Source::new();
    let cold = source.cold("tree:0", "tree-and-child")?;
    cold.missing(&source.b_tree);
    cold.missing(&source.f);
    let before = request_ref_state(&cold, std::slice::from_ref(&source.f));
    let request = ObjectRequest {
        required: vec![
            ObjectRead {
                path: repo_path(""),
                id: ObjectIdRef::Tree(&source.b_tree),
            },
            request_file(&source.f),
        ],
        markers: Vec::new(),
    };
    let outcomes = cold.backend().prefetch_objects(&request).block_on();
    outcomes.check_required(&request)?;
    assert_eq!(current_ref_state(&cold), before);
    assert_eq!(
        cold.backend()
            .read_tree(repo_path(""), &source.b_tree)
            .block_on()?,
        backend(&source.test_repo.repo)
            .read_tree(repo_path(""), &source.b_tree)
            .block_on()?,
    );
    assert_eq!(read_bytes(cold.backend(), &source.f)?, FILE_BYTES);
    assert_eq!(
        cold.backend()
            .file_size(repo_path("f"), &source.f)
            .block_on()?,
        Some(FILE_BYTES.len() as u64)
    );
    cold.missing(&source.packs[83].0);
    #[cfg(unix)]
    {
        assert_eq!(
            cold.fetch_sets(),
            vec![vec![source.b_tree.hex()], vec![source.f.hex()]]
        );
        assert_eq!(
            cold.fetches(),
            2,
            "tree and child blob need separate ordered fetches"
        );
        assert!(cold.classified_ids().is_empty());
    }
    assert_eq!(current_ref_state(&cold), before);
    Ok(())
}
