// Copyright 2023 The Jujutsu Authors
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

use std::fs;
use std::time::Duration;
use std::time::SystemTime;

use insta::assert_snapshot;
use test_case::test_case;
use testutils::TestRepoBackend;
use testutils::TestResult;
use testutils::TestWorkspace;

use crate::common::TestEnvironment;
use crate::common::TestWorkDir;

#[test_case(TestRepoBackend::Simple, "Simple" ; "simple backend")]
#[test_case(TestRepoBackend::Git, "git" ; "git backend")]
fn test_util_backend_name(backend: TestRepoBackend, expected_name: &str) {
    let test_env = TestEnvironment::default();
    let test_workspace = TestWorkspace::init_with_backend(backend);
    let root = test_workspace.workspace.workspace_root();
    let output = test_env
        .run_jj_in(&root, ["util", "backend", "name"])
        .success();
    assert_eq!(output.stdout.raw(), &[expected_name, "\n"].concat());
}

#[test]
fn test_util_config_schema() {
    let test_env = TestEnvironment::default();
    let output = test_env.run_jj_in(".", ["util", "config-schema"]);
    // Validate partial snapshot, redacting any lines nested 2+ indent levels.
    insta::with_settings!({filters => vec![(r"(?m)(^        .*$\r?\n)+", "        [...]\n")]}, {
        assert_snapshot!(output, @r#"
        {
            "$schema": "http://json-schema.org/draft-04/schema",
            "$comment": "`taplo` and the corresponding VS Code plugins only support version draft-04 of JSON Schema, see <https://taplo.tamasfe.dev/configuration/developing-schemas.html>. draft-07 is mostly compatible with it, newer versions may not be.",
            "title": "Jujutsu config",
            "type": "object",
            "description": "User configuration for Jujutsu VCS. See https://docs.jj-vcs.dev/latest/config/ for details",
            "properties": {
                [...]
            }
        }
        [EOF]
        "#);
    });
}

#[test]
fn test_gc_args() {
    let test_env = TestEnvironment::default();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    let output = work_dir.run_jj(["util", "gc"]);
    insta::assert_snapshot!(output, @"");

    let output = work_dir.run_jj(["util", "gc", "--at-op=@-"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    Error: Cannot garbage collect from a non-head operation
    [EOF]
    [exit status: 1]
    ");

    let output = work_dir.run_jj(["util", "gc", "--expire=foobar"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    Error: --expire accepts 'now' or a positive duration such as '24h' or '14d'
    [EOF]
    [exit status: 1]
    ");
}

#[test]
fn test_gc_operation_log() {
    let test_env = TestEnvironment::default();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    // Create an operation.
    work_dir.write_file("file", "a change\n");
    work_dir.run_jj(["commit", "-m", "a change"]).success();
    let op_to_remove = work_dir.current_operation_id();

    // Make another operation the head.
    work_dir.write_file("file", "another change\n");
    work_dir
        .run_jj(["commit", "-m", "another change"])
        .success();

    // This works before the operation is removed.
    work_dir
        .run_jj(["debug", "object", "operation", &op_to_remove])
        .success();

    // Remove some operations.
    work_dir.run_jj(["operation", "abandon", "..@-"]).success();
    work_dir.run_jj(["util", "gc", "--expire=now"]).success();

    // Now this doesn't work.
    let output = work_dir.run_jj(["debug", "object", "operation", &op_to_remove]);
    insta::assert_snapshot!(output.strip_stderr_last_line(), @"
    ------- stderr -------
    Internal error: Failed to load an operation
    Caused by:
    1: Object 2bf28acab8bf15817f17f696d4483584440e13d155280691c7dd5abfa2e7e9b67258f06022cfdd5b86295cbfcfd42e9132740b8d3a75d18c2b0718b45f69d8d9 of type operation not found
    2: Cannot access $TEST_ENV/repo/.jj/repo/op_store/operations/2bf28acab8bf15817f17f696d4483584440e13d155280691c7dd5abfa2e7e9b67258f06022cfdd5b86295cbfcfd42e9132740b8d3a75d18c2b0718b45f69d8d9
    [EOF]
    [exit status: 255]
    ");
}

/// Sets the modification time of every operation and view file to two days
/// ago.
fn age_op_store(work_dir: &TestWorkDir) {
    let two_days_ago = SystemTime::now() - Duration::from_secs(2 * 86400);
    for dir in ["operations", "views"] {
        let dir = work_dir.root().join(".jj/repo/op_store").join(dir);
        for entry in fs::read_dir(dir).unwrap() {
            fs::File::options()
                .write(true)
                .open(entry.unwrap().path())
                .unwrap()
                .set_modified(two_days_ago)
                .unwrap();
        }
    }
}

fn count_views(work_dir: &TestWorkDir) -> usize {
    fs::read_dir(work_dir.root().join(".jj/repo/op_store/views"))
        .unwrap()
        .count()
}

/// Makes a repo whose head operation and whose second workspace's
/// working-copy operation are two different old operations. Returns the
/// operation ids from the newest to the oldest.
fn init_repo_with_stale_workspace(test_env: &TestEnvironment) -> Vec<String> {
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");
    work_dir.run_jj(["new", "-m", "one"]).success();
    work_dir
        .run_jj(["workspace", "add", "../secondary"])
        .success();
    work_dir.run_jj(["new", "-m", "two"]).success();
    work_dir.run_jj(["new", "-m", "three"]).success();
    work_dir.run_jj(["new", "-m", "four"]).success();
    let output = work_dir
        .run_jj(["op", "log", "--no-graph", "-T", r#"id ++ "\n""#])
        .success();
    output.stdout.raw().lines().map(str::to_owned).collect()
}

#[test]
fn test_gc_views_only() {
    let test_env = TestEnvironment::default();
    let ops = init_repo_with_stale_workspace(&test_env);
    // four, three, two, initial working copy of secondary, add workspace
    // secondary, one, add workspace default, root
    assert_eq!(ops.len(), 8);
    let work_dir = test_env.work_dir("repo");
    let secondary_dir = test_env.work_dir("secondary");
    assert_eq!(count_views(&work_dir), 7);

    // Nothing is older than the threshold yet.
    let output = work_dir.run_jj(["util", "gc", "--views-only", "--expire=1d"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    Removed 0 views of old operations (0.0B); 7 views remain.
    [EOF]
    ");

    // The head ("four") keeps its view and its parent's ("three"). The
    // secondary workspace's operation keeps its view and its parent's.
    age_op_store(&work_dir);
    let output = work_dir.run_jj(["util", "gc", "--views-only", "--expire=1d", "--dry-run"]);
    let stderr = output.stderr.normalized().to_owned();
    assert!(
        stderr.starts_with("Would remove 3 views of old operations ("),
        "{stderr}"
    );
    assert_eq!(count_views(&work_dir), 7);
    let output = work_dir
        .run_jj(["util", "gc", "--views-only", "--expire=1d"])
        .success();
    let stderr = output.stderr.normalized().to_owned();
    assert!(
        stderr.starts_with("Removed 3 views of old operations ("),
        "{stderr}"
    );
    assert!(stderr.ends_with("; 4 views remain.\n"), "{stderr}");
    assert_eq!(count_views(&work_dir), 7 - 3);

    // Operations without a view stay in the log, but cannot be shown.
    let output = work_dir
        .run_jj(["op", "log", "--no-graph", "-T", r#"id ++ "\n""#])
        .success();
    assert_eq!(output.stdout.raw().lines().count(), 8);
    let output = work_dir.run_jj(["op", "show", &ops[2]]);
    assert!(
        output.stderr.raw().contains("of type view not found"),
        "{output}"
    );
    work_dir.run_jj(["op", "show", &ops[0]]).success();
    work_dir.run_jj(["op", "show", &ops[3]]).success();

    // The stale workspace can still be updated, and the head undone.
    secondary_dir
        .run_jj(["workspace", "update-stale"])
        .success();
    work_dir.run_jj(["undo"]).success();
    work_dir.run_jj(["log"]).success();
}

#[test]
fn test_gc_views_only_workspaces() {
    let test_env = TestEnvironment::default();
    init_repo_with_stale_workspace(&test_env);
    let work_dir = test_env.work_dir("repo");
    age_op_store(&work_dir);

    // A workspace whose path is not known stops the trim: its working-copy
    // operation cannot be read.
    let index = work_dir.root().join(".jj/repo/workspace_store/index");
    let saved_index = fs::read(&index).unwrap();
    fs::remove_file(&index).unwrap();
    let output = work_dir.run_jj(["util", "gc", "--views-only", "--expire=1d"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    Error: Cannot trim operation views: workspace default has no recorded path, so its working-copy operation is unknown
    [EOF]
    [exit status: 1]
    ");
    assert_eq!(count_views(&work_dir), 7);
    fs::write(&index, saved_index).unwrap();

    // A moved workspace stops the trim too: it still needs the view of its
    // working-copy operation to update, and the trim cannot find it. A
    // command that commits a transaction warns about the failed automatic
    // trim, and succeeds.
    fs::rename(
        test_env.env_root().join("secondary"),
        test_env.env_root().join("moved"),
    )
    .unwrap();
    let output = work_dir.run_jj(["util", "gc", "--views-only", "--expire=1d"]);
    let stderr = output.stderr.normalized().to_owned();
    assert!(
        stderr.starts_with(
            "Error: Cannot trim operation views: workspace secondary is not at its recorded path"
        ),
        "{stderr}"
    );
    assert!(
        stderr.contains("Hint: Move the workspace back, or run `jj workspace forget secondary`"),
        "{stderr}"
    );
    assert_eq!(output.status.code(), Some(1));
    let output = work_dir
        .run_jj(["--config", "gc.auto-trim-op-views=1d", "new", "-m", "five"])
        .success();
    let stderr = output.stderr.normalized().to_owned();
    assert!(
        stderr.contains(
            "Warning: Failed to trim the views of old operations: Cannot trim operation views: \
             workspace secondary is not at its recorded path"
        ),
        "{stderr}"
    );
    assert_eq!(count_views(&work_dir), 8);
    test_env
        .work_dir("moved")
        .run_jj(["workspace", "update-stale"])
        .success();

    // Once the workspace is forgotten, the trim runs again.
    work_dir
        .run_jj(["workspace", "forget", "secondary"])
        .success();
    age_op_store(&work_dir);
    let output = work_dir
        .run_jj(["util", "gc", "--views-only", "--expire=1d"])
        .success();
    let stderr = output.stderr.normalized().to_owned();
    assert!(stderr.starts_with("Removed "), "{stderr}");
    assert!(stderr.ends_with("; 2 views remain.\n"), "{stderr}");
}

/// Makes an operation that is not published, at the operation of `jj new -m
/// one`, then two more operations. Returns the full id of the unpublished
/// operation.
fn init_repo_with_unpublished_op(test_env: &TestEnvironment) -> String {
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");
    work_dir.run_jj(["new", "-m", "one"]).success();
    let output = work_dir
        .run_jj(["--no-integrate-operation", "describe", "-m", "unpublished"])
        .success();
    let short_id = output
        .stderr
        .raw()
        .lines()
        .find_map(|line| {
            line.strip_prefix(
                "Operation left uncommitted because --no-integrate-operation was requested: ",
            )
        })
        .unwrap()
        .to_owned();
    let output = work_dir
        .run_jj([
            "--at-op",
            &short_id,
            "op",
            "log",
            "--no-graph",
            "-n1",
            "-T",
            "id",
        ])
        .success();
    let op_id = output.stdout.raw().trim().to_owned();
    work_dir.run_jj(["new", "-m", "two"]).success();
    work_dir.run_jj(["new", "-m", "three"]).success();
    op_id
}

#[test]
fn test_gc_views_only_op_integrate() {
    // The trim deletes the view of an old unpublished operation. Integrating
    // it would make a head that no command can load.
    let test_env = TestEnvironment::default();
    let op_id = init_repo_with_unpublished_op(&test_env);
    let work_dir = test_env.work_dir("repo");
    age_op_store(&work_dir);
    work_dir
        .run_jj(["util", "gc", "--views-only", "--expire=1d"])
        .success();
    let output = work_dir.run_jj(["op", "integrate", &op_id]);
    let stderr = output.stderr.normalized().to_owned();
    assert!(
        stderr.starts_with(&format!(
            "Error: Cannot integrate operation {}: the view of operation {} is missing",
            &op_id[..12],
            &op_id[..12]
        )),
        "{stderr}"
    );
    assert_eq!(output.status.code(), Some(1));
    let output = work_dir
        .run_jj(["log", "-r", "@", "--no-graph", "-T", "description"])
        .success();
    insta::assert_snapshot!(output, @"
    three
    [EOF]
    ");

    // The unpublished operation keeps its view, but the trim deletes the view
    // of the operation it started from, which the merge with the head needs.
    let test_env = TestEnvironment::default();
    let op_id = init_repo_with_unpublished_op(&test_env);
    let work_dir = test_env.work_dir("repo");
    age_op_store(&work_dir);
    let output = work_dir
        .run_jj(["debug", "object", "operation", &op_id])
        .success();
    let view_id = output.stdout.raw().split('"').nth(1).unwrap().to_owned();
    fs::File::options()
        .write(true)
        .open(
            work_dir
                .root()
                .join(".jj/repo/op_store/views")
                .join(view_id),
        )
        .unwrap()
        .set_modified(SystemTime::now())
        .unwrap();
    work_dir
        .run_jj(["util", "gc", "--views-only", "--expire=1d"])
        .success();
    let output = work_dir.run_jj(["op", "integrate", &op_id]);
    let stderr = output.stderr.normalized().to_owned();
    assert!(
        stderr.starts_with(&format!(
            "Error: Cannot integrate operation {}: ",
            &op_id[..12]
        )),
        "{stderr}"
    );
    assert!(
        !stderr.contains(&format!("the view of operation {}", &op_id[..12])),
        "{stderr}"
    );
    assert!(
        stderr.contains("Hint: `jj util gc --views-only` deletes the views of old operations."),
        "{stderr}"
    );
    assert_eq!(output.status.code(), Some(1));
    work_dir.run_jj(["log"]).success();

    // An operation whose views are there is integrated.
    let test_env = TestEnvironment::default();
    let op_id = init_repo_with_unpublished_op(&test_env);
    let work_dir = test_env.work_dir("repo");
    work_dir.run_jj(["op", "integrate", &op_id]).success();
    let output = work_dir
        .run_jj([
            "log",
            "-r",
            "description(substring:unpublished)",
            "--no-graph",
            "-T",
            "description",
        ])
        .success();
    insta::assert_snapshot!(output, @"
    unpublished
    [EOF]
    ");
}

#[test]
fn test_gc_views_only_args() {
    let test_env = TestEnvironment::default();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    let output = work_dir.run_jj(["util", "gc", "--dry-run"]);
    assert!(
        output
            .stderr
            .raw()
            .contains("the following required arguments were not provided"),
        "{output}"
    );
    let output = work_dir.run_jj(["util", "gc", "--views-only", "--expire=-1h"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    Error: --expire accepts 'now' or a positive duration such as '24h' or '14d'
    [EOF]
    [exit status: 1]
    ");

    // A trim never removes the views of operations younger than an hour, or
    // than gc.auto-trim-op-views-interval if that is longer.
    let output = work_dir.run_jj(["util", "gc", "--views-only", "--expire=now"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    Error: --views-only refuses an --expire shorter than 1h
    Hint: The minimum is 1 hour, or gc.auto-trim-op-views-interval if that is longer. A command that is still running may need the views of recent operations.
    [EOF]
    [exit status: 1]
    ");
    let output = work_dir.run_jj(["util", "gc", "--views-only", "--expire=59m"]);
    assert_eq!(output.status.code(), Some(1), "{output}");
    work_dir
        .run_jj(["util", "gc", "--views-only", "--expire=1h"])
        .success();
    let output = work_dir.run_jj([
        "--config",
        "gc.auto-trim-op-views-interval=2h",
        "util",
        "gc",
        "--views-only",
        "--expire=1h",
    ]);
    assert!(
        output
            .stderr
            .raw()
            .contains("Error: --views-only refuses an --expire shorter than 2h"),
        "{output}"
    );
}

#[test]
fn test_auto_trim_op_views() {
    let test_env = TestEnvironment::default();
    init_repo_with_stale_workspace(&test_env);
    test_env.add_config(r#"gc.auto-trim-op-views = "1d""#);
    let work_dir = test_env.work_dir("repo");
    age_op_store(&work_dir);
    assert_eq!(count_views(&work_dir), 7);

    // The new operation and its parent keep their views, and so do the
    // secondary workspace's operation and its parent. The trim prints nothing.
    let output = work_dir.run_jj(["new", "-m", "five"]).success();
    assert!(!output.stderr.raw().contains("view"), "{output}");
    assert_eq!(count_views(&work_dir), 4);

    // The next trim waits for gc.auto-trim-op-views-interval.
    age_op_store(&work_dir);
    work_dir.run_jj(["new", "-m", "six"]).success();
    assert_eq!(count_views(&work_dir), 5);
    // Once the interval has passed, the next command trims again.
    let stamp = work_dir.root().join(".jj/repo/op_store/views-trimmed");
    fs::File::options()
        .write(true)
        .open(&stamp)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(7200))
        .unwrap();
    age_op_store(&work_dir);
    work_dir.run_jj(["new", "-m", "seven"]).success();
    assert_eq!(count_views(&work_dir), 4);

    // A minimum age shorter than an hour fails the automatic trim, but not
    // the command.
    let output = work_dir
        .run_jj([
            "--config",
            "gc.auto-trim-op-views=10m",
            "new",
            "-m",
            "eight",
        ])
        .success();
    insta::assert_snapshot!(output.stderr, @"
    Working copy  (@) now at: kpqxywon a266ba4b (empty) eight
    Parent commit (@-)      : znkkpsqq 321eef50 (empty) seven
    Warning: Failed to trim the views of old operations: Invalid `gc.auto-trim-op-views`: 10m is shorter than 1h, the minimum age (one hour, or gc.auto-trim-op-views-interval if that is longer)
    [EOF]
    ");
}

#[test]
fn test_shell_completions() {
    #[track_caller]
    fn test(shell: &str) {
        let test_env = TestEnvironment::default();
        // Use the local backend because GitBackend::gc() depends on the git CLI.
        let output = test_env
            .run_jj_in(".", ["util", "completion", shell])
            .success();
        // Ensures only stdout contains text
        assert!(
            !output.stdout.is_empty() && output.stderr.is_empty(),
            "{output}"
        );
    }

    test("bash");
    test("elvish");
    test("fish");
    test("nushell");
    test("power-shell");
    test("zsh");
}

#[test]
fn test_util_diff() {
    let test_env = TestEnvironment::default();
    let work_dir = test_env.work_dir("").create_dir("work");

    // file1 == file2, != file3
    work_dir.write_file("file1", "foo\nbar\n");
    work_dir.write_file("file2", "foo\nbar\n");
    work_dir.write_file("file3", "foo\nbaz\n");

    let output = work_dir.run_jj(["util", "diff", "--git", "file1", "file2"]);
    insta::assert_snapshot!(output, @"");

    let output = work_dir.run_jj(["util", "diff", "--git", "file1", "file3"]);
    insta::assert_snapshot!(output, @"
    diff --git a/file1 b/file3
    --- file1
    +++ file3
    @@ -1,2 +1,2 @@
     foo
    -bar
    +baz
    [EOF]
    ");

    let output = work_dir.run_jj(["util", "diff", "file1", "file3", "--color=debug"]);
    insta::assert_snapshot!(output, @"
    [38;5;3m<<diff color_words header::Modified file3 (file1 => file3):>>[39m
    [2m[38;5;1m<<diff color_words context removed line_number::   1>>[0m<<diff color_words context:: >>[2m[38;5;2m<<diff color_words context added line_number::   1>>[0m<<diff color_words context::: foo>>
    [38;5;1m<<diff color_words removed line_number::   2>>[39m<<diff color_words:: >>[38;5;2m<<diff color_words added line_number::   2>>[39m<<diff color_words::: >>[4m[38;5;1m<<diff color_words removed token::bar>>[38;5;2m<<diff color_words added token::baz>>[24m[39m<<diff color_words::>>
    [EOF]
    ");
}

#[test]
fn test_util_exec() {
    let test_env = TestEnvironment::default();
    let formatter_path = assert_cmd::cargo::cargo_bin!("fake-formatter");
    let output = test_env.run_jj_in(
        ".",
        [
            "util",
            "exec",
            "--",
            formatter_path.to_str().unwrap(),
            "--append",
            "hello",
        ],
    );
    // Ensures only stdout contains text
    insta::assert_snapshot!(output, @"hello[EOF]");
}

#[test]
fn test_util_exec_fail() {
    let test_env = TestEnvironment::default();
    let formatter_path = assert_cmd::cargo::cargo_bin!("fake-formatter");
    let output = test_env.run_jj_in(
        ".",
        [
            "util",
            "exec",
            "--",
            formatter_path.to_str().unwrap(),
            "--badopt",
        ],
    );
    // Ensures only stdout contains text
    insta::assert_snapshot!(output.normalize_stderr_with(|s| s.replace(".exe", "")), @"
    ------- stderr -------
    error: unexpected argument '--badopt' found

      tip: a similar argument exists: '--abort'

    Usage: fake-formatter --abort

    For more information, try '--help'.
    [EOF]
    [exit status: 2]
    ");
}

#[test]
fn test_util_exec_not_found() {
    let test_env = TestEnvironment::default();
    let output = test_env.run_jj_in(".", ["util", "exec", "--", "jj-test-missing-program"]);
    insta::assert_snapshot!(output.strip_stderr_last_line(), @"
    ------- stderr -------
    Error: Failed to execute external command 'jj-test-missing-program'
    [EOF]
    [exit status: 1]
    ");
}

#[test]
fn test_util_exec_crash() {
    let test_env = TestEnvironment::default();
    let formatter_path = assert_cmd::cargo::cargo_bin!("fake-formatter");
    let output = test_env.run_jj_in(
        ".",
        [
            "util",
            "exec",
            "--",
            formatter_path.to_str().unwrap(),
            "--abort",
        ],
    );

    if cfg!(unix) {
        insta::assert_snapshot!(output, @"
        ------- stderr -------
        Error: External command was terminated by signal: 15 (SIGTERM)
        [EOF]
        [exit status: 1]
        ");
    } else if cfg!(windows) {
        // abort produces STATUS_STACK_BUFFER_OVERRUN (0xc0000409)
        insta::assert_snapshot!(output, @r"
        [exit status: -1073740791]
        ");
    }
}

#[cfg(unix)]
#[test]
fn test_util_exec_sets_env() {
    let test_env = TestEnvironment::default();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let output = test_env.run_jj_in(
        ".",
        [
            "-R",
            "repo",
            "util",
            "exec",
            "--",
            "/bin/sh",
            "-c",
            r#"echo "$JJ_WORKSPACE_ROOT""#,
        ],
    );
    insta::assert_snapshot!(output, @"
    $TEST_ENV/repo
    [EOF]
    ");
}

#[test]
fn test_install_man_pages() -> TestResult {
    let test_env = TestEnvironment::default();

    // no man pages present
    let man_dir = test_env.env_root().join("man1");
    assert!(!man_dir.exists());

    // install man pages
    let output = test_env.run_jj_in(".", ["util", "install-man-pages", "."]);
    insta::assert_snapshot!(output, @"");

    // confirm something is now present
    assert!(man_dir.is_dir());
    assert!(fs::read_dir(man_dir)?.next().is_some());
    Ok(())
}

#[test]
fn test_util_snapshot() {
    let test_env = TestEnvironment::default();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.write_file("foo", "foo");

    let output = work_dir.run_jj(["util", "snapshot"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    Snapshot complete.
    [EOF]
    ");
}

#[test]
fn test_util_snapshot_nothing_changed() {
    let test_env = TestEnvironment::default();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    let output = work_dir.run_jj(["util", "snapshot"]);
    insta::assert_snapshot!(output, @"
    ------- stderr -------
    No snapshot needed.
    [EOF]
    ");
}
