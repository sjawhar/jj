// Copyright 2025 The Jujutsu Authors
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

use crate::common::CommandOutput;
use crate::common::TestEnvironment;
use crate::common::TestWorkDir;

fn create_test_environment() -> TestEnvironment {
    let mut test_env = TestEnvironment::default();
    test_env.add_env_var("JJ_RANDOMNESS_SEED", "0");
    test_env.add_env_var("JJ_TIMESTAMP", "2001-01-01T00:00:00+00:00");
    test_env.add_config("experimental.record-predecessors-in-commit = false");
    test_env
}

/// Unlike `create_test_environment()`, each command draws its own change IDs
/// and commit time, so the fixture's commits stay distinct. A rewrite run with
/// `FIXED_COMMIT_TIME` writes the same commits each time it is repeated.
fn create_replay_test_environment() -> TestEnvironment {
    let test_env = TestEnvironment::default();
    test_env.add_config("experimental.record-predecessors-in-commit = false");
    test_env
}

const FIXED_COMMIT_TIME: &str = "--config=debug.commit-timestamp='2001-01-01T00:00:00+00:00'";

#[test]
fn test_identical_commits() {
    let test_env = create_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.run_jj(["new", "root()", "-m=test"]).success();
    // TODO: Should not fail
    insta::assert_snapshot!(work_dir.run_jj(["new", "root()", "-m=test"]), @"
    ------- stderr -------
    Internal error: Unexpected error from backend
    Caused by: Newly-created commit e94ed463cbb0776612e308eba2ecaae74a7f8a73 already exists
    [EOF]
    [exit status: 255]
    ");
    // There should be a single "test" commit
    insta::assert_snapshot!(get_log_output(&work_dir), @"
    @  e94ed463cbb0 test
    ◆  000000000000
    [EOF]
    ");
}

/// Create "test1" commit, then rewrite it in the same way "concurrently" (by
/// starting at the same operation)
#[test]
fn test_identical_commits_concurrently() {
    let test_env = create_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.run_jj(["new", "root()", "-m=test1"]).success();
    work_dir.run_jj(["describe", "-m=test2"]).success();
    work_dir
        .run_jj(["describe", "-m=test2", "--at-op=@-"])
        .success();
    // There should be a single "test2" commit
    insta::assert_snapshot!(get_log_output(&work_dir), @"
    @  c5abd2256ac0 test2
    ◆  000000000000
    [EOF]
    ------- stderr -------
    Concurrent modification detected, resolving automatically.
    [EOF]
    ");
}

/// Create commit "test1", then rewrite it to "test2", then rewrite it back to
/// "test1"
#[test]
fn test_identical_commits_by_cycling_rewrite() {
    let test_env = create_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.run_jj(["new", "root()", "-m=test1"]).success();
    work_dir.run_jj(["describe", "-m=test2"]).success();
    // TODO: Should not fail
    insta::assert_snapshot!(work_dir.run_jj(["describe", "-m=test1"]), @"
    ------- stderr -------
    Internal error: Unexpected error from backend
    Caused by: Newly-created commit 053222c21fa06b9492e22346f8f70e732231ad4f already exists
    [EOF]
    [exit status: 255]
    ");
    insta::assert_snapshot!(work_dir.run_jj(["evolog"]), @"
    @  oxmtprsl test.user@example.com 2001-01-01 11:00:00 c5abd225
    │  (empty) test2
    │  -- operation 0b504315f7ba describe commit 053222c21fa06b9492e22346f8f70e732231ad4f
    ○  oxmtprsl/1 test.user@example.com 2001-01-01 11:00:00 053222c2 (hidden)
       (empty) test1
       -- operation 166b2bc3dc53 new empty commit
    [EOF]
    ");
    // TODO: Test `jj op diff --from @--`
}

/// Create commit "test1", rewrite it to "test2", undo the rewrite, then redo
/// the same rewrite
#[test]
fn test_identical_commits_by_redoing_rewrite() {
    let test_env = create_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.run_jj(["new", "root()", "-m=test1"]).success();
    work_dir.run_jj(["describe", "-m=test2"]).success();
    let original_evolution = work_dir.run_jj(["evolog"]).success();
    work_dir.run_jj(["undo"]).success();
    // The rewrite is re-created identically. That is fine because the operation
    // history already records it, so no edge is added to the predecessors
    // graph.
    insta::assert_snapshot!(work_dir.run_jj(["describe", "-m=test2"]), @"
    ------- stderr -------
    Working copy  (@) now at: oxmtprsl c5abd225 (empty) test2
    Parent commit (@-)      : zzzzzzzz 00000000 (empty) (no description set)
    [EOF]
    ");
    insta::assert_snapshot!(get_log_output(&work_dir), @"
    @  c5abd2256ac0 test2
    ◆  000000000000
    [EOF]
    ");
    assert_eq!(
        work_dir.run_jj(["evolog"]).success().stdout.raw(),
        original_evolution.stdout.raw()
    );
}

/// Create commits "test1" and "test2" and rewrite "test1". Then rewrite "test2"
/// to become identical to the rewritten "test1".
#[test]
fn test_identical_commits_by_convergent_rewrite() {
    let test_env = create_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.run_jj(["new", "root()", "-m=test1"]).success();
    work_dir.run_jj(["new", "root()", "-m=test2"]).success();
    work_dir
        .run_jj(["describe", "-m=test3", "subject(test1)"])
        .success();
    // TODO: Should not fail
    insta::assert_snapshot!(work_dir.run_jj(["describe", "-m=test3", "subject(test2)"]), @"
    ------- stderr -------
    Internal error: Unexpected error from backend
    Caused by: Newly-created commit 460733f1f6f9283d5a810b231dd3f846fd3a6f04 already exists
    [EOF]
    [exit status: 255]
    ");
    // TODO: The "test3" commit should have either "test1" or "test2" as predecessor
    // (or both?)
    insta::assert_snapshot!(work_dir.run_jj(["evolog"]), @"
    @  oxmtprsl/1 test.user@example.com 2001-01-01 11:00:00 c5abd225 (divergent)
       (empty) test2
       -- operation 4249d34636d2 new empty commit
    [EOF]
    ");
}

/// Create commits "test1" and "test2" and then rewrite both of them to be
/// identical in a single operation
#[test]
fn test_identical_commits_by_convergent_rewrite_one_operation() {
    let test_env = create_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.run_jj(["new", "root()", "-m=test1"]).success();
    work_dir.run_jj(["new", "root()", "-m=test2"]).success();
    // TODO: Should not fail
    insta::assert_snapshot!(work_dir.run_jj(["describe", "-m=test3", "root()+"]), @"
    ------- stderr -------
    Internal error: Unexpected error from backend
    Caused by: Newly-created commit 460733f1f6f9283d5a810b231dd3f846fd3a6f04 already exists
    [EOF]
    [exit status: 255]
    ");
    // TODO: There should be a single "test3" commit
    insta::assert_snapshot!(get_log_output(&work_dir), @"
    @  c5abd2256ac0 test2
    │ ○  053222c21fa0 test1
    ├─╯
    ◆  000000000000
    [EOF]
    ");
    // TODO: The "test3" commit should have either "test1" or "test2" as predecessor
    // (or both?)
    insta::assert_snapshot!(work_dir.run_jj(["evolog"]), @"
    @  oxmtprsl/0 test.user@example.com 2001-01-01 11:00:00 c5abd225 (divergent)
       (empty) test2
       -- operation 4249d34636d2 new empty commit
    [EOF]
    ");
}

/// Create two stacked commits. Then reorder them so they become rewrites of
/// each other.
#[test]
fn test_identical_commits_swap_by_reordering() {
    let test_env = create_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");

    work_dir.run_jj(["new", "root()", "-m=test"]).success();
    work_dir.run_jj(["new", "-m=test"]).success();
    // Test the setup
    insta::assert_snapshot!(get_log_output(&work_dir), @"
    @  5bae90c9b34d test
    ○  e94ed463cbb0 test
    ◆  000000000000
    [EOF]
    ");
    // TODO: Should not fail
    insta::assert_snapshot!(work_dir.run_jj(["rebase", "-r=@", "-B=@-"]), @"
    ------- stderr -------
    Internal error: Unexpected error from backend
    Caused by: Newly-created commit e94ed463cbb0776612e308eba2ecaae74a7f8a73 already exists
    [EOF]
    [exit status: 255]
    ");
    // There same two commits should still be visible
    insta::assert_snapshot!(get_log_output(&work_dir), @"
    @  5bae90c9b34d test
    ○  e94ed463cbb0 test
    ◆  000000000000
    [EOF]
    ");
    // TODO: Each commit should be a predecessor of the other
    insta::assert_snapshot!(work_dir.run_jj(["evolog", "-r=@"]), @"
    @  oxmtprsl/0 test.user@example.com 2001-01-01 11:00:00 5bae90c9 (divergent)
       (empty) test
       -- operation af5cee55f7e1 new empty commit
    [EOF]
    ");
    insta::assert_snapshot!(work_dir.run_jj(["evolog", "-r=@-"]), @"
    ○  oxmtprsl/1 test.user@example.com 2001-01-01 11:00:00 e94ed463 (divergent)
       (empty) test
       -- operation 9d92250a8782 new empty commit
    [EOF]
    ");
    // TODO: Test that `jj op show` displays something reasonable
}

/// Give commit "parent" two divergent children that add different files,
/// restore a file in "parent", undo, then repeat the restore. The repeated
/// operation records no rewrites, yet its diff pairs each rebased child with
/// its own original, like the first operation's diff.
#[test]
fn test_identical_commits_by_redoing_rewrite_of_divergent_children() {
    let test_env = create_replay_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");
    let id = |revset: &str| commit_id(&work_dir, revset);

    work_dir.run_jj(["new", "root()", "-m=parent"]).success();
    work_dir.write_file("p", "p\n");
    work_dir.run_jj(["new", "-m=left"]).success();
    work_dir.write_file("left", "left\n");
    work_dir.run_jj(["status"]).success();
    work_dir
        .run_jj(["describe", "-m=right", "--at-op=@-"])
        .success();
    work_dir
        .run_jj(["edit", "description(substring:right)"])
        .success();
    work_dir.write_file("right", "right\n");
    work_dir.run_jj(["status"]).success();
    work_dir.run_jj(["new", "root()", "-m=other"]).success();
    let parent = id("description(substring:parent)");
    let left = id("description(substring:left)");
    let right = id("description(substring:right)");
    let change_ids = work_dir
        .run_jj([
            "log",
            "--no-graph",
            "-r",
            &format!("{left}|{right}"),
            "-T=change_id ++ '\n'",
        ])
        .success();
    let change_ids: Vec<&str> = change_ids.stdout.raw().lines().collect();
    assert_eq!(change_ids.len(), 2);
    assert_eq!(change_ids[0], change_ids[1]);

    let restore = [
        "restore",
        FIXED_COMMIT_TIME,
        "--from=root()",
        &format!("--into={parent}"),
        "p",
    ];
    work_dir.run_jj(restore).success();
    let first_op = work_dir
        .run_jj(["op", "log", "--no-graph", "-n1", "-T=id"])
        .success()
        .stdout
        .raw()
        .to_owned();
    let new_parent = id("description(substring:parent)");
    let new_left = id("description(substring:left)");
    let new_right = id("description(substring:right)");
    assert!(new_parent != parent && new_left != left && new_right != right);
    let first_diff = op_diff_changed_commits(&work_dir, "@");
    assert_eq!(
        originals_listed_after(&first_diff, &new_parent),
        [parent.as_str()]
    );
    assert_eq!(
        originals_listed_after(&first_diff, &new_left),
        [left.as_str()]
    );
    assert_eq!(
        originals_listed_after(&first_diff, &new_right),
        [right.as_str()]
    );
    assert_eq!(
        first_diff
            .lines()
            .filter(|line| line.starts_with("- "))
            .count(),
        3
    );
    // The only patch is the restored file: each child only moved.
    assert!(first_diff.contains("diff --git a/p b/p"));
    assert!(!first_diff.contains("b/left") && !first_diff.contains("b/right"));

    work_dir.run_jj(["undo"]).success();
    assert_eq!(id("description(substring:left)"), left);
    work_dir.run_jj(restore).success();
    assert_eq!(id("description(substring:parent)"), new_parent);
    assert_eq!(id("description(substring:left)"), new_left);
    assert_eq!(id("description(substring:right)"), new_right);
    assert_eq!(op_diff_changed_commits(&work_dir, "@"), first_diff);

    // Restoring the first operation's view, and redoing that restore after
    // undoing it, pair the commits the same way.
    work_dir.run_jj(["undo"]).success();
    work_dir.run_jj(["op", "restore", &first_op]).success();
    assert_eq!(id("description(substring:left)"), new_left);
    assert_eq!(op_diff_changed_commits(&work_dir, "@"), first_diff);
    work_dir.run_jj(["undo"]).success();
    work_dir.run_jj(["redo"]).success();
    assert_eq!(id("description(substring:left)"), new_left);
    assert_eq!(op_diff_changed_commits(&work_dir, "@"), first_diff);
}

/// Squash a commit into its parent, undo, then repeat the squash. The repeated
/// operation lists the folded source among the destination's originals, like
/// the first operation.
#[test]
fn test_identical_commits_by_redoing_squash() {
    let test_env = create_replay_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");
    let id = |revset: &str| commit_id(&work_dir, revset);

    work_dir
        .run_jj(["new", "root()", "-m=destination"])
        .success();
    work_dir.write_file("destination", "destination\n");
    work_dir.run_jj(["new", "-m=source"]).success();
    work_dir.write_file("source", "source\n");
    work_dir.run_jj(["status"]).success();
    let destination = id("@-");
    let source = id("@");

    let squash = ["squash", FIXED_COMMIT_TIME, "--keep-emptied", "-m=squashed"];
    work_dir.run_jj(squash).success();
    let new_destination = id("@-");
    let new_source = id("@");
    assert!(new_destination != destination && new_source != source);
    let first_diff = op_diff_changed_commits(&work_dir, "@");
    let mut originals = [destination.as_str(), source.as_str()];
    originals.sort_unstable();
    assert_eq!(
        originals_listed_after(&first_diff, &new_destination),
        originals
    );
    assert_eq!(
        originals_listed_after(&first_diff, &new_source),
        [source.as_str()]
    );

    work_dir.run_jj(["undo"]).success();
    assert_eq!(id("@"), source);
    work_dir.run_jj(squash).success();
    assert_eq!(id("@-"), new_destination);
    assert_eq!(id("@"), new_source);
    assert_eq!(op_diff_changed_commits(&work_dir, "@"), first_diff);
}

/// A commit a plain `jj undo` makes visible again has an older creation record,
/// which describes commits that the undo does not hide. The diff pairs it with
/// the commit the undo really replaced.
#[test]
fn test_undo_of_a_rewrite_pairs_the_commit_it_replaced() {
    let test_env = create_replay_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");
    let id = |revset: &str| commit_id(&work_dir, revset);

    work_dir.run_jj(["new", "root()", "-m=original"]).success();
    let original = id("@");
    work_dir.run_jj(["duplicate", "@"]).success();
    let copy_revset = format!("description(substring:original) ~ {original}");
    let copy = id(&copy_revset);
    work_dir
        .run_jj(["describe", "-r", &copy, "-m=rewritten"])
        .success();
    let rewritten = id("description(substring:rewritten)");
    assert!(copy != original && rewritten != copy);

    work_dir.run_jj(["undo"]).success();
    assert_eq!(id(&copy_revset), copy);
    let undo_diff = op_diff_changed_commits(&work_dir, "@");
    assert_eq!(
        originals_listed_after(&undo_diff, &copy),
        [rewritten.as_str()]
    );
    assert!(!undo_diff.contains(&original));
}

/// When the compared change also hides a later version of a commit, which the
/// commit's creation record does not name, the change id pairs the commit with
/// that later version.
#[test]
fn test_op_restore_pairs_a_commit_with_its_hidden_later_version() {
    let test_env = create_replay_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");
    let id = |revset: &str| commit_id(&work_dir, revset);

    work_dir.run_jj(["new", "root()", "-m=original"]).success();
    let original = id("@");
    work_dir.run_jj(["duplicate", "@"]).success();
    let copy_revset = format!("description(substring:original) ~ {original}");
    let copy = id(&copy_revset);
    work_dir.run_jj(["abandon", &original]).success();
    let abandon_op = work_dir
        .run_jj(["op", "log", "--no-graph", "-n1", "-T=id"])
        .success()
        .stdout
        .raw()
        .to_owned();
    work_dir.run_jj(["op", "revert", &abandon_op]).success();
    work_dir
        .run_jj(["describe", "-r", &copy, "-m=rewritten"])
        .success();
    let rewritten = id("description(substring:rewritten)");

    work_dir.run_jj(["op", "restore", &abandon_op]).success();
    assert_eq!(id(&copy_revset), copy);
    let restore_diff = op_diff_changed_commits(&work_dir, "@");
    assert_eq!(
        originals_listed_after(&restore_diff, &copy),
        [rewritten.as_str()]
    );
    assert!(
        restore_diff
            .lines()
            .any(|line| line == format!("- {original}"))
    );
}

/// A filter on the displayed revisions selects which changes are shown. It does
/// not change the predecessors of a change that is shown.
#[test]
fn test_redoing_squash_keeps_its_sources_under_a_revset_filter() {
    let test_env = create_replay_test_environment();
    test_env.run_jj_in(".", ["git", "init", "repo"]).success();
    let work_dir = test_env.work_dir("repo");
    let id = |revset: &str| commit_id(&work_dir, revset);

    work_dir
        .run_jj(["new", "root()", "-m=destination"])
        .success();
    work_dir.write_file("destination", "destination\n");
    work_dir.run_jj(["new", "-m=source"]).success();
    work_dir.write_file("source", "source\n");
    work_dir.run_jj(["status"]).success();
    let destination = id("@-");
    let source = id("@");

    let squash = ["squash", FIXED_COMMIT_TIME, "--keep-emptied", "-m=squashed"];
    let filter = "--show-changes-in=description(substring:squashed)";
    work_dir.run_jj(squash).success();
    let new_destination = id("@-");
    let first_diff = op_diff_changed_commits_in(&work_dir, "@", filter);
    let mut originals = [destination.as_str(), source.as_str()];
    originals.sort_unstable();
    assert_eq!(
        originals_listed_after(&first_diff, &new_destination),
        originals
    );

    work_dir.run_jj(["undo"]).success();
    work_dir.run_jj(squash).success();
    assert_eq!(id("@-"), new_destination);
    assert_eq!(
        op_diff_changed_commits_in(&work_dir, "@", filter),
        first_diff
    );
}

fn commit_id(work_dir: &TestWorkDir, revset: &str) -> String {
    work_dir
        .run_jj(["log", "--no-graph", "-r", revset, "-T=commit_id"])
        .success()
        .stdout
        .raw()
        .to_owned()
}

/// Returns the "Changed commits" part of `jj op diff --op <op>`, with each
/// commit shown by its full ID.
fn op_diff_changed_commits(work_dir: &TestWorkDir, op: &str) -> String {
    op_diff_changed_commits_in(work_dir, op, "--show-changes-in=all()")
}

fn op_diff_changed_commits_in(work_dir: &TestWorkDir, op: &str, filter: &str) -> String {
    let output = work_dir
        .run_jj([
            "op",
            "diff",
            "--op",
            op,
            "--no-graph",
            "--patch",
            "--git",
            filter,
            "--config=templates.commit_summary='commit_id'",
        ])
        .success();
    let stdout = output.stdout.raw();
    let section = &stdout[stdout.find("Changed commits:\n").unwrap()..];
    let end = section
        .find("\nChanged working copy")
        .unwrap_or(section.len());
    section[..end].to_owned()
}

/// Returns the sorted commits that `jj op diff --no-graph` lists as removed
/// right after the added commit `new_commit`.
fn originals_listed_after(section: &str, new_commit: &str) -> Vec<String> {
    let added = format!("+ {new_commit}");
    let mut originals: Vec<String> = section
        .lines()
        .skip_while(|line| *line != added)
        .skip(1)
        .map_while(|line| line.strip_prefix("- "))
        .map(str::to_owned)
        .collect();
    originals.sort_unstable();
    originals
}

#[must_use]
fn get_log_output(work_dir: &TestWorkDir) -> CommandOutput {
    let template = r#"commit_id.short() ++ " " ++ description"#;
    work_dir.run_jj(["log", "-T", template])
}
