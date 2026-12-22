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

use std::io::Write as _;
use std::slice;
use std::time::Duration;
use std::time::SystemTime;

use itertools::Itertools as _;
use jj_lib::repo::Repo as _;
use jj_lib::settings::HumanByteSize;

use crate::cli_util::CommandHelper;
use crate::command_error::CommandError;
use crate::command_error::user_error;
use crate::op_view_trim::format_duration;
use crate::op_view_trim::min_trim_age;
use crate::op_view_trim::parse_duration;
use crate::op_view_trim::trim_op_views;
use crate::ui::Ui;

/// Run backend-dependent garbage collection.
///
/// To garbage-collect old operations and the commits/objects referenced by
/// them, run `jj op abandon ..<some old operation>` before `jj util gc`.
///
/// To save space without abandoning operations, `--views-only` deletes only
/// the views of old operations. The `gc.auto-trim-op-views` setting runs it
/// automatically.
#[derive(clap::Args, Clone, Debug)]
pub struct UtilGcArgs {
    /// Time threshold
    ///
    /// By default, only obsolete objects and operations older than 2 weeks are
    /// pruned.
    ///
    /// Accepts "now" or a duration such as "24h" or "14d". With
    /// `--views-only`, it must be at least 1 hour, and at least
    /// `gc.auto-trim-op-views-interval` if that is longer.
    #[arg(long)]
    expire: Option<String>,

    /// Delete only the views of old operations, and keep every operation
    ///
    /// Keeps the views of the operation heads, of each workspace's
    /// working-copy operation, of the operations newer than `--expire`, and of
    /// the parents of all these operations. Holds the operation heads lock
    /// while it runs. Runs no backend garbage collection. Refuses to run while
    /// a workspace is not at its recorded path.
    ///
    /// `jj op show`, `jj op diff`, `jj op log --op-diff`, `jj op restore`,
    /// `jj op revert`, `jj undo` (from the second undo in a row on),
    /// `--at-operation` and the `at_operation()` revset fail for an operation
    /// whose view was deleted, or whose parent's view was deleted. `jj op
    /// integrate` refuses an operation whose view, or the view of the
    /// operation its merge starts from, was deleted.
    #[arg(long)]
    views_only: bool,

    /// Print what `--views-only` would delete, and delete nothing
    #[arg(long, requires = "views_only")]
    dry_run: bool,
}

pub async fn cmd_util_gc(
    ui: &mut Ui,
    command: &CommandHelper,
    args: &UtilGcArgs,
) -> Result<(), CommandError> {
    if !command.is_at_head_operation() {
        return Err(user_error(
            "Cannot garbage collect from a non-head operation",
        ));
    }
    let age = match args.expire.as_deref() {
        None => Duration::from_secs(14 * 86400),
        Some(expire) => parse_duration(expire).ok_or_else(|| {
            user_error("--expire accepts 'now' or a positive duration such as '24h' or '14d'")
        })?,
    };
    if args.views_only {
        let min_age = min_trim_age(command)?;
        if age < min_age {
            return Err(user_error(format!(
                "--views-only refuses an --expire shorter than {}",
                format_duration(min_age)
            ))
            .hinted(
                "The minimum is 1 hour, or gc.auto-trim-op-views-interval if that is longer. A \
                 command that is still running may need the views of recent operations.",
            ));
        }
    }
    let keep_newer = SystemTime::now() - age;
    let workspace_command = command.workspace_helper(ui).await?;

    let repo = workspace_command.repo();
    if args.views_only {
        let stats = trim_op_views(command, repo, age, args.dry_run).await?;
        let verb = if args.dry_run {
            "Would remove"
        } else {
            "Removed"
        };
        writeln!(
            ui.status(),
            "{verb} {removed} views of old operations ({size}); {remain} views remain.",
            removed = stats.removed_views,
            size = HumanByteSize(stats.removed_bytes),
            remain = stats.views - stats.removed_views,
        )?;
        return Ok(());
    }
    repo.op_store()
        .gc(slice::from_ref(repo.op_id()), keep_newer)
        .await?;

    let new_heads = repo.index().all_heads_for_gc()?.collect_vec();
    repo.store().backend().gc(&new_heads, keep_newer).await?;
    Ok(())
}
