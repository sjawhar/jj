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

//! Deletes the views of old operations, as `jj util gc --views-only` and the
//! `gc.auto-trim-op-views` setting do.

use std::collections::BTreeSet;
use std::time::Duration;
use std::time::SystemTime;

use jj_lib::config::ConfigGetResultExt as _;
use jj_lib::op_store::OperationId;
use jj_lib::repo::ReadonlyRepo;
use jj_lib::repo::Repo as _;
use jj_lib::simple_op_store::SimpleOpStore;
use jj_lib::simple_op_store::TrimViewsStats;

use crate::cli_util::CommandHelper;
use crate::command_error::CommandError;
use crate::command_error::config_error;
use crate::command_error::user_error;

/// The shortest age of the views that a trim deletes, whatever the settings.
const MIN_TRIM_AGE: Duration = Duration::from_secs(3600);

/// Parses "now" or a positive duration such as "24h" or "14d".
pub fn parse_duration(text: &str) -> Option<Duration> {
    if text == "now" {
        return Some(Duration::ZERO);
    }
    let span: jiff::Span = text.parse().ok()?;
    let duration = span
        .to_duration(jiff::SpanRelativeTo::days_are_24_hours())
        .ok()?;
    if duration.is_negative() {
        return None;
    }
    duration.try_into().ok()
}

/// Formats a duration in whole hours, minutes or seconds, such as "1h".
pub fn format_duration(duration: Duration) -> String {
    let secs = duration.as_secs();
    if secs != 0 && secs.is_multiple_of(3600) {
        format!("{}h", secs / 3600)
    } else if secs != 0 && secs.is_multiple_of(60) {
        format!("{}m", secs / 60)
    } else {
        format!("{secs}s")
    }
}

/// Returns the shortest age of the views that a trim may delete: one hour, or
/// `gc.auto-trim-op-views-interval` if that is longer.
///
/// A command that is still running may need the view of the operation it
/// started from. A transaction restores that view before it publishes, but
/// other reads, such as `jj op log --op-diff`, do not.
pub fn min_trim_age(command: &CommandHelper) -> Result<Duration, CommandError> {
    Ok(trim_interval(command)?.max(MIN_TRIM_AGE))
}

/// Deletes the views of operations older than `older_than`, except the views
/// of the operation heads, of each workspace's working-copy operation, of the
/// operations newer than `older_than`, and of the parents of all these
/// operations.
///
/// Holds the operation heads lock for the whole trim, so that no operation is
/// published meanwhile.
pub async fn trim_op_views(
    command: &CommandHelper,
    repo: &ReadonlyRepo,
    older_than: Duration,
    dry_run: bool,
) -> Result<TrimViewsStats, CommandError> {
    let Some(op_store) = repo.op_store().downcast_ref::<SimpleOpStore>() else {
        return Err(user_error(
            "Cannot trim operation views: only the simple operation store supports it",
        ));
    };
    let _lock = repo.loader().op_heads_store().lock().await?;
    trim_locked(command, repo, op_store, older_than, dry_run).await
}

/// Runs [`trim_op_views()`] if `gc.auto-trim-op-views` is set and no trim of
/// this repo ended in the last `gc.auto-trim-op-views-interval`.
pub async fn auto_trim_op_views(
    command: &CommandHelper,
    repo: &ReadonlyRepo,
) -> Result<(), CommandError> {
    let settings = command.settings();
    let Some(older_than) = settings.get_string("gc.auto-trim-op-views").optional()? else {
        return Ok(());
    };
    let older_than = parse_config_duration("gc.auto-trim-op-views", &older_than)?;
    let interval = trim_interval(command)?;
    let min_age = interval.max(MIN_TRIM_AGE);
    if older_than < min_age {
        return Err(config_error(format!(
            "Invalid `gc.auto-trim-op-views`: {} is shorter than {}, the minimum age (one hour, \
             or gc.auto-trim-op-views-interval if that is longer)",
            format_duration(older_than),
            format_duration(min_age)
        )));
    }
    let Some(op_store) = repo.op_store().downcast_ref::<SimpleOpStore>() else {
        return Ok(());
    };
    // Most commands stop here, without taking the lock.
    if !op_store.view_trim_due(interval)? {
        return Ok(());
    }
    let _lock = repo.loader().op_heads_store().lock().await?;
    // Another process may have trimmed while this one waited for the lock.
    if !op_store.view_trim_due(interval)? {
        return Ok(());
    }
    let result = trim_locked(command, repo, op_store, older_than, false).await;
    // Record a failed trim too, so that it warns at most once per interval. A
    // process killed during the trim records nothing, so the next command
    // trims.
    op_store.record_view_trim()?;
    let stats = result?;
    tracing::info!(?stats, "trimmed the views of old operations");
    Ok(())
}

/// Trims while the caller holds the operation heads lock.
async fn trim_locked(
    command: &CommandHelper,
    repo: &ReadonlyRepo,
    op_store: &SimpleOpStore,
    older_than: Duration,
    dry_run: bool,
) -> Result<TrimViewsStats, CommandError> {
    // Read the heads and the working-copy operations under the lock.
    let keep_ops = ops_to_keep(command, repo).await?;
    Ok(op_store.trim_views(&keep_ops, SystemTime::now() - older_than, dry_run)?)
}

fn trim_interval(command: &CommandHelper) -> Result<Duration, CommandError> {
    let text = command
        .settings()
        .get_string("gc.auto-trim-op-views-interval")?;
    parse_config_duration("gc.auto-trim-op-views-interval", &text)
}

fn parse_config_duration(name: &str, text: &str) -> Result<Duration, CommandError> {
    parse_duration(text).ok_or_else(|| {
        config_error(format!(
            "Invalid `{name}`: expected a positive duration such as \"24h\", got \"{text}\""
        ))
    })
}

/// Lists the operations whose views a trim keeps besides the recent ones: the
/// current operation heads, and the working-copy operation of each workspace
/// that the heads' views name.
async fn ops_to_keep(
    command: &CommandHelper,
    repo: &ReadonlyRepo,
) -> Result<Vec<OperationId>, CommandError> {
    let loader = repo.loader();
    let mut keep_ops = loader.op_heads_store().get_op_heads().await?;
    let mut workspace_names = BTreeSet::new();
    for op_id in &keep_ops {
        let view = loader.load_operation(op_id).await?.view().await?;
        workspace_names.extend(view.wc_commit_ids().keys().cloned());
    }
    for name in &workspace_names {
        let Some(path) = loader.workspace_store().get_workspace_path(name)? else {
            return Err(user_error(format!(
                "Cannot trim operation views: workspace {} has no recorded path, so its \
                 working-copy operation is unknown",
                name.as_symbol()
            )));
        };
        // A moved workspace still needs the view of its working-copy
        // operation to update, but the trim cannot find it.
        if !path.try_exists()? {
            return Err(user_error(format!(
                "Cannot trim operation views: workspace {} is not at its recorded path {}, so its \
                 working-copy operation is unknown",
                name.as_symbol(),
                path.display()
            ))
            .hinted(format!(
                "Move the workspace back, or run `jj workspace forget {}` if it is gone.",
                name.as_symbol()
            )));
        }
        let workspace = command.load_workspace_at(&path, command.settings())?;
        keep_ops.push(workspace.working_copy().operation_id().clone());
    }
    Ok(keep_ops)
}
