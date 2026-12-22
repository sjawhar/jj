// Copyright 2020-2023 The Jujutsu Authors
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

use std::iter;

use jj_lib::op_heads_store;
use jj_lib::op_store::OpStoreError;
use jj_lib::op_walk;
use jj_lib::operation::Operation;
use jj_lib::repo::RepoLoader;

use crate::cli_util::CommandHelper;
use crate::cli_util::merge_operations;
use crate::cli_util::short_operation_hash;
use crate::command_error::CommandError;
use crate::command_error::user_error;
use crate::ui::Ui;

/// Make an operation part of the operation log
///
/// By default, operations are automatically integrated into the operation log,
/// but `--no-integrate-operation` or internal errors may cause that to not
/// happen. This command can then be used for making such operations part of the
/// operation log.
///
/// Running this command on an operation that is already in the operation log
/// (`jj op log`) has no effect.
///
/// Fails if `jj util gc --views-only` deleted the view of the operation, or of
/// the operation that its merge with the current operations starts from.
#[derive(clap::Args, Clone, Debug)]
pub struct OperationIntegrateArgs {
    /// The operation to integrate
    operation: String,
}

pub async fn cmd_op_integrate(
    ui: &mut Ui,
    command: &CommandHelper,
    args: &OperationIntegrateArgs,
) -> Result<(), CommandError> {
    let workspace_command = command.workspace_helper_no_snapshot(ui).await?;
    let target_op = workspace_command.resolve_single_op(&args.operation)?;
    let repo_loader = workspace_command.repo().loader();
    {
        // A trim of old views holds the operation heads lock, so the views
        // checked under it stay until the operation is a head.
        let _lock = repo_loader.op_heads_store().lock().await?;
        check_views_to_integrate(repo_loader, &target_op).await?;
        repo_loader
            .op_heads_store()
            .update_op_heads(target_op.parent_ids(), target_op.id())
            .await?;
    }

    op_heads_store::resolve_op_heads(
        repo_loader.op_heads_store().as_ref(),
        repo_loader.op_store(),
        async |op_heads| -> Result<Operation, CommandError> {
            // TODO: It may be helpful to print each operation we're merging here
            let transaction_description = "reconcile divergent operations";
            let merged_operation = merge_operations(
                Some(ui),
                repo_loader,
                op_heads,
                Some(workspace_command.workspace_name()),
                Some(transaction_description),
                command.string_args(),
            )
            .await?;
            writeln!(
                ui.status(),
                "The specified operation has been integrated with other existing operations."
            )?;
            Ok(merged_operation)
        },
    )
    .await?;

    Ok(())
}

/// Fails if the view of `target_op`, or of an operation that its merge with
/// the current operation heads starts from, is missing. Otherwise the
/// operation would become a head that no command can load.
async fn check_views_to_integrate(
    repo_loader: &RepoLoader,
    target_op: &Operation,
) -> Result<(), CommandError> {
    let mut head_ops = vec![];
    for id in repo_loader.op_heads_store().get_op_heads().await? {
        head_ops.push(repo_loader.load_operation(&id).await?);
    }
    let bases = op_walk::closest_common_ancestors(head_ops, [target_op.clone()]).await?;
    if bases.iter().any(|op| op.id() == target_op.id()) {
        // The operation is already in the operation log.
        return Ok(());
    }
    for op in iter::once(target_op).chain(&bases) {
        match op.view().await {
            Ok(_) => {}
            Err(OpStoreError::ObjectNotFound { .. }) => {
                return Err(user_error(format!(
                    "Cannot integrate operation {}: the view of operation {} is missing",
                    short_operation_hash(target_op.id()),
                    short_operation_hash(op.id())
                ))
                .hinted("`jj util gc --views-only` deletes the views of old operations."));
            }
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}
