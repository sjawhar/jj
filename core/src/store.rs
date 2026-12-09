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

//! A wrapper around the [`Backend`] that provides convenient types and caching.

use std::fmt::Debug;
use std::fmt::Formatter;
use std::hash::RandomState;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;

use clru::CLruCache;
use clru::WeightScale;
use futures::AsyncRead;
use futures::AsyncReadExt as _;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use pollster::FutureExt as _;

use crate::backend;
use crate::backend::Backend;
use crate::backend::BackendError;
use crate::backend::BackendResult;
use crate::backend::ChangeId;
use crate::backend::CommitId;
use crate::backend::CopyRecord;
use crate::backend::FileId;
use crate::backend::SigningFn;
use crate::backend::SymlinkId;
use crate::backend::TreeId;
use crate::cached_loader::CachedLoader;
use crate::commit::Commit;
use crate::files::MergeOptions;
use crate::merge::Merge;
use crate::merged_tree::MergedTree;
use crate::object_read::ObjectRead;
use crate::object_read::ObjectReadResults;
use crate::object_read::ObjectRequest;
use crate::repo_path::RepoPath;
use crate::repo_path::RepoPathBuf;
use crate::signing::Signer;
use crate::tree::Tree;

// There are more tree objects than commits, and trees are often shared across
// commits.
pub(crate) const COMMIT_CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::new(100).unwrap();
const TREE_CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::new(1000).unwrap();
// A merge resolves the same conflict of files again at each step that leaves
// it, and a debug build merges each resolved tree again to check it; a merge
// of many paths needs as many entries as it has conflicts of files.
const FILE_MERGE_CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::new(100_000).unwrap();
// The bytes allocated for file contents, and one more for each file, that the
// store keeps for the merges that read them: a merge reads the files of a
// conflict again at each step that leaves it.
const FILE_CONTENT_CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::new(64 << 20).unwrap();

/// The path and the file ids of a merge of files' contents, simplified.
pub(crate) type FileMergeInputs = (RepoPathBuf, Merge<FileId>);

/// The contents of the files that merges read, by path and id.
///
/// The cache weighs each content by the bytes allocated for it, which can be
/// more than the bytes it holds.
type FileContentCache = CLruCache<(RepoPathBuf, FileId), Arc<Vec<u8>>, RandomState, ContentSize>;

/// Weighs a file's content in the store's cache by its buffer's capacity.
struct ContentSize;

impl WeightScale<(RepoPathBuf, FileId), Arc<Vec<u8>>> for ContentSize {
    fn weight(&self, _key: &(RepoPathBuf, FileId), content: &Arc<Vec<u8>>) -> usize {
        content.capacity()
    }
}

/// Wraps the low-level backend and makes it return more convenient types. Also
/// adds caching.
pub struct Store {
    backend: Box<dyn Backend>,
    signer: Signer,
    // Concurrent cache misses for the same object share a single backend read.
    commit_cache: CachedLoader<CommitId, Arc<backend::Commit>>,
    tree_cache: CachedLoader<(RepoPathBuf, TreeId), Arc<backend::Tree>>,
    /// The file that each merge of files' contents wrote.
    ///
    /// The value is none where the contents did not merge.
    file_merge_cache: Mutex<CLruCache<FileMergeInputs, Option<FileId>>>,
    /// The contents of the files that merges read, by path and id.
    file_content_cache: Mutex<FileContentCache>,
    merge_options: MergeOptions,
}

impl Debug for Store {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error> {
        f.debug_struct("Store")
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

impl Store {
    /// Creates a store wrapping `backend`.
    pub fn new(
        backend: Box<dyn Backend>,
        signer: Signer,
        merge_options: MergeOptions,
    ) -> Arc<Self> {
        Arc::new(Self {
            backend,
            signer,
            commit_cache: CachedLoader::new(COMMIT_CACHE_CAPACITY),
            tree_cache: CachedLoader::new(TREE_CACHE_CAPACITY),
            file_merge_cache: Mutex::new(CLruCache::new(FILE_MERGE_CACHE_CAPACITY)),
            file_content_cache: Mutex::new(CLruCache::with_scale(
                FILE_CONTENT_CACHE_CAPACITY,
                ContentSize,
            )),
            merge_options,
        })
    }

    /// The underlying backend.
    pub fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    /// Returns backend as the implementation type.
    pub fn backend_impl<T: Backend>(&self) -> Option<&T> {
        self.backend.downcast_ref()
    }

    /// The signer used for signing and verifying commits.
    pub fn signer(&self) -> &Signer {
        &self.signer
    }

    /// Default merge options to be used when resolving parent trees.
    pub fn merge_options(&self) -> &MergeOptions {
        &self.merge_options
    }

    /// Returns the copy records between `root` and `head`. See
    /// [`Backend::get_copy_records()`].
    pub fn get_copy_records(
        &self,
        paths: Option<&[RepoPathBuf]>,
        root: &CommitId,
        head: &CommitId,
    ) -> BackendResult<BoxStream<'_, BackendResult<CopyRecord>>> {
        self.backend.get_copy_records(paths, root, head)
    }

    /// The length of commit IDs in bytes.
    pub fn commit_id_length(&self) -> usize {
        self.backend.commit_id_length()
    }

    /// The length of change IDs in bytes.
    pub fn change_id_length(&self) -> usize {
        self.backend.change_id_length()
    }

    /// The root commit's ID.
    pub fn root_commit_id(&self) -> &CommitId {
        self.backend.root_commit_id()
    }

    /// The root commit's change ID.
    pub fn root_change_id(&self) -> &ChangeId {
        self.backend.root_change_id()
    }

    /// The empty tree's ID.
    pub fn empty_tree_id(&self) -> &TreeId {
        self.backend.empty_tree_id()
    }

    /// The number of concurrent requests the backend can handle well. See
    /// [`Backend::concurrency()`].
    pub fn concurrency(&self) -> usize {
        self.backend.concurrency()
    }

    /// Whether known reads should be collected before content readers run.
    pub fn supports_object_recovery(&self) -> bool {
        self.backend.supports_object_recovery()
    }

    /// Prepares this request and returns its request-local ordered outcomes.
    pub async fn prefetch_objects(&self, request: &ObjectRequest<'_>) -> ObjectReadResults {
        self.backend.prefetch_objects(request).await
    }

    fn uncached_file_request<'a>(
        &self,
        files: impl IntoIterator<Item = (&'a RepoPath, &'a FileId)>,
    ) -> ObjectRequest<'a> {
        ObjectRequest {
            required: files
                .into_iter()
                .filter(|&(path, id)| !self.has_file_content(path, id))
                .map(|(path, id)| ObjectRead::file(path, id))
                .collect(),
            markers: vec![],
        }
    }

    /// Prepares file contents that are not already in the store's content cache.
    pub(crate) fn prefetch_uncached_files<'a>(
        &'a self,
        files: impl IntoIterator<Item = (&'a RepoPath, &'a FileId)>,
    ) -> BoxFuture<'a, ObjectReadResults> {
        let request = self.uncached_file_request(files);
        Box::pin(async move { self.prefetch_objects(&request).await })
    }

    /// Prepares file contents that are not already in the store's content cache
    /// and reports any preparation failure in request order.
    pub(crate) fn prefetch_file_contents<'a>(
        &'a self,
        files: impl IntoIterator<Item = (&'a RepoPath, &'a FileId)>,
    ) -> BoxFuture<'a, BackendResult<()>> {
        let request = self.uncached_file_request(files);
        Box::pin(async move {
            self.prefetch_objects(&request)
                .await
                .check_required(&request)
        })
    }

    /// Returns a resolved empty tree.
    pub fn empty_merged_tree(self: &Arc<Self>) -> MergedTree {
        let empty_tree_id = self.backend.empty_tree_id().clone();
        MergedTree::resolved(self.clone(), empty_tree_id)
    }

    /// Returns the ID of a resolved empty tree.
    pub fn empty_merged_tree_id(&self) -> Merge<TreeId> {
        Merge::resolved(self.backend.empty_tree_id().clone())
    }

    /// Returns the root commit.
    pub async fn root_commit(self: &Arc<Self>) -> Commit {
        self.get_commit_async(self.backend.root_commit_id())
            .await
            .unwrap()
    }

    /// Reads a commit, blocking until it's loaded. Prefer
    /// [`Self::get_commit_async()`] in new code.
    pub fn get_commit(self: &Arc<Self>, id: &CommitId) -> BackendResult<Commit> {
        self.get_commit_async(id).block_on()
    }

    /// Reads a commit, using the cache if possible.
    pub async fn get_commit_async(self: &Arc<Self>, id: &CommitId) -> BackendResult<Commit> {
        let data = self.get_backend_commit(id).await?;
        Ok(Commit::new(self.clone(), id.clone(), data))
    }

    async fn get_backend_commit(
        self: &Arc<Self>,
        id: &CommitId,
    ) -> BackendResult<Arc<backend::Commit>> {
        self.commit_cache
            .get_or_load(id, || {
                let store = self.clone();
                let id = id.clone();
                async move {
                    let commit = store.backend.read_commit(&id).await?;
                    Ok(Arc::new(commit))
                }
            })
            .await
    }

    /// Writes a commit to the backend, optionally signing it. The commit must
    /// have at least one parent.
    pub async fn write_commit(
        self: &Arc<Self>,
        commit: backend::Commit,
        sign_with: Option<&mut SigningFn<'_>>,
    ) -> BackendResult<Commit> {
        assert!(!commit.parents.is_empty());

        let (commit_id, commit) = self.backend.write_commit(commit, sign_with).await?;
        let data = Arc::new(commit);
        self.commit_cache.insert(commit_id.clone(), data.clone());

        Ok(Commit::new(self.clone(), commit_id, data))
    }

    /// Reads the tree at directory `dir`, using the cache if possible.
    pub async fn get_tree(self: &Arc<Self>, dir: RepoPathBuf, id: &TreeId) -> BackendResult<Tree> {
        let data = self.get_backend_tree(&dir, id).await?;
        Ok(Tree::new(self.clone(), dir, id.clone(), data))
    }

    async fn get_backend_tree(
        self: &Arc<Self>,
        dir: &RepoPath,
        id: &TreeId,
    ) -> BackendResult<Arc<backend::Tree>> {
        let key = (dir.to_owned(), id.clone());
        self.tree_cache
            .get_or_load(&key, || {
                let store = self.clone();
                let key = key.clone();
                async move {
                    let (dir, id) = &key;
                    let data = store.backend.read_tree(dir, id).await?;
                    Ok(Arc::new(data))
                }
            })
            .await
    }

    /// Writes a tree for the directory at `path` to the backend.
    pub async fn write_tree(
        self: &Arc<Self>,
        path: &RepoPath,
        tree: backend::Tree,
    ) -> BackendResult<Tree> {
        // Every empty tree has the empty tree's id, whatever its path
        // (`Backend::empty_tree_id`), so the store writes none.
        if tree.is_empty() {
            return Ok(Tree::empty(self.clone(), path.to_owned()));
        }
        let tree_id = self.backend.write_tree(path, &tree).await?;
        let data = Arc::new(tree);
        self.tree_cache
            .insert((path.to_owned(), tree_id.clone()), data.clone());

        Ok(Tree::new(self.clone(), path.to_owned(), tree_id, data))
    }

    /// Returns a reader for the contents of a file.
    pub async fn read_file(
        &self,
        path: &RepoPath,
        id: &FileId,
    ) -> BackendResult<Pin<Box<dyn AsyncRead + Send>>> {
        self.backend.read_file(path, id).await
    }

    /// Whether the existing content cache can satisfy this read without I/O.
    fn has_file_content(&self, path: &RepoPath, id: &FileId) -> bool {
        self.file_content_cache
            .lock()
            .unwrap()
            .peek(&(path.to_owned(), id.clone()))
            .is_some()
    }

    /// Reads the content of the file `id` at `path` whole.
    ///
    /// A merge reads the files of a conflict this way. The store keeps the
    /// contents that it read this way, up to 64 MiB of allocated buffers in
    /// all, so that a later read of a file that it holds comes from the store
    /// and not from the backend.
    pub(crate) async fn read_file_content(
        &self,
        path: &RepoPath,
        id: &FileId,
    ) -> BackendResult<Arc<Vec<u8>>> {
        let key = (path.to_owned(), id.clone());
        if let Some(content) = self.file_content_cache.lock().unwrap().get(&key) {
            return Ok(content.clone());
        }
        let mut content = vec![];
        self.read_file(path, id)
            .await?
            .read_to_end(&mut content)
            .await
            .map_err(|err| BackendError::ReadFile {
                path: path.to_owned(),
                id: id.clone(),
                source: err.into(),
            })?;
        let content = Arc::new(content);
        // A content whose buffer is larger than the cache is given back, and
        // not kept.
        drop(
            self.file_content_cache
                .lock()
                .unwrap()
                .put_with_weight(key, content.clone()),
        );
        Ok(content)
    }

    /// Returns the size of a file's contents if the backend can tell it
    /// without reading them. See [`Backend::file_size()`].
    pub async fn file_size(&self, path: &RepoPath, id: &FileId) -> BackendResult<Option<u64>> {
        self.backend.file_size(path, id).await
    }

    /// Writes the contents of a file to the backend.
    pub async fn write_file(
        &self,
        path: &RepoPath,
        contents: &mut (dyn AsyncRead + Send + Unpin),
    ) -> BackendResult<FileId> {
        self.backend.write_file(path, contents).await
    }

    /// Returns what this store's merge of the files of `key` gave before.
    ///
    /// The merge of the contents of the files of `key` at its path gave the
    /// file it wrote, or none where the contents did not merge. Returns `None`
    /// where this store did not merge them before. The merge reads the contents
    /// and the store's merge options alone, so a merge of the same files gives
    /// the same.
    pub(crate) fn cached_file_merge(&self, key: &FileMergeInputs) -> Option<Option<FileId>> {
        self.file_merge_cache.lock().unwrap().get(key).cloned()
    }

    /// Keeps what the merge of the contents of the files of `key` gave.
    pub(crate) fn cache_file_merge(&self, key: FileMergeInputs, merged: Option<FileId>) {
        self.file_merge_cache.lock().unwrap().put(key, merged);
    }

    /// Reads the target of a symlink.
    pub async fn read_symlink(&self, path: &RepoPath, id: &SymlinkId) -> BackendResult<String> {
        self.backend.read_symlink(path, id).await
    }

    /// Writes a symlink with the given target to the backend.
    pub async fn write_symlink(&self, path: &RepoPath, contents: &str) -> BackendResult<SymlinkId> {
        self.backend.write_symlink(path, contents).await
    }

    /// Clear cached objects. Mainly intended for testing.
    pub fn clear_caches(&self) {
        self.commit_cache.clear();
        self.tree_cache.clear();
        self.file_merge_cache.lock().unwrap().clear();
        self.file_content_cache.lock().unwrap().clear();
    }
}
