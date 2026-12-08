"""
Copyright [2026] [Yash Verma]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

from __future__ import annotations

from mnemos.data.download import (
    ArchiveSecurityError,
    ByteLimitExceededError,
    CredentialsError,
    DownloadError,
    DownloadManifest,
    DownloadResult,
    FileChecksum,
    default_datasets_dir,
    download_hf,
    download_kaggle,
    download_url,
    is_supported_archive,
    resolve_project_root,
    safe_extract_archive,
    sanitize_filename,
    sha256_file,
    validate_hf_repo_id,
    validate_http_url,
    validate_kaggle_slug,
    validate_target_name,
)
from mnemos.data.loader import ByteWindowLoader, PackedSequenceLoader, ShardCorpus
from mnemos.data.sharding import (
    IDX_MAGIC,
    IDX_VERSION,
    ByteShardBuilder,
    DatasetMeta,
    ShardDocument,
    ShardIndex,
    ShardManifestEntry,
    ShardSourceSpec,
    SplitMode,
    assign_split,
    build_shards,
    discover_source_files,
    doc_digest64,
    infer_split_from_path,
    iter_source_documents,
    iter_source_records,
    normalize_split_name,
    normalize_text,
    read_shard_index,
    validate_license,
)

__all__ = [
    "IDX_MAGIC",
    "IDX_VERSION",
    "ArchiveSecurityError",
    "ByteLimitExceededError",
    "ByteShardBuilder",
    "ByteWindowLoader",
    "CredentialsError",
    "DatasetMeta",
    "DownloadError",
    "DownloadManifest",
    "DownloadResult",
    "FileChecksum",
    "PackedSequenceLoader",
    "ShardCorpus",
    "ShardDocument",
    "ShardIndex",
    "ShardManifestEntry",
    "ShardSourceSpec",
    "SplitMode",
    "assign_split",
    "build_shards",
    "default_datasets_dir",
    "discover_source_files",
    "doc_digest64",
    "download_hf",
    "download_kaggle",
    "download_url",
    "infer_split_from_path",
    "is_supported_archive",
    "iter_source_documents",
    "iter_source_records",
    "normalize_split_name",
    "normalize_text",
    "read_shard_index",
    "resolve_project_root",
    "safe_extract_archive",
    "sanitize_filename",
    "sha256_file",
    "validate_hf_repo_id",
    "validate_http_url",
    "validate_kaggle_slug",
    "validate_license",
    "validate_target_name",
]
