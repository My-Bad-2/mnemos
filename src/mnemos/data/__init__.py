from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.data.download import (
        ArchiveSecurityError,
        CredentialsError,
        DownloadError,
        DownloadManifest,
        DownloadResult,
        FileChecksum,
        default_datasets_dir,
        download_hf,
        download_kaggle,
        download_url,
        resolve_project_root,
        safe_extract_archive,
    )
    from mnemos.data.loader import ByteWindowBatch, ByteWindowLoader, ShardCorpus
    from mnemos.data.parquet import (
        DEFAULT_PARQUET_BATCH_SIZE,
        DEFAULT_TEXT_COLUMNS,
        ParquetByteIterableDataset,
        ParquetRowGroupUnit,
        build_parquet_dataloader,
        discover_parquet_files,
        iter_parquet_documents,
        iter_parquet_rows,
        iter_parquet_texts,
        plan_row_groups,
        resolve_text_column,
    )
    from mnemos.data.sequence_loader import PackedSequenceBatch, PackedSequenceLoader
    from mnemos.data.sharding import (
        INDEX_MAGIC,
        INDEX_VERSION,
        XXHASH_AVAILABLE,
        ByteShardBuilder,
        RawDocument,
        ShardBuildStats,
        ShardIndexHeader,
        assign_split,
        hash_document_bytes,
        normalize_utf8_text,
        read_shard_index,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_PARQUET_BATCH_SIZE": ("mnemos.data.parquet", "DEFAULT_PARQUET_BATCH_SIZE"),
    "DEFAULT_TEXT_COLUMNS": ("mnemos.data.parquet", "DEFAULT_TEXT_COLUMNS"),
    "INDEX_MAGIC": ("mnemos.data.sharding", "INDEX_MAGIC"),
    "INDEX_VERSION": ("mnemos.data.sharding", "INDEX_VERSION"),
    "XXHASH_AVAILABLE": ("mnemos.data.sharding", "XXHASH_AVAILABLE"),
    "ArchiveSecurityError": ("mnemos.data.download", "ArchiveSecurityError"),
    "ByteShardBuilder": ("mnemos.data.sharding", "ByteShardBuilder"),
    "ByteWindowBatch": ("mnemos.data.loader", "ByteWindowBatch"),
    "ByteWindowLoader": ("mnemos.data.loader", "ByteWindowLoader"),
    "CredentialsError": ("mnemos.data.download", "CredentialsError"),
    "DownloadError": ("mnemos.data.download", "DownloadError"),
    "DownloadManifest": ("mnemos.data.download", "DownloadManifest"),
    "DownloadResult": ("mnemos.data.download", "DownloadResult"),
    "FileChecksum": ("mnemos.data.download", "FileChecksum"),
    "PackedSequenceBatch": ("mnemos.data.sequence_loader", "PackedSequenceBatch"),
    "PackedSequenceLoader": ("mnemos.data.sequence_loader", "PackedSequenceLoader"),
    "ParquetByteIterableDataset": ("mnemos.data.parquet", "ParquetByteIterableDataset"),
    "ParquetRowGroupUnit": ("mnemos.data.parquet", "ParquetRowGroupUnit"),
    "RawDocument": ("mnemos.data.sharding", "RawDocument"),
    "ShardBuildStats": ("mnemos.data.sharding", "ShardBuildStats"),
    "ShardCorpus": ("mnemos.data.loader", "ShardCorpus"),
    "ShardIndexHeader": ("mnemos.data.sharding", "ShardIndexHeader"),
    "assign_split": ("mnemos.data.sharding", "assign_split"),
    "build_parquet_dataloader": ("mnemos.data.parquet", "build_parquet_dataloader"),
    "default_datasets_dir": ("mnemos.data.download", "default_datasets_dir"),
    "discover_parquet_files": ("mnemos.data.parquet", "discover_parquet_files"),
    "download_hf": ("mnemos.data.download", "download_hf"),
    "download_kaggle": ("mnemos.data.download", "download_kaggle"),
    "download_url": ("mnemos.data.download", "download_url"),
    "hash_document_bytes": ("mnemos.data.sharding", "hash_document_bytes"),
    "iter_parquet_documents": ("mnemos.data.parquet", "iter_parquet_documents"),
    "iter_parquet_rows": ("mnemos.data.parquet", "iter_parquet_rows"),
    "iter_parquet_texts": ("mnemos.data.parquet", "iter_parquet_texts"),
    "normalize_utf8_text": ("mnemos.data.sharding", "normalize_utf8_text"),
    "plan_row_groups": ("mnemos.data.parquet", "plan_row_groups"),
    "read_shard_index": ("mnemos.data.sharding", "read_shard_index"),
    "resolve_project_root": ("mnemos.data.download", "resolve_project_root"),
    "resolve_text_column": ("mnemos.data.parquet", "resolve_text_column"),
    "safe_extract_archive": ("mnemos.data.download", "safe_extract_archive"),
}

__all__ = [
    "DEFAULT_PARQUET_BATCH_SIZE",
    "DEFAULT_TEXT_COLUMNS",
    "INDEX_MAGIC",
    "INDEX_VERSION",
    "XXHASH_AVAILABLE",
    "ArchiveSecurityError",
    "ByteShardBuilder",
    "ByteWindowBatch",
    "ByteWindowLoader",
    "CredentialsError",
    "DownloadError",
    "DownloadManifest",
    "DownloadResult",
    "FileChecksum",
    "PackedSequenceBatch",
    "PackedSequenceLoader",
    "ParquetByteIterableDataset",
    "ParquetRowGroupUnit",
    "RawDocument",
    "ShardBuildStats",
    "ShardCorpus",
    "ShardIndexHeader",
    "assign_split",
    "build_parquet_dataloader",
    "default_datasets_dir",
    "discover_parquet_files",
    "download_hf",
    "download_kaggle",
    "download_url",
    "hash_document_bytes",
    "iter_parquet_documents",
    "iter_parquet_rows",
    "iter_parquet_texts",
    "normalize_utf8_text",
    "plan_row_groups",
    "read_shard_index",
    "resolve_project_root",
    "resolve_text_column",
    "safe_extract_archive",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
