from __future__ import annotations

from mnemos.data.loader import ByteWindowBatch, ByteWindowLoader, ShardCorpus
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

__all__ = [
    "INDEX_MAGIC",
    "INDEX_VERSION",
    "XXHASH_AVAILABLE",
    "ByteShardBuilder",
    "ByteWindowBatch",
    "ByteWindowLoader",
    "RawDocument",
    "ShardBuildStats",
    "ShardCorpus",
    "ShardIndexHeader",
    "assign_split",
    "hash_document_bytes",
    "normalize_utf8_text",
    "read_shard_index",
]