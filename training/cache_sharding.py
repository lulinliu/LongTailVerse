from __future__ import annotations


def select_shard(items: list, num_shards: int, shard_index: int) -> list:
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    return list(items[shard_index::num_shards])
