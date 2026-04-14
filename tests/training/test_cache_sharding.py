import pytest

from training.cache_sharding import select_shard


def test_select_shard_evenly_distributes_items():
    items = list(range(10))

    shards = [select_shard(items, num_shards=3, shard_index=i) for i in range(3)]

    assert shards == [
        [0, 3, 6, 9],
        [1, 4, 7],
        [2, 5, 8],
    ]


def test_select_shard_rejects_invalid_shard_index():
    with pytest.raises(ValueError, match="shard_index"):
        select_shard([1, 2, 3], num_shards=2, shard_index=2)


def test_select_shard_rejects_invalid_num_shards():
    with pytest.raises(ValueError, match="num_shards"):
        select_shard([1, 2, 3], num_shards=0, shard_index=0)
