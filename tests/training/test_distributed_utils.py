from training.distributed import get_distributed_state_from_env


def test_distributed_state_defaults_to_single_process():
    state = get_distributed_state_from_env({})

    assert not state.enabled
    assert state.rank == 0
    assert state.world_size == 1
    assert state.local_rank == 0
    assert state.is_main_process


def test_distributed_state_reads_torchrun_env():
    state = get_distributed_state_from_env(
        {
            "RANK": "1",
            "WORLD_SIZE": "4",
            "LOCAL_RANK": "1",
        }
    )

    assert state.enabled
    assert state.rank == 1
    assert state.world_size == 4
    assert state.local_rank == 1
    assert not state.is_main_process
