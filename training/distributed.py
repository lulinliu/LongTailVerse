from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class DistributedState:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def get_distributed_state_from_env(env: dict[str, str] | None = None) -> DistributedState:
    env = os.environ if env is None else env
    world_size = int(env.get("WORLD_SIZE", "1"))
    rank = int(env.get("RANK", "0"))
    local_rank = int(env.get("LOCAL_RANK", "0"))
    return DistributedState(
        enabled=world_size > 1,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
    )
