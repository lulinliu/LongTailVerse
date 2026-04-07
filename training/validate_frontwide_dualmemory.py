from __future__ import annotations


def summarize_frontwide_dualmemory_preview(batch: dict) -> dict[str, int]:
    return {
        "source_frames": int(batch["source_frames"].shape[1]),
        "target_frames": int(batch["target_frames"].shape[1]),
    }
