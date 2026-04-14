from pathlib import Path
from types import SimpleNamespace
import sys

import torch

sys.modules.setdefault("DracoPy", SimpleNamespace())

from training.build_depthcrafter_cache import build_cache_for_uuid, depthcrafter_inference_size


def test_depthcrafter_inference_size_rounds_up_to_model_friendly_grid():
    assert depthcrafter_inference_size((576, 1024)) == (576, 1024)
    assert depthcrafter_inference_size((384, 672)) == (384, 704)


def test_build_cache_for_uuid_pads_depthcrafter_input_and_crops_saved_cache(monkeypatch, tmp_path: Path):
    uuid_dir = tmp_path / "demo-uuid"
    uuid_dir.mkdir()

    metadata = SimpleNamespace(
        uuid="demo-uuid",
        source=SimpleNamespace(video_path=uuid_dir / "front.mp4"),
    )
    monkeypatch.setattr("training.build_depthcrafter_cache.build_stage1_metadata", lambda _: metadata)
    monkeypatch.setattr("training.build_depthcrafter_cache.source_frame_count", lambda _: 2)

    def fake_read_video_clip(video_path: Path, frame_indices: list[int], output_size: tuple[int, int]) -> torch.Tensor:
        assert video_path == metadata.source.video_path
        assert frame_indices == [0, 1]
        assert output_size == (384, 672)
        return torch.arange(2 * 3 * 384 * 672, dtype=torch.float32).reshape(2, 3, 384, 672)

    monkeypatch.setattr("training.build_depthcrafter_cache.read_video_clip", fake_read_video_clip)

    class FakeDepthCrafterDemo:
        def __init__(self) -> None:
            self.calls = []

        def infer(self, frames, *args, **kwargs):
            self.calls.append(frames.shape)
            assert frames.shape == (2, 384, 704, 3)
            return torch.ones((2, 1, 384, 704), dtype=torch.float32)

    estimator = FakeDepthCrafterDemo()
    cache_path = build_cache_for_uuid(
        uuid_dir=uuid_dir,
        output_size=(384, 672),
        depth_estimater=estimator,
        cache_root=tmp_path,
        depth_inference_steps=5,
        depth_guidance_scale=1.0,
        near=1e-4,
        far=1e4,
        window_size=110,
        overlap=25,
        overwrite=True,
    )

    assert estimator.calls == [(2, 384, 704, 3)]
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    assert payload["output_size"] == (384, 672)
    assert payload["depth_sequence"].shape == (2, 1, 384, 672)
