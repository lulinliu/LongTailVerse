from pathlib import Path

from training.config import Stage1RigDataConfig
from training.dataset_rig_stage1 import Stage1RigDataset


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid")
ALLOWLIST = Path(
    "/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json"
)


def test_dataset_honors_uuid_allowlist():
    config = Stage1RigDataConfig(
        data_root=DATA_ROOT,
        clip_length=2,
        output_size=(96, 160),
        fixed_target="cross_left",
        max_items=3,
        uuid_allowlist_json=ALLOWLIST,
    )
    dataset = Stage1RigDataset(config=config)

    assert len(dataset) == 3
    for uuid_dir in dataset.uuid_dirs:
        assert uuid_dir.exists()
        assert uuid_dir.parent == DATA_ROOT
