"""Dataset registry, licence verification, and local directory checker."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    task: str
    licence: str
    commercial_allowed: bool
    source_url: str
    expected_subdirs: tuple[str, ...]


DATASETS: dict[str, DatasetSpec] = {
    "visdrone": DatasetSpec(
        name="VisDrone2019-DET",
        task="UAV people & vehicle object detection (YOLOv8)",
        licence="Academic / Non-Commercial Research Only (AISKYEYE)",
        commercial_allowed=False,
        source_url="https://github.com/VisDrone/VisDrone-Dataset",
        expected_subdirs=("VisDrone2019-DET-train", "VisDrone2019-DET-val"),
    ),
    "floodnet": DatasetSpec(
        name="FloodNet-Supervised_v1.0",
        task="UAV semantic segmentation (buildings, roads, flooding)",
        licence="Academic / Non-Commercial Research (FloodNet / IEEE DataPort)",
        commercial_allowed=False,
        source_url="https://github.com/BinaLab/FloodNet-Supervised_v1.0",
        expected_subdirs=("train", "val"),
    ),
    "xbd": DatasetSpec(
        name="xBD (xView2)",
        task="Satellite pre/post-disaster building damage assessment",
        licence="CC-BY-NC-SA 4.0 (Non-Commercial)",
        commercial_allowed=False,
        source_url="https://xview2.org/",
        expected_subdirs=("train", "tier3", "hold"),
    ),
}


def check_dataset_ready(dataset_key: str, root_dir: Path, accept_noncommercial: bool = False) -> dict[str, object]:
    key = dataset_key.lower()
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Choose from: {list(DATASETS.keys())}")
    spec = DATASETS[key]

    if not accept_noncommercial and not spec.commercial_allowed:
        return {
            "ready": False,
            "dataset": spec.name,
            "licence": spec.licence,
            "reason": "Non-commercial dataset licence not acknowledged (pass --accept-licence).",
        }

    if not root_dir.exists():
        return {
            "ready": False,
            "dataset": spec.name,
            "licence": spec.licence,
            "reason": f"Dataset directory not found: {root_dir}. Download from {spec.source_url}",
        }

    present = [d for d in spec.expected_subdirs if (root_dir / d).exists()]
    if not present:
        return {
            "ready": False,
            "dataset": spec.name,
            "licence": spec.licence,
            "reason": f"Expected subdirectories {spec.expected_subdirs} not found in {root_dir}.",
        }

    return {
        "ready": True,
        "dataset": spec.name,
        "licence": spec.licence,
        "present_splits": present,
    }


if __name__ == "__main__":
    for k, s in DATASETS.items():
        print(f"- {s.name} ({k}): {s.task} | Licence: {s.licence} | URL: {s.source_url}")
