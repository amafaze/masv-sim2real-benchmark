"""Project paths. Override with environment variables on the server if the
layout differs (AQUATIC_PROJECT, AQUATIC_SOURCES, AQUATIC_RUNS).

Label versions (decision 2026-11-23, see REVISION_PLAN.md):
  v2  (default) visibility-cleaned synthetic labels in image_dataset_labels_v2/:
      segments the human-validated visibility rule marks as imperceptible are
      void (ignored). Final study runs -> runs_v2/.
  v1  original Gazebo labels in image_dataset/ (AQUATIC_LABELS=v1). Used by the
      seed-42 convergence round (runs/) and for the secondary evaluation.
RGB images always come from image_dataset/. The real-image test set is
human-annotated and identical in both versions.
"""
import os
from pathlib import Path

REVISED = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get("AQUATIC_PROJECT", REVISED.parents[1]))
DATASET = PROJECT / "image_dataset"
FROZEN = PROJECT / "dataset_preparation" / "frozen"
SOURCES = Path(os.environ.get(
    "AQUATIC_SOURCES",
    PROJECT / "models" / "training" / "environments" / ".runtime" / "sources"))
PRETRAINED = REVISED / "pretrained"
CONFIGS = REVISED / "configs"

LABELS = os.environ.get("AQUATIC_LABELS", "v2")
if LABELS not in ("v1", "v2"):
    raise SystemExit(f"AQUATIC_LABELS must be v1 or v2, not {LABELS!r}")
LABELS_V2 = PROJECT / "image_dataset_labels_v2"
DERIVED = PROJECT / "models" / "training" / ("derived_data" if LABELS == "v1" else "derived_data_v2")
RUNS = Path(os.environ.get("AQUATIC_RUNS", REVISED / ("runs" if LABELS == "v1" else "runs_v2")))


def label_root(split):
    """Folder holding annotations/panoptic_<split>.json and annotations/panoptic_masks/."""
    if LABELS == "v1" or split == "real_image_test":
        return DATASET / split
    return LABELS_V2 / split
