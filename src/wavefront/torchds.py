"""Optional PyTorch data loaders for a fetched :class:`~wavefront.models.Dataset`.

`Dataset.torch()` returns the ``torch.utils.data.Dataset`` for whatever task the
dataset is *for* — inferred from the dataset + manifest:

* **identification** exports (one folder per individual) → a **classification**
  dataset yielding ``(image, class_index)``, the label being the individual;
* **detector** datasets (YOLO ``images/`` + ``labels/``) → a **detection**
  dataset yielding ``(image, {"boxes", "labels"})`` with YOLO-normalized boxes.

Torch is an optional extra — ``pip install "finwave-wavefront[torch]"`` — so this
module never imports it at load time; the import happens inside
:func:`build_torch_dataset` with a clear error if the extra is missing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional


def _load_image(path: Path):
    """Load an RGB PIL image. Pillow ships with the torch extra (via torchvision)."""
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - guarded by the extra
        raise ImportError(
            "reading images needs Pillow — install the extra: "
            "`pip install 'finwave-wavefront[torch]'`"
        ) from e
    with Image.open(path) as im:
        return im.convert("RGB")


def build_torch_dataset(ds, transform: Optional[Callable[[Any], Any]] = None):
    """Build the task-appropriate ``torch.utils.data.Dataset`` for ``ds``.

    Raises :class:`ImportError` if the ``torch`` extra is not installed.
    """
    try:
        from torch.utils.data import Dataset as TorchDataset
    except ImportError as e:
        raise ImportError(
            "Dataset.torch() requires PyTorch — install the extra: "
            "`pip install 'finwave-wavefront[torch]'`"
        ) from e

    task = ds.task

    if task == "classification":
        class_to_idx, samples = ds._classification_index()

        class ClassificationDataset(TorchDataset):
            """``(image, class_index)`` — the label is the individual (folder name)."""

            classes = list(ds.classes)

            def __init__(self) -> None:
                self.samples = samples
                self.class_to_idx = class_to_idx
                self.transform = transform

            def __len__(self) -> int:
                return len(self.samples)

            def __getitem__(self, index: int):
                path, label = self.samples[index]
                image = _load_image(path)
                if self.transform is not None:
                    image = self.transform(image)
                return image, label

        return ClassificationDataset()

    if task == "detection":
        import torch

        samples = ds._detection_index()
        class_to_idx = ds.class_to_idx

        class DetectionDataset(TorchDataset):
            """``(image, target)`` with ``target = {"boxes", "labels"}``.

            Boxes are YOLO-normalized ``[cx, cy, w, h]`` in ``[0, 1]`` (as stored on
            disk); convert to pixels/``xyxy`` in your ``transform`` if a detector
            wants that.
            """

            classes = list(ds.classes)

            def __init__(self) -> None:
                self.samples = samples
                self.class_to_idx = class_to_idx
                self.transform = transform

            def __len__(self) -> int:
                return len(self.samples)

            def __getitem__(self, index: int):
                image_path, label_path = self.samples[index]
                image = _load_image(image_path)
                boxes, labels = [], []
                if label_path is not None and label_path.exists():
                    for line in label_path.read_text().splitlines():
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        labels.append(int(float(parts[0])))
                        boxes.append([float(v) for v in parts[1:5]])
                target = {
                    "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                    "labels": torch.tensor(labels, dtype=torch.int64),
                }
                if self.transform is not None:
                    image = self.transform(image)
                return image, target

        return DetectionDataset()

    raise ValueError(f"cannot build a torch dataset for task {task!r}")
