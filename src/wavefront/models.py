"""Typed views over the finwave dataset-API responses and the local result.

These are thin, read-only dataclasses; the wire shapes they mirror are the
``/manifest`` and handshake responses of ``/api/datasets-api/{id}``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
_SIDECAR_DIRS = {"images", "labels"}


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass(frozen=True)
class Manifest:
    """Cheap pre-flight metadata for a dataset version (no download minted)."""

    dataset_version_id: str
    parent_dataset_id: str
    name: str
    version_number: int
    fingerprint: str
    sample_count: int
    annotation_count: int
    includes_negatives: bool
    available_formats: list[str]
    frozen_at: Optional[datetime] = None
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_response(cls, d: dict) -> "Manifest":
        return cls(
            dataset_version_id=d.get("datasetVersionId", ""),
            parent_dataset_id=d.get("parentDatasetId", ""),
            name=d.get("name", ""),
            version_number=int(d.get("versionNumber", 0) or 0),
            fingerprint=d.get("fingerprint", ""),
            sample_count=int(d.get("sampleCount", 0) or 0),
            annotation_count=int(d.get("annotationCount", 0) or 0),
            includes_negatives=bool(d.get("includesNegatives", False)),
            available_formats=list(d.get("availableFormats", []) or []),
            frozen_at=_parse_dt(d.get("frozenAt")),
            raw=d,
        )

    def has_format(self, fmt: str) -> bool:
        return fmt.lower() in {f.lower() for f in self.available_formats}


@dataclass(frozen=True)
class Dataset:
    """A fetched, extracted dataset on local disk.

    ``fingerprint`` is the server's content hash for this exact version — record
    it alongside any model you train so the data is traceable.
    """

    id: str
    name: str
    version: int
    fmt: str
    fingerprint: str
    path: Path
    classes: list[str] = field(default_factory=list)
    num_images: int = 0
    num_labels: int = 0

    def __fspath__(self) -> str:        # usable directly as a path
        return str(self.path)

    def __str__(self) -> str:
        return str(self.path)

    @property
    def images_dir(self) -> Path:
        return self.path / "images"

    @property
    def labels_dir(self) -> Path:
        return self.path / "labels"

    @property
    def task(self) -> str:
        """What this dataset is *for*, inferred from its layout.

        ``"detection"`` for detector datasets (extracted to the YOLO ``images/`` +
        ``labels/`` layout); ``"classification"`` for identification exports (one
        folder per individual, no ``images/`` dir). Drives :meth:`torch`.
        """
        return "detection" if self.images_dir.is_dir() else "classification"

    @property
    def class_to_idx(self) -> dict:
        """Map each class label to its index (order follows :attr:`classes`)."""
        return {name: i for i, name in enumerate(self.classes)}

    def _classification_index(self):
        """Return ``(class_to_idx, [(image_path, class_index)])`` for the per-individual
        folders — skipping the ``labels/`` / ``images/`` sidecars and non-images."""
        names = list(self.classes) or sorted(
            d.name
            for d in self.path.iterdir()
            if d.is_dir() and d.name.lower() not in _SIDECAR_DIRS
        )
        class_to_idx = {name: i for i, name in enumerate(names)}
        samples = []
        for name in names:
            d = self.path / name
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in _IMG_EXTS:
                    samples.append((p, class_to_idx[name]))
        return class_to_idx, samples

    def _detection_index(self):
        """Return ``[(image_path, label_path_or_None)]`` pairing each image with its
        YOLO label file under ``labels/`` (``None`` when there is no label = negative)."""
        img_root = self.images_dir if self.images_dir.is_dir() else self.path
        samples = []
        for p in sorted(img_root.rglob("*")):
            if p.suffix.lower() not in _IMG_EXTS:
                continue
            lp = self.labels_dir / f"{p.stem}.txt"
            samples.append((p, lp if lp.exists() else None))
        return samples

    def torch(self, transform=None, image_size=None):
        """A ``torch.utils.data.Dataset`` for this dataset's :attr:`task`.

        Classification datasets yield ``(image, class_index)``; detection datasets
        yield ``(image, {"boxes", "labels"})``. Requires the ``torch`` extra:
        ``pip install "finwave-wavefront[torch]"``. ``transform`` is applied to the
        PIL image (pass e.g. a torchvision transform).

        ``image_size`` is a convenience that *prepends* a resize to the transform
        pipeline (an ``int`` → a square ``(image_size, image_size)``; a ``(h, w)``
        tuple → that size). It only resizes at load time — the fetched bytes on
        disk are never modified, so ``fingerprint`` stays faithful. For
        aspect-preserving or pad-to-square behaviour, pass your own ``transform``
        instead.
        """
        if image_size is not None:
            from torchvision import transforms as T

            size = (image_size, image_size) if isinstance(image_size, int) else image_size
            resize = T.Resize(size)
            transform = resize if transform is None else T.Compose([resize, transform])

        from .torchds import build_torch_dataset

        return build_torch_dataset(self, transform)

    @classmethod
    def from_extracted(cls, *, root: Path, manifest: Manifest, fmt: str) -> "Dataset":
        exts = _IMG_EXTS
        imgs = [p for p in root.rglob("*") if p.suffix.lower() in exts]
        labels = [p for p in root.rglob("*.txt") if "label" in str(p.parent).lower()]
        classes: list[str] = []
        cf = next((p for p in root.rglob("classes.txt")), None)
        if cf is not None:
            classes = [ln.strip() for ln in cf.read_text().splitlines() if ln.strip()]
        return cls(
            id=manifest.dataset_version_id,
            name=manifest.name,
            version=manifest.version_number,
            fmt=fmt,
            fingerprint=manifest.fingerprint,
            path=root,
            classes=classes,
            num_images=len(imgs),
            num_labels=len(labels),
        )
