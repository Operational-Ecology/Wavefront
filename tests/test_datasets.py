"""Dataset views (task inference, indexes), the torch loader, and manifest
resume / gone-sample behaviour."""
from __future__ import annotations

import json

import httpx
import pytest
import respx

from wavefront import Client
from wavefront.models import Dataset, Manifest

BASE = "https://finwave.io"
DVID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
FP = "fp-deadbeef"


def _man(**over):
    d = {
        "datasetVersionId": DVID, "parentDatasetId": "p", "name": "T",
        "versionNumber": 1, "fingerprint": FP, "sampleCount": 0,
        "annotationCount": 0, "includesNegatives": False,
        "availableFormats": ["Yolo"],
    }
    d.update(over)
    return d


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


def _img_bytes():
    """A real 16x16 JPEG when Pillow is available (the loader tests decode it),
    else a JPEG magic-number stub (the index/resume tests never decode)."""
    try:
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (123, 0, 0)).save(buf, "JPEG")
        return buf.getvalue()
    except ImportError:
        return b"\xff\xd8\xff"


# ── Dataset views (no network) ───────────────────────────────────────────────

def _make_id_dataset(root) -> Dataset:
    """An identification layout: one folder per individual + labels/ sidecar."""
    for ind, files in {"J38": ["a.jpg", "b.jpg"], "SKU202": ["c.jpg"]}.items():
        (root / ind).mkdir(parents=True)
        for f in files:
            (root / ind / f).write_bytes(_img_bytes())
    (root / "labels").mkdir()
    (root / "labels" / "a.txt").write_text("1 0.5 0.5 1.0 1.0\n")
    (root / "classes.txt").write_text("J38\nSKU202\n")
    (root / "data.yaml").write_text("names:\n  0: J38\n  1: SKU202\n")
    return Dataset.from_extracted(root=root, manifest=Manifest.from_response(_man()), fmt="yolo")


def _make_detector_dataset(root) -> Dataset:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "images" / "x.jpg").write_bytes(_img_bytes())
    (root / "labels" / "x.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (root / "classes.txt").write_text("fin\n")
    return Dataset.from_extracted(root=root, manifest=Manifest.from_response(_man()), fmt="yolo")


def test_task_and_indexes_classification(tmp_path):
    ds = _make_id_dataset(tmp_path / "ds")
    assert ds.task == "classification"
    assert ds.classes == ["J38", "SKU202"]
    assert ds.class_to_idx == {"J38": 0, "SKU202": 1}

    class_to_idx, samples = ds._classification_index()
    # 3 crops; the labels/ dir and classes.txt/data.yaml are NOT classes.
    assert set(class_to_idx) == {"J38", "SKU202"}
    assert len(samples) == 3
    # each sample is (image_path, correct_class_index), never from a sidecar dir
    by_dir = {p.parent.name for p, _ in samples}
    assert by_dir == {"J38", "SKU202"}
    assert all(p.suffix == ".jpg" for p, _ in samples)
    assert {lbl for p, lbl in samples if p.parent.name == "J38"} == {0}
    assert {lbl for p, lbl in samples if p.parent.name == "SKU202"} == {1}


def test_task_and_index_detection(tmp_path):
    ds = _make_detector_dataset(tmp_path / "ds")
    assert ds.task == "detection"
    samples = ds._detection_index()
    assert len(samples) == 1
    img, label = samples[0]
    assert img.name == "x.jpg"
    assert label is not None and label.name == "x.txt"


@pytest.mark.skipif(_torch_available(), reason="torch extra is installed")
def test_torch_without_extra_raises(tmp_path):
    ds = _make_id_dataset(tmp_path / "ds")
    with pytest.raises(ImportError, match=r"finwave-wavefront\[torch\]"):
        ds.torch()


@pytest.mark.skipif(not _torch_available(), reason="needs the torch extra")
def test_torch_classification_dataset(tmp_path):
    ds = _make_id_dataset(tmp_path / "ds")
    tds = ds.torch()
    assert len(tds) == 3
    seen_labels = {tds[i][1] for i in range(len(tds))}
    assert seen_labels == {0, 1}
    img, label = tds[0]
    assert isinstance(label, int)
    assert img.__class__.__module__.split(".")[0] == "PIL"  # no transform → PIL image


def _torchvision_available() -> bool:
    try:
        import torchvision  # noqa: F401
        return _torch_available()
    except ImportError:
        return False


@pytest.mark.skipif(not _torchvision_available(), reason="needs torch + torchvision")
def test_torch_image_size_resizes_at_load(tmp_path):
    ds = _make_id_dataset(tmp_path / "ds")
    img, _ = ds.torch(image_size=64)[0]
    assert img.size == (64, 64)  # resized at load
    # the source crop on disk is unchanged (16x16) — resize was load-time only,
    # so `fingerprint` stays faithful.
    from PIL import Image
    on_disk = next((tmp_path / "ds").rglob("*.jpg"))
    assert Image.open(on_disk).size == (16, 16)


# ── manifest resume / gone-sample (mocked network) ──────────────────────────

def _id_items():
    return [
        {"RelativePath": "J38/a.jpg", "BlobKey": "k/a", "Url": "https://blob/a.jpg",
         "AnimalIdentifier": "J38",
         "Boxes": [{"ClassIndex": 0, "X": 0.5, "Y": 0.5, "Width": 1.0, "Height": 1.0}]},
        {"RelativePath": "SKU202/b.jpg", "BlobKey": "k/b", "Url": "https://blob/b.jpg",
         "AnimalIdentifier": "SKU202",
         "Boxes": [{"ClassIndex": 1, "X": 0.5, "Y": 0.5, "Width": 1.0, "Height": 1.0}]},
    ]


def _mock_handshake(items):
    respx.get(f"{BASE}/api/datasets-api/{DVID}/manifest").mock(
        return_value=httpx.Response(200, json=_man()))
    respx.get(f"{BASE}/api/datasets-api/{DVID}").mock(
        return_value=httpx.Response(200, json={"manifestJson": json.dumps(
            {"Classes": ["J38", "SKU202"], "Items": items})}))


@respx.mock
def test_manifest_resume_skips_already_downloaded(tmp_path):
    _mock_handshake(_id_items())
    a = respx.get("https://blob/a.jpg").mock(return_value=httpx.Response(200, content=b"\xff\xd8\xff"))
    b = respx.get("https://blob/b.jpg").mock(return_value=httpx.Response(200, content=b"\xff\xd8\xff"))

    out = tmp_path / "ds"
    (out / "J38").mkdir(parents=True)
    (out / "J38" / "a.jpg").write_bytes(b"\xff\xd8\xff")  # pre-seed → should be skipped

    ds = Client("k").fetch(DVID, format="yolo", dest=out)

    assert a.call_count == 0   # already on disk → not re-downloaded
    assert b.call_count == 1   # missing → fetched
    assert ds.task == "classification"
    assert (out / ".wavefront-complete").exists()  # nothing transient → marked complete


@respx.mock
def test_manifest_gone_sample_still_completes(tmp_path):
    _mock_handshake(_id_items())
    respx.get("https://blob/a.jpg").mock(return_value=httpx.Response(200, content=b"\xff\xd8\xff"))
    respx.get("https://blob/b.jpg").mock(return_value=httpx.Response(404))  # deleted upstream

    out = tmp_path / "ds"
    ds = Client("k").fetch(DVID, format="yolo", dest=out)

    assert (out / "J38" / "a.jpg").exists()
    assert not (out / "SKU202" / "b.jpg").exists()
    assert ds.num_images == 1
    # a 404 is permanent, so the dataset is as-complete-as-possible → marked.
    assert (out / ".wavefront-complete").exists()


@respx.mock
def test_manifest_transient_failure_leaves_unmarked(tmp_path):
    _mock_handshake(_id_items())
    respx.get("https://blob/a.jpg").mock(return_value=httpx.Response(200, content=b"\xff\xd8\xff"))
    respx.get("https://blob/b.jpg").mock(return_value=httpx.Response(503))  # transient

    out = tmp_path / "ds"
    ds = Client("k").fetch(DVID, format="yolo", dest=out)

    assert ds.num_images == 1
    # transient failure → NOT marked, so a later fetch() resumes the missing sample.
    assert not (out / ".wavefront-complete").exists()
