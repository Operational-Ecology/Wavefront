# wavefront

The official Python client for **[Finwave](https://finwave.io)** datasets.

Finwave serves frozen, versioned wildlife datasets behind a small handshake API.
`wavefront` turns that into one call — whichever kind of dataset it is, and
however Finwave chooses to deliver the bytes.

```bash
pip install finwave-wavefront
```

## Two kinds of dataset, one call

Finwave publishes two kinds of dataset, and `wavefront.fetch(...)` returns both
the same way — a path-like `Dataset` you can hand straight to a trainer. You do
not need to know, or care, which delivery mechanism the server used.

| Kind | What a "class" is | On disk after fetch | Trains |
|---|---|---|---|
| **Detector dataset** | the object to find (`fin`, `fluke`, `eyepatch`) | `data.yaml` + `images/` + `labels/` (standard YOLO) | an object detector |
| **Identification dataset** | an individual animal (`SKU202`, `J38`) | one folder **per individual**, image-folder style | an ID / re-ID model |

### Detector dataset

```python
import wavefront

ds = wavefront.fetch("a7673931-9810-4c52-9654-1c9b1fafb63d", format="yolo")

print(ds.path)          # extracted, ready to train on
print(ds.classes)       # ['fluke']
print(ds.num_images)    # 497
print(ds.fingerprint)   # content hash — record it next to any model you train
```

`ds` is path-like, so it drops straight into a detector trainer:

```python
from ultralytics import YOLO
YOLO("yolo11n.pt").train(data=f"{ds.path}/data.yaml")
```

### Identification dataset

A population's training-data export (the catalogued crops of its identified
individuals) fetches with the *same* call. Instead of a flat `images/`, the
crops land in one folder per individual — ready for an `ImageFolder`-style
classifier or a metric-learning / re-ID trainer:

```python
ds = wavefront.fetch("66f7ad13-f06b-46cb-b7ec-d2a7ac671999", format="yolo")

print(ds.classes)       # ['J16', 'J38', 'SKU202', ...] — the individuals
print(ds.num_images)    # 12053

# ds.path/
#   J16/<crop>.jpg
#   J38/<crop>.jpg
#   SKU202/<crop>.jpg
#   data.yaml, classes.txt
```

Each individual is its own folder, so the class label is the folder name.
Finwave also writes YOLO sidecars (`labels/`, `classes.txt`, `data.yaml`)
alongside them — one full-frame box per crop — so the same export doubles as a
detection dataset if you'd rather consume it that way.

### A ready-to-train loader

Rather than wire up the folders yourself, ask for the loader — `ds.torch()`
returns the `torch.utils.data.Dataset` **for whatever the dataset is for**,
inferred from the dataset:

```python
loader = torch.utils.data.DataLoader(
    ds.torch(image_size=384, transform=my_transform), batch_size=32, shuffle=True)

# identification dataset → yields (image, class_index)   the label is the individual
# detector dataset       → yields (image, {"boxes", "labels"})   YOLO-normalized boxes
```

It skips the `labels/`/`data.yaml` sidecars (so you don't get a phantom class),
and exposes `.classes` / `.class_to_idx`. The optional `image_size=` is a
convenience that resizes **at load time** — the fetched bytes on disk are never
touched, so `fingerprint` stays faithful (resize your dataset on disk yourself if
you want the decode-speed win). Needs the `torch` extra:

```bash
pip install "finwave-wavefront[torch]"
```

### Pre-flight without downloading

```python
m = wavefront.manifest("a7673931-9810-4c52-9654-1c9b1fafb63d")
print(m.name, m.sample_count, m.available_formats)   # Flukes v1 497 ['Yolo']
```

### A reusable client

```python
from wavefront import Client
client = Client(api_key="...", base_url="https://finwave.io")
ds = client.fetch(dataset_id, format="yolo", dest="./data/flukes")
```

### Command line

```bash
export FW_API_TOKEN=...
wavefront manifest a7673931-9810-4c52-9654-1c9b1fafb63d
wavefront fetch    a7673931-9810-4c52-9654-1c9b1fafb63d --format yolo --dest ./data/flukes
```

## How it works

1. `GET /manifest` — cheap metadata + which export formats are ready.
2. `GET ?format=…` — a **handshake** that returns one of two shapes:
   - a signed **`downloadUrl`** → download a zip → extract (detector datasets), or
   - an inline **`manifestJson`** enumerating each sample's signed URL → download
     each into place (identification exports — no zip, no byte duplication).
3. Either way you get a `Dataset` with the same accessors: `ds.path`,
   `ds.classes`, `ds.num_images`, `ds.fingerprint`.

The client picks the path automatically from which field the handshake returns,
so a caller never has to branch on dataset kind.

Downloads are **cached by content fingerprint**, so re-fetching a completed
frozen version is a no-op — cheap to call inside a training loop. And an
interrupted fetch **resumes**: samples already on disk are skipped, so you only
ever pull what you don't already have. A sample that has been deleted upstream
since the version froze is skipped with a warning rather than failing the whole
fetch. The key needs the dataset-download scope.

## Authentication

Provide the key explicitly (`fetch(..., api_key=...)`) or set **`FW_API_TOKEN`**.
For compatibility, `WAVEFRONT_API_KEY`, `FINWAVE_DATASET_API_KEY` and
`DATASET_API_KEY` are also accepted (in that order).

## Errors

All errors subclass `wavefront.WavefrontError`:

| Exception | When |
|---|---|
| `AuthError` | key missing / rejected (401/403) |
| `DatasetNotFoundError` | no such version, or not visible to the key (404) |
| `FormatNotAvailableError` | the version exists but that export hasn't been generated yet (`.available` lists what is) |
| `APIError` | any other non-success response |

## License

MIT © Alexander Barnhill / [Operational Ecology](https://operationalecology.io).
A partnership artifact between finwave and Operational Ecology.
