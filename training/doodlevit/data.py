# Vendored unchanged from the DoodleViT project (tinyvit_course/data.py, sha256 5dae34d26221aa15).
# The Tiny ViT course (ADR 0023) reads this exact file in its videos; vendor.py checks it is the source byte for byte.

"""Reproducible sampling of official Quick, Draw! bitmaps and shared preprocessing."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

CLASSES = ("airplane", "apple", "bicycle", "cat", "clock", "fish", "flower", "house", "star", "umbrella")
SOURCE_BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
PREPROCESSING_VERSION = "bright-strokes-28-v1"
DATA_LICENSE = "CC BY 4.0"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_fingerprint(manifest):
    payload = {key: value for key, value in manifest.items() if key != "fingerprint"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class DataConfig:
    classes: tuple[str, ...] = CLASSES
    train_per_class: int = 3000
    val_per_class: int = 500
    test_per_class: int = 500
    seed: int = 42

    def __post_init__(self):
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must be nonempty and unique")
        if any(name not in CLASSES for name in self.classes):
            raise ValueError("use categories from the course's fixed class list")
        if min(self.train_per_class, self.val_per_class, self.test_per_class) <= 0:
            raise ValueError("all per-class split sizes must be positive")
        if self.seed < 0:
            raise ValueError("data seed must be nonnegative")

    @property
    def counts(self):
        return {"train": self.train_per_class, "val": self.val_per_class, "test": self.test_per_class}


def download_category(name, directory, retries=3):
    """Cache complete downloads atomically; a failed download never looks complete."""
    path = Path(directory) / f"{name}.npy"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = SOURCE_BASE + urllib.parse.quote(name) + ".npy"
    temporary = path.with_suffix(".npy.part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as response, temporary.open("wb") as output:
                expected = response.headers.get("Content-Length")
                received = 0
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    output.write(chunk)
            if expected is not None and received != int(expected):
                raise OSError("download length does not match Content-Length")
            validate_source(temporary)
            temporary.replace(path)
            return path
        except (OSError, ValueError, EOFError, urllib.error.URLError) as error:
            temporary.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise RuntimeError(
                    f"Could not download {name}: {error}. Supply official category .npy files "
                    "with --source-dir DIRECTORY --offline, or retry with network access."
                ) from error
            time.sleep(attempt + 1)


def validate_source(path):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2 or array.shape[1] != 784 or array.dtype != np.uint8:
        raise ValueError(f"{path}: expected an official uint8 array with shape [N,784]")
    return array


def prepare_dataset(source_dir, output_dir, config=None, download=True):
    """Sample whole categories, exclude exact duplicates globally, and freeze splits.

    Duplicate policy: retain the first selected occurrence in fixed class order.
    This prevents exact-image leakage; it does not detect near duplicates or
    identify artists, because bitmap files contain neither artist IDs nor metadata.
    """
    config = config or DataConfig()
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        existing = load_manifest(output_dir)
        if (existing["classes"] != list(config.classes) or existing["counts_per_class"] != config.counts
                or existing["seed"] != config.seed):
            raise ValueError("output contains a different dataset; select a new --output directory")
        for split in config.counts:
            load_split(output_dir, split)
        return manifest_path
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = {split: {"images": [], "labels": [], "source_rows": []} for split in config.counts}
    manifest = {
        "format_version": 1, "dataset": "Quick, Draw! course subset", "classes": list(config.classes),
        "counts_per_class": config.counts, "seed": config.seed,
        "preprocessing_version": PREPROCESSING_VERSION,
        "attribution": "Quick, Draw! Dataset, Google, Inc.", "license": DATA_LICENSE,
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_documentation": "https://github.com/googlecreativelab/quickdraw-dataset",
        "duplicate_policy": "first selected exact image retained in class order, before splitting",
        "sources": [], "files": {},
    }
    seen = set()
    needed = sum(config.counts.values())
    for label, name in enumerate(config.classes):
        path = source_dir / f"{name}.npy"
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing official category file: {path}")
            path = download_category(name, source_dir)
        raw = validate_source(path)
        generator = np.random.default_rng(np.random.SeedSequence([config.seed, label]))
        chosen, blank_count, duplicate_count = [], 0, 0
        for index in generator.permutation(len(raw)):
            pixels = raw[index]
            if not np.any(pixels):
                blank_count += 1
                continue
            digest = hashlib.sha256(pixels.tobytes()).digest()
            if digest in seen:
                duplicate_count += 1
                continue
            seen.add(digest)
            chosen.append(int(index))
            if len(chosen) == needed:
                break
        if len(chosen) != needed:
            raise ValueError(f"{name}: only {len(chosen)} unique nonblank examples; need {needed}")
        offset = 0
        for split, count in config.counts.items():
            indices = chosen[offset:offset + count]
            selected[split]["images"].append(np.array(raw[indices]).reshape(count, 28, 28))
            selected[split]["labels"].append(np.full(count, label, dtype=np.int64))
            selected[split]["source_rows"].append(np.array(indices, dtype=np.int64))
            offset += count
        manifest["sources"].append({
            "class": name, "url": SOURCE_BASE + urllib.parse.quote(name) + ".npy",
            "sha256": sha256_file(path), "source_examples": len(raw),
            "blank_candidates_skipped": blank_count, "duplicate_candidates_skipped": duplicate_count,
        })
        print(f"Prepared {name}: {needed} images", flush=True)
    for split, arrays in selected.items():
        path = output_dir / f"{split}.npz"
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **{key: np.concatenate(values) for key, values in arrays.items()})
        temporary.replace(path)
        manifest["files"][split] = {"name": path.name, "sha256": sha256_file(path)}
    manifest["fingerprint"] = manifest_fingerprint(manifest)
    write_json(manifest_path, manifest)
    (output_dir / "ATTRIBUTION.txt").write_text(
        "Quick, Draw! Dataset — Google, Inc.\n"
        "Source: https://github.com/googlecreativelab/quickdraw-dataset\n"
        "License: Creative Commons Attribution 4.0 International\n"
        "https://creativecommons.org/licenses/by/4.0/\n"
        "Changes: ten-category sampling, blank/exact-duplicate removal, and new fixed splits.\n"
        "This subset includes noisy drawings; recognition metadata is unavailable in bitmaps.\n"
    )
    return manifest_path


def load_manifest(directory):
    path = Path(directory) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"No prepared dataset at {directory}. Run the prepare command first.")
    manifest = json.loads(path.read_text())
    if manifest.get("format_version") != 1 or manifest.get("fingerprint") != manifest_fingerprint(manifest):
        raise ValueError("dataset manifest version or fingerprint is invalid")
    if manifest["preprocessing_version"] != PREPROCESSING_VERSION:
        raise ValueError("unsupported dataset preprocessing version")
    return manifest


def load_split(directory, split):
    manifest = load_manifest(directory)
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val, or test")
    entry = manifest["files"][split]
    if entry["name"] != f"{split}.npz":
        raise ValueError("invalid split filename in manifest")
    path = Path(directory) / entry["name"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        images, labels, rows = data["images"], data["labels"], data["source_rows"]
    expected = manifest["counts_per_class"][split] * len(manifest["classes"])
    if images.shape != (expected, 28, 28) or images.dtype != np.uint8:
        raise ValueError(f"invalid image array in {path}")
    if labels.shape != (expected,) or rows.shape != (expected,) or labels.dtype != np.int64:
        raise ValueError(f"invalid labels or source rows in {path}")
    if np.any(labels < 0) or np.any(labels >= len(manifest["classes"])):
        raise ValueError("labels are outside the manifest class range")
    counts = np.bincount(labels, minlength=len(manifest["classes"]))
    if not np.all(counts == manifest["counts_per_class"][split]):
        raise ValueError("class counts differ from the manifest")
    return images, labels, rows


def image_to_tensor(image):
    """The shared dataset/prediction conversion: uint8 28x28 -> float32 1x28x28."""
    image = np.asarray(image)
    if image.shape != (28, 28) or image.dtype != np.uint8:
        raise ValueError("expected a uint8 grayscale image of shape [28,28]")
    return torch.from_numpy(image.copy()).unsqueeze(0).float().div(255)


class DrawingDataset(Dataset):
    def __init__(self, directory, split, max_per_class=None):
        self.images, self.labels, self.source_rows = load_split(directory, split)
        if max_per_class is not None:
            if split != "train" or max_per_class <= 0:
                raise ValueError("max_per_class is a positive training-only setting")
            indices = []
            for label in np.unique(self.labels):
                candidates = np.flatnonzero(self.labels == label)
                if len(candidates) < max_per_class:
                    raise ValueError(f"training class {label} has fewer than {max_per_class} images")
                indices.extend(candidates[:max_per_class])
            self.images, self.labels, self.source_rows = (
                values[indices] for values in (self.images, self.labels, self.source_rows))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return image_to_tensor(self.images[index]), int(self.labels[index])


def preprocess_drawing(image, polarity="dark-on-light", prepared=False):
    """Load a drawing; prepared=True preserves an existing QuickDraw bitmap exactly.

    Bounding boxes use intensity >16 to avoid expanding to almost-white JPEG noise.
    Crop/resize is an approximation for imported drawings, not the vector rasterizer.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            image = source.copy()
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    if prepared:
        if image.mode != "L" or image.size != (28, 28):
            raise ValueError("prepared images must be 28x28 grayscale PNGs")
        pixels = np.array(image)
    else:
        if polarity not in ("dark-on-light", "light-on-dark"):
            raise ValueError("polarity must be dark-on-light or light-on-dark")
        image = ImageOps.exif_transpose(image)
        background = "white" if polarity == "dark-on-light" else "black"
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, background), rgba).convert("L")
        if polarity == "dark-on-light":
            image = ImageOps.invert(image)
        pixels = np.array(image)
        rows, columns = np.where(pixels > 16)
        if len(rows) == 0:
            raise ValueError("The drawing is empty. Add a visible stroke before predicting.")
        cropped = image.crop((int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1))
        scale = 24 / max(cropped.size)
        size = tuple(max(1, round(side * scale)) for side in cropped.size)
        resized = cropped.resize(size, Image.Resampling.LANCZOS)
        centered = Image.new("L", (28, 28), 0)
        centered.paste(resized, ((28 - size[0]) // 2, (28 - size[1]) // 2))
        pixels = np.array(centered)
    if not pixels.any():
        raise ValueError("The drawing is empty. Add a visible stroke before predicting.")
    return image_to_tensor(pixels)
