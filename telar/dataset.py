"""Carga de CIFAR-10 sin frameworks: descarga, parseo y muestras.

El dataset se usa para dos cosas:
- ajustar TELAR a imagenes reales (entrenamiento por imagen).
- aprender un vocabulario compartido de resonancias (prior del dataset).
"""

from __future__ import annotations

import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_DIR = "cifar-10-batches-py"

CLASSES = [
    "avion",
    "auto",
    "pajaro",
    "gato",
    "ciervo",
    "perro",
    "rana",
    "caballo",
    "barco",
    "camion",
]


def _download(url: str, dest: Path, verbose: bool = True) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        with open(tmp, "wb") as fh:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if verbose and total:
                    pct = 100.0 * done / total
                    print(
                        f"\r  descargando CIFAR-10: {done / 1e6:7.1f} / "
                        f"{total / 1e6:.1f} MB ({pct:5.1f}%)",
                        end="",
                        flush=True,
                    )
    if verbose:
        print()
    tmp.replace(dest)


def ensure_cifar(root: str | Path = "data", verbose: bool = True) -> Path:
    """Descarga y extrae solo las particiones que usa TELAR."""
    root = Path(root)
    batch_dir = root / CIFAR_DIR
    needed = ["data_batch_1", "test_batch"]
    if all((batch_dir / name).exists() for name in needed):
        return batch_dir

    tar_path = root / "cifar-10-python.tar.gz"
    if not tar_path.exists():
        if verbose:
            print("CIFAR-10 no esta en cache; descargando (~163 MB)...")
        _download(CIFAR_URL, tar_path, verbose=verbose)

    batch_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if name in needed and member.isfile():
                member.name = f"{CIFAR_DIR}/{name}"
                tar.extract(member, path=root)
    try:
        tar_path.unlink()
    except OSError:
        pass
    if verbose:
        print(f"  CIFAR-10 listo en {batch_dir}")
    return batch_dir


def load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as fh:
        entry = pickle.load(fh, encoding="bytes")
    data = entry[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(entry[b"labels"], dtype=np.int64)
    return data, labels


def select_samples(
    data: np.ndarray,
    labels: np.ndarray,
    per_class: int = 2,
    seed: int = 0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    samples: list[dict] = []
    for cls in range(10):
        idx = np.where(labels == cls)[0]
        if idx.size == 0:
            continue
        chosen = rng.choice(idx, size=min(per_class, idx.size), replace=False)
        for i in chosen:
            samples.append(
                {
                    "image": data[int(i)],
                    "label": cls,
                    "name": CLASSES[cls],
                }
            )
    return samples


def load_samples(
    root: str | Path = "data",
    split: str = "train",
    per_class: int = 2,
    seed: int = 0,
    verbose: bool = True,
) -> list[dict]:
    batch_dir = ensure_cifar(root, verbose=verbose)
    fname = "data_batch_1" if split == "train" else "test_batch"
    data, labels = load_batch(batch_dir / fname)
    return select_samples(data, labels, per_class=per_class, seed=seed)


def resize_sample(img: np.ndarray, size: int) -> np.ndarray:
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def save_samples(
    samples: list[dict],
    out_dir: str | Path,
    size: int = 96,
    prefix: str = "train",
) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict] = []
    for i, s in enumerate(samples):
        img = resize_sample(s["image"], size)
        path = out_dir / f"{prefix}_{i:02d}_{s['name']}.png"
        Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
        saved.append({**s, "resized": img, "path": str(path)})
    return saved


def contact_sheet(
    images: list[np.ndarray],
    names: list[str],
    path: str | Path,
    cols: int = 5,
    cell: int = 128,
    pad: int = 6,
) -> None:
    rows = int(np.ceil(len(images) / cols))
    width = cols * (cell + pad) + pad
    height = rows * (cell + pad + 14) + pad
    sheet = Image.new("RGB", (width, height), (12, 13, 20))
    draw = ImageDraw.Draw(sheet)
    for i, (img, name) in enumerate(zip(images, names)):
        r, c = divmod(i, cols)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + pad + 14)
        thumb = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
        thumb = thumb.resize((cell, cell), Image.LANCZOS)
        sheet.paste(thumb, (x, y))
        draw.text((x + 2, y + cell + 2), name, fill=(180, 184, 200))
    sheet.save(path)
