"""TELAR Studio — Interfaz web local sin dependencias externas.

Permite:
1. Generar escenas nuevas desde cualquier checkpoint TELAR-GLO (con clases,
   modos de variedad, temperatura/shrink, seed, resolucion vectorial hasta 512 px
   y morphs entre dos escenas).
2. Entrenar modelos TELAR-GLO con TUS PROPIAS imagenes (subida drag & drop o
   carpeta local), ajustando hiperparametros y viendo progreso, curva PSNR/MSE
   y reconstrucciones en vivo.
3. Ajustar una imagen custom individual con el motor GPU OpenCL
   (GpuBrushSculptor + Adam + birth-death) con comparador antes/despues,
   metricas PSNR/SSIM y exportacion PNG / HD.

Uso:
    python telar_ui.py
    python telar_ui.py --port 7860 --no-browser
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import mimetypes
import re
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image

from telar.engine import mse, psnr, to_uint8
from telar.glo import (
    BezierStrokeDecoder,
    OpenCLStrokeBatchRenderer,
    TelarGLOModel,
    resolve_backend,
)
from telar.gpu import (
    GpuBrushSculptor,
    gpu_available,
    gpu_info,
    refine_strokes_gpu,
    render_strokes_gpu,
    ssim_score,
)
from telar.brush import BrushSculptor, render_strokes
from telar.refine_brush import HAS_TORCH, refine_strokes
from telar.torch_render import TorchStrokeBatchRenderer, telar_loss_torch

ROOT = Path(__file__).resolve().parent
CUSTOM_DATA_DIR = ROOT / "custom_datasets"
CUSTOM_MODELS_DIR = ROOT / "custom_models"
UI_HTML_PATH = ROOT / "telar" / "ui.html"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _safe_name(name: str, fallback: str = "custom") -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_")
    return s[:48] if s else fallback


def _img_to_data_url(arr: np.ndarray) -> str:
    im = Image.fromarray(to_uint8(arr))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _decode_data_url_image(data_url: str) -> Image.Image:
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _pil_to_square_array(im: Image.Image, size: int, fit_mode: str = "crop") -> np.ndarray:
    im = im.convert("RGB")
    if fit_mode == "crop":
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def _band_gain(strokes: int) -> np.ndarray:
    """Boost suave por bandas (wash / medio / fino) para equilibrar gradientes."""
    n_wash = max(8, int(round(strokes * 0.16)))
    n_mid = max(16, int(round(strokes * 0.44)))
    g = np.ones((1, strokes, 1), dtype=np.float32)
    g[:, :n_wash, :] = 0.65
    g[:, n_wash : n_wash + n_mid, :] = 1.65
    g[:, n_wash + n_mid :, :] = 2.40
    return g


class StudioState:
    """Estado compartido thread-safe de TELAR Studio."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.gpu_lock = threading.Lock()  # Serializa acceso a la cola GPU
        self.loaded_path: str | None = None
        self.model: TelarGLOModel | None = None
        self.backend = "cpu"
        self.backend_label = "CPU (PyTorch)"
        self.device = torch.device("cpu")
        self._configure_backend("auto")

        # Estado de entrenamiento en segundo plano
        self.train_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.train_status: dict[str, Any] = {
            "running": False,
            "done": False,
            "error": None,
            "backend": self.backend_label,
            "model_name": None,
            "checkpoint": None,
            "epoch": 0,
            "epochs": 0,
            "mse": None,
            "psnr": None,
            "eta_secs": None,
            "elapsed_secs": 0.0,
            "train_count": 0,
            "classes": [],
            "history": [],
            "previews": [],
            "logs": [],
        }

        # Cargar automaticamente el mejor checkpoint existente si existe
        models = self.list_models()
        preferred: list[str] = []
        for want in ("telar_glo_5k.pt", "telar_glo_1k.pt", "out_glo_5k", "out_glo_1k"):
            preferred += [m["path"] for m in models if want in m["path"]]
        target = preferred[0] if preferred else (models[0]["path"] if models else None)
        if target:
            try:
                self.load_model(target)
            except Exception:
                pass

    def _configure_backend(self, backend: str = "auto") -> None:
        """Fija el backend activo: CUDA (PyTorch) > OpenCL > CPU segun disponibilidad."""
        self.backend = resolve_backend(backend)
        self.device = torch.device("cuda" if self.backend == "cuda" else "cpu")
        if self.backend == "cuda":
            name = torch.cuda.get_device_name(0)
            self.backend_label = f"CUDA · {name}"
        elif self.backend == "opencl":
            g = gpu_info()
            self.backend_label = f"OpenCL · {g.name if g.available else 'GPU'}"
        else:
            self.backend_label = "CPU (PyTorch)"

    def configure_backend(self, backend: str = "auto") -> str:
        """Cambia el backend en caliente (si no hay entrenamiento en curso)."""
        with self.lock:
            if self.train_status["running"]:
                raise RuntimeError("No se puede cambiar de backend con un entrenamiento en curso.")
            prev = (self.backend, str(self.device))
            try:
                self._configure_backend(backend)
            except Exception as exc:
                print(f"[TELAR Studio] backend {backend!r} no disponible ({exc}); se usa 'auto'.")
                self._configure_backend("auto")
            self.train_status["backend"] = self.backend_label
            if (self.backend, str(self.device)) != prev and self.loaded_path:
                try:
                    self.load_model(self.loaded_path)
                except Exception as exc:
                    print(f"[TELAR Studio] aviso: no se pudo recargar el modelo: {exc}")
            return self.backend

    def backend_info(self) -> dict[str, Any]:
        g = gpu_info()
        return {
            "kind": self.backend,
            "label": self.backend_label,
            "gpu": self.backend in ("cuda", "opencl"),
            "opencl": bool(g.available),
            "name": g.name if g.available else ("CUDA" if self.backend == "cuda" else "CPU"),
        }

    def list_models(self) -> list[dict[str, Any]]:
        candidates: list[Path] = []
        for p in ROOT.glob("out_glo*/telar_glo.pt"):
            candidates.append(p)
        ckpt_dir = ROOT / "checkpoints"
        if ckpt_dir.exists():
            for p in ckpt_dir.glob("*.pt"):
                candidates.append(p)
        if CUSTOM_MODELS_DIR.exists():
            for p in CUSTOM_MODELS_DIR.glob("*/telar_glo.pt"):
                candidates.append(p)
        items: list[dict[str, Any]] = []
        for p in sorted(candidates, key=lambda x: x.stat().st_mtime, reverse=True):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            meta: dict[str, Any] = {
                "path": rel,
                "label": p.stem if p.parent == ckpt_dir else p.parent.name,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "is_custom": CUSTOM_MODELS_DIR in p.parents,
            }
            mjson = p.parent / "metricas_glo.json"
            if mjson.exists():
                try:
                    d = json.loads(mjson.read_text(encoding="utf-8"))
                    meta["train_count"] = d.get("train_count")
                    meta["strokes"] = d.get("config", {}).get("strokes")
                    meta["image_size"] = d.get("config", {}).get("size")
                    meta["train_psnr"] = d.get("train_psnr_sample_mean")
                    meta["test_psnr"] = d.get("test_psnr_mean")
                except Exception:
                    pass
            items.append(meta)
        return items

    def list_custom_datasets(self) -> list[dict[str, Any]]:
        if not CUSTOM_DATA_DIR.exists():
            return []
        out = []
        for d in sorted(CUSTOM_DATA_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            imgs = [p for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
            classes = sorted({p.parent.name if p.parent != d else "custom" for p in imgs})
            out.append({"name": d.name, "path": str(d), "count": len(imgs), "classes": classes})
        return out

    def load_model(self, rel_or_abs: str) -> dict[str, Any]:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"No existe el checkpoint: {rel_or_abs}")
        model = TelarGLOModel.load(p, backend=self.backend, device=self.device)
        rel = str(p.relative_to(ROOT)).replace("\\", "/") if ROOT in p.parents else str(p)
        with self.lock:
            self.model = model
            self.loaded_path = rel
        return self.model_summary()

    def model_summary(self) -> dict[str, Any]:
        with self.lock:
            if self.model is None:
                return {"loaded": False}
            m = self.model
            counts = {
                cname: int((m.labels == idx).sum())
                for idx, cname in enumerate(m.class_names)
            }
            return {
                "loaded": True,
                "path": self.loaded_path,
                "class_names": list(m.class_names),
                "class_counts": counts,
                "n_train": int(len(m.latents)),
                "n_strokes": int(m.decoder.n_strokes),
                "image_size": int(m.decoder.image_size),
                "latent_dim": int(m.decoder.latent_dim),
                "hidden": int(m.decoder.hidden),
                "n_layers": int(len(m.decoder.blocks)),
                "anchored": bool(m.decoder.anchored),
            }

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self.lock:
            logs = self.train_status["logs"]
            logs.append(f"[{ts}] {msg}")
            if len(logs) > 200:
                del logs[:-200]

    def generate(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.model is None:
                raise RuntimeError("No hay ningún modelo TELAR-GLO cargado.")
            m = self.model
        cls_name = cfg.get("class_name", m.class_names[0])
        if cls_name in m.class_names:
            cls_id = m.class_names.index(cls_name)
        else:
            cls_id = 0
            cls_name = m.class_names[0]

        n_images = max(1, int(cfg.get("n_images", 4)))
        render_size = max(16, int(cfg.get("render_size", 128)))
        n_segs = max(1, int(cfg.get("n_segs", 24)))
        mode = str(cfg.get("mode", "local_manifold"))
        shrink = max(0.01, float(cfg.get("shrink", 0.72)))
        seed = int(cfg.get("seed", 42))
        show_neighbor = bool(cfg.get("show_neighbor", True))

        rng = np.random.default_rng(seed)
        results = []
        t0 = time.time()
        with self.gpu_lock:
            for i in range(n_images):
                z_new, nn_idx = m.sample_novel_latent(rng, cls_id, mode=mode, shrink=shrink)
                img, _ = m.render_latent(z_new, cls_id, render_size=render_size, n_segs=n_segs)
                item: dict[str, Any] = {
                    "i": i,
                    "class_name": cls_name,
                    "mode": mode,
                    "image": _img_to_data_url(img),
                    "z": [float(v) for v in z_new.tolist()],
                    "nn_idx": int(nn_idx),
                }
                if show_neighbor and nn_idx < len(m.latents):
                    nn_img, _ = m.render_latent(m.latents[nn_idx], cls_id, render_size=min(render_size, 128), n_segs=20)
                    item["neighbor"] = _img_to_data_url(nn_img)
                results.append(item)
        return {
            "images": results,
            "render_size": render_size,
            "secs": round(time.time() - t0, 3),
        }

    def generate_morph(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.model is None:
                raise RuntimeError("No hay ningún modelo TELAR-GLO cargado.")
            m = self.model
        c1_name = cfg.get("class_a", m.class_names[0])
        c2_name = cfg.get("class_b", c1_name)
        c1 = m.class_names.index(c1_name) if c1_name in m.class_names else 0
        c2 = m.class_names.index(c2_name) if c2_name in m.class_names else c1
        steps = max(1, int(cfg.get("steps", 8)))
        render_size = max(16, int(cfg.get("render_size", 96)))
        seed = int(cfg.get("seed", 7))
        rng = np.random.default_rng(seed)

        idx1 = m.class_indices[c1]
        idx2 = m.class_indices[c2]
        i1 = int(idx1[int(rng.integers(len(idx1)))])
        i2 = int(idx2[int(rng.integers(len(idx2)))])
        if c1 == c2 and len(idx1) > 1 and i2 == i1:
            i2 = int(idx1[(np.where(idx1 == i1)[0][0] + 1) % len(idx1)])

        z1, z2 = m.latents[i1], m.latents[i2]
        n1, n2 = float(np.linalg.norm(z1)) + 1e-8, float(np.linalg.norm(z2)) + 1e-8
        r_t = 0.5 * (n1 + n2)
        u1, u2 = z1 / n1, z2 / n2
        omega = math.acos(float(np.clip(np.dot(u1, u2), -0.999, 0.999)))
        ce1 = m.decoder.class_emb.weight.detach()[c1]
        ce2 = m.decoder.class_emb.weight.detach()[c2]

        frames = []
        with torch.no_grad(), self.gpu_lock:
            for s in range(steps):
                t = s / float(max(1, steps - 1))
                if omega < 1e-3:
                    zt = (1.0 - t) * z1 + t * z2
                else:
                    zt = (
                        math.sin((1.0 - t) * omega) / math.sin(omega) * u1
                        + math.sin(t * omega) / math.sin(omega) * u2
                    ) * r_t
                z_ten = torch.tensor(zt.reshape(1, -1), dtype=torch.float32, device=m.device)
                ce = ((1.0 - t) * ce1 + t * ce2).reshape(1, -1)
                p, col = m.decoder.decode_embedding(z_ten, ce, render_size=render_size)
                img = m.render_params(p[0], col[0], render_size=render_size, n_segs=24)
                frames.append(_img_to_data_url(img))

        return {"frames": frames, "class_a": m.class_names[c1], "class_b": m.class_names[c2]}

    def fit_single_image(self, cfg: dict[str, Any]) -> dict[str, Any]:
        im = _decode_data_url_image(cfg["image"])
        size = max(16, int(cfg.get("size", 96)))
        hd_size = max(size, int(cfg.get("hd_size", size)))
        strokes_n = max(1, int(cfg.get("strokes", 80)))
        steps = max(0, int(cfg.get("steps", 260)))
        w_grad = max(0.0, float(cfg.get("w_grad", 0.08)))
        w_ms = max(0.0, float(cfg.get("w_ms", 0.25)))
        lr_c = max(1e-6, float(cfg.get("lr_c", 0.04)))
        allow_washes = bool(cfg.get("allow_washes", True))
        respawn = bool(cfg.get("respawn", True))
        use_gpu = bool(cfg.get("use_gpu", True)) and self.backend == "opencl" and gpu_available()
        fit_mode = str(cfg.get("fit_mode", "crop"))
        seed = int(cfg.get("seed", 7))
        target = _pil_to_square_array(im, size, fit_mode=fit_mode)

        t0 = time.time()
        with self.gpu_lock:
            if use_gpu:
                sc = GpuBrushSculptor(
                    target, size=size, max_strokes=strokes_n, seed=seed,
                    allow_washes=allow_washes, n_segs=20,
                )
                strokes = sc.fit()
                fit_secs = time.time() - t0
                t1 = time.time()
                info: dict[str, Any] = {}
                if steps > 0:
                    strokes, info = refine_strokes_gpu(
                        strokes, target, steps=steps, n_segs=20,
                        w_grad=w_grad, w_ms=w_ms, lr_c=lr_c,
                        respawn=respawn, seed=seed,
                    )
                ref_secs = time.time() - t1
                out = np.clip(render_strokes_gpu(strokes, (size, size), n_segs=24), 0.0, 1.0)
                if hd_size > size:
                    fac = hd_size / float(size)
                    hd_strokes = [st.scaled(fac) for st in strokes]
                    out_hd = np.clip(render_strokes_gpu(hd_strokes, (hd_size, hd_size), n_segs=28), 0.0, 1.0)
                else:
                    out_hd = out
                backend = "OpenCL GPU"
            else:
                sc_cpu = BrushSculptor(target, size=size, max_threads=strokes_n, seed=seed, verbose=False)
                strokes = sc_cpu.fit()
                fit_secs = time.time() - t0
                t1 = time.time()
                info = {}
                refine_dev = "cuda" if (self.backend == "cuda" and torch.cuda.is_available()) else "cpu"
                if steps > 0 and HAS_TORCH:
                    strokes, info = refine_strokes(
                        strokes, target, steps=steps, n_samples=max(192, min(320, int(size * 2.5))),
                        verbose=False, device=refine_dev,
                    )
                ref_secs = time.time() - t1
                out = np.clip(render_strokes(strokes, (size, size), n_samples=max(256, int(size * 3.0)), q=1.0), 0.0, 1.0)
                out_hd = out
                backend = "CUDA (PyTorch refine)" if refine_dev == "cuda" else "CPU"

        loss = mse(out, target)
        return {
            "target": _img_to_data_url(target),
            "result": _img_to_data_url(out),
            "result_hd": _img_to_data_url(out_hd),
            "psnr": round(float(psnr(loss)), 2),
            "ssim": round(float(ssim_score(out, target)), 4),
            "mse": round(float(loss), 6),
            "strokes": len(strokes),
            "fit_secs": round(fit_secs, 2),
            "refine_secs": round(ref_secs, 2),
            "total_secs": round(fit_secs + ref_secs, 2),
            "respawned": int(info.get("respawned", 0)),
            "backend": backend,
            "hd_size": hd_size,
        }

    def invert_single_image(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.model is None:
                raise RuntimeError("No hay ningún modelo TELAR-GLO cargado.")
            m = self.model
        im = _decode_data_url_image(cfg["image"])
        size = m.decoder.image_size
        target = _pil_to_square_array(im, size, fit_mode=str(cfg.get("fit_mode", "crop")))
        cls_name = cfg.get("class_name", m.class_names[0])
        cls_id = m.class_names.index(cls_name) if cls_name in m.class_names else 0
        steps = max(1, int(cfg.get("steps", 100)))
        t0 = time.time()
        with self.gpu_lock:
            _, inv_img, p_db, ss = m.invert_image(target, cls_id, steps=steps)
        return {
            "target": _img_to_data_url(target),
            "result": _img_to_data_url(inv_img),
            "result_hd": _img_to_data_url(inv_img),
            "psnr": round(p_db, 2),
            "ssim": round(ss, 4),
            "mse": round(float(mse(inv_img, target)), 6),
            "strokes": int(m.decoder.n_strokes),
            "total_secs": round(time.time() - t0, 2),
            "backend": f"TELAR-GLO ({m.class_names[cls_id]})",
            "hd_size": size,
        }

    def _collect_dataset(self, cfg: dict[str, Any], size: int, fit_mode: str) -> tuple[np.ndarray, np.ndarray, list[str], str]:
        images_list: list[np.ndarray] = []
        label_names: list[str] = []
        source_desc = ""

        # Opcion 1: carpeta local
        folder_str = (cfg.get("folder_path") or "").strip()
        ds_name = (cfg.get("dataset_name") or "").strip()
        if ds_name:
            folder = CUSTOM_DATA_DIR / _safe_name(ds_name)
        elif folder_str:
            folder = Path(folder_str)
        else:
            folder = None

        if folder is not None:
            if not folder.exists() or not folder.is_dir():
                raise ValueError(f"La carpeta no existe: {folder}")
            files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            if not files:
                raise ValueError(f"No se encontraron imágenes en: {folder}")
            for p in files:
                try:
                    im = Image.open(p).convert("RGB")
                except Exception:
                    continue
                images_list.append(_pil_to_square_array(im, size, fit_mode=fit_mode))
                cname = p.parent.name if p.parent != folder else _safe_name(cfg.get("default_class", "custom"))
                label_names.append(cname)
            source_desc = str(folder)
        else:
            raise ValueError("Sube imágenes o indica una carpeta válida.")

        if not images_list:
            raise ValueError("No se pudo leer ninguna imagen válida.")

        class_names = sorted(set(label_names))
        name_to_id = {c: i for i, c in enumerate(class_names)}
        labels = np.array([name_to_id[n] for n in label_names], dtype=np.int64)
        images = np.stack(images_list, axis=0).astype(np.float32)
        return images, labels, class_names, source_desc

    def save_uploaded_dataset(self, name: str, files: list[dict[str, str]]) -> dict[str, Any]:
        safe_ds = _safe_name(name, "mi_dataset")
        ds_dir = CUSTOM_DATA_DIR / safe_ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        for f in files:
            raw_cls = _safe_name(f.get("class_name", "custom"), "custom")
            cls_dir = ds_dir / raw_cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            fname = Path(f.get("name", f"img_{saved:04d}.png")).name
            stem = _safe_name(Path(fname).stem, f"img_{saved:04d}")
            im = _decode_data_url_image(f["data"])
            out_path = cls_dir / f"{stem}_{saved:03d}.png"
            im.save(out_path)
            saved += 1
        return {"name": safe_ds, "path": str(ds_dir), "saved": saved}

    def start_training(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.train_status["running"]:
                raise RuntimeError("Ya hay un entrenamiento en curso.")
            if self.backend not in ("cuda", "opencl", "cpu"):
                raise RuntimeError(f"Backend no soportado para entrenar: {self.backend}")
            model_name = _safe_name(cfg.get("model_name", "custom_glo"), "custom_glo")
            self.stop_event.clear()
            self.train_status = {
                "running": True,
                "done": False,
                "error": None,
                "backend": self.backend_label,
                "model_name": model_name,
                "checkpoint": None,
                "epoch": 0,
                "epochs": int(cfg.get("epochs", 120)),
                "mse": None,
                "psnr": None,
                "eta_secs": None,
                "elapsed_secs": 0.0,
                "train_count": 0,
                "classes": [],
                "history": [],
                "previews": [],
                "logs": [],
            }
        t = threading.Thread(target=self._run_training, args=(cfg, model_name), daemon=True)
        self.train_thread = t
        t.start()
        return {"started": True, "model_name": model_name}

    def stop_training(self) -> None:
        self.stop_event.set()
        self.log("Solicitud de parada recibida...")

    def _run_training(self, cfg: dict[str, Any], model_name: str) -> None:
        try:
            size = max(16, int(cfg.get("size", 64)))
            strokes = max(24, int(cfg.get("strokes", 128)))
            latent_dim = max(1, int(cfg.get("latent_dim", 32)))
            hidden = max(1, int(cfg.get("hidden", 384)))
            n_layers = max(1, int(cfg.get("layers", 3)))
            epochs = max(1, int(cfg.get("epochs", 120)))
            batch_size = max(1, int(cfg.get("batch_size", 16)))
            lr_dec = max(1e-6, float(cfg.get("lr_dec", 2.5e-3)))
            lr_z = max(1e-6, float(cfg.get("lr_z", 0.12)))
            z_noise = max(0.0, float(cfg.get("z_noise", 0.04)))
            w_grad = max(0.0, float(cfg.get("w_grad", 0.06)))
            w_ms = max(0.0, float(cfg.get("w_ms", 0.25)))
            n_segs = max(1, int(cfg.get("n_segs", 14)))
            anchored = bool(cfg.get("anchored", True))
            fit_mode = str(cfg.get("fit_mode", "crop"))
            seed = int(cfg.get("seed", 7))

            self.log(f"Cargando dataset a {size}x{size}...")
            images, labels, class_names, source_desc = self._collect_dataset(cfg, size, fit_mode)
            N = len(images)
            batch_size = min(batch_size, N)
            # Ajustar latent_dim si hay muy pocas imagenes para evitar inestabilidad
            self.log(f"Dataset listo: {N} imgs | clases={class_names} | origen={source_desc}")

            backend = self.backend
            device = self.device
            use_opencl = backend == "opencl"
            self.log(f"Backend de entrenamiento: {self.backend_label}")

            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed)

            decoder = BezierStrokeDecoder(
                latent_dim=latent_dim,
                n_classes=len(class_names),
                n_strokes=strokes,
                hidden=hidden,
                image_size=size,
                n_layers=n_layers,
                anchored=anchored,
            ).to(device)
            n_params = sum(p.numel() for p in decoder.parameters())
            self.log(f"BezierStrokeDecoder: {n_params:,} params | K={strokes} trazos | anclado={anchored}")

            z_init = rng.normal(0.0, 1.0, size=(N, latent_dim)).astype(np.float32)
            z_init /= np.linalg.norm(z_init, axis=1, keepdims=True) + 1e-8
            radius = math.sqrt(float(latent_dim))
            z_init *= radius * 0.5
            latents = torch.nn.Parameter(torch.tensor(z_init, device=device))

            opt = torch.optim.Adam(decoder.parameters(), lr=lr_dec)
            # SparseAdam: solo actualiza los latentes del batch (Adam movia tambien el resto)
            opt_z = torch.optim.SparseAdam([latents], lr=lr_z)
            scheds = [
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    o, T_max=max(1, epochs), eta_min=lr_dec * 0.12
                )
                for o in (opt, opt_z)
            ]
            band_gain = _band_gain(strokes)
            band_gain_t = None
            if use_opencl:
                renderer: Any = OpenCLStrokeBatchRenderer(strokes, size, size, n_segs=n_segs)
                images_t = None
            else:
                renderer = TorchStrokeBatchRenderer(
                    strokes, size, size, n_segs=n_segs, device=device,
                    compile_mode="auto" if backend == "cuda" else "off",
                )
                images_t = torch.tensor(images, dtype=torch.float32, device=device)
                band_gain_t = torch.tensor(band_gain, dtype=torch.float32, device=device)
            max_norm = radius * 1.15

            with self.lock:
                self.train_status["train_count"] = N
                self.train_status["classes"] = class_names
                self.train_status["epochs"] = epochs

            t_start = time.time()
            preview_idx = list(range(min(6, N)))
            preview_every = max(1, epochs // 15)

            for epoch in range(1, epochs + 1):
                if self.stop_event.is_set():
                    self.log(f"Entrenamiento detenido por usuario en época {epoch - 1}.")
                    break
                perm = rng.permutation(N)
                ep_mses: list[float] = []
                for start in range(0, N, batch_size):
                    if self.stop_event.is_set():
                        break
                    idx = perm[start : start + batch_size]
                    idx_t = torch.tensor(idx, dtype=torch.long, device=device)
                    z_b = torch.nn.functional.embedding(idx_t, latents, sparse=True)
                    if z_noise > 0.0:
                        ns = z_noise * max(0.15, 1.0 - 0.7 * (epoch / max(1, epochs)))
                        z_b = z_b + torch.randn_like(z_b) * ns
                    c_b = torch.tensor(labels[idx], dtype=torch.long, device=device)

                    opt.zero_grad(set_to_none=True)
                    opt_z.zero_grad(set_to_none=True)
                    p_b, col_b = decoder(z_b, c_b, render_size=size)
                    if use_opencl:
                        tgt_b = images[idx]
                        with self.gpu_lock:
                            gp, gc, ms, _ = renderer.forward_and_grad(
                                p_b.detach().numpy(), col_b.detach().numpy(), tgt_b,
                                w_grad=w_grad, w_ms=w_ms,
                            )
                        gp_bal = np.clip(gp * band_gain, -0.05, 0.05)
                        gc_bal = np.clip(gc * band_gain, -0.08, 0.08)
                        torch.autograd.backward(
                            [p_b, col_b],
                            [torch.tensor(gp_bal), torch.tensor(gc_bal)],
                        )
                    else:
                        tgt_b = images_t[idx_t]
                        img_b = renderer.render(p_b, col_b)  # (B, H, W, 3) diferenciable
                        with torch.no_grad():
                            ms = (img_b - tgt_b).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()
                        loss = telar_loss_torch(
                            img_b, tgt_b, w_grad=w_grad, w_ms=w_ms
                        ).sum()
                        # Gradiente fisico exacto via autograd (CUDA/CPU), igual que train_glo.py
                        gp, gc = torch.autograd.grad(loss, (p_b, col_b))
                        gp_bal = torch.clamp(gp * band_gain_t, -0.05, 0.05)
                        gc_bal = torch.clamp(gc * band_gain_t, -0.08, 0.08)
                        torch.autograd.backward([p_b, col_b], [gp_bal, gc_bal])
                        del img_b, loss, gp, gc
                    torch.nn.utils.clip_grad_norm_(decoder.parameters(), 10.0)
                    opt.step()
                    opt_z.step()
                    with torch.no_grad():
                        zb_u = latents.data[idx_t]
                        nrm = zb_u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        latents.data[idx_t] = zb_u * torch.clamp(max_norm / nrm, max=1.0)
                    ep_mses.extend(ms.tolist())

                for sched in scheds:
                    sched.step()
                if not ep_mses:
                    break
                mean_mse = float(np.mean(ep_mses))
                ep_psnr = float(psnr(mean_mse))
                elapsed = time.time() - t_start
                eta = (elapsed / epoch) * (epochs - epoch)

                previews = None
                if epoch == 1 or epoch % preview_every == 0 or epoch == epochs:
                    previews = []
                    with torch.no_grad():
                        for pi in preview_idx:
                            zt = latents.data[pi : pi + 1]
                            ct = torch.tensor([labels[pi]], dtype=torch.long, device=device)
                            pp, cc = decoder(zt, ct, render_size=size)
                            if use_opencl:
                                sts = decoder.strokes_from_tensors(pp[0], cc[0])
                                with self.gpu_lock:
                                    ren = np.clip(render_strokes_gpu(sts, (size, size), n_segs=20), 0.0, 1.0)
                            else:
                                ren = np.clip(renderer.render(pp, cc)[0].detach().cpu().numpy(), 0.0, 1.0)
                            previews.append({
                                "label": class_names[int(labels[pi])],
                                "target": _img_to_data_url(images[pi]),
                                "recon": _img_to_data_url(ren),
                                "psnr": round(float(psnr(mse(ren, images[pi]))), 1),
                            })

                with self.lock:
                    self.train_status["epoch"] = epoch
                    self.train_status["mse"] = round(mean_mse, 5)
                    self.train_status["psnr"] = round(ep_psnr, 2)
                    self.train_status["elapsed_secs"] = round(elapsed, 1)
                    self.train_status["eta_secs"] = round(eta, 1)
                    self.train_status["history"].append({"epoch": epoch, "mse": round(mean_mse, 5), "psnr": round(ep_psnr, 2)})
                    if previews is not None:
                        self.train_status["previews"] = previews

                if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
                    self.log(f"ep {epoch:>3}/{epochs} | MSE {mean_mse:.5f} | PSNR {ep_psnr:5.2f} dB | ETA {eta:.1f}s")

            # Guardar checkpoint
            out_dir = CUSTOM_MODELS_DIR / model_name
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = out_dir / "telar_glo.pt"
            model = TelarGLOModel(
                decoder, latents.detach().cpu().numpy(), labels, class_names,
                backend=backend, device=device,
            )
            model.save(ckpt_path)

            # Metricas finales rapidas
            tr_psnrs = []
            with self.gpu_lock:
                for i in range(min(30, N)):
                    img, _ = model.render_latent(model.latents[i], int(labels[i]), render_size=size, n_segs=24)
                    tr_psnrs.append(float(psnr(mse(img, images[i]))))
            final_psnr = float(np.mean(tr_psnrs)) if tr_psnrs else 0.0
            report = {
                "model": f"TELAR-GLO custom ({model_name})",
                "backend": self.backend_label,
                "source": source_desc,
                "config": {**cfg, "size": size, "strokes": strokes, "epochs": epochs, "anchored": anchored},
                "train_count": N,
                "classes": class_names,
                "train_psnr_sample_mean": final_psnr,
                "history": self.train_status["history"],
                "checkpoint": str(ckpt_path),
            }
            (out_dir / "metricas_glo.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            # Auto-cargar modelo recien entrenado
            rel = str(ckpt_path.relative_to(ROOT)).replace("\\", "/")
            with self.lock:
                self.model = model
                self.loaded_path = rel
                self.train_status["running"] = False
                self.train_status["done"] = True
                self.train_status["checkpoint"] = rel
                self.train_status["psnr"] = round(final_psnr, 2)
            self.log(f"Listo! Modelo guardado en {rel} (PSNR medio {final_psnr:.2f} dB) y cargado en Generar.")
        except Exception as exc:
            tb = traceback.format_exc()
            print(tb)
            with self.lock:
                self.train_status["running"] = False
                self.train_status["done"] = False
                self.train_status["error"] = str(exc)
            self.log(f"ERROR: {exc}")


STATE = StudioState()


class TelarHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Silenciar logs ruidosos de polling

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = UI_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/api/status":
            g = gpu_info()
            b = STATE.backend_info()
            self._send_json({
                "gpu": {
                    "available": bool(b["gpu"]),
                    "name": b["label"],
                    "compute_units": g.compute_units if (g.available and b["kind"] == "opencl") else 0,
                    "mem_mb": g.mem_mb if g.available else 0,
                },
                "backend": b,
                "model": STATE.model_summary(),
                "models": STATE.list_models(),
                "datasets": STATE.list_custom_datasets(),
                "train": STATE.train_status,
            })
            return
        if parsed.path == "/api/train/status":
            with STATE.lock:
                self._send_json(STATE.train_status)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            body = self._read_json()
            if parsed.path == "/api/model/load":
                summary = STATE.load_model(body.get("path", ""))
                self._send_json({"ok": True, "model": summary})
                return
            if parsed.path == "/api/generate":
                res = STATE.generate(body)
                self._send_json({"ok": True, **res})
                return
            if parsed.path == "/api/morph":
                res = STATE.generate_morph(body)
                self._send_json({"ok": True, **res})
                return
            if parsed.path == "/api/fit":
                res = STATE.fit_single_image(body)
                self._send_json({"ok": True, **res})
                return
            if parsed.path == "/api/invert":
                res = STATE.invert_single_image(body)
                self._send_json({"ok": True, **res})
                return
            if parsed.path == "/api/dataset/upload":
                res = STATE.save_uploaded_dataset(body.get("name", "mi_dataset"), body.get("files", []))
                self._send_json({"ok": True, **res})
                return
            if parsed.path == "/api/train/start":
                res = STATE.start_training(body)
                self._send_json({"ok": True, **res})
                return
            if parsed.path == "/api/train/stop":
                STATE.stop_training()
                self._send_json({"ok": True})
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown API route")
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)


def main() -> int:
    parser = argparse.ArgumentParser(description="TELAR Studio — Interfaz web local")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--backend", type=str, default="auto", choices=["auto", "cuda", "opencl", "cpu"],
        help="backend de render/entrenamiento: auto (CUDA > OpenCL > CPU), cuda, opencl o cpu",
    )
    args = parser.parse_args()
    if args.backend != "auto":
        STATE.configure_backend(args.backend)

    url = f"http://{args.host}:{args.port}"
    info = STATE.backend_info()
    print("== TELAR Studio ============================================")
    print(f"  Backend: {info['label']}")
    g = gpu_info()
    if g.available:
        print(f"  GPU OpenCL: {g.name}")
    print(f"  Modelo activo: {STATE.loaded_path or 'ninguno'}")
    print(f"  Interfaz web: {url}")
    print("  Pulsa Ctrl+C para cerrar.")

    server = ThreadingHTTPServer((args.host, args.port), TelarHandler)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando TELAR Studio...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
