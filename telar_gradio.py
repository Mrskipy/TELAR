"""TELAR Studio (Gradio) — entrena y genera con TUS imágenes desde una interfaz web.

Una sola interfaz (Gradio) para todo el flujo TELAR-GLO, sin tocar celdas ni código:
- Entrenar: sube tus imágenes (sueltas y/o un ZIP con subcarpetas por clase), ajusta
  hiperparámetros y entrena en GPU CUDA / OpenCL / CPU con progreso y reconstrucciones
  en vivo.
- Generar: imágenes nuevas por clase a alta resolución (256x256 o más) desde cualquier
  checkpoint (custom_models/, checkpoints/, out_glo*/).
- Morph: transición suave entre dos escenas.
- Ajustar 1 imagen: inversión latente TELAR-GLO (rápida en GPU) o escultura directa.

Uso local:
    python telar_gradio.py                       # abre http://127.0.0.1:7860
    python telar_gradio.py --backend cpu         # fuerza CPU
    python telar_gradio.py --share               # enlace público *.gradio.live (Colab)

En Colab (una sola celda):
    import telar_gradio
    telar_gradio.launch_in_colab(port=7860, height=1000, backend="auto", share=True)
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image

import telar_ui
from telar_ui import (
    CUSTOM_DATA_DIR,
    CUSTOM_MODELS_DIR,
    IMAGE_EXTS,
    ROOT,
    STATE,
    _decode_data_url_image,
    _safe_name,
)

OUTPUTS_DIR = ROOT / "outputs"
CSS = """
.gradio-container { max-width: 1320px !important; }
.telar-status { font-family: ui-sans-serif, system-ui, sans-serif; }
.telar-status .bar { width: 100%; height: 14px; background: #e5e7eb; border-radius: 999px; overflow: hidden; margin: 8px 0 12px; }
.telar-status .bar > div { height: 100%; background: linear-gradient(90deg, #6366f1, #ec4899); border-radius: 999px; transition: width .4s ease; }
.telar-status .stats { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px; }
.telar-status .stat { background: rgba(99,102,241,.08); border: 1px solid rgba(99,102,241,.22); border-radius: 10px; padding: 8px 12px; font-size: 13px; }
.telar-status .stat b { font-size: 16px; display: block; }
.telar-status .ok { color: #059669; font-weight: 700; }
.telar-status .err { color: #dc2626; font-weight: 700; }
"""


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _pil_to_data_url(im: Image.Image) -> str:
    im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ


def _model_paths() -> list[str]:
    return [m["path"] for m in STATE.list_models()]


def _class_choices() -> list[str]:
    with STATE.lock:
        if STATE.model is None:
            return []
        return list(STATE.model.class_names)


def _model_info_md() -> str:
    summary = STATE.model_summary()
    if not summary.get("loaded"):
        return "Sin modelo cargado. Entrena uno en la pestaña **Entrenar** o elige un checkpoint."
    classes = ", ".join(summary.get("class_names", []))
    return (
        f"**Modelo activo:** `{summary['path']}` · {summary['n_train']} imgs · "
        f"K={summary['n_strokes']} pinceladas · {summary['image_size']} px · "
        f"clases: {classes} · backend: {STATE.backend_label}"
    )


def _class_updates(classes: list[str]) -> tuple[Any, Any, Any, Any]:
    first = classes[0] if classes else None
    last = classes[-1] if len(classes) > 1 else first
    return (
        gr.update(choices=classes, value=first),   # generar: clase
        gr.update(choices=classes, value=first),   # morph: clase A
        gr.update(choices=classes, value=last),    # morph: clase B
        gr.update(choices=classes, value=first),   # ajustar: clase (inversión)
    )


def _status_html(tr: dict[str, Any]) -> str:
    epochs = max(1, int(tr.get("epochs") or 0))
    epoch = int(tr.get("epoch") or 0)
    pct = min(100.0, 100.0 * epoch / epochs)
    if tr.get("running"):
        state = "⏳ Entrenando..."
        state_cls = ""
    elif tr.get("done"):
        state = "✅ Completado"
        state_cls = "ok"
    elif tr.get("error"):
        state = "❌ Error"
        state_cls = "err"
    else:
        state = "En espera"
        state_cls = ""

    def _num(key: str, fmt: str, suffix: str = "") -> str:
        val = tr.get(key)
        return "—" if val is None else (fmt.format(val) + suffix)

    psnr_txt = _num("psnr", "{:.2f}", " dB")
    mse_txt = _num("mse", "{:.5f}")
    eta_txt = _num("eta_secs", "{:.0f}", " s")
    elapsed_txt = _num("elapsed_secs", "{:.1f}", " s")
    backend = html.escape(str(tr.get("backend") or STATE.backend_label))
    classes = ", ".join(tr.get("classes") or [])
    model_name = html.escape(str(tr.get("model_name") or ""))
    err = tr.get("error")
    err_html = f'<div class="err" style="margin-top:8px;">{html.escape(str(err))}</div>' if err else ""
    return f"""
<div class="telar-status">
  <div><span class="{state_cls}">{state}</span>
    &nbsp;·&nbsp; modelo <code>{model_name}</code>
    &nbsp;·&nbsp; backend {backend}
    &nbsp;·&nbsp; {int(tr.get("train_count") or 0)} imágenes{(" · clases: " + html.escape(classes)) if classes else ""}
  </div>
  <div class="bar"><div style="width:{pct:.1f}%;"></div></div>
  <div class="stats">
    <div class="stat">Época<b>{epoch}/{epochs}</b></div>
    <div class="stat">PSNR<b>{psnr_txt}</b></div>
    <div class="stat">MSE<b>{mse_txt}</b></div>
    <div class="stat">ETA<b>{eta_txt}</b></div>
    <div class="stat">Tiempo<b>{elapsed_txt}</b></div>
  </div>
  {err_html}
</div>
"""


def save_dataset_files(
    files: Any, dataset_name: str, default_class: str = "custom"
) -> tuple[str, int, dict[str, int]]:
    """Guarda en `custom_datasets/<dataset>/` las imágenes y/o ZIP subidos.

    - Imágenes sueltas -> `custom_datasets/<dataset>/<default_class>/`
    - ZIP: cada subcarpeta se convierte en una clase; si el ZIP es plano (sin
      subcarpetas), sus imágenes van a `<default_class>/`.
    Devuelve (carpeta_destino, nº guardadas, conteo por clase).
    """
    ds_dir = CUSTOM_DATA_DIR / _safe_name(dataset_name, "mi_dataset")
    ds_dir.mkdir(parents=True, exist_ok=True)
    cls_default = _safe_name(default_class, "custom")

    entries = files or []
    if not isinstance(entries, (list, tuple)):
        entries = [entries]
    saved = 0
    for entry in entries:
        raw_path = entry.name if hasattr(entry, "name") else str(entry)
        src = Path(raw_path)
        if not src.exists():
            continue
        suffix = src.suffix.lower()
        if suffix == ".zip":
            try:
                with zipfile.ZipFile(src) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        ip = Path(info.filename)
                        if any(part == "__MACOSX" or part.startswith("._") for part in ip.parts):
                            continue
                        if ip.suffix.lower() not in IMAGE_EXTS:
                            continue
                        parts = [x for x in ip.parts if x not in ("", ".", "..")]
                        if not parts:
                            continue
                        fname = _safe_name(Path(parts[-1]).stem, f"img_{saved:04d}") + Path(parts[-1]).suffix.lower()
                        cls = _safe_name(parts[-2], cls_default) if len(parts) >= 2 else cls_default
                        target = ds_dir / cls / fname
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info) as fsrc, open(target, "wb") as fdst:
                            shutil.copyfileobj(fsrc, fdst)
                        saved += 1
            except zipfile.BadZipFile:
                print(f"[TELAR Studio] ZIP inválido: {src}")
        elif suffix in IMAGE_EXTS:
            cls = cls_default
            target = ds_dir / cls / (_safe_name(src.stem, "img") + suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            saved += 1

    counts: dict[str, int] = {}
    for p in ds_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            counts[p.parent.name] = counts.get(p.parent.name, 0) + 1
    return str(ds_dir), saved, counts


def _save_png(im: Image.Image, folder_name: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUTS_DIR / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{folder_name}_{stamp}.png"
    im.convert("RGB").save(path)
    return path


def _zip_folder(folder: Path) -> Path:
    zip_path = folder.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(folder.glob("*.png")):
            zf.write(p, arcname=p.name)
    return zip_path


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def on_model_change(path: str):
    if not path:
        return (gr.update(choices=[], value=None), gr.update(choices=[], value=None),
                gr.update(choices=[], value=None), gr.update(choices=[], value=None),
                "Sin modelo cargado.")
    try:
        summary = STATE.load_model(path)
    except Exception as exc:
        return (gr.skip(), gr.skip(), gr.skip(), gr.skip(), f"❌ No se pudo cargar `{path}`: {exc}")
    classes = summary.get("class_names", [])
    updates = _class_updates(classes)
    return (*updates, _model_info_md())


def refresh_models():
    paths = _model_paths()
    cur = STATE.loaded_path if STATE.loaded_path in paths else (paths[0] if paths else None)
    if cur and cur != STATE.loaded_path:
        try:
            STATE.load_model(cur)
        except Exception:
            pass
    classes = _class_choices()
    updates = _class_updates(classes)
    return (gr.update(choices=paths, value=cur), *updates, _model_info_md())


def train_fn(
    files: Any,
    class_name: str,
    dataset_name: str,
    model_name: str,
    fit_mode: str,
    size: int,
    strokes: int,
    latent_dim: int,
    hidden: int,
    layers: int,
    epochs: int,
    batch_size: int,
    lr_dec: float,
    lr_z: float,
    z_noise: float,
    w_grad: float,
    w_ms: float,
    n_segs: int,
    anchored: bool,
    eval_per_class: int,
    seed: int,
):
    """Generador de entrenamiento: guarda el dataset, entrena y va cediendo el progreso."""
    try:
        ds_dir, saved, counts = save_dataset_files(files, dataset_name, class_name)
    except Exception as exc:
        yield (f'<div class="telar-status err">❌ Error guardando el dataset: {html.escape(str(exc))}</div>',
               "", [], gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
        return
    if saved == 0:
        yield ('<div class="telar-status err">⚠️ Sube al menos una imagen (PNG/JPG/WEBP) o un ZIP con imágenes.</div>',
               "No se recibió ninguna imagen válida.", [], gr.skip(), gr.skip(), gr.skip(),
               gr.skip(), gr.skip(), gr.skip(), gr.skip())
        return

    ds_safe = Path(ds_dir).name
    summary = ", ".join(f"{c}: {n}" for c, n in sorted(counts.items()))
    cfg: dict[str, Any] = {
        "dataset_name": ds_safe,
        "model_name": _safe_name(model_name, "modelo_telar"),
        "fit_mode": fit_mode,
        "size": int(size),
        "strokes": int(strokes),
        "latent_dim": int(latent_dim),
        "hidden": int(hidden),
        "layers": int(layers),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr_dec": float(lr_dec),
        "lr_z": float(lr_z),
        "z_noise": float(z_noise),
        "w_grad": float(w_grad),
        "w_ms": float(w_ms),
        "n_segs": int(n_segs),
        "anchored": bool(anchored),
        "eval_per_class": int(eval_per_class),
        "seed": int(seed),
    }
    try:
        STATE.start_training(cfg)
    except Exception as exc:
        yield (f'<div class="telar-status err">❌ No se pudo iniciar el entrenamiento: {html.escape(str(exc))}</div>',
               "", [], gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
        return

    print(f"[TELAR Studio] Dataset '{ds_safe}' guardado en {ds_dir}: {summary}")
    last_key: tuple | None = None
    while True:
        with STATE.lock:
            tr = json.loads(json.dumps(STATE.train_status, default=str))
        key = (
            tr.get("epoch"), len(tr.get("history") or []), len(tr.get("previews") or []),
            tr.get("running"), tr.get("done"), tr.get("error"),
        )
        if key != last_key:
            last_key = key
            status = _status_html(tr)
            logs = "\n".join(tr.get("logs", [])[-80:])
            previews: list[tuple[Image.Image, str]] = []
            for pv in tr.get("previews") or []:
                try:
                    previews.append((_decode_data_url_image(pv["target"]), f"Real · {pv['label']}"))
                    previews.append((_decode_data_url_image(pv["recon"]), f"TELAR · {pv['psnr']} dB"))
                except Exception:
                    pass
            if not tr.get("running"):
                # Entrenamiento terminado (o error): actualizar selector de modelos y clases
                paths = _model_paths()
                rel = tr.get("checkpoint") or STATE.loaded_path
                classes = _class_choices()
                if not classes:
                    first = last = None
                else:
                    first, last = classes[0], (classes[-1] if len(classes) > 1 else classes[0])
                model_upd = gr.update(choices=paths, value=rel)
                gen_cls = gr.update(choices=classes, value=first)
                morph_a = gr.update(choices=classes, value=first)
                morph_b = gr.update(choices=classes, value=last)
                inv_cls = gr.update(choices=classes, value=first)
                info = _model_info_md()
                ckpt = str(ROOT / rel) if (rel and tr.get("done") and (ROOT / rel).exists()) else gr.skip()
                yield (status, logs, previews, ckpt, model_upd, gen_cls, morph_a, morph_b, inv_cls, info)
                break
            yield (status, logs, previews, gr.skip(), gr.skip(), gr.skip(),
                   gr.skip(), gr.skip(), gr.skip(), gr.skip())
        time.sleep(0.4)


def stop_fn() -> str:
    STATE.stop_training()
    return "⏹ Solicitud de parada enviada: se detendrá al terminar el lote/época actual y guardará el checkpoint."


def generate_fn(
    model_path: str, class_name: str, mode: str, n_images: int, render_size: int,
    seed: int, shrink: float,
):
    try:
        if model_path and model_path != STATE.loaded_path:
            STATE.load_model(model_path)
        res = STATE.generate({
            "class_name": class_name,
            "mode": mode,
            "n_images": int(n_images),
            "render_size": int(render_size),
            "seed": int(seed),
            "shrink": float(shrink),
            "show_neighbor": False,
            "n_segs": 30,
        })
        imgs = [_decode_data_url_image(item["image"]) for item in res["images"]]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = OUTPUTS_DIR / f"generadas_{_safe_name(class_name, 'clase')}_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            im.save(folder / f"{_safe_name(class_name, 'clase')}_{i:02d}.png")
        zip_path = _zip_folder(folder)
        msg = (
            f"✅ **{len(imgs)} imágenes nuevas** de la clase **{class_name}** "
            f"a {int(render_size)}×{int(render_size)} px en {res['secs']} s "
            f"(modo `{mode}`). Descarga el ZIP o haz clic en cada imagen para ampliarla."
        )
        return imgs, str(zip_path), msg
    except Exception as exc:
        return [], None, f"❌ Error generando: {exc}"


def morph_fn(
    model_path: str, class_a: str, class_b: str, steps: int, render_size: int, seed: int
):
    try:
        if model_path and model_path != STATE.loaded_path:
            STATE.load_model(model_path)
        res = STATE.generate_morph({
            "class_a": class_a,
            "class_b": class_b,
            "steps": int(steps),
            "render_size": int(render_size),
            "seed": int(seed),
        })
        frames = [_decode_data_url_image(f) for f in res["frames"]]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = OUTPUTS_DIR / f"morph_{_safe_name(class_a, 'a')}_{_safe_name(class_b, 'b')}_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(frames):
            im.save(folder / f"morph_{i:02d}.png")
        msg = (
            f"✅ Morph **{res['class_a']} → {res['class_b']}** en {len(frames)} fotogramas "
            f"a {int(render_size)}×{int(render_size)} px (interpolación esférica + embeddings de clase)."
        )
        return frames, str(folder), msg
    except Exception as exc:
        return [], None, f"❌ Error en el morph: {exc}"


def fit_fn(
    model_path: str, image: Image.Image | None, method: str, inv_class: str, inv_steps: int,
    fit_size: int, fit_hd: int, fit_strokes: int, fit_steps: int,
    fit_wgrad: float, fit_wms: float, fit_washes: bool, fit_respawn: bool, fit_usegpu: bool,
):
    if image is None:
        return [], None, "⚠️ Sube una imagen primero."
    try:
        if model_path and model_path != STATE.loaded_path:
            STATE.load_model(model_path)
        data_url = _pil_to_data_url(image)
        if method == "invert":
            res = STATE.invert_single_image({
                "image": data_url,
                "class_name": inv_class,
                "steps": int(inv_steps),
                "fit_mode": "crop",
            })
        else:
            res = STATE.fit_single_image({
                "image": data_url,
                "size": int(fit_size),
                "hd_size": int(fit_hd),
                "strokes": int(fit_strokes),
                "steps": int(fit_steps),
                "w_grad": float(fit_wgrad),
                "w_ms": float(fit_wms),
                "allow_washes": bool(fit_washes),
                "respawn": bool(fit_respawn),
                "use_gpu": bool(fit_usegpu),
                "fit_mode": "crop",
            })
        target = _decode_data_url_image(res["target"])
        result = _decode_data_url_image(res.get("result_hd") or res["result"])
        out_path = _save_png(result, "ajuste")
        method_txt = "Inversión latente TELAR-GLO" if method == "invert" else "Escultura directa TELAR"
        msg = (
            f"✅ **{method_txt}** · PSNR **{res['psnr']} dB** · SSIM {res['ssim']} · "
            f"{res['strokes']} pinceladas · {res['total_secs']} s · {res['backend']} · "
            f"HD {res.get('hd_size', result.size[0])} px"
        )
        return [target, result], str(out_path), msg
    except Exception as exc:
        return [], None, f"❌ Error ajustando la imagen: {exc}"


# ---------------------------------------------------------------------------
# Interfaz Gradio
# ---------------------------------------------------------------------------

def create_app(backend: str = "auto") -> gr.Blocks:
    """Construye la interfaz Gradio de TELAR Studio (backend CUDA/OpenCL/CPU)."""
    try:
        STATE.configure_backend(backend)
    except Exception as exc:
        print(f"[TELAR Studio] backend {backend!r} no disponible ({exc}); se usa 'auto'.")
        STATE.configure_backend("auto")

    paths = _model_paths()
    cur = STATE.loaded_path if STATE.loaded_path in paths else (paths[0] if paths else None)
    if cur and cur != STATE.loaded_path:
        try:
            STATE.load_model(cur)
        except Exception:
            pass
    classes = _class_choices()
    first_cls = classes[0] if classes else None
    last_cls = classes[-1] if len(classes) > 1 else first_cls
    info_md = _model_info_md()

    with gr.Blocks(title="TELAR Studio · pinceladas de luz", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.Markdown(
            "# TELAR Studio · entrenamiento y generación con pinceladas de luz\n"
            f"Backend activo: **{STATE.backend_label}** · "
            "TELAR genera imágenes como exposiciones aditivas de pinceladas Bézier "
            "(sin difusión, sin GAN, sin VAE, sin autoregresión)."
        )

        with gr.Tabs():
            # ------------------------------------------------------------------
            # TAB 1: ENTRENAR
            # ------------------------------------------------------------------
            with gr.Tab("🏋️ Entrenar con mis imágenes"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown(
                            "**1)** Sube tus imágenes (varias sueltas) y/o un **ZIP con una subcarpeta por clase**. "
                            "Si subes imágenes sueltas o un ZIP plano, todas van a la clase que escribas abajo."
                        )
                        tr_files = gr.File(
                            label="Tus imágenes y/o ZIP (subcarpetas = clases)",
                            file_count="multiple",
                            file_types=["image", ".zip"],
                            type="filepath",
                            height=170,
                        )
                        with gr.Row():
                            tr_class = gr.Textbox(value="custom", label="Clase para imágenes sueltas")
                            tr_dataset = gr.Textbox(value="mi_dataset", label="Nombre del dataset")
                            tr_model = gr.Textbox(value="mi_modelo", label="Nombre del modelo")
                        tr_fitmode = gr.Radio(
                            choices=[("crop", "Recorte central"), ("stretch", "Estirar")],
                            value="crop", label="Imágenes no cuadradas",
                        )
                        with gr.Accordion("⚙️ Hiperparámetros de entrenamiento", open=False):
                            with gr.Row():
                                tr_size = gr.Number(value=64, precision=0, label="Tamaño (px)", info="Ej: 32, 48, 64, 96, 128…")
                                tr_strokes = gr.Number(value=128, precision=0, label="Pinceladas K", info="Ej: 32, 64, 128, 160, 256…")
                                tr_latent = gr.Number(value=32, precision=0, label="Latent dim", info="Ej: 8, 16, 32, 64, 128…")
                            with gr.Row():
                                tr_hidden = gr.Number(value=384, precision=0, label="Hidden MLP", info="Ej: 64, 128, 256, 384, 512, 1024…")
                                tr_layers = gr.Number(value=3, precision=0, label="Capas MLP", info="Ej: 1, 2, 3, 4, 5, 6…")
                                tr_epochs = gr.Number(value=120, precision=0, label="Épocas", info="Ej: 10, 50, 100, 200, 600…")
                            with gr.Row():
                                tr_batch = gr.Number(value=16, precision=0, label="Batch size", info="Ej: 1, 4, 8, 16, 32, 64…")
                                tr_eval = gr.Number(value=2, precision=0, label="Test por clase", info="Ej: 0, 1, 2, 3, 5, 10…")
                                tr_nsegs = gr.Number(value=14, precision=0, label="Segmentos Bézier", info="Ej: 8, 10, 14, 16, 20, 24…")
                            with gr.Row():
                                tr_lr_dec = gr.Number(value=2.8e-3, label="lr decoder", info="Ej: 1e-3, 2.8e-3, 5e-3, 1e-2…")
                                tr_lr_z = gr.Number(value=0.12, label="lr latentes", info="Ej: 0.05, 0.1, 0.12, 0.2…")
                                tr_znoise = gr.Number(value=0.05, label="ruido z", info="Ej: 0.0, 0.03, 0.05, 0.1…")
                            with gr.Row():
                                tr_wgrad = gr.Number(value=0.06, label="w_grad", info="Ej: 0.0, 0.03, 0.06, 0.1…")
                                tr_wms = gr.Number(value=0.25, label="w_ms", info="Ej: 0.0, 0.1, 0.25, 0.5…")
                                tr_seed = gr.Number(value=7, precision=0, label="Semilla", info="Ej: 0, 1, 7, 42…")
                            tr_anchored = gr.Checkbox(
                                value=True, label="Pinceladas ancladas a celdas (recomendado)",
                            )
                        with gr.Row():
                            tr_btn = gr.Button("🚀 Entrenar TELAR-GLO", variant="primary", scale=3)
                            tr_stop = gr.Button("⏹ Detener", variant="stop", scale=1)
                        tr_stop_msg = gr.Markdown("")
                    with gr.Column(scale=2):
                        tr_status = gr.HTML(
                            '<div class="telar-status">Configura tus imágenes y pulsa <b>Entrenar TELAR-GLO</b>.</div>'
                        )
                        tr_previews = gr.Gallery(
                            label="Reconstrucciones en vivo (real | TELAR)",
                            columns=4, height="auto", format="png", allow_preview=True,
                        )
                        with gr.Row():
                            tr_ckpt = gr.File(label="Checkpoint entrenado (.pt)", interactive=False)
                            tr_logs = gr.Textbox(label="Registro", lines=10, max_lines=10, autoscroll=True)

            # ------------------------------------------------------------------
            # TAB 2: GENERAR
            # ------------------------------------------------------------------
            with gr.Tab("✨ Generar"):
                gen_info = gr.Markdown(info_md)
                with gr.Row():
                    gen_model = gr.Dropdown(choices=paths, value=cur, label="Modelo (checkpoint)", scale=3)
                    gen_refresh = gr.Button("🔄 Recargar modelos", scale=1)
                with gr.Row():
                    gen_class = gr.Dropdown(choices=classes, value=first_cls, label="Clase")
                    gen_mode = gr.Radio(
                        choices=[
                            ("Variedad local (recomendado)", "local_manifold"),
                            ("Mezcla de 3 escenas", "slerp_manifold"),
                            ("Gaussiana de la clase", "gaussian"),
                        ],
                        value="local_manifold", label="Muestreo",
                    )
                with gr.Row():
                    gen_n = gr.Number(value=4, precision=0, label="Nº de imágenes", info="Ej: 1, 2, 4, 6, 8, 12…")
                    gen_size = gr.Number(value=256, precision=0, label="Resolución", info="Ej: 64, 128, 192, 256, 384, 512, 1024…")
                    gen_seed = gr.Number(value=42, precision=0, label="Semilla", info="Ej: 0, 1, 42, 123…")
                    gen_shrink = gr.Number(value=0.72, label="Escala de muestreo", info="Ej: 0.5, 0.72, 1.0, 1.2…")
                gen_btn = gr.Button("✨ Generar imágenes nuevas", variant="primary")
                gen_msg = gr.Markdown("")
                gen_gallery = gr.Gallery(label="Imágenes nuevas", columns=4, height="auto", format="png")
                gen_file = gr.File(label="Descargar todas (ZIP)", interactive=False)

            # ------------------------------------------------------------------
            # TAB 3: MORPH
            # ------------------------------------------------------------------
            with gr.Tab("🌊 Morph"):
                gr.Markdown("Transición suave entre dos escenas del modelo activo (interpolación esférica de latentes + embeddings de clase).")
                with gr.Row():
                    morph_a = gr.Dropdown(choices=classes, value=first_cls, label="Clase A")
                    morph_b = gr.Dropdown(choices=classes, value=last_cls, label="Clase B")
                with gr.Row():
                    morph_steps = gr.Number(value=8, precision=0, label="Fotogramas", info="Ej: 3, 4, 8, 12, 16, 32…")
                    morph_size = gr.Number(value=96, precision=0, label="Resolución", info="Ej: 64, 96, 128, 192, 256, 512…")
                    morph_seed = gr.Number(value=7, precision=0, label="Semilla", info="Ej: 0, 1, 7, 42…")
                morph_btn = gr.Button("🌊 Crear morph", variant="primary")
                morph_msg = gr.Markdown("")
                morph_gallery = gr.Gallery(label="Fotogramas del morph", columns=4, height="auto", format="png")
                morph_file = gr.File(label="Descargar fotogramas (ZIP)", interactive=False)

            # ------------------------------------------------------------------
            # TAB 4: AJUSTAR 1 IMAGEN
            # ------------------------------------------------------------------
            with gr.Tab("🎨 Ajustar 1 imagen"):
                gr.Markdown(
                    "Sube una foto y reconstruye su escena con pinceladas de luz. "
                    "**Inversión latente** usa el modelo TELAR-GLO activo (rápida en GPU CUDA); "
                    "**Escultura directa** ajusta pinceladas solo para esa imagen (usa OpenCL si está; "
                    "en Colab sin OpenCL hace el refinamiento en GPU pero el escultor inicial en CPU)."
                )
                with gr.Row():
                    fit_image = gr.Image(type="pil", label="Tu imagen", sources=["upload", "clipboard"], height=320)
                    with gr.Column():
                        fit_method = gr.Radio(
                            choices=[
                                ("Inversión latente TELAR-GLO (rápida en GPU)", "invert"),
                                ("Escultura directa TELAR (OpenCL/CPU)", "sculpt"),
                            ],
                            value="invert", label="Método",
                        )
                        with gr.Row():
                            inv_class = gr.Dropdown(choices=classes, value=first_cls, label="Clase (inversión)")
                            inv_steps = gr.Number(value=100, precision=0, label="Pasos de inversión", info="Ej: 20, 50, 100, 150, 200, 300, 500…")
                        with gr.Accordion("Opciones de escultura directa", open=False):
                            with gr.Row():
                                fit_size = gr.Number(value=64, precision=0, label="Resolución de ajuste", info="Ej: 32, 48, 64, 96, 128, 192…")
                                fit_hd = gr.Number(value=256, precision=0, label="Exportación HD", info="Ej: 64, 128, 256, 384, 512, 1024…")
                                fit_strokes = gr.Number(value=64, precision=0, label="Pinceladas", info="Ej: 12, 16, 32, 64, 80, 128, 240…")
                            with gr.Row():
                                fit_steps = gr.Number(value=200, precision=0, label="Pasos Adam", info="Ej: 0, 50, 100, 200, 300, 500, 1000…")
                                fit_wgrad = gr.Number(value=0.08, label="w_grad", info="Ej: 0.0, 0.04, 0.08, 0.1, 0.2…")
                                fit_wms = gr.Number(value=0.25, label="w_ms", info="Ej: 0.0, 0.1, 0.25, 0.5, 1.0…")
                            with gr.Row():
                                fit_washes = gr.Checkbox(value=True, label="Washes amplios de fondo")
                                fit_respawn = gr.Checkbox(value=True, label="Re-siembra birth-death")
                                fit_usegpu = gr.Checkbox(value=True, label="Usar GPU OpenCL si está disponible")
                        fit_btn = gr.Button("🎨 Procesar imagen", variant="primary")
                        fit_msg = gr.Markdown("")
                        fit_file = gr.File(label="Descargar resultado HD (PNG)", interactive=False)
                fit_gallery = gr.Gallery(label="Objetivo | Resultado TELAR", columns=2, height="auto", format="png")

        # ----------------------------------------------------------------------
        # Eventos
        # ----------------------------------------------------------------------
        train_outputs = [
            tr_status, tr_logs, tr_previews, tr_ckpt,
            gen_model, gen_class, morph_a, morph_b, inv_class, gen_info,
        ]
        train_inputs = [
            tr_files, tr_class, tr_dataset, tr_model, tr_fitmode,
            tr_size, tr_strokes, tr_latent, tr_hidden, tr_layers, tr_epochs,
            tr_batch, tr_lr_dec, tr_lr_z, tr_znoise, tr_wgrad, tr_wms, tr_nsegs,
            tr_anchored, tr_eval, tr_seed,
        ]
        tr_btn.click(fn=train_fn, inputs=train_inputs, outputs=train_outputs)
        tr_stop.click(fn=stop_fn, outputs=[tr_stop_msg])

        gen_model.change(fn=on_model_change, inputs=[gen_model],
                         outputs=[gen_class, morph_a, morph_b, inv_class, gen_info])
        gen_refresh.click(fn=refresh_models, inputs=[],
                          outputs=[gen_model, gen_class, morph_a, morph_b, inv_class, gen_info])
        gen_btn.click(fn=generate_fn,
                      inputs=[gen_model, gen_class, gen_mode, gen_n, gen_size, gen_seed, gen_shrink],
                      outputs=[gen_gallery, gen_file, gen_msg])

        morph_btn.click(fn=morph_fn,
                        inputs=[gen_model, morph_a, morph_b, morph_steps, morph_size, morph_seed],
                        outputs=[morph_gallery, morph_file, morph_msg])

        fit_btn.click(
            fn=fit_fn,
            inputs=[gen_model, fit_image, fit_method, inv_class, inv_steps,
                    fit_size, fit_hd, fit_strokes, fit_steps,
                    fit_wgrad, fit_wms, fit_washes, fit_respawn, fit_usegpu],
            outputs=[fit_gallery, fit_file, fit_msg],
        )
    return demo


# ---------------------------------------------------------------------------
# Lanzadores (local y Colab)
# ---------------------------------------------------------------------------

_ACTIVE_DEMO: gr.Blocks | None = None


def launch(
    backend: str = "auto",
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = False,
    inbrowser: bool | None = None,
    quiet: bool = False,
):
    """Crea la app y lanza el servidor Gradio en un hilo (no bloquea; usar demo.block_thread())."""
    demo = create_app(backend=backend)
    demo.queue(default_concurrency_limit=4)
    if inbrowser is None:
        inbrowser = (not share) and (not _in_colab())
    app, local_url, share_url = demo.launch(
        server_name=host,
        server_port=int(port),
        share=bool(share),
        inbrowser=bool(inbrowser),
        prevent_thread_lock=True,
        quiet=bool(quiet),
        show_error=True,
        allowed_paths=[str(ROOT)],
    )
    return demo, app, local_url, share_url


def launch_in_colab(
    port: int = 7860,
    height: int = 1000,
    backend: str = "auto",
    share: bool = True,
):
    """Lanza TELAR Studio en un hilo y lo muestra en la celda de Colab (una sola celda)."""
    global _ACTIVE_DEMO
    if _ACTIVE_DEMO is not None:
        try:
            from google.colab import output
            output.serve_kernel_port_as_iframe(int(port), height=int(height))
        except Exception:
            pass
        print(f"[TELAR Studio] Ya estaba en marcha en http://127.0.0.1:{port}; reutilizando el servidor.")
        return _ACTIVE_DEMO

    demo = create_app(backend=backend)
    demo.queue(default_concurrency_limit=4)
    kwargs = dict(
        server_name="0.0.0.0", server_port=int(port), prevent_thread_lock=True,
        inbrowser=False, show_error=True, quiet=False, allowed_paths=[str(ROOT)],
    )
    try:
        app, local_url, share_url = demo.launch(share=bool(share), **kwargs)
    except Exception as exc:
        print(f"[TELAR Studio] No se pudo crear el enlace público ({exc}); se usa el proxy de Colab.")
        try:
            demo.close()
        except Exception:
            pass
        demo = create_app(backend=backend)
        demo.queue(default_concurrency_limit=4)
        app, local_url, share_url = demo.launch(share=False, **kwargs)

    _ACTIVE_DEMO = demo
    print(f"[TELAR Studio] Backend activo: {STATE.backend_label} | Modelo: {STATE.loaded_path or 'ninguno'}")
    print(f"[TELAR Studio] Servidor local: {local_url}")
    if share_url:
        print(f"[TELAR Studio] Enlace público temporal (útil si el iframe no carga): {share_url}")
    try:
        from google.colab import output
        output.serve_kernel_port_as_iframe(int(port), height=int(height))
    except Exception as exc:
        print(f"[TELAR Studio] No se pudo incrustar el iframe ({exc}); abre el enlace de arriba.")
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="TELAR Studio (Gradio) — entrena y genera con tus imágenes")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="interfaz de red (0.0.0.0 o 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "opencl", "cpu"])
    parser.add_argument("--share", action="store_true", help="crea un enlace público temporal *.gradio.live (Colab)")
    parser.add_argument("--no-browser", action="store_true", help="no abrir el navegador automáticamente")
    args = parser.parse_args()

    print("== TELAR Studio (Gradio) ===================================")
    print(f"  Backend solicitado: {args.backend}")
    demo, app, local_url, share_url = launch(
        backend=args.backend, host=args.host, port=args.port,
        share=args.share, inbrowser=False if args.no_browser else None,
    )
    print(f"  Backend activo: {STATE.backend_label}")
    print(f"  Modelo activo: {STATE.loaded_path or 'ninguno'}")
    print(f"  Interfaz web: {local_url}")
    if share_url:
        print(f"  Enlace público temporal: {share_url}")
    print("  Pulsa Ctrl+C para cerrar.")
    try:
        demo.block_thread()
    except (KeyboardInterrupt, OSError):
        pass
    finally:
        try:
            demo.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
