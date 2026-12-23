"""Entrena TELAR con CIFAR-10 real (GPU OpenCL o CPU): ajuste, vocabulario y generacion.

Flujo:
1. Carga CIFAR-10 (cache local `data_batch_1` + `test_batch`: hasta 10.000 train / 10.000 test).
2. Ajusta TELAR (capsulas gaussianas Bezier en GPU OpenCL por defecto) a cada imagen de train:
   resonancia codiciosa paralela + mezcla no negativa + refinamiento Adam + birth-death.
3. Aprende un vocabulario mejorado de pinceladas (k-means++):
   - `motifs` canonicos (invariantes a traslacion y rotacion) como prior para test.
   - `class_atoms` espacio-cromaticos por clase (washes/medios/finos) + paletas para generacion.
4. Evalua en imagenes de test nunca vistas: ajuste libre vs ajuste guiado por motivos.
5. Genera escenas nuevas (por clase y globales) muestreando atomos de resonancia.
6. Guarda estados, hojas de contacto, metricas JSON (PSNR, MSE, SSIM, tiempos) y galeria HTML.

Uso:
    python train_dataset.py --per-class 30 --size 96 --strokes 64 --k 96 --train-steps 220 --eval-per-class 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from telar.brush import BrushSculptor, render_strokes
from telar.brush_vocab import StrokeVocabulary, build_stroke_vocabulary
from telar.dataset import (
    CLASSES,
    contact_sheet,
    load_samples,
    resize_sample,
)
from telar.engine import mse, psnr, save_png, to_uint8
from telar.gallery import build_gallery
from telar.gpu import (
    GpuBrushSculptor,
    gpu_available,
    gpu_info,
    refine_strokes_gpu,
    render_strokes_gpu,
    ssim_score,
)
from telar.refine_brush import HAS_TORCH, refine_strokes


def _utf8_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def save_compare(target: np.ndarray, result: np.ndarray, path: Path) -> None:
    from PIL import Image

    a = to_uint8(target)
    b = to_uint8(result)
    gap = np.full((a.shape[0], 6, 3), 235, dtype=np.uint8)
    Image.fromarray(np.concatenate([a, gap, b], axis=1)).save(path)


def fit_image(
    target: np.ndarray,
    size: int,
    strokes: int,
    seed: int,
    refine_steps: int,
    vocab: StrokeVocabulary | None = None,
    prior_ratio: float = 0.35,
    use_gpu: bool = True,
    n_segs: int = 20,
    allow_washes: bool = True,
    respawn: bool = True,
    verbose: bool = False,
) -> dict:
    """Ajusta una imagen en GPU OpenCL (o CPU) y devuelve pinceladas, render y metricas."""
    t0 = time.time()
    if use_gpu and gpu_available():
        prior_motifs = None
        if vocab is not None and len(vocab.motifs) > 0:
            prior_motifs = vocab.motifs
        sc = GpuBrushSculptor(
            target,
            size=size,
            max_strokes=strokes,
            seed=seed,
            prior_motifs=prior_motifs,
            prior_ratio=prior_ratio if prior_motifs is not None else 0.0,
            allow_washes=allow_washes,
            verbose=verbose,
            n_segs=min(20, n_segs),
        )
        sc.fit()
        fit_secs = time.time() - t0
        psy = [st.copy() for st in sc.strokes]

        refine_secs = 0.0
        info: dict = {}
        if refine_steps > 0:
            t1 = time.time()
            psy, info = refine_strokes_gpu(
                psy,
                target,
                steps=refine_steps,
                n_segs=n_segs,
                respawn=respawn,
                seed=seed,
                verbose=verbose,
            )
            refine_secs = time.time() - t1

        img = np.clip(render_strokes_gpu(psy, (size, size), n_segs=max(24, n_segs)), 0.0, 1.0)
        backend = "opencl-gpu"
    else:
        prior = None
        if vocab is not None:
            prior = [st.scaled(vocab.size / float(size)) for st in vocab.strokes]
        sc_cpu = BrushSculptor(
            target,
            size=size,
            max_threads=strokes,
            seed=seed,
            verbose=verbose,
            prior=prior,
            prior_ratio=prior_ratio,
        )
        sc_cpu.fit()
        fit_secs = time.time() - t0
        psy = [st.copy() for st in sc_cpu.strokes]

        refine_secs = 0.0
        info = {}
        if refine_steps > 0 and HAS_TORCH:
            t1 = time.time()
            n_samples = max(256, min(384, int(size * 2.5)))
            psy, info = refine_strokes(
                sc_cpu.strokes, target, steps=refine_steps, n_samples=n_samples, verbose=False
            )
            refine_secs = time.time() - t1

        n_samples = max(384, int(size * 3.0))
        img = np.clip(render_strokes(psy, (size, size), n_samples=n_samples, q=1.0), 0.0, 1.0)
        backend = "cpu"

    loss = mse(img, target)
    ss = ssim_score(img, target)
    return {
        "strokes": psy,
        "image": img,
        "mse": float(loss),
        "psnr": float(psnr(loss)),
        "ssim": float(ss),
        "fit_secs": float(fit_secs),
        "refine_secs": float(refine_secs),
        "secs": float(fit_secs + refine_secs),
        "refine": info,
        "backend": backend,
    }


def save_state(strokes, size: int, mse_value: float, path: Path, renderer: str = "capsule") -> None:
    params = (
        np.stack([st.to_row() for st in strokes], axis=0)
        if strokes
        else np.zeros((0, 9))
    )
    colors = (
        np.stack([st.color for st in strokes], axis=0)
        if strokes
        else np.zeros((0, 3))
    )
    np.savez(
        path,
        params=params,
        colors=colors,
        size=np.int64(size),
        q=np.float64(1.0),
        mse=np.float64(mse_value),
        psnr=np.float64(psnr(mse_value)),
        renderer=np.asarray(renderer),
    )


def render_motifs_sheet(vocab: StrokeVocabulary, path: Path, cols: int = 12, cell: int = 64, use_gpu: bool = True) -> None:
    """Visualiza los motivos canonicos aprendidos sobre una cuadricula limpia."""
    from PIL import Image, ImageDraw
    from telar.brush import Stroke

    motifs = vocab.motifs
    if len(motifs) == 0:
        flat = render_strokes([st.copy() for st in vocab.strokes], (vocab.size, vocab.size), n_samples=256, q=1.0)
        save_png(np.clip(flat / max(1e-6, float(flat.max())), 0, 1), str(path))
        return

    n = min(len(motifs), 96)
    rows = int(np.ceil(n / cols))
    pad = 4
    W = cols * (cell + pad) + pad
    H = rows * (cell + pad) + pad
    sheet = Image.new("RGB", (W, H), (10, 12, 18))
    draw = ImageDraw.Draw(sheet)
    for i in range(n):
        m = motifs[i]
        sc = cell * 0.85
        st = Stroke(
            p0x=cell * 0.5 + float(m[0]) * sc,
            p0y=cell * 0.5 + float(m[1]) * sc,
            p1x=cell * 0.5 + float(m[2]) * sc,
            p1y=cell * 0.5 + float(m[3]) * sc,
            p2x=cell * 0.5 + float(m[4]) * sc,
            p2y=cell * 0.5 + float(m[5]) * sc,
            p3x=cell * 0.5 + float(m[6]) * sc,
            p3y=cell * 0.5 + float(m[7]) * sc,
            sigma=float(np.clip(float(m[8]) * sc, 0.8, cell * 0.22)),
            color=np.array([1.0, 0.82, 0.55], dtype=np.float32),
        )
        if use_gpu and gpu_available():
            tile = np.clip(render_strokes_gpu([st], (cell, cell), n_segs=16), 0.0, 1.0)
        else:
            tile = np.clip(render_strokes([st], (cell, cell), n_samples=128, q=1.0), 0.0, 1.0)
        r, c = divmod(i, cols)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + pad)
        sheet.paste(Image.fromarray(to_uint8(tile)), (x, y))
        draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(28, 32, 48))
    sheet.save(path)


def generate_scenes(
    vocab: StrokeVocabulary,
    n_strokes: int,
    size: int,
    out: Path,
    seed: int = 0,
    gen_per_class: int = 2,
    gen_global: int = 4,
    use_gpu: bool = True,
    exposure_q: float = 0.992,
) -> list[dict]:
    """Genera escenas nuevas por clase y globales usando el vocabulario."""
    results: list[dict] = []
    rng = np.random.default_rng(seed)

    def _render_and_expose(strokes):
        if use_gpu and gpu_available():
            raw = render_strokes_gpu(strokes, (size, size), n_segs=24)
        else:
            raw = render_strokes(strokes, (size, size), n_samples=max(256, int(size * 2.5)), q=1.0)
        peak = float(np.quantile(raw, exposure_q)) if raw.size else 0.0
        gain = float(np.clip(1.05 / peak, 0.14, 1.25)) if peak > 0 else 1.0
        exposed = raw * gain
        # Curva suave de pelicula (Reinhard-lite): conserva luz media sin quemar luces altas
        img = exposed / (1.0 + 0.18 * np.maximum(0.0, exposed))
        img = np.clip(img * 1.12, 0.0, 1.0)
        return img, gain

    # 1. Generacion condicional por clase (atomos espacio-cromaticos)
    class_imgs = []
    class_names = []
    for cname in [c for c in CLASSES if c in vocab.class_atoms]:
        for j in range(gen_per_class):
            n = int(n_strokes * rng.uniform(0.90, 1.25))
            strokes = vocab.sample_class_scene(rng, cname, n_strokes=n, size=size)
            img, gain = _render_and_expose(strokes)
            path = out / f"generada_{cname}_{j + 1:02d}.png"
            save_png(img, str(path))
            results.append({"kind": "class", "class": cname, "i": j + 1, "strokes": n, "gain": gain, "path": str(path)})
            class_imgs.append(img)
            class_names.append(f"{cname} #{j + 1}")

    if class_imgs:
        contact_sheet(class_imgs, class_names, out / "generadas_por_clase.png", cols=max(2, gen_per_class * 2), cell=112)

    # 2. Generacion global (vocabulario completo)
    for i in range(gen_global):
        n = int(n_strokes * rng.uniform(0.85, 1.20))
        strokes = vocab.sample(rng, n=n, size=size)
        img, gain = _render_and_expose(strokes)
        path = out / f"generada_global_{i + 1:02d}.png"
        save_png(img, str(path))
        results.append({"kind": "global", "i": i + 1, "strokes": n, "gain": gain, "path": str(path)})
    return results


def main() -> int:
    _utf8_stdout()
    parser = argparse.ArgumentParser(description="Entrena TELAR con CIFAR-10 (GPU OpenCL / CPU)")
    parser.add_argument("--per-class", type=int, default=60, help="imagenes de train por clase (max 1000 en data_batch_1)")
    parser.add_argument("--train-limit", type=int, default=0, help="limite opcional de imagenes de train (0 = todas)")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--strokes", type=int, default=80, help="pinceladas por imagen")
    parser.add_argument("--k", type=int, default=96, help="tamano del vocabulario (k-means++)")
    parser.add_argument("--atoms-per-band", type=int, default=48, help="atomos espacio-cromaticos por clase y banda")
    parser.add_argument("--eval-per-class", type=int, default=3, help="imagenes de test por clase para evaluar")
    parser.add_argument("--train-steps", type=int, default=260, help="pasos Adam en train")
    parser.add_argument("--eval-steps", type=int, default=260, help="pasos Adam en evaluacion")
    parser.add_argument("--prior-ratio", type=float, default=0.35, help="fraccion de candidatos desde motivos del vocabulario")
    parser.add_argument("--n-segs", type=int, default=20, help="segmentos de la curva Bezier en GPU")
    parser.add_argument("--gen-per-class", type=int, default=2, help="imagenes generadas por clase")
    parser.add_argument("--gen-global", type=int, default=4, help="imagenes generadas globales")
    parser.add_argument("--gen-strokes", type=int, default=80)
    parser.add_argument("--save-cmp-limit", type=int, default=20, help="cuantas comparaciones train guardar en PNG")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cpu", action="store_true", help="forzar ejecucion en CPU")
    parser.add_argument("--no-washes", action="store_true", help="desactivar pinceladas amplias de fondo")
    parser.add_argument("--no-respawn", action="store_true", help="desactivar birth-death de trazos muertos")
    parser.add_argument("--out", type=str, default="out_dataset_gpu")
    args = parser.parse_args()

    use_gpu = (not args.cpu) and gpu_available()
    ginfo = gpu_info()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    report: dict = {
        "dataset": "CIFAR-10",
        "backend": f"opencl ({ginfo.name})" if use_gpu else "cpu",
        "gpu_info": {
            "available": ginfo.available,
            "name": ginfo.name,
            "vendor": ginfo.vendor,
            "mem_mb": ginfo.mem_mb,
            "compute_units": ginfo.compute_units,
        },
        "config": vars(args),
        "torch": bool(HAS_TORCH),
    }

    print(f"== Hardware ================================================")
    if use_gpu:
        print(f"  GPU OpenCL: {ginfo.name} ({ginfo.compute_units} CUs, {ginfo.mem_mb} MB)")
    else:
        print("  Ejecutando en CPU (OpenCL GPU no disponible o --cpu activado)")

    print("\n== Datos ===================================================")
    train = load_samples("data", split="train", per_class=args.per_class, seed=args.seed, verbose=True)
    if args.train_limit > 0:
        train = train[: args.train_limit]
    test = load_samples("data", split="test", per_class=args.eval_per_class, seed=args.seed + 101, verbose=False)
    print(f"  train: {len(train)} imagenes ({args.per_class}/clase) | test eval: {len(test)} imagenes ({args.eval_per_class}/clase)")

    # Hoja de contactos de una muestra de train (hasta 20 imagenes)
    sample_show = train[: min(20, len(train))]
    contact_sheet(
        [resize_sample(s["image"], args.size) for s in sample_show],
        [f"{i:02d} {s['name']}" for i, s in enumerate(sample_show)],
        out / "dataset_train.png",
        cols=5,
    )

    print("\n== 1. Ajuste de imagenes reales de train ===================")
    all_strokes = []
    strokes_by_class: dict[str, list] = {c: [] for c in CLASSES}
    image_records_by_class: dict[str, list] = {c: [] for c in CLASSES}
    train_rows = []
    recon_show = []
    recon_names = []
    cmp_saved = 0
    per_cls_saved: dict[str, int] = {}

    t_train = time.time()
    for i, s in enumerate(train):
        target = resize_sample(s["image"], args.size)
        res = fit_image(
            target,
            size=args.size,
            strokes=args.strokes,
            seed=args.seed + i,
            refine_steps=args.train_steps,
            use_gpu=use_gpu,
            n_segs=args.n_segs,
            allow_washes=not args.no_washes,
            respawn=not args.no_respawn,
        )
        all_strokes.extend(res["strokes"])
        strokes_by_class[s["name"]].extend(res["strokes"])
        # Guardar descriptor grueso 4x4 RGB para agrupar modos de escena por clase
        layout4 = target.reshape(4, args.size // 4, 4, args.size // 4, 3).mean(axis=(1, 3))
        image_records_by_class[s["name"]].append((layout4, res["strokes"]))

        # Guardar PNGs comparativos representativos (max 1-2 por clase hasta save_cmp_limit)
        cls_cnt = per_cls_saved.get(s["name"], 0)
        if cmp_saved < args.save_cmp_limit and cls_cnt < max(1, args.save_cmp_limit // 10):
            stem = f"train_{cmp_saved:02d}_{s['name']}"
            save_compare(target, res["image"], out / f"{stem}_cmp.png")
            save_state(res["strokes"], args.size, res["mse"], out / f"{stem}.npz")
            recon_show.append(res["image"])
            recon_names.append(f"{s['name']} {res['psnr']:.1f}dB")
            per_cls_saved[s["name"]] = cls_cnt + 1
            cmp_saved += 1

        row = {
            "i": i,
            "name": s["name"],
            "psnr": res["psnr"],
            "ssim": res["ssim"],
            "mse": res["mse"],
            "secs": res["secs"],
            "fit_secs": res["fit_secs"],
            "refine_secs": res["refine_secs"],
            "strokes": len(res["strokes"]),
        }
        train_rows.append(row)

        if len(train) <= 25 or (i + 1) % max(1, len(train) // 10) == 0 or i == 0 or i == len(train) - 1:
            elapsed = time.time() - t_train
            eta = (elapsed / (i + 1)) * (len(train) - i - 1)
            avg_psnr = float(np.mean([r["psnr"] for r in train_rows]))
            avg_ssim = float(np.mean([r["ssim"] for r in train_rows]))
            print(
                f"  [{i + 1:>4}/{len(train)}] {s['name']:<8} "
                f"PSNR {res['psnr']:5.2f} dB (media {avg_psnr:5.2f}) | "
                f"SSIM {avg_ssim:.3f} | {res['secs']:.2f}s | ETA {eta:5.1f}s"
            )

    if recon_show:
        contact_sheet(recon_show, recon_names, out / "train_reconstrucciones.png", cols=5)

    report["train_summary_by_class"] = {
        cname: {
            "count": len([r for r in train_rows if r["name"] == cname]),
            "psnr_mean": float(np.mean([r["psnr"] for r in train_rows if r["name"] == cname])),
            "ssim_mean": float(np.mean([r["ssim"] for r in train_rows if r["name"] == cname])),
        }
        for cname in CLASSES
        if any(r["name"] == cname for r in train_rows)
    }
    report["train_count"] = len(train_rows)
    report["train_psnr_mean"] = float(np.mean([r["psnr"] for r in train_rows]))
    report["train_ssim_mean"] = float(np.mean([r["ssim"] for r in train_rows]))
    report["train_mse_mean"] = float(np.mean([r["mse"] for r in train_rows]))
    report["train_secs_mean"] = float(np.mean([r["secs"] for r in train_rows]))
    report["train_fit_secs_mean"] = float(np.mean([r["fit_secs"] for r in train_rows]))
    report["train_refine_secs_mean"] = float(np.mean([r["refine_secs"] for r in train_rows]))
    report["train_total_secs"] = float(time.time() - t_train)
    report["train_strokes_total"] = len(all_strokes)
    report["train"] = train_rows if len(train_rows) <= 50 else train_rows[:50]

    print(
        f"  TRAIN TOTAL: {len(train_rows)} imgs | {len(all_strokes)} trazos | "
        f"PSNR {report['train_psnr_mean']:.2f} dB | SSIM {report['train_ssim_mean']:.4f} | "
        f"{report['train_secs_mean']:.2f}s/img ({report['train_total_secs']:.1f}s)"
    )

    print("\n== 2. Vocabulario de resonancias (k-means++) ===============")
    t_v = time.time()
    vocab = build_stroke_vocabulary(
        all_strokes,
        size=args.size,
        k=args.k,
        seed=args.seed,
        strokes_by_class=strokes_by_class,
        image_records_by_class=image_records_by_class,
        atoms_per_band=args.atoms_per_band,
    )
    vocab_path = out / "vocabulario.npz"
    vocab.save(vocab_path)
    render_motifs_sheet(vocab, out / "vocabulario_motivos.png", use_gpu=use_gpu)
    report["vocab"] = {
        "k": vocab.k,
        "motifs": int(len(vocab.motifs)),
        "scene_modes": int(sum(len(v) for v in vocab.class_modes.values())),
        "strokes_seen": len(all_strokes),
        "inertia": vocab.inertia,
        "motif_inertia": vocab.motif_inertia,
        "classes": len(vocab.class_atoms),
        "secs": float(time.time() - t_v),
        "path": str(vocab_path),
    }

    print("\n== 3. Evaluacion en test (nunca vistas) ====================")
    eval_rows = []
    for i, s in enumerate(test):
        target = resize_sample(s["image"], args.size)
        free = fit_image(
            target,
            size=args.size,
            strokes=args.strokes,
            seed=args.seed + 300 + i,
            refine_steps=args.eval_steps,
            vocab=None,
            use_gpu=use_gpu,
            n_segs=args.n_segs,
            allow_washes=not args.no_washes,
            respawn=not args.no_respawn,
        )
        guided = fit_image(
            target,
            size=args.size,
            strokes=args.strokes,
            seed=args.seed + 300 + i,
            refine_steps=args.eval_steps,
            vocab=vocab,
            prior_ratio=args.prior_ratio,
            use_gpu=use_gpu,
            n_segs=args.n_segs,
            allow_washes=not args.no_washes,
            respawn=not args.no_respawn,
        )
        if i < 10:
            save_png(target, str(out / f"test_{i:02d}_{s['name']}_objetivo.png"))
            save_compare(target, free["image"], out / f"test_{i:02d}_{s['name']}_libre.png")
            save_compare(target, guided["image"], out / f"test_{i:02d}_{s['name']}_vocab.png")
        row = {
            "i": i,
            "name": s["name"],
            "libre": {
                "psnr": free["psnr"],
                "ssim": free["ssim"],
                "mse": free["mse"],
                "secs": free["secs"],
                "fit_secs": free["fit_secs"],
            },
            "vocab": {
                "psnr": guided["psnr"],
                "ssim": guided["ssim"],
                "mse": guided["mse"],
                "secs": guided["secs"],
                "fit_secs": guided["fit_secs"],
            },
        }
        eval_rows.append(row)
        print(
            f"  [{i + 1:>2}/{len(test)}] {s['name']:<8} "
            f"libre {free['psnr']:5.2f} dB (SSIM {free['ssim']:.3f}, {free['secs']:.2f}s) | "
            f"vocab {guided['psnr']:5.2f} dB (SSIM {guided['ssim']:.3f}, {guided['secs']:.2f}s)"
        )

    report["eval"] = eval_rows
    report["eval_count"] = len(eval_rows)
    report["eval_libre_psnr_mean"] = float(np.mean([r["libre"]["psnr"] for r in eval_rows]))
    report["eval_vocab_psnr_mean"] = float(np.mean([r["vocab"]["psnr"] for r in eval_rows]))
    report["eval_libre_ssim_mean"] = float(np.mean([r["libre"]["ssim"] for r in eval_rows]))
    report["eval_vocab_ssim_mean"] = float(np.mean([r["vocab"]["ssim"] for r in eval_rows]))
    report["eval_libre_secs_mean"] = float(np.mean([r["libre"]["secs"] for r in eval_rows]))
    report["eval_vocab_secs_mean"] = float(np.mean([r["vocab"]["secs"] for r in eval_rows]))
    delta_psnr = report["eval_vocab_psnr_mean"] - report["eval_libre_psnr_mean"]
    print(
        f"  MEDIA TEST: libre {report['eval_libre_psnr_mean']:.2f} dB (SSIM {report['eval_libre_ssim_mean']:.4f}) | "
        f"vocab {report['eval_vocab_psnr_mean']:.2f} dB (SSIM {report['eval_vocab_ssim_mean']:.4f}) | "
        f"delta {delta_psnr:+.2f} dB"
    )

    print("\n== 4. Generacion de escenas nuevas =========================")
    gen = generate_scenes(
        vocab,
        n_strokes=args.gen_strokes,
        size=args.size,
        out=out,
        seed=args.seed + 900,
        gen_per_class=args.gen_per_class,
        gen_global=args.gen_global,
        use_gpu=use_gpu,
    )
    report["generated"] = gen
    print(f"  Generadas {len(gen)} imagenes nuevas ({args.gen_per_class}/clase + {args.gen_global} globales)")

    report["total_secs"] = float(time.time() - t_all)
    (out / "metricas.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    html = build_gallery(
        out,
        title="TELAR / CIFAR-10 (GPU OpenCL)",
        subtitle=(
            f"Entrenamiento sobre {len(train_rows)} imagenes reales de CIFAR-10 en "
            f"{report['backend']}: {len(all_strokes)} capsulas gaussianas Bezier, "
            f"{vocab.k} motivos canonicos y {len(vocab.class_atoms)} campos de resonancia "
            f"por clase. PSNR medio train: {report['train_psnr_mean']:.2f} dB "
            f"(SSIM {report['train_ssim_mean']:.3f})."
        ),
    )
    print(f"\nMetricas: {(out / 'metricas.json').resolve()}")
    print(f"Galeria:  {html.resolve()}")
    print(f"Tiempo total: {report['total_secs']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
