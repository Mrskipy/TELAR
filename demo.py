"""Demo de TELAR.

Dos primitivas de luz, mismo espiritu (exposicion aditiva de trazos):
- brush (por defecto): pinceladas de luz Bezier cubicas.
- threads: hilos de Lissajous amortiguados (primitiva original).

Ejemplos:
    python demo.py all
    python demo.py galaxia --size 256 --threads 96
    python demo.py random --n 3 --threads 48
    python demo.py improvise --state out/galaxia_pinceladas.npz --n 4
    python demo.py galaxia --engine threads --size 128 --threads 48
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from telar.engine import mse, psnr, render, save_png, to_uint8
from telar.gallery import build_gallery
from telar.improvise import (
    improvise,
    improvise_strokes,
    random_art,
    random_brush_art,
)
from telar.refine import HAS_TORCH, refine_threads
from telar.targets import TARGETS, make_target
from telar.train import ResonanceSculptor, load_state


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


def train_brush(name: str, args: argparse.Namespace, out_dir: Path, target: np.ndarray, seed_offset: int) -> dict:
    from telar.brush import BrushSculptor, render_strokes
    from telar.refine_brush import refine_strokes

    print(f"\n[{name}] objetivo {args.size}x{args.size} | {args.threads} pinceladas")
    sc = BrushSculptor(
        target,
        size=args.size,
        max_threads=args.threads,
        seed=args.seed + seed_offset,
        candidates=args.candidates,
        verbose=True,
    )
    sc.fit()
    t_refine = 0.0
    if args.refine_steps > 0 and HAS_TORCH:
        print(f"[{name}] refinando {len(sc.strokes)} pinceladas con Adam ({args.refine_steps} pasos)...")
        t0 = time.time()
        strokes, _ = refine_strokes(
            sc.strokes,
            sc.target,
            steps=args.refine_steps,
            n_samples=max(256, min(384, int(args.size * 2.5))),
            verbose=True,
            seed=args.seed + seed_offset,
        )
        t_refine = time.time() - t0
        sc.strokes = strokes
        sc.colors = np.stack([st.color for st in strokes], axis=0)
    else:
        strokes = sc.strokes

    n_samples = max(512, int(args.size * 3.0))
    result = np.clip(render_strokes(strokes, (args.size, args.size), n_samples=n_samples, q=1.0), 0.0, 1.0)
    final_mse = mse(result, target)
    final_psnr = psnr(final_mse)

    save_png(result, str(out_dir / f"{name}_telar.png"))
    save_compare(target, result, out_dir / f"{name}_comparacion.png")
    state_path = out_dir / f"{name}_pinceladas.npz"
    sc.save(str(state_path))

    for i, img in enumerate(
        improvise_strokes(strokes, args.size, n=args.variations, seed=args.seed + 500 + seed_offset),
        start=1,
    ):
        save_png(img, str(out_dir / f"{name}_var{i}.png"))

    total = sc.elapsed + t_refine
    print(
        f"[{name}] listo en {total:.1f}s | {len(strokes)} pinceladas | "
        f"MSE {final_mse:.5f} | PSNR {final_psnr:.2f} dB"
    )
    return {
        "name": name,
        "engine": "brush",
        "threads": len(strokes),
        "mse": final_mse,
        "psnr": final_psnr,
        "seconds": total,
        "state": str(state_path),
    }


def train_threads(name: str, args: argparse.Namespace, out_dir: Path, target: np.ndarray, seed_offset: int) -> dict:
    print(f"\n[{name}] objetivo {args.size}x{args.size} | {args.threads} hilos (Lissajous)")
    sculptor = ResonanceSculptor(
        target,
        size=args.size,
        max_threads=args.threads,
        seed=args.seed + seed_offset,
        candidates=args.candidates,
        verbose=True,
    )
    sculptor.fit()
    t_refine = 0.0
    if args.refine_steps > 0 and HAS_TORCH:
        print(f"[{name}] refinando {len(sculptor.threads)} hilos con Adam ({args.refine_steps} pasos)...")
        t0 = time.time()
        threads, _ = refine_threads(
            sculptor.threads,
            sculptor.target,
            steps=args.refine_steps,
            n_samples=max(256, min(512, int(args.size * 2.0))),
            verbose=True,
        )
        t_refine = time.time() - t0
        sculptor.threads = threads
        sculptor.colors = np.stack([th.color for th in threads], axis=0)
        sculptor.q = 1.0

    n_samples = max(512, int(args.size * 2.0))
    result = np.clip(render(sculptor.threads, (args.size, args.size), n_samples=n_samples, q=sculptor.q), 0.0, 1.0)
    final_mse = mse(result, target)
    final_psnr = psnr(final_mse)

    save_png(result, str(out_dir / f"{name}_telar.png"))
    save_compare(target, result, out_dir / f"{name}_comparacion.png")
    state_path = out_dir / f"{name}_telar.npz"
    sculptor.save(str(state_path))

    for i, img in enumerate(
        improvise(sculptor.threads, args.size, n=args.variations, seed=args.seed + 500 + seed_offset, q=sculptor.q),
        start=1,
    ):
        save_png(img, str(out_dir / f"{name}_var{i}.png"))

    total = sculptor.elapsed + t_refine
    print(
        f"[{name}] listo en {total:.1f}s | {len(sculptor.threads)} hilos | "
        f"MSE {final_mse:.5f} | PSNR {final_psnr:.2f} dB"
    )
    return {
        "name": name,
        "engine": "threads",
        "threads": len(sculptor.threads),
        "mse": final_mse,
        "psnr": final_psnr,
        "seconds": total,
        "state": str(state_path),
    }


def train_target(name: str, args: argparse.Namespace, out_dir: Path, seed_offset: int = 0) -> dict:
    target = make_target(name, size=args.size, seed=args.seed)
    save_png(target, str(out_dir / f"{name}_objetivo.png"))
    if args.engine == "brush":
        return train_brush(name, args, out_dir, target, seed_offset)
    return train_threads(name, args, out_dir, target, seed_offset)


def main() -> int:
    _utf8_stdout()
    parser = argparse.ArgumentParser(description="TELAR: imagenes como estelas de luz")
    parser.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=["all", *TARGETS.keys(), "random", "improvise"],
        help="objetivo a entrenar, 'random' o 'improvise'",
    )
    parser.add_argument("--engine", choices=["brush", "threads"], default="brush")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=96, help="pinceladas o hilos segun el motor")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--variations", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=None)
    parser.add_argument("--refine-steps", type=int, default=200)
    parser.add_argument("--out", type=str, default="out")
    parser.add_argument("--state", type=str, default=None)
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summaries = []

    if args.mode == "random":
        palettes = ["neon", "oceano", "brasa"]
        for i in range(args.n):
            palette = palettes[i % len(palettes)]
            if args.engine == "brush":
                img, _ = random_brush_art(size=args.size, n_strokes=args.threads, seed=args.seed + i, palette=palette)
                tag = "pincelada"
            else:
                img, _ = random_art(size=args.size, n_threads=args.threads, seed=args.seed + i, palette=palette)
                tag = "hilo"
            path = out_dir / f"aleatoria_{tag}_{palette}_{i + 1}.png"
            save_png(img, str(path))
            print(f"[random] {path}")
    elif args.mode == "improvise":
        state = args.state
        if state is None:
            candidates = sorted(list(out_dir.glob("*_pinceladas.npz")) + list(out_dir.glob("*_telar.npz")))
            if not candidates:
                print("No hay estados entrenados en la carpeta de salida.")
                return 1
            state = str(candidates[-1])
        z = np.load(state, allow_pickle=False)
        is_brush = z["params"].ndim == 2 and z["params"].shape[1] == 9
        stem = Path(state).stem
        for suffix in ("_pinceladas", "_telar"):
            stem = stem.replace(suffix, "")
        if is_brush:
            from telar.brush import load_strokes

            strokes, size, q, meta = load_strokes(state)
            print(f"[improvise] {state} | {len(strokes)} pinceladas | size {size}")
            for i, img in enumerate(
                improvise_strokes(strokes, size, n=args.n, seed=args.seed), start=1
            ):
                path = out_dir / f"impro_{stem}_{i}.png"
                save_png(img, str(path))
                print(f"[improvise] {path}")
        else:
            threads, size, q, meta = load_state(state)
            print(f"[improvise] {state} | {len(threads)} hilos | size {size}")
            for i, img in enumerate(
                improvise(threads, size, n=args.n, seed=args.seed, q=q), start=1
            ):
                path = out_dir / f"impro_{stem}_{i}.png"
                save_png(img, str(path))
                print(f"[improvise] {path}")
    else:
        names = list(TARGETS.keys()) if args.mode == "all" else [args.mode]
        for i, name in enumerate(names):
            summaries.append(train_target(name, args, out_dir, seed_offset=i))

    gallery = build_gallery(out_dir)
    print(f"\nGaleria: {gallery.resolve()}")
    print(f"Tiempo total: {time.time() - t0:.1f}s")
    for s in summaries:
        print(
            f"  {s['name']:<9} {s['engine']:<7} {s['threads']:>3} | "
            f"PSNR {s['psnr']:5.2f} dB | {s['seconds']:5.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
