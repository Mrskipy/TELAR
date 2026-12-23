"""Improvisacion y generacion libre con el mismo motor.

- `improvise`: perturba un estado ya entrenado para producir variaciones.
- `random_art`: muestrea un ensemble de hilos y lo revela como exposicion.
"""

from __future__ import annotations

import numpy as np

from .engine import Thread, bloom, neighbor_freq, random_thread, render

PALETTES = {
    "neon": np.array(
        [
            [1.00, 0.20, 0.75],
            [0.15, 0.95, 0.95],
            [0.65, 1.00, 0.25],
            [1.00, 0.55, 0.15],
            [0.55, 0.35, 1.00],
        ]
    ),
    "oceano": np.array(
        [
            [0.10, 0.65, 0.75],
            [0.20, 0.40, 0.95],
            [0.35, 0.90, 0.80],
            [0.85, 0.95, 0.85],
            [0.10, 0.25, 0.55],
        ]
    ),
    "brasa": np.array(
        [
            [1.00, 0.25, 0.15],
            [1.00, 0.60, 0.10],
            [1.00, 0.85, 0.35],
            [0.95, 0.20, 0.45],
            [0.55, 0.10, 0.20],
        ]
    ),
}


def improvise(
    threads: list[Thread],
    size: int,
    n: int = 4,
    seed: int = 0,
    q: float = 0.95,
    bloom_amount: float = 0.18,
) -> list[np.ndarray]:
    """Variaciones de un estado entrenado: mismas resonancias, otra fase."""
    rng = np.random.default_rng(seed)
    n_samples = int(np.clip(1.7 * size, 256, 1024))
    out: list[np.ndarray] = []

    for _ in range(n):
        variant: list[Thread] = []
        for th in threads:
            t = th.copy()
            t.px += float(rng.normal(0.0, 0.14))
            t.py += float(rng.normal(0.0, 0.14))
            t.theta += float(rng.normal(0.0, 0.035))
            t.cx += float(rng.normal(0.0, 0.006 * size))
            t.cy += float(rng.normal(0.0, 0.006 * size))
            t.ax *= float(rng.uniform(0.97, 1.03))
            t.ay *= float(rng.uniform(0.97, 1.03))
            if rng.random() < 0.22:
                t.fx = neighbor_freq(t.fx, rng)
            if rng.random() < 0.22:
                t.fy = neighbor_freq(t.fy, rng)
            gain = rng.uniform(0.92, 1.08, 3)
            t.color = np.clip(t.color * gain, 0.0, 2.0)
            variant.append(t)

        img = render(variant, (size, size), n_samples=n_samples, q=q)
        img = np.clip(img, 0.0, 1.0)
        if bloom_amount > 0.0:
            img = bloom(img, amount=bloom_amount, radius=max(1, size // 160))
        out.append(img)

    return out


def random_art(
    size: int = 256,
    n_threads: int = 48,
    seed: int = 0,
    palette: str = "neon",
    exposure: float = 1.6,
) -> tuple[np.ndarray, list[Thread]]:
    """Genera una pieza nueva sin objetivo: pura exposicion de hilos."""
    rng = np.random.default_rng(seed)
    colors = PALETTES.get(palette, PALETTES["neon"])
    threads: list[Thread] = []

    for _ in range(n_threads):
        th = random_thread(rng, (size, size), size)
        th.color = colors[int(rng.integers(len(colors)))] * float(
            rng.uniform(0.45, 1.05)
        )
        threads.append(th)

    n_samples = int(np.clip(2.0 * size, 384, 1400))
    img = render(threads, (size, size), n_samples=n_samples)
    img = 1.0 - np.exp(-exposure * np.clip(img, 0.0, None))
    img = bloom(np.clip(img, 0.0, 1.0), amount=0.25, radius=max(1, size // 128))
    return img, threads


def improvise_strokes(
    strokes: list,
    size: int,
    n: int = 4,
    seed: int = 0,
    bloom_amount: float = 0.0,
) -> list[np.ndarray]:
    """Variaciones de un estado de pinceladas: mismos trazos, otra curva."""
    from .brush import jitter_stroke, render_strokes

    rng = np.random.default_rng(seed)
    n_samples = int(np.clip(2.5 * size, 256, 512))
    out: list[np.ndarray] = []
    shape = (size, size)
    for _ in range(n):
        variant = []
        for st in strokes:
            v = jitter_stroke(st, rng, shape)
            v.p1x += float(rng.normal(0.0, 0.012 * size))
            v.p1y += float(rng.normal(0.0, 0.012 * size))
            v.p2x += float(rng.normal(0.0, 0.012 * size))
            v.p2y += float(rng.normal(0.0, 0.012 * size))
            v.color = np.clip(st.color * rng.uniform(0.90, 1.10, 3), 0.0, 2.5)
            variant.append(v)
        img = np.clip(render_strokes(variant, shape, n_samples=n_samples, q=1.0), 0.0, 1.0)
        if bloom_amount > 0.0:
            img = bloom(img, amount=bloom_amount, radius=max(1, size // 160))
        out.append(img)
    return out


def random_brush_art(
    size: int = 256,
    n_strokes: int = 48,
    seed: int = 0,
    palette: str = "neon",
) -> tuple[np.ndarray, list]:
    """Pieza nueva sin objetivo: pinceladas generadas al azar sobre paleta."""
    from .brush import Stroke, random_stroke, render_strokes

    rng = np.random.default_rng(seed)
    colors = PALETTES.get(palette, PALETTES["neon"])
    strokes: list[Stroke] = []
    for _ in range(n_strokes):
        st = random_stroke(rng, (size, size), size)
        st.color = colors[int(rng.integers(len(colors)))] * float(
            rng.uniform(0.35, 0.90)
        )
        strokes.append(st)
    raw = render_strokes(strokes, (size, size), n_samples=int(np.clip(2.5 * size, 256, 512)), q=1.0)
    img = 1.0 - np.exp(-1.5 * np.clip(raw, 0.0, None))
    return np.clip(img, 0.0, 1.0), strokes
