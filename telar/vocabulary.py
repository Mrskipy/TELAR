"""Vocabulario de resonancias aprendido de un dataset.

Entrenar TELAR imagen por imagen descubre hilos. Al ajustar muchas imagenes
aparecen familias de trazos recurrentes. Este modulo las agrupa con k-means
(tecnica existente) y las convierte en un prior:

- `prior`: candidatos probables para ajustar imagenes nuevas mas rapido.
- `sample`: generador que compone imagenes nuevas con esas familias.

El nucleo sigue siendo propio: las "palabras" son trayectorias de luz, no
parches, tokens ni vectores latentes de una red.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .engine import Thread, neighbor_freq

FEATURE_WEIGHTS = np.array(
    [1.0, 1.0, 1.0, 1.0, 1.2, 1.2, 0.8, 0.8, 0.6, 0.5, 1.5, 0.9, 0.9],
    dtype=np.float64,
)


def thread_features(threads: list[Thread], size: int) -> np.ndarray:
    rows = []
    for th in threads:
        rows.append(
            [
                th.cx / size,
                th.cy / size,
                th.ax / size,
                th.ay / size,
                th.fx / 8.0,
                th.fy / 8.0,
                th.px / (2.0 * np.pi),
                th.py / (2.0 * np.pi),
                th.theta / np.pi,
                th.damp / 3.0,
                th.sigma / size,
                th.t0,
                th.t1,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def features_to_thread(row: np.ndarray, size: int) -> Thread:
    r = np.asarray(row, dtype=np.float64)
    t0 = float(np.clip(r[11], 0.0, 0.95))
    t1 = float(np.clip(r[12], t0 + 0.03, 1.0))
    return Thread(
        cx=float(r[0] * size),
        cy=float(r[1] * size),
        ax=float(max(0.5, r[2] * size)),
        ay=float(max(0.5, r[3] * size)),
        fx=float(np.clip(r[4] * 8.0, 0.5, 10.0)),
        fy=float(np.clip(r[5] * 8.0, 0.5, 10.0)),
        px=float(r[6] * 2.0 * np.pi),
        py=float(r[7] * 2.0 * np.pi),
        theta=float(r[8] * np.pi),
        damp=float(np.clip(r[9] * 3.0, 0.0, 3.0)),
        sigma=float(np.clip(r[10] * size, 0.3, 8.0)),
        t0=t0,
        t1=t1,
    )


def kmeans(
    X: np.ndarray,
    k: int,
    seed: int = 0,
    iters: int = 50,
) -> tuple[np.ndarray, np.ndarray, float]:
    """k-means++ en numpy puro, suficiente para unos miles de hilos."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    k = int(min(k, n))
    centers = np.empty((k, X.shape[1]), dtype=np.float64)

    first = int(rng.integers(n))
    centers[0] = X[first]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        total = float(d2.sum())
        if total <= 0.0:
            idx = int(rng.integers(n))
        else:
            idx = int(rng.choice(n, p=d2 / total))
        centers[j] = X[idx]
        d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(axis=1))

    labels = np.full(n, -1, dtype=np.int64)
    for _ in range(iters):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if mask.any():
                centers[j] = X[mask].mean(axis=0)
            else:
                centers[j] = X[int(rng.integers(n))]

    dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    inertia = float(dist[np.arange(n), labels].mean())
    return centers, labels, inertia


@dataclass
class Vocabulary:
    threads: list[Thread]
    colors: np.ndarray
    size: int
    k: int
    inertia: float

    def sample(
        self,
        rng: np.random.Generator,
        n: int,
        size: int | None = None,
        color_jitter: float = 0.12,
    ) -> list[Thread]:
        size = int(size or self.size)
        factor = size / float(self.size)
        out: list[Thread] = []
        for _ in range(n):
            base = self.threads[int(rng.integers(len(self.threads)))]
            th = base.scaled(factor)
            th.px += float(rng.normal(0.0, 0.22))
            th.py += float(rng.normal(0.0, 0.22))
            th.theta += float(rng.normal(0.0, 0.06))
            th.cx += float(rng.normal(0.0, 0.012 * size))
            th.cy += float(rng.normal(0.0, 0.012 * size))
            th.ax *= float(rng.uniform(0.94, 1.06))
            th.ay *= float(rng.uniform(0.94, 1.06))
            th.sigma *= float(rng.uniform(0.90, 1.12))
            if rng.random() < 0.25:
                th.fx = neighbor_freq(th.fx, rng)
            if rng.random() < 0.25:
                th.fy = neighbor_freq(th.fy, rng)
            span = float(np.clip(th.t1 - th.t0, 0.05, 1.0))
            shift = float(rng.normal(0.0, 0.02))
            th.t0 = float(np.clip(th.t0 + shift, 0.0, 1.0 - span))
            th.t1 = th.t0 + span
            th.cx = float(np.clip(th.cx, -0.05 * size, 1.05 * size))
            th.cy = float(np.clip(th.cy, -0.05 * size, 1.05 * size))
            th.ax = float(np.clip(th.ax, 0.5, 0.75 * size))
            th.ay = float(np.clip(th.ay, 0.5, 0.75 * size))
            th.sigma = float(np.clip(th.sigma, 0.3, 8.0))

            if len(self.colors):
                color = self.colors[int(rng.integers(len(self.colors)))].copy()
                gain = rng.uniform(0.75, 1.10, 3)
                jitter = rng.normal(0.0, color_jitter, 3)
                color = np.clip(color * gain + jitter, 0.0, 2.0)
            else:
                color = np.ones(3)
            th.color = color
            out.append(th)
        return out

    def save(self, path: str | Path) -> None:
        params = np.stack([th.to_row() for th in self.threads], axis=0)
        np.savez(
            path,
            params=params,
            colors=np.asarray(self.colors, dtype=np.float64),
            size=np.int64(self.size),
            k=np.int64(self.k),
            inertia=np.float64(self.inertia),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        z = np.load(path, allow_pickle=False)
        params = np.asarray(z["params"], dtype=np.float64)
        size = int(z["size"])
        threads = [Thread.from_row(params[i], np.ones(3)) for i in range(len(params))]
        return cls(
            threads=threads,
            colors=np.asarray(z["colors"], dtype=np.float64),
            size=size,
            k=int(z["k"]),
            inertia=float(z["inertia"]),
        )


def build_vocabulary(
    threads: list[Thread],
    size: int,
    k: int = 48,
    seed: int = 0,
    verbose: bool = True,
) -> Vocabulary:
    if not threads:
        raise ValueError("no hay hilos para construir el vocabulario")
    X = thread_features(threads, size)
    Xw = X * FEATURE_WEIGHTS[None, :]
    centers, _, inertia = kmeans(Xw, k=k, seed=seed)
    centers = centers / FEATURE_WEIGHTS[None, :]
    vocab_threads = [features_to_thread(c, size) for c in centers]
    colors = np.stack([np.asarray(th.color, dtype=np.float64) for th in threads])
    vocab = Vocabulary(
        threads=vocab_threads,
        colors=colors,
        size=size,
        k=len(vocab_threads),
        inertia=inertia,
    )
    if verbose:
        print(
            f"  vocabulario: {vocab.k} resonancias de {len(threads)} hilos "
            f"(inercia media {inertia:.4f})"
        )
    return vocab
