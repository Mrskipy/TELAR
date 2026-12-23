"""Entrenamiento por resonancia: convertir un objetivo en hilos de luz.

El ajuste no usa retropropagacion. Usa cuatro mecanismos propios:

1. Tejido piramidal: se aprende la estructura global a baja resolucion y se
   refina al subir, reutilizando los hilos ya descubiertos.
2. Resonancia codiciosa: cada hilo nuevo se elige entre cientos de candidatos
   maximizando la energia que explica del residuo (persecucion de coincidencia
   sobre atomos que son trayectorias, no parches).
3. Mezcla no negativa: los colores de todos los hilos se resuelven a la vez con
   actualizaciones multiplicativas, garantizando intensidades no negativas.
4. Pulido por coordenadas: se perturba la geometria de cada hilo y se acepta
   solo si baja el error; nunca hay gradientes.
"""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from .engine import (
    Thread,
    jitter_thread,
    mse,
    psnr,
    random_thread,
    render_masks,
    residual_cdf,
    sample_prior_thread,
    thread_mask,
)


def resize_target(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return np.asarray(img, dtype=np.float64)
    arr = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(arr).resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float64) / 255.0


class ResonanceSculptor:
    def __init__(
        self,
        target: np.ndarray,
        size: int | None = None,
        max_threads: int = 64,
        seed: int = 0,
        candidates: int | None = None,
        verbose: bool = True,
        q: float = 0.95,
        jitters: int = 6,
        prior: list[Thread] | None = None,
        prior_ratio: float = 0.45,
    ) -> None:
        target = np.asarray(target, dtype=np.float64)
        if target.ndim == 2:
            target = np.repeat(target[..., None], 3, axis=2)
        self.size = int(size or target.shape[0])
        self.target = np.clip(resize_target(target, self.size), 0.0, 1.0)
        self.max_threads = int(max_threads)
        self.rng = np.random.default_rng(seed)
        self.fixed_candidates = candidates
        self.verbose = verbose
        self.q = float(q)
        self.jitters = int(jitters)
        self.prior = prior
        self.prior_ratio = float(prior_ratio)

        self.scales = self._make_scales(self.size)
        self.counts = self._make_counts(self.max_threads, len(self.scales))

        self.threads: list[Thread] = []
        self.masks: list[np.ndarray] = []
        self.colors = np.zeros((0, 3), dtype=np.float64)
        self.history: list[dict] = []
        self.prev_s: int | None = None
        self.elapsed = 0.0

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _make_scales(size: int) -> list[int]:
        if size >= 160:
            raw = [max(24, size // 4), max(48, size // 2), size]
        elif size >= 80:
            raw = [max(20, size // 3), max(40, size // 2), size]
        else:
            raw = [max(16, size // 2), size]
        out: list[int] = []
        for s in raw:
            s = int(min(size, max(16, s)))
            if not out or s > out[-1]:
                out.append(s)
        if out[-1] != size:
            out.append(size)
        return out

    @staticmethod
    def _make_counts(k: int, levels: int) -> list[int]:
        if levels >= 3:
            raw = [max(6, int(0.40 * k)), max(10, int(0.70 * k)), k]
        elif levels == 2:
            raw = [max(6, int(0.55 * k)), k]
        else:
            raw = [k]
        raw = raw[-levels:]
        for i in range(1, len(raw)):
            raw[i] = max(raw[i], raw[i - 1])
        return [min(k, max(4, v)) for v in raw]

    def _n_samples(self, scale: int) -> int:
        return int(np.clip(1.7 * scale, 192, 768))

    def _n_candidates(self, scale: int) -> int:
        if self.fixed_candidates:
            return int(self.fixed_candidates)
        return int(np.clip(round(500.0 * (128.0 / scale) ** 0.45), 140, 1200))

    # ------------------------------------------------------------------- fit
    def fit(self) -> list[Thread]:
        t0 = time.time()
        for level, scale in enumerate(self.scales):
            target_s = resize_target(self.target, scale)
            shape = (scale, scale)

            if self.prev_s is not None and scale != self.prev_s:
                factor = scale / float(self.prev_s)
                self.threads = [th.scaled(factor) for th in self.threads]
                self.masks = [
                    thread_mask(th, shape, self._n_samples(scale), self.q)
                    for th in self.threads
                ]

            if self.threads:
                self.colors = self._solve_colors(self.masks, target_s)
                self._apply_colors()
                self._prune()
                residual = target_s - render_masks(self.masks, self.colors)
            else:
                residual = target_s.copy()

            n_add = max(0, self.counts[level] - len(self.threads))
            for _ in range(n_add):
                th, mask, proj = self._best_candidate(
                    residual, shape, self._n_candidates(scale), scale
                )
                color = np.clip(proj, 0.0, 2.0)
                th.color = color
                self.threads.append(th)
                self.masks.append(mask)
                self.colors = np.vstack([self.colors, color.reshape(1, 3)])
                residual = residual - mask[..., None] * color

            passes = 2 if level == len(self.scales) - 1 else 1
            self._refine(target_s, shape, passes, scale)

            self.colors = self._solve_colors(self.masks, target_s)
            self._apply_colors()
            self._prune()
            residual = target_s - render_masks(self.masks, self.colors)
            loss = mse(residual, 0.0)
            entry = {
                "scale": scale,
                "threads": len(self.threads),
                "mse": loss,
                "psnr": psnr(loss),
            }
            self.history.append(entry)
            if self.verbose:
                print(
                    f"  nivel {scale:>3}px | hilos {len(self.threads):>3} "
                    f"| MSE {loss:.5f} | PSNR {entry['psnr']:5.2f} dB"
                )
            self.prev_s = scale

        self.elapsed = time.time() - t0
        return self.threads

    # -------------------------------------------------------------- internals
    def _best_candidate(
        self,
        residual: np.ndarray,
        shape: tuple[int, int],
        n_candidates: int,
        scale: int,
    ) -> tuple[Thread, np.ndarray, np.ndarray]:
        best_gain = -1.0
        best: tuple[Thread, np.ndarray, np.ndarray] | None = None
        n_samples = self._n_samples(scale)
        cdf = residual_cdf(residual)

        for _ in range(n_candidates):
            if self.prior is not None and self.rng.random() < self.prior_ratio:
                th = sample_prior_thread(self.prior, self.rng, shape, self.size)
            else:
                th = random_thread(self.rng, shape, self.size, cdf=cdf)
            mask = thread_mask(th, shape, n_samples, self.q)
            denom = float(np.dot(mask.ravel(), mask.ravel())) + 1e-12
            proj = np.einsum("hw,hwc->c", mask, residual) / denom
            np.clip(proj, 0.0, None, out=proj)
            gain = float(np.dot(proj, proj) * denom)
            if gain > best_gain:
                best_gain = gain
                best = (th, mask, proj)

        if best is None:
            raise RuntimeError("no se pudo muestrear ningun candidato")
        return best

    def _solve_colors(self, masks: list[np.ndarray], target: np.ndarray) -> np.ndarray:
        """Mezcla no negativa por actualizaciones multiplicativas (Lee-Seung)."""
        k = len(masks)
        if k == 0:
            return np.zeros((0, 3), dtype=np.float64)
        M = np.stack([m.ravel() for m in masks], axis=0).astype(np.float64)
        T = target.reshape(-1, 3)
        G = M @ M.T
        G += 1e-6 * np.eye(k)
        B = M @ T
        C = np.full((k, 3), 0.25, dtype=np.float64)
        for _ in range(160):
            C *= B / (G @ C + 1e-9)
            np.clip(C, 0.0, 4.0, out=C)
        return C

    def _apply_colors(self) -> None:
        for i, th in enumerate(self.threads):
            th.color = self.colors[i].copy()

    def _prune(self) -> None:
        if not self.threads:
            return
        strength = self.colors.max(axis=1)
        keep = np.where(strength > 0.012)[0]
        if keep.size < 4:
            keep = np.argsort(strength)[-min(4, strength.size) :]
            keep = np.sort(keep)
        if keep.size == len(self.threads):
            return
        self.threads = [self.threads[i] for i in keep]
        self.masks = [self.masks[i] for i in keep]
        self.colors = self.colors[keep]

    def _refine(
        self,
        target: np.ndarray,
        shape: tuple[int, int],
        passes: int,
        scale: int,
    ) -> None:
        n_samples = self._n_samples(scale)
        for _ in range(passes):
            residual = target - render_masks(self.masks, self.colors)
            improved = 0
            for k in range(len(self.threads)):
                color = self.colors[k]
                base_loss = float(np.mean(residual * residual))
                best_loss = base_loss
                best_mask: np.ndarray | None = None
                best_thread: Thread | None = None

                for _ in range(self.jitters):
                    cand = jitter_thread(self.threads[k], self.rng, shape)
                    mask = thread_mask(cand, shape, n_samples, self.q)
                    trial = (
                        residual
                        + self.masks[k][..., None] * color
                        - mask[..., None] * color
                    )
                    loss = float(np.mean(trial * trial))
                    if loss < best_loss - 1e-10:
                        best_loss = loss
                        best_mask = mask
                        best_thread = cand

                if best_thread is not None and best_mask is not None:
                    residual = (
                        residual
                        + self.masks[k][..., None] * color
                        - best_mask[..., None] * color
                    )
                    self.masks[k] = best_mask
                    self.threads[k] = best_thread
                    improved += 1
            if improved == 0:
                break

    # ------------------------------------------------------------------ state
    def save(self, path: str) -> None:
        params = (
            np.stack([th.to_row() for th in self.threads], axis=0)
            if self.threads
            else np.zeros((0, 11))
        )
        colors = (
            np.stack([th.color for th in self.threads], axis=0)
            if self.threads
            else np.zeros((0, 3))
        )
        loss = self.history[-1]["mse"] if self.history else float("nan")
        np.savez(
            path,
            params=params,
            colors=colors,
            size=np.int64(self.size),
            q=np.float64(self.q),
            mse=np.float64(loss),
            psnr=np.float64(psnr(loss)),
        )


def load_state(path: str) -> tuple[list[Thread], int, float, dict]:
    z = np.load(path, allow_pickle=False)
    params = np.asarray(z["params"], dtype=np.float64)
    if params.ndim == 2 and params.shape[1] == 11:
        extra = np.tile(np.array([[0.0, 1.0]]), (params.shape[0], 1))
        params = np.concatenate([params, extra], axis=1)
    colors = np.asarray(z["colors"], dtype=np.float64)
    size = int(z["size"])
    q = float(z["q"]) if "q" in z else 0.95
    threads = [
        Thread.from_row(params[i], colors[i]) for i in range(params.shape[0])
    ]
    meta = {
        "mse": float(z["mse"]) if "mse" in z else float("nan"),
        "psnr": float(z["psnr"]) if "psnr" in z else float("nan"),
    }
    return threads, size, q, meta
