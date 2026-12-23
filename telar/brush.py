"""Pinceladas de luz: curvas de Bezier cubicas como segunda primitiva TELAR.

Cada pincelada son 4 puntos de control, un ancho gaussiano y un color. El
motor de ajuste es el mismo espiritu que con los hilos de Lissajous:
piramide + resonancia codiciosa + mezcla no negativa + pulido por coordenadas,
pero ahora la geometria es una curva abierta que puede seguir bordes, arcos y
rectas sin dejar bucles.

La tecnica de curvas de Bezier y el k-means del vocabulario son existentes;
el paradigma (pintar con exposicion de luz y ajustar por resonancia) es propio.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image

from .engine import mse, normalize_mask, psnr, residual_cdf, splat


@dataclass
class Stroke:
    p0x: float
    p0y: float
    p1x: float
    p1y: float
    p2x: float
    p2y: float
    p3x: float
    p3y: float
    sigma: float
    color: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))

    def copy(self) -> "Stroke":
        return replace(self, color=self.color.copy())

    def scaled(self, factor: float) -> "Stroke":
        return Stroke(
            self.p0x * factor,
            self.p0y * factor,
            self.p1x * factor,
            self.p1y * factor,
            self.p2x * factor,
            self.p2y * factor,
            self.p3x * factor,
            self.p3y * factor,
            max(self.sigma * factor, 0.35),
            self.color.copy(),
        )

    def to_row(self) -> np.ndarray:
        return np.array(
            [
                self.p0x,
                self.p0y,
                self.p1x,
                self.p1y,
                self.p2x,
                self.p2y,
                self.p3x,
                self.p3y,
                self.sigma,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_row(cls, row: np.ndarray, color: np.ndarray) -> "Stroke":
        vals = [float(v) for v in np.asarray(row).ravel()]
        return cls(*vals, color=np.asarray(color, dtype=np.float64).copy())

    def centroid(self) -> tuple[float, float]:
        return (
            0.125 * (self.p0x + 3.0 * self.p1x + 3.0 * self.p2x + self.p3x),
            0.125 * (self.p0y + 3.0 * self.p1y + 3.0 * self.p2y + self.p3y),
        )

    def length(self) -> float:
        pts = np.array(
            [
                [self.p0x, self.p0y],
                [self.p1x, self.p1y],
                [self.p2x, self.p2y],
                [self.p3x, self.p3y],
            ]
        )
        poly = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        return float(poly)


def stroke_trajectory(stroke: Stroke, n_samples: int = 256) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, int(n_samples), dtype=np.float64)
    mt = 1.0 - t
    x = (
        mt**3 * stroke.p0x
        + 3.0 * mt**2 * t * stroke.p1x
        + 3.0 * mt * t**2 * stroke.p2x
        + t**3 * stroke.p3x
    )
    y = (
        mt**3 * stroke.p0y
        + 3.0 * mt**2 * t * stroke.p1y
        + 3.0 * mt * t**2 * stroke.p2y
        + t**3 * stroke.p3y
    )
    return x, y


def stroke_mask(stroke: Stroke, shape: tuple[int, int], n_samples: int = 256, q: float = 1.0) -> np.ndarray:
    xs, ys = stroke_trajectory(stroke, n_samples)
    m = splat(shape, xs, ys, stroke.sigma)
    return normalize_mask(m, q=q)


def render_strokes(strokes: list[Stroke], shape: tuple[int, int], n_samples: int = 256, q: float = 1.0) -> np.ndarray:
    H, W = int(shape[0]), int(shape[1])
    out = np.zeros((H, W, 3), dtype=np.float64)
    for st in strokes:
        out += stroke_mask(st, (H, W), n_samples=n_samples, q=q)[..., None] * np.asarray(
            st.color, dtype=np.float64
        )
    return out


def render_stroke_masks(masks: list[np.ndarray], colors: np.ndarray) -> np.ndarray:
    M = np.stack(masks, axis=0).astype(np.float64)
    C = np.asarray(colors, dtype=np.float64).reshape(len(masks), 3)
    return np.einsum("khw,kc->hwc", M, C)


def gradient_maps(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Magnitud de borde y angulo tangente (para pinceladas que siguen contornos)."""
    rgb = np.asarray(target, dtype=np.float64)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gy, gx = np.gradient(lum)
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx) + 0.5 * np.pi
    return mag, angle


def edge_cdf(mag: np.ndarray) -> np.ndarray:
    flat = np.sqrt(np.clip(mag, 0.0, None).ravel()) + 1e-12
    cdf = np.cumsum(flat)
    cdf /= cdf[-1]
    return cdf


def random_stroke(
    rng: np.random.Generator,
    shape: tuple[int, int],
    final_size: int,
    cdf: np.ndarray | None = None,
    e_cdf: np.ndarray | None = None,
    e_angle: np.ndarray | None = None,
) -> Stroke:
    H, W = int(shape[0]), int(shape[1])
    size = min(H, W)
    mode = rng.random()

    if mode < 0.55:
        frac_lo, frac_hi = 0.10, 0.38
        sigma_final = 0.55 + 1.10 * float(rng.random() ** 1.4)
        bend_span = 0.30
    elif mode < 0.86:
        frac_lo, frac_hi = 0.28, 0.70
        sigma_final = 0.80 + 1.30 * float(rng.random() ** 1.4)
        bend_span = 0.22
    else:
        frac_lo, frac_hi = 0.55, 1.00
        sigma_final = 1.30 + 1.90 * float(rng.random() ** 1.2)
        bend_span = 0.14

    sigma = max(0.35, sigma_final * size / float(final_size))
    length = float(rng.uniform(frac_lo, frac_hi)) * size

    guided = cdf is not None and not (mode >= 0.86 and rng.random() < 0.45)
    use_edge = guided and e_cdf is not None and e_angle is not None and rng.random() < 0.42

    if use_edge:
        idx = int(np.searchsorted(e_cdf, float(rng.random())))
        cy, cx = divmod(idx, W)
        cx = float(np.clip(cx + rng.normal(0.0, 0.012 * W), 0.0, W))
        cy = float(np.clip(cy + rng.normal(0.0, 0.012 * H), 0.0, H))
        angle = float(e_angle[int(np.clip(cy, 0, H - 1)), int(np.clip(cx, 0, W - 1))]) + float(
            rng.normal(0.0, 0.32)
        )
    elif guided:
        idx = int(np.searchsorted(cdf, float(rng.random())))
        cy, cx = divmod(idx, W)
        cx = float(np.clip(cx + rng.normal(0.0, 0.018 * W), 0.0, W))
        cy = float(np.clip(cy + rng.normal(0.0, 0.018 * H), 0.0, H))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
    else:
        cx = float(rng.uniform(0.12, 0.88) * W)
        cy = float(rng.uniform(0.12, 0.88) * H)
        angle = float(rng.uniform(0.0, 2.0 * np.pi))

    dirx, diry = np.cos(angle), np.sin(angle)
    perpx, perpy = -diry, dirx
    half = 0.5 * length
    bend = float(rng.uniform(-bend_span, bend_span)) * length
    bend2 = bend * float(rng.uniform(0.55, 1.35)) + float(rng.normal(0.0, 0.06 * length))

    p0x, p0y = cx - dirx * half, cy - diry * half
    p3x, p3y = cx + dirx * half, cy + diry * half
    p1x = cx - dirx * half * 0.35 + perpx * bend
    p1y = cy - diry * half * 0.35 + perpy * bend
    p2x = cx + dirx * half * 0.35 + perpx * bend2
    p2y = cy + diry * half * 0.35 + perpy * bend2

    return Stroke(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, sigma)


def jitter_stroke(st: Stroke, rng: np.random.Generator, shape: tuple[int, int]) -> Stroke:
    H, W = int(shape[0]), int(shape[1])
    size = min(H, W)
    s = st.copy()
    pts = [[s.p0x, s.p0y], [s.p1x, s.p1y], [s.p2x, s.p2y], [s.p3x, s.p3y]]
    n_changes = int(rng.integers(1, 4))
    changes = rng.choice(6, size=n_changes, replace=False)
    for ch in changes:
        if ch < 4:
            pts[ch][0] += float(rng.normal(0.0, 0.014 * size))
            pts[ch][1] += float(rng.normal(0.0, 0.014 * size))
        elif ch == 4:
            s.sigma *= float(rng.uniform(0.86, 1.14))
        else:
            dx = float(rng.normal(0.0, 0.008 * size))
            dy = float(rng.normal(0.0, 0.008 * size))
            for p in pts:
                p[0] += dx
                p[1] += dy
    lo = -0.20 * size
    hi = 1.20 * size
    for p in pts:
        p[0] = float(np.clip(p[0], lo, hi))
        p[1] = float(np.clip(p[1], lo, hi))
    s.p0x, s.p0y = pts[0]
    s.p1x, s.p1y = pts[1]
    s.p2x, s.p2y = pts[2]
    s.p3x, s.p3y = pts[3]
    s.sigma = float(np.clip(s.sigma, 0.30, 8.0))
    return s


def sample_prior_stroke(
    prior: list[Stroke],
    rng: np.random.Generator,
    shape: tuple[int, int],
    final_size: int,
) -> Stroke:
    base = prior[int(rng.integers(len(prior)))]
    factor = min(shape) / float(final_size)
    st = base.scaled(factor)
    st = jitter_stroke(st, rng, shape)
    st.color = np.ones(3, dtype=np.float64)
    return st


def solve_colors(masks: list[np.ndarray], target: np.ndarray) -> np.ndarray:
    k = len(masks)
    if k == 0:
        return np.zeros((0, 3), dtype=np.float64)
    M = np.stack([m.ravel() for m in masks], axis=0).astype(np.float64)
    T = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    G = M @ M.T + 1e-6 * np.eye(k)
    B = M @ T
    C = np.full((k, 3), 0.25, dtype=np.float64)
    for _ in range(160):
        C *= B / (G @ C + 1e-9)
        np.clip(C, 0.0, 4.0, out=C)
    return C


def resize_target(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return np.asarray(img, dtype=np.float64)
    arr = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(arr).resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float64) / 255.0


class BrushSculptor:
    """Ajusta pinceladas de luz a un objetivo por resonancia + coordenadas."""

    def __init__(
        self,
        target: np.ndarray,
        size: int | None = None,
        max_threads: int = 64,
        seed: int = 0,
        candidates: int | None = None,
        verbose: bool = True,
        jitters: int = 6,
        prior: list[Stroke] | None = None,
        prior_ratio: float = 0.40,
        q: float = 1.0,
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
        self.jitters = int(jitters)
        self.prior = prior
        self.prior_ratio = float(prior_ratio)
        self.q = float(q)

        self.scales = self._make_scales(self.size)
        self.counts = self._make_counts(self.max_threads, len(self.scales))

        self.strokes: list[Stroke] = []
        self.masks: list[np.ndarray] = []
        self.colors = np.zeros((0, 3), dtype=np.float64)
        self.history: list[dict] = []
        self.prev_s: int | None = None
        self.elapsed = 0.0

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
            raw = [max(4, int(0.30 * k)), max(8, int(0.62 * k)), k]
        elif levels == 2:
            raw = [max(4, int(0.55 * k)), k]
        else:
            raw = [k]
        for i in range(1, len(raw)):
            raw[i] = max(raw[i], raw[i - 1])
        return [min(k, max(3, v)) for v in raw]

    def _n_samples(self, scale: int) -> int:
        return int(np.clip(1.8 * scale, 160, 512))

    def _n_candidates(self, scale: int) -> int:
        if self.fixed_candidates:
            return int(self.fixed_candidates)
        return int(np.clip(round(430.0 * (128.0 / scale) ** 0.45), 130, 1000))

    def fit(self) -> list[Stroke]:
        import time

        t0 = time.time()
        for level, scale in enumerate(self.scales):
            target_s = resize_target(self.target, scale)
            shape = (scale, scale)
            mag, angle = gradient_maps(target_s)
            e_cdf = edge_cdf(mag)

            if self.prev_s is not None and scale != self.prev_s:
                factor = scale / float(self.prev_s)
                self.strokes = [st.scaled(factor) for st in self.strokes]
                self.masks = [
                    stroke_mask(st, shape, self._n_samples(scale), self.q)
                    for st in self.strokes
                ]

            if self.strokes:
                self.colors = solve_colors(self.masks, target_s)
                self._apply_colors()
                self._prune()
                residual = target_s - render_stroke_masks(self.masks, self.colors)
            else:
                residual = target_s.copy()

            n_add = max(0, self.counts[level] - len(self.strokes))
            for _ in range(n_add):
                st, mask, proj = self._best_candidate(
                    residual, shape, self._n_candidates(scale), scale, e_cdf, angle
                )
                color = np.clip(proj, 0.0, 2.5)
                st.color = color
                self.strokes.append(st)
                self.masks.append(mask)
                self.colors = np.vstack([self.colors, color.reshape(1, 3)])
                residual = residual - mask[..., None] * color

            passes = 2 if level == len(self.scales) - 1 else 1
            self._refine(target_s, shape, passes, scale)

            self.colors = solve_colors(self.masks, target_s)
            self._apply_colors()
            self._prune()
            residual = target_s - render_stroke_masks(self.masks, self.colors)
            loss = mse(residual, 0.0)
            entry = {
                "scale": scale,
                "threads": len(self.strokes),
                "mse": loss,
                "psnr": psnr(loss),
            }
            self.history.append(entry)
            if self.verbose:
                print(
                    f"  nivel {scale:>3}px | pinceladas {len(self.strokes):>3} "
                    f"| MSE {loss:.5f} | PSNR {entry['psnr']:5.2f} dB"
                )
            self.prev_s = scale

        self.elapsed = time.time() - t0
        return self.strokes

    def _best_candidate(
        self,
        residual: np.ndarray,
        shape: tuple[int, int],
        n_candidates: int,
        scale: int,
        e_cdf: np.ndarray,
        e_angle: np.ndarray,
    ) -> tuple[Stroke, np.ndarray, np.ndarray]:
        best_gain = -1.0
        best: tuple[Stroke, np.ndarray, np.ndarray] | None = None
        n_samples = self._n_samples(scale)
        cdf = residual_cdf(residual)

        for _ in range(n_candidates):
            if self.prior is not None and self.rng.random() < self.prior_ratio:
                st = sample_prior_stroke(self.prior, self.rng, shape, self.size)
            else:
                st = random_stroke(self.rng, shape, self.size, cdf=cdf, e_cdf=e_cdf, e_angle=e_angle)
            mask = stroke_mask(st, shape, n_samples, self.q)
            denom = float(np.dot(mask.ravel(), mask.ravel())) + 1e-12
            proj = np.einsum("hw,hwc->c", mask, residual) / denom
            np.clip(proj, 0.0, None, out=proj)
            gain = float(np.dot(proj, proj) * denom)
            if gain > best_gain:
                best_gain = gain
                best = (st, mask, proj)

        if best is None:
            raise RuntimeError("no se pudo muestrear ninguna pincelada")
        return best

    def _apply_colors(self) -> None:
        for i, st in enumerate(self.strokes):
            st.color = self.colors[i].copy()

    def _prune(self) -> None:
        if not self.strokes:
            return
        strength = self.colors.max(axis=1)
        keep = np.where(strength > 0.012)[0]
        if keep.size < 3:
            keep = np.argsort(strength)[-min(3, strength.size) :]
            keep = np.sort(keep)
        if keep.size == len(self.strokes):
            return
        self.strokes = [self.strokes[i] for i in keep]
        self.masks = [self.masks[i] for i in keep]
        self.colors = self.colors[keep]

    def _refine(self, target: np.ndarray, shape: tuple[int, int], passes: int, scale: int) -> None:
        n_samples = self._n_samples(scale)
        for _ in range(passes):
            residual = target - render_stroke_masks(self.masks, self.colors)
            improved = 0
            for k in range(len(self.strokes)):
                color = self.colors[k]
                base_loss = float(np.mean(residual * residual))
                best_loss = base_loss
                best_mask: np.ndarray | None = None
                best_stroke: Stroke | None = None
                for _ in range(self.jitters):
                    cand = jitter_stroke(self.strokes[k], self.rng, shape)
                    mask = stroke_mask(cand, shape, n_samples, self.q)
                    trial = residual + self.masks[k][..., None] * color - mask[..., None] * color
                    loss = float(np.mean(trial * trial))
                    if loss < best_loss - 1e-10:
                        best_loss = loss
                        best_mask = mask
                        best_stroke = cand
                if best_stroke is not None and best_mask is not None:
                    residual = (
                        residual
                        + self.masks[k][..., None] * color
                        - best_mask[..., None] * color
                    )
                    self.masks[k] = best_mask
                    self.strokes[k] = best_stroke
                    improved += 1
            if improved == 0:
                break

    def save(self, path: str) -> None:
        params = (
            np.stack([st.to_row() for st in self.strokes], axis=0)
            if self.strokes
            else np.zeros((0, 9))
        )
        colors = (
            np.stack([st.color for st in self.strokes], axis=0)
            if self.strokes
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


def load_strokes(path: str) -> tuple[list[Stroke], int, float, dict]:
    z = np.load(path, allow_pickle=False)
    params = np.asarray(z["params"], dtype=np.float64)
    colors = np.asarray(z["colors"], dtype=np.float64)
    size = int(z["size"])
    q = float(z["q"]) if "q" in z else 1.0
    strokes = [Stroke.from_row(params[i], colors[i]) for i in range(params.shape[0])]
    meta = {
        "mse": float(z["mse"]) if "mse" in z else float("nan"),
        "psnr": float(z["psnr"]) if "psnr" in z else float("nan"),
    }
    return strokes, size, q, meta
