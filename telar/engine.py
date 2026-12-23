"""TELAR - motor de sintesis de imagenes por estelas de luz.

Una imagen se construye como la exposicion acumulada de hilos luminosos.
Cada hilo recorre una curva de Lissajous amortiguada y deposita luz con un
pincel gaussiano. El resultado es una suma lineal de mascaras por color.

No hay ruido, denoisers, discriminadores ni tokens: solo un simulador
fisico y optimizacion directa de sus parametros.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageFilter

# Banco de frecuencias. Los enteros cierran la curva; las fracciones dejan
# trayectorias abiertas que cubren mejor el plano.
FREQ_BANK = np.array(
    [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0],
    dtype=np.float64,
)
# Frecuencias bajas: con una ventana corta producen arcos simples (pinceladas)
# en vez de bucles que llenan un area.
STROKE_BANK = np.array([1.0, 1.5, 2.0, 2.5], dtype=np.float64)


@dataclass
class Thread:
    """Un hilo de luz: geometria + color."""

    cx: float
    cy: float
    ax: float
    ay: float
    fx: float
    fy: float
    px: float
    py: float
    theta: float
    damp: float
    sigma: float
    t0: float = 0.0
    t1: float = 1.0
    color: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))

    def copy(self) -> "Thread":
        return replace(self, color=self.color.copy())

    def scaled(self, factor: float) -> "Thread":
        """Escala la geometria al cambiar de nivel de la piramide."""
        return Thread(
            cx=self.cx * factor,
            cy=self.cy * factor,
            ax=self.ax * factor,
            ay=self.ay * factor,
            fx=self.fx,
            fy=self.fy,
            px=self.px,
            py=self.py,
            theta=self.theta,
            damp=self.damp,
            sigma=max(self.sigma * factor, 0.3),
            t0=self.t0,
            t1=self.t1,
            color=self.color.copy(),
        )

    def to_row(self) -> np.ndarray:
        return np.array(
            [
                self.cx,
                self.cy,
                self.ax,
                self.ay,
                self.fx,
                self.fy,
                self.px,
                self.py,
                self.theta,
                self.damp,
                self.sigma,
                self.t0,
                self.t1,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_row(cls, row: np.ndarray, color: np.ndarray) -> "Thread":
        vals = [float(v) for v in np.asarray(row).ravel()]
        return cls(*vals, color=np.asarray(color, dtype=np.float64).copy())


def trajectory(th: Thread, n_samples: int = 384) -> tuple[np.ndarray, np.ndarray]:
    """Puntos (x, y) del arco de Lissajous amortiguado del hilo.

    t0 y t1 recortan la curva: un hilo puede ser una linea global o una
    pincelada local. Esa ventana es lo que permite seguir detalles.
    """
    t = np.linspace(th.t0, th.t1, int(n_samples), dtype=np.float64)
    env = np.exp(-th.damp * t)
    x = th.ax * np.sin(2.0 * np.pi * th.fx * t + th.px) * env
    y = th.ay * np.sin(2.0 * np.pi * th.fy * t + th.py) * env
    ct, st = np.cos(th.theta), np.sin(th.theta)
    xs = th.cx + x * ct - y * st
    ys = th.cy + x * st + y * ct
    return xs, ys


def splat(
    shape: tuple[int, int],
    xs: np.ndarray,
    ys: np.ndarray,
    sigma: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Deposita puntos con un pincel gaussiano sobre un lienzo HxW."""
    H, W = int(shape[0]), int(shape[1])
    xs = np.asarray(xs, dtype=np.float64).ravel()
    ys = np.asarray(ys, dtype=np.float64).ravel()
    if weights is None:
        weights = np.ones_like(xs)
    else:
        weights = np.asarray(weights, dtype=np.float64).ravel()

    sigma = max(float(sigma), 0.25)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offs = np.arange(-radius, radius + 1, dtype=np.int64)
    dx, dy = np.meshgrid(offs, offs)
    dx = dx.ravel()
    dy = dy.ravel()

    bx = np.rint(xs).astype(np.int64)
    by = np.rint(ys).astype(np.int64)
    px = bx[:, None] + dx[None, :]
    py = by[:, None] + dy[None, :]

    d2 = (px - xs[:, None]) ** 2 + (py - ys[:, None]) ** 2
    w = np.exp(-0.5 * d2 / (sigma * sigma)) * weights[:, None]

    valid = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    idx = (py * W + px)[valid]
    canvas = np.bincount(idx, weights=w[valid], minlength=H * W)
    return canvas.reshape(H, W).astype(np.float64)


def normalize_mask(m: np.ndarray, q: float = 0.95) -> np.ndarray:
    """Normaliza la mascara y aplana los puntos de retorno.

    La exposicion fisica acumula mas luz donde la curva se frena. Normalizar
    por el maximo dejaria el resto de la estela casi invisible; normalizar por
    un cuantil alto y recortar produce un trazo mas parejo, como una pelicula
    que satura.
    """
    flat = m.ravel()
    if q >= 0.999:
        scale = float(flat.max())
    else:
        sub = flat[::7]
        pos = sub[sub > 0.0]
        if pos.size:
            k = min(pos.size - 1, max(0, int(q * (pos.size - 1))))
            scale = float(np.partition(pos, k)[k])
        else:
            scale = float(flat.max())
    if scale <= 0.0:
        return m.astype(np.float32)
    return np.clip(m / scale, 0.0, 1.0).astype(np.float32)


def thread_mask(th: Thread, shape: tuple[int, int], n_samples: int = 384, q: float = 0.95) -> np.ndarray:
    xs, ys = trajectory(th, n_samples)
    m = splat(shape, xs, ys, th.sigma)
    return normalize_mask(m, q=q)


def render(threads: list[Thread], shape: tuple[int, int], n_samples: int = 384, q: float = 0.95) -> np.ndarray:
    """Renderiza una lista de hilos (H, W, 3) en [0, ~N]."""
    H, W = int(shape[0]), int(shape[1])
    out = np.zeros((H, W, 3), dtype=np.float64)
    for th in threads:
        m = thread_mask(th, shape, n_samples=n_samples, q=q)
        out += m[..., None] * np.asarray(th.color, dtype=np.float64)
    return out


def render_masks(masks: list[np.ndarray], colors: np.ndarray | list[np.ndarray]) -> np.ndarray:
    """Suma lineal de mascaras ya calculadas: la operacion base del modelo."""
    if not masks:
        raise ValueError("render_masks necesita al menos una mascara")
    M = np.stack(masks, axis=0).astype(np.float64)
    C = np.asarray(colors, dtype=np.float64).reshape(len(masks), 3)
    return np.einsum("khw,kc->hwc", M, C)


def residual_cdf(residual: np.ndarray) -> np.ndarray:
    """Distribucion acumulada para atraer pinceladas hacia el error."""
    energy = np.clip(np.asarray(residual, dtype=np.float64), 0.0, None).sum(axis=2)
    flat = np.sqrt(energy.ravel()) + 1e-12
    cdf = np.cumsum(flat)
    cdf /= cdf[-1]
    return cdf


def random_thread(
    rng: np.random.Generator,
    shape: tuple[int, int],
    final_size: int = 256,
    cdf: np.ndarray | None = None,
) -> Thread:
    """Muestrea un hilo nuevo para la busqueda por resonancia.

    Tres escalas con lenguajes distintos:
    - local: frecuencia baja y ventana corta -> pincelada que sigue un borde.
    - media: arco mas largo -> estructura.
    - global: curva completa -> composicion.

    Los hilos locales y medios se colocan sobre el residuo y luego se
    recentran por el centroide real de la trayectoria: en un arco corto el
    centro de oscilacion no coincide con el centro visible del trazo.
    """
    H, W = int(shape[0]), int(shape[1])
    mode = rng.random()
    if mode < 0.46:
        amp_lo, amp_hi = 0.035, 0.17
        freq_bank = STROKE_BANK[:3]
        guided = True
        window = float(rng.uniform(0.06, 0.24)) if rng.random() < 0.85 else float(rng.uniform(0.3, 0.5))
        sigma_final = 0.45 + 0.95 * float(rng.random() ** 1.4)
        center_lo, center_hi = 0.12, 0.88
    elif mode < 0.82:
        amp_lo, amp_hi = 0.10, 0.34
        freq_bank = STROKE_BANK
        guided = True
        window = float(rng.uniform(0.12, 0.38)) if rng.random() < 0.82 else float(rng.uniform(0.45, 0.7))
        sigma_final = 0.60 + 1.20 * float(rng.random() ** 1.4)
        center_lo, center_hi = 0.20, 0.80
    else:
        amp_lo, amp_hi = 0.28, 0.58
        freq_bank = FREQ_BANK
        guided = False
        window = 1.0 if rng.random() < 0.72 else float(rng.uniform(0.55, 1.0))
        sigma_final = 0.80 + 1.40 * float(rng.random() ** 1.4)
        center_lo, center_hi = 0.28, 0.72

    if cdf is not None and guided:
        idx = int(np.searchsorted(cdf, float(rng.random())))
        ty, tx = divmod(idx, W)
        tx = float(np.clip(tx + rng.normal(0.0, 0.020 * W), 0.0, W))
        ty = float(np.clip(ty + rng.normal(0.0, 0.020 * H), 0.0, H))
    else:
        tx = float(rng.uniform(center_lo, center_hi) * W)
        ty = float(rng.uniform(center_lo, center_hi) * H)

    if window >= 0.999:
        t0, t1 = 0.0, 1.0
    else:
        t0 = float(rng.uniform(0.0, 1.0 - window))
        t1 = t0 + window

    sigma = max(0.3, sigma_final * min(H, W) / float(final_size))
    damp = float(rng.uniform(0.3, 2.2)) if rng.random() < 0.30 else 0.0
    th = Thread(
        cx=0.0,
        cy=0.0,
        ax=float(rng.uniform(amp_lo, amp_hi) * W),
        ay=float(rng.uniform(amp_lo, amp_hi) * H),
        fx=float(rng.choice(freq_bank)),
        fy=float(rng.choice(freq_bank)),
        px=float(rng.uniform(0.0, 2.0 * np.pi)),
        py=float(rng.uniform(0.0, 2.0 * np.pi)),
        theta=float(rng.uniform(0.0, np.pi)),
        damp=damp,
        sigma=sigma,
        t0=t0,
        t1=t1,
    )

    xs, ys = trajectory(th, 48)
    th.cx = float(np.clip(tx - float(xs.mean()), -0.10 * W, 1.10 * W))
    th.cy = float(np.clip(ty - float(ys.mean()), -0.10 * H, 1.10 * H))
    return th


def sample_prior_thread(
    prior: list[Thread],
    rng: np.random.Generator,
    shape: tuple[int, int],
    final_size: int,
) -> Thread:
    """Candidato sacado del vocabulario aprendido, con jitter local."""
    base = prior[int(rng.integers(len(prior)))]
    factor = min(shape) / float(final_size)
    th = base.scaled(factor)
    th = jitter_thread(th, rng, shape)
    th.px += float(rng.normal(0.0, 0.25))
    th.py += float(rng.normal(0.0, 0.25))
    th.color = np.ones(3, dtype=np.float64)
    return th


def neighbor_freq(freq: float, rng: np.random.Generator, steps: int = 1) -> float:
    idx = int(np.argmin(np.abs(FREQ_BANK - freq)))
    direction = -1 if rng.random() < 0.5 else 1
    idx = int(np.clip(idx + direction * steps, 0, len(FREQ_BANK) - 1))
    return float(FREQ_BANK[idx])


def jitter_thread(th: Thread, rng: np.random.Generator, shape: tuple[int, int]) -> Thread:
    """Perturbacion local de un hilo para el pulido por coordenadas."""
    H, W = int(shape[0]), int(shape[1])
    t = th.copy()
    n_changes = int(rng.integers(2, 5))
    changes = rng.choice(7, size=n_changes, replace=False)
    for ch in changes:
        if ch == 0:
            t.px += float(rng.normal(0.0, 0.18))
            t.py += float(rng.normal(0.0, 0.18))
        elif ch == 1:
            t.ax *= float(rng.uniform(0.93, 1.07))
            t.ay *= float(rng.uniform(0.93, 1.07))
        elif ch == 2:
            t.theta += float(rng.normal(0.0, 0.06))
        elif ch == 3:
            t.cx += float(rng.normal(0.0, 0.012 * W))
            t.cy += float(rng.normal(0.0, 0.012 * H))
        elif ch == 4:
            t.sigma *= float(rng.uniform(0.88, 1.14))
        elif ch == 5:
            if rng.random() < 0.5:
                t.fx = neighbor_freq(t.fx, rng)
            else:
                t.fy = neighbor_freq(t.fy, rng)
            t.damp = float(np.clip(t.damp + rng.normal(0.0, 0.15), 0.0, 3.0))
        else:
            if rng.random() < 0.5:
                span = t.t1 - t.t0
                shift = float(rng.normal(0.0, 0.05))
                t.t0 = float(np.clip(t.t0 + shift, 0.0, 1.0 - span))
                t.t1 = t.t0 + span
            else:
                t.t1 = float(
                    np.clip(
                        t.t1 + rng.normal(0.0, 0.06),
                        t.t0 + 0.05,
                        1.0,
                    )
                )

    t.cx = float(np.clip(t.cx, -0.10 * W, 1.10 * W))
    t.cy = float(np.clip(t.cy, -0.10 * H, 1.10 * H))
    t.ax = float(np.clip(t.ax, 0.01 * W, 0.75 * W))
    t.ay = float(np.clip(t.ay, 0.01 * H, 0.75 * H))
    t.sigma = float(np.clip(t.sigma, 0.25, 6.0))
    t.damp = float(np.clip(t.damp, 0.0, 3.0))
    t.px %= 2.0 * np.pi
    t.py %= 2.0 * np.pi
    t.theta %= np.pi
    return t


def mse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(d * d))


def psnr(loss: float) -> float:
    return float("inf") if loss <= 0.0 else float(10.0 * np.log10(1.0 / loss))


def bloom(img: np.ndarray, amount: float = 0.2, radius: int = 2) -> np.ndarray:
    """Resplandor opcional para la salida final."""
    arr = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    blurred = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius))
    b = np.asarray(blurred, dtype=np.float32) / 255.0
    return np.clip(np.asarray(img, dtype=np.float32) + amount * b, 0.0, 1.0)


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_png(img: np.ndarray, path: str) -> None:
    Image.fromarray(to_uint8(img)).save(path)
