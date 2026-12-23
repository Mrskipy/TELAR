"""Objetivos sinteticos para entrenar el telar.

Todo se genera con numpy: no hacen falta datasets ni descargas.
Cada objetivo es una imagen HxWx3 en [0, 1].
"""

from __future__ import annotations

import numpy as np

from .engine import splat


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size]
    u = (x + 0.5) / size
    v = (y + 0.5) / size
    return u, v


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t)[..., None]
    return a * (1.0 - t) + b * t


def target_galaxia(size: int = 256, seed: int = 0) -> np.ndarray:
    """Espiral de dos brazos con nucleo calido y estrellas."""
    u, v = _grid(size)
    x = (u - 0.5) * 2.0
    y = (v - 0.5) * 2.0
    r = np.sqrt(x * x + y * y) + 1e-9
    ang = np.arctan2(y, x)

    core = np.exp(-((r / 0.16) ** 2))
    arms = np.exp(-(((r - 0.50) / 0.30) ** 2)) * (
        0.5 + 0.5 * np.cos(2.0 * ang - 8.5 * r + 0.6)
    ) ** 2
    disk = np.exp(-((r / 0.80) ** 2)) * 0.35
    halo = np.exp(-((r / 1.20) ** 2)) * 0.10
    inten = np.clip(core * 1.25 + arms * 1.00 + disk + halo, 0.0, 1.6)

    warm = np.array([1.00, 0.80, 0.52])
    cool = np.array([0.40, 0.58, 1.00])
    mix = (core * 1.2) / (core * 1.2 + arms + 1e-9)
    rgb = mix[..., None] * warm + (1.0 - mix)[..., None] * cool
    rgb = rgb * inten[..., None]

    # Estrellas: puntos con brillo variable.
    rng = np.random.default_rng(seed)
    n_stars = max(120, int(0.006 * size * size))
    rad = np.sqrt(rng.uniform(0.0, 1.0, n_stars)) * 0.98
    tha = rng.uniform(0.0, 2.0 * np.pi, n_stars)
    sx = (0.5 + 0.5 * rad * np.cos(tha)) * size
    sy = (0.5 + 0.5 * rad * np.sin(tha)) * size
    bright = rng.uniform(0.25, 1.0, n_stars) ** 2.2
    star_sigma = max(0.55, 0.75 * size / 256.0)
    stars = splat((size, size), sx, sy, star_sigma, weights=bright)
    rgb = rgb + stars[..., None] * np.array([1.00, 0.93, 0.82]) * 0.9

    bg = np.array([0.008, 0.010, 0.025])
    return np.clip(rgb + bg, 0.0, 1.0).astype(np.float32)


def target_amanecer(size: int = 256, seed: int = 0) -> np.ndarray:
    """Sol bajo sobre un mar en calma."""
    u, v = _grid(size)
    horizon = 0.54

    top = np.array([0.03, 0.05, 0.16])
    mid = np.array([0.55, 0.20, 0.22])
    low = np.array([1.00, 0.62, 0.30])
    t = np.clip(v / horizon, 0.0, 1.0) ** 1.5
    sky = _lerp(top, mid, np.clip(t * 2.0, 0.0, 1.0))
    sky = _lerp(sky, low, np.clip((t - 0.45) / 0.55, 0.0, 1.0))

    # Nubes horizontales suaves.
    band = np.exp(-(((v - 0.30) / 0.075) ** 2)) * (
        0.5 + 0.5 * np.sin(u * 11.0 + 1.3)
    )
    band2 = np.exp(-(((v - 0.40) / 0.045) ** 2)) * (
        0.5 + 0.5 * np.sin(u * 17.0 + 4.0)
    )
    cloud = np.clip(band * 0.55 + band2 * 0.35, 0.0, 1.0)
    sky = sky * (1.0 - 0.28 * cloud[..., None]) + np.array([0.32, 0.16, 0.22]) * (
        0.28 * cloud[..., None]
    )

    # Sol y halo.
    sun_y = horizon - 0.055
    d = np.sqrt((u - 0.50) ** 2 + (v - sun_y) ** 2)
    disc = np.clip((0.075 - d) / 0.010, 0.0, 1.0)
    glow = np.exp(-((d / 0.22) ** 2))
    sun_col = np.array([1.00, 0.88, 0.62])
    sky = sky + glow[..., None] * sun_col * 0.55
    sky = sky * (1.0 - disc[..., None]) + sun_col * disc[..., None]

    # Mar.
    sea_t = np.clip((v - horizon) / (1.0 - horizon), 0.0, 1.0)
    sea = _lerp(
        np.array([0.22, 0.13, 0.16]), np.array([0.01, 0.02, 0.05]), sea_t
    )
    ripple = 0.5 + 0.5 * np.sin(v * 240.0 + np.sin(u * 18.0) * 2.0)
    reflection = (
        np.exp(-(((u - 0.50) / 0.060) ** 2))
        * np.exp(-sea_t / 0.35)
        * (0.45 + 0.55 * ripple)
    )
    sea = sea + reflection[..., None] * sun_col * 0.85

    img = np.where((v < horizon)[..., None], sky, sea)
    horizon_glow = np.exp(-(((v - horizon) / 0.012) ** 2))
    img = img + horizon_glow[..., None] * np.array([1.0, 0.55, 0.30]) * 0.35
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def target_esferas(size: int = 256, seed: int = 0) -> np.ndarray:
    """Tres esferas con luz dura, brillo especular y sombras."""
    u, v = _grid(size)
    d_bg = np.sqrt((u - 0.50) ** 2 + (v - 0.42) ** 2) / 0.85
    bg = _lerp(
        np.array([0.10, 0.12, 0.18]),
        np.array([0.01, 0.01, 0.03]),
        np.clip(d_bg, 0.0, 1.0) ** 1.4,
    )

    spheres = [
        (0.36, 0.60, 0.205, np.array([0.95, 0.32, 0.24])),
        (0.63, 0.53, 0.245, np.array([0.22, 0.55, 0.95])),
        (0.50, 0.735, 0.165, np.array([0.97, 0.78, 0.30])),
    ]

    img = bg.copy()
    for cx, cy, r, _ in spheres:
        scx, scy = cx + 0.035, cy + r * 0.92
        srx, sry = r * 1.15, r * 0.30
        sh = np.exp(-(((u - scx) / srx) ** 2 + ((v - scy) / sry) ** 2))
        img *= (1.0 - 0.55 * sh)[..., None]

    light = np.array([-0.50, -0.70, 0.60])
    light = light / np.linalg.norm(light)
    half = light + np.array([0.0, 0.0, 1.0])
    half = half / np.linalg.norm(half)

    for cx, cy, r, base in spheres:
        dx = u - cx
        dy = v - cy
        d = np.sqrt(dx * dx + dy * dy) / r
        inside = d < 1.0
        z = np.sqrt(np.clip(1.0 - d * d, 0.0, 1.0))
        nx = dx / r
        ny = dy / r
        nz = z
        diff = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0.0, 1.0)
        spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0.0, 1.0) ** 55
        rim = (1.0 - z) ** 2
        shade = 0.08 + 0.92 * diff
        col = (
            base[None, None, :] * shade[..., None]
            + spec[..., None] * 0.95
            + base[None, None, :] * rim[..., None] * 0.35
        )
        img = np.where(inside[..., None], col, img)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def target_ondas(size: int = 256, seed: int = 0) -> np.ndarray:
    """Interferencia cromatica de ondas planas."""
    u, v = _grid(size)
    a = np.sin(2.0 * np.pi * (1.6 * u + 1.1 * v) + 0.4)
    b = np.sin(2.0 * np.pi * (2.3 * u - 1.7 * v) + 1.3)
    c = np.sin(2.0 * np.pi * (3.1 * u + 0.6 * v) + 2.1)

    r = 0.5 + 0.5 * np.sin(2.2 * a + 1.6 * b + 0.5)
    g = 0.5 + 0.5 * np.sin(1.7 * b + 2.4 * c + 1.0)
    bl = 0.5 + 0.5 * np.sin(2.8 * c + 1.3 * a + 2.0)

    img = np.stack([r, g, bl], axis=-1) ** 1.7
    vig = 1.0 - 0.35 * ((u - 0.5) ** 2 + (v - 0.5) ** 2)
    img *= vig[..., None]

    lines = np.abs(np.sin(2.0 * np.pi * (2.0 * u + 1.4 * v) + 1.2)) ** 26
    img = img + lines[..., None] * 0.30
    return np.clip(img, 0.0, 1.0).astype(np.float32)


TARGETS = {
    "galaxia": target_galaxia,
    "amanecer": target_amanecer,
    "esferas": target_esferas,
    "ondas": target_ondas,
}


def make_target(name: str, size: int = 256, seed: int = 0) -> np.ndarray:
    if name not in TARGETS:
        raise KeyError(f"objetivo desconocido: {name!r}. Opciones: {', '.join(TARGETS)}")
    return TARGETS[name](size=size, seed=seed)
