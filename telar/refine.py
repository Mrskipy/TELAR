"""Refinamiento por gradientes de un estado TELAR.

La resonancia codiciosa descubre la estructura; este modulo anade una tecnica
conocida (descenso por gradientes con Adam) para pulir geometria, tiempos de
exposicion y color de forma conjunta a traves del renderizador.

La perdida combina:
- MSE en color (fidelidad),
- MSE de gradientes (bordes),
- MSE en dos escalas de promedio (estructura gruesa).

Todo sigue siendo el mismo modelo de hilos de luz; solo cambia el optimizador.
"""

from __future__ import annotations

import math

import numpy as np

from .engine import Thread, mse, psnr, thread_mask

try:  # torch es opcional: sin el, TELAR funciona solo con resonancia
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


def _render_torch(p, colors, H: int, W: int, n_samples: int):
    """Renderizador diferenciable de hilos (K,13) -> imagen (H,W,3)."""
    K = p.shape[0]
    device = p.device
    t = torch.linspace(0.0, 1.0, int(n_samples), device=device, dtype=p.dtype).view(1, -1)
    t0 = p[:, 11:12]
    t1 = p[:, 12:13]
    ts = t0 + (t1 - t0) * t
    env = torch.exp(-p[:, 9:10] * ts)

    x = p[:, 2:3] * torch.sin(2.0 * math.pi * p[:, 4:5] * ts + p[:, 6:7]) * env
    y = p[:, 3:4] * torch.sin(2.0 * math.pi * p[:, 5:6] * ts + p[:, 7:8]) * env
    ct = torch.cos(p[:, 8:9])
    st = torch.sin(p[:, 8:9])
    xs = p[:, 0:1] + x * ct - y * st
    ys = p[:, 1:2] + x * st + y * ct

    sigma = p[:, 10:11].clamp(min=0.3)
    radius = max(1, min(16, int(math.ceil(3.0 * float(sigma.detach().max())))))
    offs = torch.arange(-radius, radius + 1, device=device, dtype=p.dtype)
    gy, gx = torch.meshgrid(offs, offs, indexing="ij")
    dx = gx.reshape(1, 1, -1)
    dy = gy.reshape(1, 1, -1)

    bx = torch.round(xs).unsqueeze(-1)
    by = torch.round(ys).unsqueeze(-1)
    px = bx + dx
    py = by + dy
    d2 = (px - xs.unsqueeze(-1)) ** 2 + (py - ys.unsqueeze(-1)) ** 2
    w = torch.exp(-0.5 * d2 / (sigma.unsqueeze(-1) ** 2))

    valid = (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
    pix = py.clamp(0, H - 1).long() * W + px.clamp(0, W - 1).long()
    koff = torch.arange(K, device=device).view(K, 1, 1) * (H * W)
    flat = (pix + koff).reshape(-1)
    wf = (w * valid.to(w.dtype)).reshape(-1)

    canvas = torch.zeros(K * H * W, device=device, dtype=p.dtype)
    canvas = canvas.index_add(0, flat, wf)
    masks = canvas.view(K, H, W)
    masks = masks / (masks.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return torch.einsum("khw,kc->hwc", masks, colors)


def _loss_torch(img, target, w_grad: float, w_ms: float):
    mse_term = torch.mean((img - target) ** 2)

    dx = img[:, 1:, :] - img[:, :-1, :]
    dxt = target[:, 1:, :] - target[:, :-1, :]
    dy = img[1:, :, :] - img[:-1, :, :]
    dyt = target[1:, :, :] - target[:-1, :, :]
    grad_term = torch.mean((dx - dxt) ** 2) + torch.mean((dy - dyt) ** 2)

    ms_term = torch.zeros((), device=img.device, dtype=img.dtype)
    if img.shape[0] >= 32:
        a = img.permute(2, 0, 1).unsqueeze(0)
        b = target.permute(2, 0, 1).unsqueeze(0)
        a2 = F.avg_pool2d(a, 2)
        b2 = F.avg_pool2d(b, 2)
        ms_term = torch.mean((a2 - b2) ** 2)
        if img.shape[0] >= 64:
            a4 = F.avg_pool2d(a2, 2)
            b4 = F.avg_pool2d(b2, 2)
            ms_term = ms_term + 0.5 * torch.mean((a4 - b4) ** 2)

    return mse_term + w_grad * grad_term + w_ms * ms_term


def _solve_colors_np(masks: list[np.ndarray], target: np.ndarray) -> np.ndarray:
    k = len(masks)
    if k == 0:
        return np.zeros((0, 3))
    M = np.stack([m.ravel() for m in masks], axis=0).astype(np.float64)
    T = target.reshape(-1, 3)
    G = M @ M.T + 1e-6 * np.eye(k)
    B = M @ T
    C = np.full((k, 3), 0.25, dtype=np.float64)
    for _ in range(160):
        C *= B / (G @ C + 1e-9)
        np.clip(C, 0.0, 4.0, out=C)
    return C


def refine_threads(
    threads: list[Thread],
    target: np.ndarray,
    steps: int = 240,
    n_samples: int = 256,
    w_grad: float = 0.08,
    w_ms: float = 0.25,
    verbose: bool = True,
    seed: int = 0,
) -> tuple[list[Thread], dict]:
    """Pule los hilos con Adam. Devuelve hilos nuevos y metricas."""
    if not HAS_TORCH:
        if verbose:
            print("  [refine] torch no esta instalado; se omite el refinamiento")
        return threads, {"skipped": True, "mse0": float("nan"), "mse": float("nan")}
    if not threads:
        return threads, {"skipped": True, "mse0": float("nan"), "mse": float("nan")}

    torch.manual_seed(seed)
    target_np = np.asarray(target, dtype=np.float64)
    H, W = target_np.shape[:2]
    target_t = torch.tensor(target_np, dtype=torch.float32)

    p0 = np.stack([th.to_row() for th in threads], axis=0).astype(np.float32)
    c0 = np.stack([np.asarray(th.color, dtype=np.float32) for th in threads], axis=0)

    pos = torch.tensor(
        np.stack(
            [p0[:, 0] / W, p0[:, 1] / H, p0[:, 2] / W, p0[:, 3] / H, p0[:, 10] / 2.0],
            axis=1,
        ),
        requires_grad=True,
    )
    freq = torch.tensor(p0[:, 4:6] / 4.0, requires_grad=True)
    ang = torch.tensor(p0[:, 6:9], requires_grad=True)
    misc = torch.tensor(
        np.stack([p0[:, 9], p0[:, 11], p0[:, 12]], axis=1), requires_grad=True
    )
    colors = torch.tensor(c0, requires_grad=True)

    def build_p():
        cx = (pos[:, 0:1] * W).clamp(-0.10 * W, 1.10 * W)
        cy = (pos[:, 1:2] * H).clamp(-0.10 * H, 1.10 * H)
        ax = (pos[:, 2:3] * W).clamp(0.5, 0.80 * W)
        ay = (pos[:, 3:4] * H).clamp(0.5, 0.80 * H)
        sigma = (pos[:, 4:5] * 2.0).clamp(0.3, 6.0)
        fx = (freq[:, 0:1] * 4.0).clamp(0.5, 12.0)
        fy = (freq[:, 1:2] * 4.0).clamp(0.5, 12.0)
        px = ang[:, 0:1]
        py = ang[:, 1:2]
        theta = ang[:, 2:3]
        damp = misc[:, 0:1].clamp(0.0, 3.0)
        t0 = misc[:, 1:2].clamp(0.0, 0.95)
        t1 = torch.minimum(torch.maximum(misc[:, 2:3], t0 + 0.03), torch.ones_like(t0))
        return torch.cat([cx, cy, ax, ay, fx, fy, px, py, theta, damp, sigma, t0, t1], dim=1)

    optimizer = torch.optim.Adam(
        [
            {"params": [pos], "lr": 0.0030},
            {"params": [freq], "lr": 0.0120},
            {"params": [ang], "lr": 0.0120},
            {"params": [misc], "lr": 0.0080},
            {"params": [colors], "lr": 0.0400},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps), eta_min=5e-4
    )

    best_mse = float("inf")
    best_p = None
    best_c = None
    history: list[tuple[int, float, float]] = []

    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        p = build_p()
        c = colors.clamp(0.0, 4.0)
        img = _render_torch(p, c, H, W, n_samples)
        loss = _loss_torch(img, target_t, w_grad=w_grad, w_ms=w_ms)
        loss.backward()
        optimizer.step()
        scheduler.step()

        raw = float(torch.mean((img.detach() - target_t) ** 2))
        if raw < best_mse:
            best_mse = raw
            best_p = p.detach().clone()
            best_c = c.detach().clone()
        if verbose and (step % 60 == 0 or step == int(steps) - 1):
            print(
                f"  [refine] paso {step + 1:>3}/{steps} | MSE {raw:.5f} "
                f"| PSNR {psnr(raw):5.2f} dB"
            )
        history.append((step, raw, float(loss.detach())))

    if best_p is None or best_c is None:
        return threads, {"skipped": True, "mse0": float("nan"), "mse": float("nan")}

    p_np = best_p.cpu().numpy().astype(np.float64)
    c_np = best_c.cpu().numpy().astype(np.float64)
    new_threads = [
        Thread.from_row(p_np[i], np.clip(c_np[i], 0.0, 4.0)) for i in range(len(p_np))
    ]

    # Reajuste final de color con el render de numpy (q=1.0) para que la salida
    # coincida exactamente con el motor guardado.
    masks = [thread_mask(th, (H, W), n_samples=n_samples, q=1.0) for th in new_threads]
    M = np.stack(masks, axis=0)
    c_torch = np.stack([th.color for th in new_threads], axis=0)
    loss_torch_colors = mse(target_np, np.einsum("khw,kc->hwc", M, c_torch))
    c_np2 = _solve_colors_np(masks, target_np)
    loss_nnls = mse(target_np, np.einsum("khw,kc->hwc", M, c_np2))
    if loss_nnls <= loss_torch_colors:
        for i, th in enumerate(new_threads):
            th.color = c_np2[i].copy()
        final_mse = loss_nnls
    else:
        final_mse = loss_torch_colors
    return new_threads, {
        "skipped": False,
        "mse_torch": float(best_mse),
        "mse": float(final_mse),
        "psnr": psnr(final_mse),
        "history": history,
    }
