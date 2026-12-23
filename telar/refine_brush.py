"""Refinamiento por gradientes de pinceladas Bezier (Adam + perdida multiple)."""

from __future__ import annotations

import math

import numpy as np

from .brush import Stroke, solve_colors, stroke_mask
from .engine import mse, psnr
from .refine import HAS_TORCH, _loss_torch, torch

if HAS_TORCH:
    import torch as _torch  # noqa: F401


def _render_strokes_torch(coords, sigma, colors, H: int, W: int, n_samples: int):
    """coords (K,4,2) en pixeles; sigma (K,1); colors (K,3) -> imagen (H,W,3)."""
    K = coords.shape[0]
    device = coords.device
    t = torch.linspace(0.0, 1.0, int(n_samples), device=device, dtype=coords.dtype).view(1, -1, 1)
    mt = 1.0 - t
    b = (
        mt**3 * coords[:, 0:1, :]
        + 3.0 * mt**2 * t * coords[:, 1:2, :]
        + 3.0 * mt * t**2 * coords[:, 2:3, :]
        + t**3 * coords[:, 3:4, :]
    )
    xs = b[..., 0]
    ys = b[..., 1]

    sigma = sigma.clamp(min=0.3, max=8.0)
    radius = max(1, min(16, int(math.ceil(3.0 * float(sigma.detach().max())))))
    offs = torch.arange(-radius, radius + 1, device=device, dtype=coords.dtype)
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
    canvas = torch.zeros(K * H * W, device=device, dtype=coords.dtype)
    canvas = canvas.index_add(0, flat, wf)
    masks = canvas.view(K, H, W)
    masks = masks / (masks.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return torch.einsum("khw,kc->hwc", masks, colors)


def refine_strokes(
    strokes: list[Stroke],
    target: np.ndarray,
    steps: int = 240,
    n_samples: int = 256,
    w_grad: float = 0.08,
    w_ms: float = 0.25,
    verbose: bool = True,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> tuple[list[Stroke], dict]:
    if not HAS_TORCH:
        if verbose:
            print("  [refine] torch no esta instalado; se omite el refinamiento")
        return strokes, {"skipped": True}
    if not strokes:
        return strokes, {"skipped": True}

    dev = torch.device(device) if device is not None else torch.device("cpu")
    torch.manual_seed(seed)
    target_np = np.asarray(target, dtype=np.float64)
    H, W = target_np.shape[:2]
    target_t = torch.tensor(target_np, dtype=torch.float32, device=dev)
    size = float(min(H, W))

    rows = np.stack([st.to_row() for st in strokes], axis=0).astype(np.float32)
    colors_np = np.stack([np.asarray(st.color, dtype=np.float32) for st in strokes], axis=0)
    coords_np = rows[:, :8].reshape(-1, 4, 2)
    scale_xy = np.array([W, H], dtype=np.float32).reshape(1, 1, 2)
    scale_t = torch.tensor(scale_xy, dtype=torch.float32, device=dev)

    xy = torch.tensor(coords_np / scale_xy, device=dev, requires_grad=True)
    sig = torch.tensor((rows[:, 8:9] / 2.0).astype(np.float32), device=dev, requires_grad=True)
    colors = torch.tensor(colors_np, device=dev, requires_grad=True)

    optimizer = torch.optim.Adam(
        [
            {"params": [xy], "lr": 0.0030},
            {"params": [sig], "lr": 0.0040},
            {"params": [colors], "lr": 0.0400},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps), eta_min=5e-4
    )

    best_mse = float("inf")
    best_xy = None
    best_sig = None
    best_c = None
    history: list[tuple[int, float, float]] = []

    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        coords = (xy * scale_t).clamp(-0.25 * size, 1.25 * size)
        sigma = (sig * 2.0).clamp(0.30, 8.0)
        c = colors.clamp(0.0, 4.0)
        img = _render_strokes_torch(coords, sigma, c, H, W, n_samples)
        loss = _loss_torch(img, target_t, w_grad=w_grad, w_ms=w_ms)
        loss.backward()
        optimizer.step()
        scheduler.step()

        raw = float(torch.mean((img.detach() - target_t) ** 2))
        if raw < best_mse:
            best_mse = raw
            best_xy = xy.detach().clone()
            best_sig = sig.detach().clone()
            best_c = c.detach().clone()
        if verbose and (step % 60 == 0 or step == int(steps) - 1):
            print(
                f"  [refine] paso {step + 1:>3}/{steps} | MSE {raw:.5f} "
                f"| PSNR {psnr(raw):5.2f} dB"
            )
        history.append((step, raw, float(loss.detach())))

    if best_xy is None or best_sig is None or best_c is None:
        return strokes, {"skipped": True}

    coords_np = (best_xy.cpu().numpy().astype(np.float64) * scale_xy.astype(np.float64))
    sigma_np = best_sig.cpu().numpy().astype(np.float64) * 2.0
    colors_final = best_c.cpu().numpy().astype(np.float64)
    new_strokes: list[Stroke] = []
    for i in range(len(strokes)):
        row = np.concatenate([coords_np[i].reshape(-1), sigma_np[i].reshape(-1)])
        new_strokes.append(Stroke.from_row(row, np.clip(colors_final[i], 0.0, 4.0)))

    # Reajuste de color con el render de numpy para que la salida coincida.
    masks = [stroke_mask(st, (H, W), n_samples=n_samples, q=1.0) for st in new_strokes]
    M = np.stack(masks, axis=0)
    c_torch = np.stack([st.color for st in new_strokes], axis=0)
    loss_torch = mse(target_np, np.einsum("khw,kc->hwc", M, c_torch))
    c_nnls = solve_colors(masks, target_np)
    loss_nnls = mse(target_np, np.einsum("khw,kc->hwc", M, c_nnls))
    if loss_nnls <= loss_torch:
        for i, st in enumerate(new_strokes):
            st.color = c_nnls[i].copy()
        final_mse = loss_nnls
    else:
        final_mse = loss_torch

    return new_strokes, {
        "skipped": False,
        "mse_torch": float(best_mse),
        "mse": float(final_mse),
        "psnr": psnr(final_mse),
        "history": history,
    }
