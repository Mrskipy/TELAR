"""Renderizador TELAR en PyTorch (CUDA / CPU) con backward analítico exacto.

Replica el mismo modelo físico del renderizador OpenCL de TELAR-GLO:

    imagen(x, y) = Σ_k exp(-d(x, y; polilínea Bézier_k)^2 / (2 σ_k²)) · color_k

donde cada pincelada k es una Bézier cúbica (p0..p3, σ, color RGB >= 0) muestreada
en `n_segs` segmentos rectos (igual que `precompute_strokes` + `render_forward`
en `telar/gpu.py`) y la pérdida es la misma multi-escala:

    MSE + w_grad · (gradientes horizontal y vertical) + w_ms · (pool 2×2 + ½ pool 4×4)

La diferencia clave es que aquí todo se ejecuta con tensores PyTorch y un
`torch.autograd.Function` con backward analítico (teorema de la envolvente), de
modo que TELAR-GLO puede entrenarse en **GPU NVIDIA con CUDA** (p. ej. Colab T4)
sin necesitar OpenCL.

Optimizaciones para GPU:
- El forward vectoriza (batch × bloque de trazos) y guarda la geometría del
  segmento más cercano (dx, dy, d2, u, s) una sola vez, de modo que el backward
  no recalcula distancias (≈2× menos trabajo que recalcular todo).
- En CUDA se puede activar `torch.compile` (Inductor/Triton viene incluido con
  PyTorch en Colab) para fusionar las cadenas de operaciones punto a punto; si
  la compilación falla por cualquier motivo, se cae automáticamente a eager.

Este módulo no importa `pyopencl`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MIN_SIGMA = 0.30
BUDGET_ELEMS = 12_000_000  # elementos (B × C × n_segs × H × W) por bloque forward
BACK_CHUNK = 32            # trazos por bloque en el backward


def _bezier_basis(n_segs: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Matriz (n_segs+1, 4) con las bases de Bernstein en t = i / n_segs."""
    t = torch.linspace(0.0, 1.0, n_segs + 1, device=device, dtype=dtype)
    mt = 1.0 - t
    return torch.stack(
        [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t], dim=1
    )


def _chunk_size(B: int, K: int, n_segs: int, H: int, W: int, budget: int = BUDGET_ELEMS) -> int:
    denom = max(1, B * n_segs * H * W)
    return int(max(1, min(K, budget // denom)))


def _mask_and_geo_chunk(
    params_c: torch.Tensor,
    basis: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    n_segs: int,
):
    """Forward de un bloque (B, C, 9) -> máscara (B, C, H, W) + geometría del mínimo.

    Devuelve (m, best_dx, best_dy, best_d2, best_u, best_s, sigma), todo sin
    gradiente (se invoca dentro de forward/backward de un autograd.Function).
    """
    B, C = params_c.shape[0], params_c.shape[1]
    P = params_c[..., :8].reshape(B * C, 4, 2)
    poly = torch.einsum("ckj,sk->csj", P, basis).reshape(B, C, n_segs + 1, 2)

    a = poly[:, :, :-1, :]  # (B, C, n_segs, 2)
    ab = poly[:, :, 1:, :] - a
    abx = ab[..., 0].unsqueeze(-1).unsqueeze(-1)  # (B, C, ns, 1, 1)
    aby = ab[..., 1].unsqueeze(-1).unsqueeze(-1)
    # apx solo depende de x (W) y apy solo de y (H): se combinan por broadcast
    apx = px.view(1, 1, 1, 1, -1) - a[..., 0].unsqueeze(-1).unsqueeze(-1)  # (B,C,ns,1,W)
    apy = py.view(1, 1, 1, -1, 1) - a[..., 1].unsqueeze(-1).unsqueeze(-1)  # (B,C,ns,H,1)
    ab2_raw = abx * abx + aby * aby
    seg_ok = ab2_raw > 1e-10
    ab2 = ab2_raw.clamp_min(1e-10)
    dot = apx * abx + apy * aby  # (B, C, ns, H, W) por broadcast
    u = torch.clamp(dot.div_(ab2), 0.0, 1.0)
    # Segmentos degenerados (ab2 <= 1e-10): u = 0
    u = torch.where(seg_ok, u, torch.zeros_like(u))
    del dot
    dx = apx - u * abx  # (B, C, ns, H, W)
    dy = apy - u * aby
    d2 = dx * dx
    d2.addcmul_(dy, dy)  # (B, C, ns, H, W)

    best_d2, best_s = d2.min(dim=2)  # (B, C, H, W); best_s es int64
    idx = best_s.unsqueeze(2)
    best_dx = dx.gather(2, idx).squeeze(2)
    best_dy = dy.gather(2, idx).squeeze(2)
    best_u = u.gather(2, idx).squeeze(2)

    raw_sigma = params_c[..., 8]  # (B, C)
    sigma = raw_sigma.clamp(min=MIN_SIGMA).view(B, C, 1, 1)
    m = torch.exp(best_d2 * (-0.5 / (sigma * sigma)))  # (B, C, H, W)
    return m, best_dx, best_dy, best_d2, best_u, best_s, sigma


# ---------------------------------------------------------------------------
# Backward de un bloque de trazos (función pura -> compilable con torch.compile)
# ---------------------------------------------------------------------------
def _backward_chunk_fn(pc, cc, m_c, dx_c, dy_c, d2_c, u_c, s_c, sigma_raw, dI, n_segs):
    """Devuelve (grad_params (B,C,9), grad_colors (B,C,3)) para un bloque C."""
    B, C = pc.shape[0], pc.shape[1]
    H, W = m_c.shape[2], m_c.shape[3]
    N = H * W
    inv_n = 1.0 / float(n_segs)
    dtype = m_c.dtype

    m_f = m_c.reshape(B, C, N)
    dx_f = dx_c.reshape(B, C, N)
    dy_f = dy_c.reshape(B, C, N)
    d2_f = d2_c.reshape(B, C, N)
    u_f = u_c.reshape(B, C, N)
    s_f = s_c.to(dtype).reshape(B, C, N)
    sig = sigma_raw.clamp(min=MIN_SIGMA).reshape(B, C, 1)

    # dL/dcolor = Σ_p m_{k,p} dI_p
    grad_colors = torch.matmul(m_f, dI)  # (B, C, 3)

    # dL/dm_{k,p} = Σ_c dI_{p,c} color_{k,c}
    dm = torch.matmul(cc, dI.transpose(1, 2))  # (B, C, N)
    inv_s2 = 1.0 / (sig * sig)
    inv_s3 = inv_s2 / sig
    dm_m = dm * m_f
    factor = dm_m * inv_s2
    gx = factor * dx_f
    gy = factor * dy_f

    t0 = s_f * inv_n
    t1 = (s_f + 1.0) * inv_n
    mt0 = 1.0 - t0
    mt1 = 1.0 - t1
    wu0 = 1.0 - u_f
    wu1 = u_f

    w0 = wu0 * (mt0 * mt0 * mt0) + wu1 * (mt1 * mt1 * mt1)
    w1 = wu0 * (3.0 * mt0 * mt0 * t0) + wu1 * (3.0 * mt1 * mt1 * t1)
    w2 = wu0 * (3.0 * mt0 * t0 * t0) + wu1 * (3.0 * mt1 * t1 * t1)
    w3 = wu0 * (t0 * t0 * t0) + wu1 * (t1 * t1 * t1)

    g = torch.empty_like(pc)
    g[..., 0] = (w0 * gx).sum(dim=2)
    g[..., 1] = (w0 * gy).sum(dim=2)
    g[..., 2] = (w1 * gx).sum(dim=2)
    g[..., 3] = (w1 * gy).sum(dim=2)
    g[..., 4] = (w2 * gx).sum(dim=2)
    g[..., 5] = (w2 * gy).sum(dim=2)
    g[..., 6] = (w3 * gx).sum(dim=2)
    g[..., 7] = (w3 * gy).sum(dim=2)
    gsig = (dm_m * d2_f * inv_s3).sum(dim=2)
    g[..., 8] = torch.where(sigma_raw >= MIN_SIGMA, gsig, torch.zeros_like(gsig))
    return g, grad_colors


class _MaybeCompiled:
    """Envoltorio opcional de torch.compile con caída automática a eager."""

    def __init__(self, fn, name: str = "fn") -> None:
        self.raw = fn
        self.name = name
        self.compiled = None
        self.enabled = False

    def enable(self, flag: bool = True) -> None:
        if flag and not self.enabled:
            self.enabled = True
            try:
                self.compiled = torch.compile(self.raw, fullgraph=True, dynamic=False)
            except Exception as exc:  # pragma: no cover - depende de la plataforma
                print(f"[torch_render] torch.compile no disponible ({self.name}): {exc}; se usa eager")
                self.compiled = None
        elif not flag:
            self.enabled = False
            self.compiled = None

    def __call__(self, *args):
        if self.compiled is not None:
            try:
                return self.compiled(*args)
            except Exception as exc:  # pragma: no cover - depende de la plataforma
                print(
                    f"[torch_render] fallo en torch.compile ({self.name}): "
                    f"{type(exc).__name__}: {exc}; se usa eager desde ahora"
                )
                self.compiled = None
                self.enabled = False
        return self.raw(*args)


_FWD_OP = _MaybeCompiled(_mask_and_geo_chunk, "forward")
_BWD_OP = _MaybeCompiled(_backward_chunk_fn, "backward")


def configure_compile(flag: bool = True) -> None:
    """Activa o desactiva torch.compile para el render forward/backward."""
    _FWD_OP.enable(flag)
    _BWD_OP.enable(flag)


class _StrokeRenderTorch(torch.autograd.Function):
    """Render aditivo de K pinceladas Bézier por imagen con backward analítico.

    Forward:  I_b = Σ_k m_{b,k} · color_{b,k},  m = exp(-d² / (2σ²))
    Guarda por trazo/píxel: m, dx, dy, d2, u, s (un solo paso de distancias).
    Backward: gradientes exactos de color, puntos de control y sigma.
    """

    @staticmethod
    def forward(ctx, params, colors, H, W, n_segs, chunk, use_compile):
        device, dtype = params.device, params.dtype
        B, K = params.shape[0], params.shape[1]
        basis = _bezier_basis(n_segs, device, dtype)
        px = torch.arange(W, device=device, dtype=dtype)
        py = torch.arange(H, device=device, dtype=dtype)
        C = int(max(1, min(K, chunk)))
        N = H * W

        img = torch.zeros((B, N, 3), device=device, dtype=dtype)
        need_grad = bool(params.requires_grad or colors.requires_grad)
        if need_grad:
            m_all = torch.empty((B, K, H, W), device=device, dtype=dtype)
            dx_all = torch.empty((B, K, H, W), device=device, dtype=dtype)
            dy_all = torch.empty((B, K, H, W), device=device, dtype=dtype)
            d2_all = torch.empty((B, K, H, W), device=device, dtype=dtype)
            u_all = torch.empty((B, K, H, W), device=device, dtype=dtype)
            s_all = torch.empty((B, K, H, W), device=device, dtype=torch.int8)
        else:
            m_all = dx_all = dy_all = d2_all = u_all = s_all = None

        fwd = _FWD_OP if use_compile else _mask_and_geo_chunk
        for k0 in range(0, K, C):
            k1 = min(K, k0 + C)
            pc = params[:, k0:k1]
            # La función compilada solo se usa con el tamaño de bloque completo
            # (el último bloque parcial va en eager para no recompilar).
            fn = fwd if (k1 - k0) == C else _mask_and_geo_chunk
            m, bdx, bdy, bd2, bu, bs, _ = fn(pc, basis, px, py, n_segs)
            # (B, C, N)^T @ (B, C, 3) -> (B, N, 3)
            img = img.add(torch.matmul(m.reshape(B, k1 - k0, N).transpose(1, 2), colors[:, k0:k1]))
            if need_grad:
                m_all[:, k0:k1] = m
                dx_all[:, k0:k1] = bdx
                dy_all[:, k0:k1] = bdy
                d2_all[:, k0:k1] = bd2
                u_all[:, k0:k1] = bu
                s_all[:, k0:k1] = bs.to(torch.int8)
            del m, bdx, bdy, bd2, bu, bs

        out = img.reshape(B, H, W, 3)
        if need_grad:
            ctx.save_for_backward(params, colors, m_all, dx_all, dy_all, d2_all, u_all, s_all)
        else:
            ctx.save_for_backward(params, colors)
        ctx.H, ctx.W, ctx.n_segs, ctx.has_geo, ctx.use_compile = int(H), int(W), int(n_segs), need_grad, bool(use_compile)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        params, colors = ctx.saved_tensors[0], ctx.saved_tensors[1]
        B, K = params.shape[0], params.shape[1]
        grad_params = torch.zeros_like(params)
        grad_colors = torch.zeros_like(colors)
        if not getattr(ctx, "has_geo", False):
            return grad_params, grad_colors, None, None, None, None, None

        W, n_segs = ctx.W, ctx.n_segs
        N = ctx.H * ctx.W
        _, _, m_all, dx_all, dy_all, d2_all, u_all, s_all = ctx.saved_tensors
        sigma_raw_all = params[..., 8]  # (B, K)

        use_compiled = getattr(ctx, "use_compile", False) and _BWD_OP.compiled is not None
        with torch.no_grad():
            dI = grad_out.reshape(B, N, 3)
            for k0 in range(0, K, BACK_CHUNK):
                k1 = min(K, k0 + BACK_CHUNK)
                c_cur = k1 - k0
                if use_compiled and c_cur == BACK_CHUNK and _BWD_OP.compiled is not None:
                    g_c, gc_c = _BWD_OP(
                        params[:, k0:k1],
                        colors[:, k0:k1],
                        m_all[:, k0:k1],
                        dx_all[:, k0:k1],
                        dy_all[:, k0:k1],
                        d2_all[:, k0:k1],
                        u_all[:, k0:k1],
                        s_all[:, k0:k1],
                        sigma_raw_all[:, k0:k1],
                        dI,
                        n_segs,
                    )
                else:
                    g_c, gc_c = _backward_chunk_fn(
                        params[:, k0:k1],
                        colors[:, k0:k1],
                        m_all[:, k0:k1],
                        dx_all[:, k0:k1],
                        dy_all[:, k0:k1],
                        d2_all[:, k0:k1],
                        u_all[:, k0:k1],
                        s_all[:, k0:k1],
                        sigma_raw_all[:, k0:k1],
                        dI,
                        n_segs,
                    )
                grad_params[:, k0:k1] = g_c
                grad_colors[:, k0:k1] = gc_c

        return grad_params, grad_colors, None, None, None, None, None


def telar_loss_torch(
    img: torch.Tensor,
    target: torch.Tensor,
    w_grad: float = 0.08,
    w_ms: float = 0.25,
) -> torch.Tensor:
    """Pérdida TELAR multi-escala (idéntica a `compute_dI_loss` de OpenCL).

    img, target: (B, H, W, 3). Devuelve pérdida por muestra (B,).
    """
    diff = img - target
    loss = diff.pow(2).mean(dim=(1, 2, 3))
    H, W = int(img.shape[1]), int(img.shape[2])
    if w_grad > 0.0:
        parts = []
        if W > 1:
            dh = diff[:, :, 1:, :] - diff[:, :, :-1, :]
            parts.append(dh.pow(2).mean(dim=(1, 2, 3)))
        if H > 1:
            dv = diff[:, 1:, :, :] - diff[:, :-1, :, :]
            parts.append(dv.pow(2).mean(dim=(1, 2, 3)))
        if parts:
            loss = loss + w_grad * sum(parts)
    if w_ms > 0.0 and H >= 32 and W >= 32:
        d = diff.permute(0, 3, 1, 2)  # (B, 3, H, W)
        p2 = F.avg_pool2d(d, kernel_size=2, stride=2)
        loss = loss + w_ms * p2.pow(2).mean(dim=(1, 2, 3))
        if H >= 64 and W >= 64:
            p4 = F.avg_pool2d(d, kernel_size=4, stride=4)
            loss = loss + 0.5 * w_ms * p4.pow(2).mean(dim=(1, 2, 3))
    return loss


class TorchStrokeBatchRenderer:
    """Renderizador TELAR-GLO en PyTorch (CUDA o CPU), drop-in del OpenCL.

    - `render(params, colors)` es diferenciable (autograd analítico exacto).
    - `forward_and_grad(...)` mantiene la misma interfaz NumPy que
      `OpenCLStrokeBatchRenderer` para evaluación e inversión.
    - `compile_mode="auto"` activa torch.compile en CUDA (con fallback a eager).
    """

    def __init__(
        self,
        K: int,
        H: int,
        W: int,
        n_segs: int = 16,
        device: str | torch.device | None = None,
        chunk: int | None = None,
        pad_sigmas: float = 3.2,
        budget: int = BUDGET_ELEMS,
        compile_mode: str = "auto",
    ) -> None:
        self.K = int(K)
        self.H = int(H)
        self.W = int(W)
        self.n_segs = int(min(32, max(4, n_segs)))
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.budget = int(budget)
        self.chunk_override = int(chunk) if chunk is not None else None
        self.pad_sigmas = float(pad_sigmas)
        mode = (compile_mode or "auto").lower()
        self.use_compile = bool(
            mode in ("auto", "on", "true", "1")
            and (mode != "auto" or self.device.type == "cuda")
        )
        if self.use_compile and not (_FWD_OP.enabled and _BWD_OP.enabled):
            configure_compile(True)

    def _chunk(self, B: int, K: int) -> int:
        return self.chunk_override or _chunk_size(B, K, self.n_segs, self.H, self.W, self.budget)

    def render(self, params: torch.Tensor, colors: torch.Tensor) -> torch.Tensor:
        """params (B,K,9), colors (B,K,3) -> imagen (B,H,W,3) aditiva (sin clip)."""
        if params.device != self.device:
            params = params.to(self.device)
        if colors.device != self.device:
            colors = colors.to(self.device)
        B, K = params.shape[0], params.shape[1]
        chunk = self._chunk(B, K)
        return _StrokeRenderTorch.apply(
            params.contiguous(),
            colors.contiguous(),
            self.H,
            self.W,
            self.n_segs,
            chunk,
            self.use_compile,
        )

    @torch.no_grad()
    def render_numpy(self, params_np: np.ndarray, colors_np: np.ndarray) -> np.ndarray:
        """Igual que `render_strokes_gpu`: params (B,K,9), colors (B,K,3) -> (B,H,W,3)."""
        p = torch.as_tensor(np.asarray(params_np), dtype=torch.float32, device=self.device)
        c = torch.as_tensor(np.asarray(colors_np), dtype=torch.float32, device=self.device)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        if c.ndim == 2:
            c = c.unsqueeze(0)
        return self.render(p, c).cpu().numpy()

    def forward_and_grad(
        self,
        params_batch: np.ndarray,
        colors_batch: np.ndarray,
        targets_batch: np.ndarray,
        w_grad: float = 0.08,
        w_ms: float = 0.25,
        return_images: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Gradientes analíticos y MSE por muestra (misma interfaz que OpenCL)."""
        dev = self.device
        p = torch.tensor(np.asarray(params_batch), dtype=torch.float32, device=dev, requires_grad=True)
        c = torch.tensor(np.asarray(colors_batch), dtype=torch.float32, device=dev, requires_grad=True)
        tgt = torch.tensor(np.asarray(targets_batch), dtype=torch.float32, device=dev)
        img = self.render(p, c)
        loss = telar_loss_torch(img, tgt, w_grad=w_grad, w_ms=w_ms).sum()
        gp, gc = torch.autograd.grad(loss, (p, c))
        with torch.no_grad():
            mse = (img - tgt).pow(2).mean(dim=(1, 2, 3))
        imgs = img.detach().cpu().numpy() if return_images else None
        return gp.detach().cpu().numpy(), gc.detach().cpu().numpy(), mse.cpu().numpy(), imgs
