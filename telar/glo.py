"""TELAR-GLO: Generative Latent Optimization sobre pinceladas de luz Bezier.

Evolucion generativa pura de TELAR:
- Sin difusion, sin GAN, sin VAE (sin encoder ni KL), sin autoregresion
  y sin decodificador convolucional de pixeles.
- Una red MLP compacta (`StrokeDecoder`) mapea (z, clase) -> K pinceladas
  Bezier cubicas (p0..p3, sigma, r, g, b).
- CADA imagen se renderiza UNICAMENTE con el modelo fisico de TELAR:
  exposicion aditiva de capsulas gaussianas en OpenCL GPU.
- El entrenamiento usa Generative Latent Optimization (GLO): cada imagen de
  entrenamiento i tiene su propio vector latente z_i en la esfera unitaria,
  optimizado conjuntamente con el decodificador usando los gradientes
  analiticos exactos del renderizador OpenCL GPU.
- Al ser pinceladas vectoriales continuas, una escena generada a 64x64 se
  puede renderizar de forma nitida a 256x256 o mas.

Backends de render (misma matematica, mismo checkpoint):
- OpenCL (`telar/gpu.py`): Intel Iris Xe / AMD / NVIDIA con `pyopencl`.
- PyTorch (`telar/torch_render.py`): CUDA (NVIDIA T4 y similares) o CPU.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # OpenCL es opcional: en Colab/T4 sin pyopencl se usa el backend PyTorch CUDA
    import pyopencl as cl
except Exception:  # pragma: no cover
    cl = None  # type: ignore

from .brush import Stroke
from .engine import mse, psnr
from .gpu import get_gpu_engine, gpu_available, render_strokes_gpu, ssim_score
from .torch_render import TorchStrokeBatchRenderer, telar_loss_torch


def resolve_backend(backend: str = "auto") -> str:
    """Devuelve 'opencl', 'cuda' o 'cpu' segun disponibilidad real."""
    backend = (backend or "auto").lower()
    if backend == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if gpu_available():
            return "opencl"
        return "cpu"
    if backend == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Backend CUDA pedido pero torch.cuda.is_available() es False")
    if backend == "opencl" and not gpu_available():
        raise RuntimeError("Backend OpenCL pedido pero no hay GPU OpenCL disponible")
    if backend not in ("cuda", "opencl", "cpu"):
        raise ValueError(f"Backend desconocido: {backend}")
    return backend


class OpenCLStrokeBatchRenderer:
    """Puente persistente OpenCL para forward + dI_loss + backward en GPU.

    Reutiliza todos los buffers OpenCL entre iteraciones para maximizar el
    throughput en Intel Iris Xe (y cualquier GPU OpenCL).
    """

    def __init__(
        self,
        K: int,
        H: int,
        W: int,
        n_segs: int = 16,
        pad_sigmas: float = 3.2,
    ) -> None:
        if cl is None:
            raise RuntimeError("OpenCL GPU no disponible (pyopencl no instalado) para TELAR-GLO")
        eng = get_gpu_engine()
        if not eng.info.available:
            raise RuntimeError("OpenCL GPU no disponible para TELAR-GLO")
        self.eng = eng
        self.K = int(K)
        self.H = int(H)
        self.W = int(W)
        self.n_segs = int(min(32, max(6, n_segs)))
        self.pad_sigmas = float(pad_sigmas)
        mf = cl.mem_flags

        self.d_p = cl.Buffer(eng.ctx, mf.READ_ONLY, self.K * 9 * 4)
        self.d_c = cl.Buffer(eng.ctx, mf.READ_ONLY, self.K * 3 * 4)
        self.d_tgt = cl.Buffer(eng.ctx, mf.READ_ONLY, self.H * self.W * 3 * 4)
        self.d_poly = cl.Buffer(eng.ctx, mf.READ_WRITE, self.K * (self.n_segs + 1) * 2 * 4)
        self.d_bb = cl.Buffer(eng.ctx, mf.READ_WRITE, self.K * 4 * 4)
        self.d_img = cl.Buffer(eng.ctx, mf.READ_WRITE, self.H * self.W * 3 * 4)
        self.d_dI = cl.Buffer(eng.ctx, mf.READ_WRITE, self.H * self.W * 3 * 4)
        self.d_se = cl.Buffer(eng.ctx, mf.WRITE_ONLY, self.H * self.W * 4)
        self.d_gp = cl.Buffer(eng.ctx, mf.WRITE_ONLY, self.K * 9 * 4)
        self.d_gc = cl.Buffer(eng.ctx, mf.WRITE_ONLY, self.K * 3 * 4)

        self.gp_host = np.empty((self.K, 9), dtype=np.float32)
        self.gc_host = np.empty((self.K, 3), dtype=np.float32)
        self.se_host = np.empty(self.H * self.W, dtype=np.float32)
        self.img_host = np.empty((self.H, self.W, 3), dtype=np.float32)

    def forward_and_grad(
        self,
        params_batch: np.ndarray,
        colors_batch: np.ndarray,
        targets_batch: np.ndarray,
        w_grad: float = 0.08,
        w_ms: float = 0.25,
        return_images: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Calcula gradientes analiticos exactos y MSE para un batch (B, ...)."""
        B = params_batch.shape[0]
        gp_all = np.empty((B, self.K, 9), dtype=np.float32)
        gc_all = np.empty((B, self.K, 3), dtype=np.float32)
        mse_all = np.empty(B, dtype=np.float32)
        imgs_all = (
            np.empty((B, self.H, self.W, 3), dtype=np.float32)
            if return_images
            else None
        )
        eng = self.eng
        K, H, W, n_segs = self.K, self.H, self.W, self.n_segs

        for b in range(B):
            cl.enqueue_copy(eng.queue, self.d_p, np.ascontiguousarray(params_batch[b], dtype=np.float32), is_blocking=False)
            cl.enqueue_copy(eng.queue, self.d_c, np.ascontiguousarray(colors_batch[b], dtype=np.float32), is_blocking=False)
            cl.enqueue_copy(eng.queue, self.d_tgt, np.ascontiguousarray(targets_batch[b], dtype=np.float32), is_blocking=False)
            eng.k_poly(
                eng.queue, (K,), None,
                self.d_p, np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs),
                np.float32(self.pad_sigmas), self.d_poly, self.d_bb,
            )
            eng.k_fwd(
                eng.queue, (H * W,), None,
                self.d_p, self.d_c, self.d_poly, self.d_bb,
                np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs), self.d_img,
            )
            eng.k_dI(
                eng.queue, (H * W,), None,
                self.d_img, self.d_tgt, np.int32(H), np.int32(W),
                np.float32(w_grad), np.float32(w_ms), self.d_dI, self.d_se,
            )
            eng.k_bwd(
                eng.queue, (K * 64,), (64,),
                self.d_p, self.d_c, self.d_poly, self.d_bb, self.d_dI,
                np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs),
                np.float32(0.0), self.d_gp, self.d_gc,
            )
            cl.enqueue_copy(eng.queue, self.gp_host, self.d_gp, is_blocking=False)
            cl.enqueue_copy(eng.queue, self.gc_host, self.d_gc, is_blocking=False)
            cl.enqueue_copy(eng.queue, self.se_host, self.d_se, is_blocking=True)
            gp_all[b] = self.gp_host
            gc_all[b] = self.gc_host
            mse_all[b] = float(self.se_host.mean())
            if imgs_all is not None:
                cl.enqueue_copy(eng.queue, self.img_host, self.d_img, is_blocking=True)
                imgs_all[b] = self.img_host

        return gp_all, gc_all, mse_all, imgs_all


class BezierStrokeDecoder(nn.Module):
    """Decodificador puro de K pinceladas Bezier cubicas (14 valores/trazo).

    Cada trazo k se parametriza como:
      centro (cx, cy) en [0, 1]^2 (via sigmoid)
      4 desplazamientos locales r0..r3 respecto al centro (via tanh * max_span)
      grosor sigma (via sigmoid -> [min_sig, max_sig])
      color aditivo RGB >= 0 (via softplus con escala suave)
    """

    def __init__(
        self,
        latent_dim: int = 32,
        n_classes: int = 10,
        n_strokes: int = 96,
        hidden: int = 384,
        image_size: int = 64,
        n_layers: int = 3,
        anchored: bool = True,
        anchor_radius: float = 0.14,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_classes = int(n_classes)
        self.n_strokes = int(n_strokes)
        self.hidden = int(hidden)
        self.image_size = int(image_size)
        self.anchored = bool(anchored)
        self.anchor_radius = float(anchor_radius)

        self.class_emb = nn.Embedding(n_classes, 32)
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim + 32, hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden)
        # 14 salidas por trazo: [cx, cy, r0x, r0y, r1x, r1y, r2x, r2y, r3x, r3y, sigma, r, g, b]
        self.head = nn.Linear(hidden, n_strokes * 14)

        # Configuracion de escala por banda (registrada como buffers)
        K = self.n_strokes
        n_wash = max(8, int(round(K * 0.16)))
        n_mid = max(16, int(round(K * 0.44)))
        n_fine = K - n_wash - n_mid

        max_span = np.empty((1, K, 1), dtype=np.float32)
        sig_lo = np.empty((1, K), dtype=np.float32)
        sig_hi = np.empty((1, K), dtype=np.float32)
        col_cap = np.empty((1, K, 1), dtype=np.float32)
        anchors = np.empty((1, K, 2), dtype=np.float32)
        anch_rad = np.empty((1, K, 1), dtype=np.float32)

        def _grid_pts(n: int, lo: float = 0.06, hi: float = 0.94) -> np.ndarray:
            g = int(math.ceil(math.sqrt(n)))
            xs = np.linspace(lo, hi, g)
            ys = np.linspace(lo, hi, g)
            pts = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
            idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
            return pts[idx].astype(np.float32)

        # Escalas expresadas como fraccion de image_size (invariantes a resolucion!)
        max_span[:, :n_wash, :] = 0.42
        sig_lo[:, :n_wash] = 0.085
        sig_hi[:, :n_wash] = 0.220
        col_cap[:, :n_wash, :] = 0.75
        anchors[:, :n_wash, :] = _grid_pts(n_wash, 0.12, 0.88)
        anch_rad[:, :n_wash, :] = 0.18

        max_span[:, n_wash : n_wash + n_mid, :] = 0.24
        sig_lo[:, n_wash : n_wash + n_mid] = 0.028
        sig_hi[:, n_wash : n_wash + n_mid] = 0.090
        col_cap[:, n_wash : n_wash + n_mid, :] = 1.15
        anchors[:, n_wash : n_wash + n_mid, :] = _grid_pts(n_mid, 0.07, 0.93)
        anch_rad[:, n_wash : n_wash + n_mid, :] = 0.14

        max_span[:, n_wash + n_mid :, :] = 0.14
        sig_lo[:, n_wash + n_mid :] = 0.010
        sig_hi[:, n_wash + n_mid :] = 0.044
        col_cap[:, n_wash + n_mid :, :] = 1.50
        anchors[:, n_wash + n_mid :, :] = _grid_pts(n_fine, 0.04, 0.96)
        anch_rad[:, n_wash + n_mid :, :] = 0.10

        self.register_buffer("max_span", torch.tensor(max_span))
        self.register_buffer("sig_lo", torch.tensor(sig_lo))
        self.register_buffer("sig_hi", torch.tensor(sig_hi))
        self.register_buffer("col_cap", torch.tensor(col_cap))
        self.register_buffer("anchors", torch.tensor(anchors))
        self.register_buffer("anch_rad", torch.tensor(anch_rad))

        self._init_grid_prior(n_wash, n_mid, n_fine)

    def _init_grid_prior(self, n_wash: int, n_mid: int, n_fine: int) -> None:
        K = self.n_strokes
        rng = np.random.default_rng(2026)
        bias = np.zeros((K, 14), dtype=np.float32)

        def _grid_centers(n: int, lo: float, hi: float) -> np.ndarray:
            g = int(math.ceil(math.sqrt(n)))
            xs = np.linspace(lo, hi, g)
            ys = np.linspace(lo, hi, g)
            pts = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
            idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
            out = pts[idx].astype(np.float32)
            out += rng.normal(0.0, 0.022, out.shape).astype(np.float32)
            return np.clip(out, 0.05, 0.95)

        def _logit(p: np.ndarray) -> np.ndarray:
            p = np.clip(p, 1e-4, 1.0 - 1e-4)
            return np.log(p / (1.0 - p))

        if self.anchored:
            bias[:, 0:2] = 0.0
        else:
            bias[:n_wash, 0:2] = _logit(_grid_centers(n_wash, 0.14, 0.86))
            bias[n_wash : n_wash + n_mid, 0:2] = _logit(_grid_centers(n_mid, 0.08, 0.92))
            bias[n_wash + n_mid :, 0:2] = _logit(_grid_centers(n_fine, 0.06, 0.94))

        for i in range(K):
            ang = float(rng.uniform(0.0, math.pi))
            ca, sa = math.cos(ang), math.sin(ang)
            if i < n_wash:
                f = 0.45
                bias[i, 10] = -0.3
                bias[i, 11:14] = -3.3  # suma inicial de washes ~ 0.25 (sin quemar!)
            elif i < n_wash + n_mid:
                f = 0.40
                bias[i, 10] = -0.4
                bias[i, 11:14] = -3.6  # suma inicial de medios ~ 0.12
            else:
                f = 0.35
                bias[i, 10] = -0.5
                bias[i, 11:14] = -3.8  # suma inicial de finos ~ 0.06
            bias[i, 2:4] = [-f * ca, -f * sa]
            bias[i, 4:6] = [-0.33 * f * ca, -0.33 * f * sa]
            bias[i, 6:8] = [0.33 * f * ca, 0.33 * f * sa]
            bias[i, 8:10] = [f * ca, f * sa]

        with torch.no_grad():
            self.head.weight.mul_(0.08)
            self.head.bias.copy_(torch.tensor(bias.reshape(-1)))

    def decode_embedding(
        self,
        z: torch.Tensor,
        ce: torch.Tensor,
        render_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decodifica (z, embedding de clase) -> params (B,K,9), colors (B,K,3)."""
        S = float(render_size if render_size is not None else self.image_size)
        h = self.in_proj(torch.cat([z, ce], dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        raw = self.head(self.out_norm(h)).view(-1, self.n_strokes, 14)

        # Centros anclados elasticamente a su celda (cero permutacion!) o libres
        if self.anchored:
            center = (self.anchors + torch.tanh(raw[..., 0:2]) * self.anch_rad).unsqueeze(2)
        else:
            center = (torch.sigmoid(raw[..., 0:2]) * 1.16 - 0.08).unsqueeze(2)  # (B,K,1,2)
        rel = torch.tanh(raw[..., 2:10]).view(-1, self.n_strokes, 4, 2) * self.max_span.unsqueeze(2)
        pts = ((center + rel) * S).reshape(-1, self.n_strokes, 8)

        sig_t = torch.sigmoid(raw[..., 10])
        sigma = (self.sig_lo + (self.sig_hi - self.sig_lo) * sig_t) * S
        sigma = sigma.clamp(min=0.32).unsqueeze(-1)
        params = torch.cat([pts, sigma], dim=-1)  # (B,K,9)

        # Color aditivo acotado suave >= 0 (sin explosiones en epoca 1!)
        colors = torch.sigmoid(raw[..., 11:14]) * self.col_cap
        return params, colors

    def forward(
        self,
        z: torch.Tensor,
        class_ids: torch.Tensor,
        render_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Devuelve (params (B,K,9) en pixeles de render_size, colors (B,K,3))."""
        return self.decode_embedding(z, self.class_emb(class_ids), render_size=render_size)

    def strokes_from_tensors(
        self, params_row: torch.Tensor | np.ndarray, colors_row: torch.Tensor | np.ndarray
    ) -> list[Stroke]:
        p = params_row.detach().cpu().numpy() if isinstance(params_row, torch.Tensor) else np.asarray(params_row)
        c = colors_row.detach().cpu().numpy() if isinstance(colors_row, torch.Tensor) else np.asarray(colors_row)
        return [Stroke.from_row(p[i], c[i]) for i in range(p.shape[0])]


class TelarGLOModel:
    """Contenedor completo: decodificador + latentes por clase + estadisticas de muestreo."""

    def __init__(
        self,
        decoder: BezierStrokeDecoder,
        latents: np.ndarray,
        labels: np.ndarray,
        class_names: list[str],
        backend: str = "auto",
        device: str | torch.device | None = None,
    ) -> None:
        self.backend = resolve_backend(backend)
        if device is None:
            self.device = torch.device("cuda" if self.backend == "cuda" else "cpu")
        else:
            self.device = torch.device(device)
        self.decoder = decoder.eval().to(self.device)
        self.latents = np.asarray(latents, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.class_names = list(class_names)

        # Estadisticas por clase para muestreo coherente dentro de la variedad latente
        self.class_mean: dict[int, np.ndarray] = {}
        self.class_cov_sqrt: dict[int, np.ndarray] = {}
        self.class_indices: dict[int, np.ndarray] = {}
        for cls in range(len(self.class_names)):
            idx = np.where(self.labels == cls)[0]
            self.class_indices[cls] = idx
            if len(idx) >= 2:
                zc = self.latents[idx].astype(np.float64)
                mu = zc.mean(axis=0)
                cov = np.cov(zc.T) + 1e-4 * np.eye(zc.shape[1])
                vals, vecs = np.linalg.eigh(cov)
                vals = np.clip(vals, 1e-5, None)
                sqrt_c = (vecs * np.sqrt(vals)[None, :]) @ vecs.T
                self.class_mean[cls] = mu.astype(np.float32)
                self.class_cov_sqrt[cls] = sqrt_c.astype(np.float32)
            elif len(idx) == 1:
                self.class_mean[cls] = self.latents[idx[0]].copy()
                self.class_cov_sqrt[cls] = np.eye(self.latents.shape[1], dtype=np.float32) * 0.25

    def render_params(
        self,
        params: torch.Tensor | np.ndarray,
        colors: torch.Tensor | np.ndarray,
        render_size: int | None = None,
        n_segs: int = 24,
    ) -> np.ndarray:
        """Renderiza pinceladas (K,9)/(K,3) con el backend activo -> (S,S,3) en [0,1]."""
        p_np = params.detach().cpu().numpy() if isinstance(params, torch.Tensor) else np.asarray(params)
        c_np = colors.detach().cpu().numpy() if isinstance(colors, torch.Tensor) else np.asarray(colors)
        S = int(render_size if render_size is not None else self.decoder.image_size)
        if self.backend == "opencl":
            strokes = self.decoder.strokes_from_tensors(p_np, c_np)
            return np.clip(render_strokes_gpu(strokes, (S, S), n_segs=n_segs), 0.0, 1.0)
        ren = TorchStrokeBatchRenderer(
            int(p_np.shape[-2]), S, S, n_segs=n_segs, device=self.device, compile_mode="off"
        )
        return np.clip(ren.render_numpy(p_np, c_np)[0], 0.0, 1.0)

    @torch.no_grad()
    def render_latent(
        self, z: np.ndarray, class_id: int, render_size: int | None = None, n_segs: int = 24
    ) -> tuple[np.ndarray, list[Stroke]]:
        zt = torch.tensor(np.asarray(z, dtype=np.float32).reshape(1, -1), device=self.device)
        ct = torch.tensor([int(class_id)], dtype=torch.long, device=self.device)
        S = int(render_size if render_size is not None else self.decoder.image_size)
        p, c = self.decoder(zt, ct, render_size=S)
        strokes = self.decoder.strokes_from_tensors(p[0], c[0])
        img = self.render_params(p[0], c[0], render_size=S, n_segs=n_segs)
        return img, strokes

    def sample_novel_latent(
        self,
        rng: np.random.Generator,
        class_id: int,
        mode: str = "local_manifold",
        shrink: float = 0.80,
    ) -> tuple[np.ndarray, int]:
        """Muestrea un vector latente NUEVO dentro de la variedad aprendida de la clase.

        - `local_manifold`: elige un ancla y sus vecinos mas cercanos en espacio
          latente (misma pose/fondo/modo) e interpola + ruido suave, evitando
          mezclas borrosas de escenas incompatibles.
        - `slerp_manifold`: interpolacion entre 3 escenas aleatorias de la clase.
        - `gaussian`: muestreo gaussiano directo de la covarianza por clase.
        """
        idx = self.class_indices[class_id]
        if mode == "gaussian" or len(idx) < 4:
            eps = rng.normal(0.0, shrink, size=self.latents.shape[1]).astype(np.float32)
            z = self.class_mean[class_id] + self.class_cov_sqrt[class_id] @ eps
        elif mode == "local_manifold":
            anchor_pos = int(rng.integers(len(idx)))
            z_a = self.latents[idx[anchor_pos]]
            dists_a = np.linalg.norm(self.latents[idx] - z_a[None, :], axis=1)
            # Excluir el propio ancla y tomar vecinos cercanos (pos 1..k_nn)
            k_nn = min(6, len(idx) - 1)
            nn_order = np.argsort(dists_a)[1 : k_nn + 1]
            chosen = rng.choice(nn_order, size=min(2, len(nn_order)), replace=False)
            z_b = self.latents[idx[int(chosen[0])]]
            z_c = self.latents[idx[int(chosen[-1])]]
            w = rng.dirichlet([1.8, 1.5, 0.9]).astype(np.float32)
            z = w[0] * z_a + w[1] * z_b + w[2] * z_c
            # Perturbacion local proporcional a la distancia real al vecino
            local_scale = float(np.clip(dists_a[int(chosen[0])] * 0.14, 0.05, 0.45))
            z = z + rng.normal(0.0, local_scale, size=z.shape).astype(np.float32)
        else:
            picks = rng.choice(idx, size=3, replace=False)
            w = rng.dirichlet([1.6, 1.6, 0.8]).astype(np.float32)
            z_mix = w[0] * self.latents[picks[0]] + w[1] * self.latents[picks[1]] + w[2] * self.latents[picks[2]]
            eps = rng.normal(0.0, 0.22, size=self.latents.shape[1]).astype(np.float32)
            z = z_mix + self.class_cov_sqrt[class_id] @ eps
        # Misma norma que los latentes de train de la clase (el decoder se entreno ahi)
        radius = float(np.median(np.linalg.norm(self.latents[idx], axis=1)))
        z = z / (float(np.linalg.norm(z)) + 1e-8) * radius
        # Indice del vecino mas cercano en train (para verificacion de novedad)
        dists = np.linalg.norm(self.latents[idx] - z[None, :], axis=1)
        nn_idx = int(idx[int(np.argmin(dists))])
        return z.astype(np.float32), nn_idx

    def invert_image(
        self,
        target: np.ndarray,
        class_id: int,
        steps: int = 120,
        lr: float = 0.08,
        w_grad: float = 0.08,
        w_ms: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Invierte una imagen de test nunca vista optimizando SOLO z (decodificador fijo)."""
        if self.backend != "opencl":
            return self._invert_image_torch(
                target, class_id, steps=steps, lr=lr, w_grad=w_grad, w_ms=w_ms
            )
        S = self.decoder.image_size
        tgt = np.ascontiguousarray(np.clip(target, 0.0, 1.0), dtype=np.float32)
        renderer = OpenCLStrokeBatchRenderer(self.decoder.n_strokes, S, S, n_segs=16)

        z0 = self.class_mean[class_id].copy()
        z = torch.tensor(z0.reshape(1, -1), requires_grad=True)
        ct = torch.tensor([int(class_id)], dtype=torch.long)
        opt = torch.optim.Adam([z], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=0.01)

        best_mse = float("inf")
        best_z = z0.copy()
        max_norm = math.sqrt(float(self.decoder.latent_dim)) * 1.15

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            p, c = self.decoder(z, ct, render_size=S)
            gp, gc, ms, _ = renderer.forward_and_grad(
                p.detach().numpy(), c.detach().numpy(), tgt[None, ...],
                w_grad=w_grad, w_ms=w_ms,
            )
            if float(ms[0]) < best_mse:
                best_mse = float(ms[0])
                best_z = z.detach().numpy()[0].copy()
            p.backward(torch.tensor(gp), retain_graph=True)
            c.backward(torch.tensor(gc))
            opt.step()
            sched.step()
            with torch.no_grad():
                n = z.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                z.mul_(torch.clamp(max_norm / n, max=1.0))

        img, _ = self.render_latent(best_z, class_id, render_size=S, n_segs=24)
        loss = mse(img, tgt)
        return best_z, img, float(psnr(loss)), float(ssim_score(img, tgt))

    def _invert_image_torch(
        self,
        target: np.ndarray,
        class_id: int,
        steps: int = 120,
        lr: float = 0.08,
        w_grad: float = 0.08,
        w_ms: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Inversion latente con autograd PyTorch (CUDA o CPU), misma perdida TELAR."""
        S = self.decoder.image_size
        dev = self.device
        tgt = np.ascontiguousarray(np.clip(target, 0.0, 1.0), dtype=np.float32)
        tgt_t = torch.tensor(tgt[None], dtype=torch.float32, device=dev)
        renderer = TorchStrokeBatchRenderer(
            self.decoder.n_strokes, S, S, n_segs=16, device=dev, compile_mode="off"
        )
        z0 = self.class_mean[class_id].copy()
        z = torch.tensor(z0.reshape(1, -1), dtype=torch.float32, device=dev, requires_grad=True)
        ct = torch.tensor([int(class_id)], dtype=torch.long, device=dev)
        opt = torch.optim.Adam([z], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=0.01)

        best_mse = float("inf")
        best_z = z0.copy()
        max_norm = math.sqrt(float(self.decoder.latent_dim)) * 1.15

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            p, c = self.decoder(z, ct, render_size=S)
            img = renderer.render(p, c)
            loss = telar_loss_torch(img, tgt_t, w_grad=w_grad, w_ms=w_ms).sum()
            with torch.no_grad():
                cur_mse = float((img.detach() - tgt_t).pow(2).mean().item())
            if cur_mse < best_mse:
                best_mse = cur_mse
                best_z = z.detach().cpu().numpy()[0].copy()
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                n = z.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                z.mul_(torch.clamp(max_norm / n, max=1.0))

        img, _ = self.render_latent(best_z, class_id, render_size=S, n_segs=24)
        loss_np = mse(img, tgt)
        return best_z, img, float(psnr(loss_np)), float(ssim_score(img, tgt))

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "config": {
                    "latent_dim": self.decoder.latent_dim,
                    "n_classes": self.decoder.n_classes,
                    "n_strokes": self.decoder.n_strokes,
                    "hidden": self.decoder.hidden,
                    "image_size": self.decoder.image_size,
                    "n_layers": len(self.decoder.blocks),
                    "anchored": self.decoder.anchored,
                },
                "state_dict": {k: v.detach().cpu() for k, v in self.decoder.state_dict().items()},
                "latents": self.latents,
                "labels": self.labels,
                "class_names": self.class_names,
            },
            str(path),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        backend: str = "auto",
        device: str | torch.device | None = None,
    ) -> "TelarGLOModel":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        dec = BezierStrokeDecoder(
            latent_dim=cfg["latent_dim"],
            n_classes=cfg["n_classes"],
            n_strokes=cfg["n_strokes"],
            hidden=cfg["hidden"],
            image_size=cfg["image_size"],
            n_layers=cfg["n_layers"],
            anchored=cfg.get("anchored", False),
        )
        dec.load_state_dict(ckpt["state_dict"])
        return cls(
            dec, ckpt["latents"], ckpt["labels"], ckpt["class_names"],
            backend=backend, device=device,
        )
