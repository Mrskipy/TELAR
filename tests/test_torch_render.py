"""Verificación del renderizador PyTorch (`telar/torch_render.py`).

Uso:
    python tests/test_torch_render.py

Comprueba:
1. `gradcheck` en doble precisión del forward/backward analítico (B=1 y B=2).
2. Si hay GPU OpenCL disponible (`pyopencl`), compara forward, pérdida y
   gradientes contra `OpenCLStrokeBatchRenderer` (misma matemática) y, si hay
   checkpoint TELAR-GLO, compara el render de una escena real entre backends.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from telar.torch_render import TorchStrokeBatchRenderer, _StrokeRenderTorch, telar_loss_torch


def test_gradcheck() -> None:
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    H = W = 8
    ns = 3
    for B in (1, 2):
        K = 3
        p = torch.tensor(rng.uniform(1.0, 7.0, size=(B, K, 9)), dtype=torch.float64, requires_grad=True).clone()
        with torch.no_grad():
            p[..., 8] = torch.tensor(rng.uniform(1.0, 2.5, size=(B, K)), dtype=torch.float64)
        c = torch.tensor(rng.uniform(0.05, 0.5, size=(B, K, 3)), dtype=torch.float64, requires_grad=True)
        tgt = torch.tensor(rng.uniform(0.0, 0.5, size=(B, H, W, 3)), dtype=torch.float64)

        def fn(p_, c_):
            return _StrokeRenderTorch.apply(p_.contiguous(), c_.contiguous(), H, W, ns, 2, False)

        assert torch.autograd.gradcheck(fn, (p, c), eps=1e-6, atol=1e-4, rtol=1e-3)
        assert torch.autograd.gradcheck(
            lambda a, b: telar_loss_torch(fn(a, b), tgt, 0.08, 0.25).sum(),
            (p, c),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
        print(f"  [OK] gradcheck B={B} (render + perdida multi-escala)")


def test_against_opencl() -> None:
    try:
        from telar.glo import OpenCLStrokeBatchRenderer
        from telar.gpu import gpu_available
    except Exception as exc:  # pragma: no cover
        print(f"  [SKIP] OpenCL no importable: {exc}")
        return
    if not gpu_available():
        print("  [SKIP] GPU OpenCL no disponible en esta maquina")
        return
    rng = np.random.default_rng(1)
    B, K, S, ns = 2, 10, 64, 14
    P = np.zeros((B, K, 9), dtype=np.float32)
    for b in range(B):
        P[b, :, 0:2] = rng.uniform(8, S - 8, size=(K, 2))
        P[b, :, 2:4] = P[b, :, 0:2] + rng.uniform(-12, 12, size=(K, 2))
        P[b, :, 4:6] = P[b, :, 0:2] + rng.uniform(-12, 12, size=(K, 2))
        P[b, :, 6:8] = P[b, :, 0:2] + rng.uniform(-12, 12, size=(K, 2))
        P[b, :, 8] = rng.uniform(2.5, 7.0, size=K)
    C = rng.uniform(0.05, 0.4, size=(B, K, 3)).astype(np.float32)
    T = rng.uniform(0.0, 0.4, size=(B, S, S, 3)).astype(np.float32)

    tr = TorchStrokeBatchRenderer(K, S, S, n_segs=ns, device="cpu", chunk=3, compile_mode="off")
    ocl = OpenCLStrokeBatchRenderer(K, S, S, n_segs=ns)
    gp_o, gc_o, ms_o, _ = ocl.forward_and_grad(P, C, T, w_grad=0.08, w_ms=0.25)
    gp_t, gc_t, ms_t, _ = tr.forward_and_grad(P, C, T, w_grad=0.08, w_ms=0.25)
    d_mse = float(np.abs(ms_o - ms_t).max())
    d_gc = float(np.abs(gc_o - gc_t).max())
    d_gp = float(np.abs(gp_o - gp_t).max())
    print(f"  PyTorch CPU vs OpenCL: MSE diff {d_mse:.2e} | grad color {d_gc:.2e} | grad params {d_gp:.2e}")
    assert d_mse < 1e-4 and d_gc < 5e-3 and d_gp < 5e-3

    # Escena real TELAR-GLO renderizada con ambos backends (si hay checkpoint)
    for ckpt in (ROOT / "checkpoints" / "telar_glo_1k.pt", ROOT / "out_glo_1k" / "telar_glo.pt"):
        if ckpt.exists():
            from telar.glo import TelarGLOModel

            m_cpu = TelarGLOModel.load(ckpt, backend="cpu")
            m_ocl = TelarGLOModel.load(ckpt, backend="opencl")
            z, cls = m_cpu.latents[0], int(m_cpu.labels[0])
            a, _ = m_cpu.render_latent(z, cls, render_size=64, n_segs=24)
            b, _ = m_ocl.render_latent(z, cls, render_size=64, n_segs=24)
            mse_ab = float(((a - b) ** 2).mean())
            psnr_ab = 10.0 * np.log10(1.0 / max(mse_ab, 1e-12))
            print(f"  Escena TELAR-GLO 64px CPU vs OpenCL: PSNR entre backends {psnr_ab:.2f} dB")
            assert psnr_ab > 50.0
            break


if __name__ == "__main__":
    print("== Gradcheck en doble precision ==")
    test_gradcheck()
    print("== Comparacion contra renderizador OpenCL ==")
    test_against_opencl()
    print("TODO OK")
