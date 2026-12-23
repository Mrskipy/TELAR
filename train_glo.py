"""Entrena TELAR-GLO (Generative Latent Optimization sobre pinceladas Bezier).

A diferencia de `train_dataset.py` (que ajusta cada imagen por separado y agrupa
sus trazos con k-means), TELAR-GLO aprende una VARIEDAD LATENTE CONJUNTA donde
cada vector (z, clase) produce K pinceladas Bezier coordinadas entre si:
  - Sin difusion, sin GAN, sin VAE (sin encoder ni KL), sin autoregresion.
  - Cada imagen es 100% exposicion aditiva de trazos de luz (`sum_k mask_k * color_k`).
  - Backend automatico: CUDA (PyTorch, p. ej. Colab T4) > OpenCL GPU (Intel/AMD/NVIDIA) > CPU.
  - Al ser vectorial, las escenas generadas se pueden renderizar a 256x256 nitidas!

Uso:
    python train_glo.py --per-class 100 --size 64 --strokes 160 --epochs 90 --out out_glo
    python train_glo.py --backend cuda --per-class 500 --size 64 --strokes 160 --epochs 100 --out out_glo_5k
    # con TUS propias imagenes (subcarpetas = clases; carpeta plana = una clase):
    python train_glo.py --custom-dir custom_datasets/mi_dataset --backend cuda --strokes 128 --epochs 120 --out out_glo_custom
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from telar.dataset import (
    CLASSES,
    contact_sheet,
    load_custom_dataset,
    load_samples,
    resize_sample,
)
from telar.engine import mse, psnr, save_png, to_uint8
from telar.gallery import build_gallery
from telar.glo import (
    BezierStrokeDecoder,
    OpenCLStrokeBatchRenderer,
    TelarGLOModel,
    resolve_backend,
)
from telar.gpu import gpu_available, gpu_info, ssim_score
from telar.torch_render import TorchStrokeBatchRenderer, telar_loss_torch


def _utf8_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def save_compare(a: np.ndarray, b: np.ndarray, path: Path) -> None:
    from PIL import Image

    ua = to_uint8(a)
    ub = to_uint8(b)
    gap = np.full((ua.shape[0], 4, 3), 235, dtype=np.uint8)
    Image.fromarray(np.concatenate([ua, gap, ub], axis=1)).save(path)


def save_morph_strip(
    model: TelarGLOModel,
    pairs: list[tuple[int, int, int, int, str]],
    path: Path,
    steps: int = 8,
    render_size: int = 96,
) -> None:
    """Genera una tira de transiciones suaves en espacio latente de pinceladas."""
    from PIL import Image, ImageDraw

    pad = 4
    label_h = 16
    rows = len(pairs)
    W = steps * (render_size + pad) + pad
    H = rows * (render_size + label_h + pad) + pad
    sheet = Image.new("RGB", (W, H), (10, 12, 18))
    draw = ImageDraw.Draw(sheet)

    for r, (i1, c1, i2, c2, title) in enumerate(pairs):
        z1 = model.latents[i1]
        z2 = model.latents[i2]
        n1 = float(np.linalg.norm(z1)) + 1e-8
        n2 = float(np.linalg.norm(z2)) + 1e-8
        r_target = 0.5 * (n1 + n2)
        u1 = z1 / n1
        u2 = z2 / n2
        dot = float(np.clip(np.dot(u1, u2), -0.999, 0.999))
        omega = math.acos(dot)
        ce1 = model.decoder.class_emb.weight.detach().cpu().numpy()[c1]
        ce2 = model.decoder.class_emb.weight.detach().cpu().numpy()[c2]
        dev = model.device

        for s in range(steps):
            t = s / float(max(1, steps - 1))
            if omega < 1e-3:
                zt = (1.0 - t) * z1 + t * z2
            else:
                zt = (
                    math.sin((1.0 - t) * omega) / math.sin(omega) * u1
                    + math.sin(t * omega) / math.sin(omega) * u2
                ) * r_target
            # Interpolacion suave tambien de embedding de clase si cambia de clase
            with torch.no_grad():
                z_ten = torch.tensor(zt.reshape(1, -1), dtype=torch.float32, device=dev)
                if c1 == c2:
                    p, col = model.decoder(
                        z_ten, torch.tensor([c1], dtype=torch.long, device=dev), render_size=render_size
                    )
                else:
                    ce = torch.tensor(
                        ((1.0 - t) * ce1 + t * ce2).reshape(1, -1), dtype=torch.float32, device=dev
                    )
                    p, col = model.decoder.decode_embedding(z_ten, ce, render_size=render_size)
            img = model.render_params(p[0], col[0], render_size=render_size, n_segs=24)
            x = pad + s * (render_size + pad)
            y = pad + r * (render_size + label_h + pad)
            sheet.paste(Image.fromarray(to_uint8(img)), (x, y))
            if s == 0:
                draw.text((x + 2, y + render_size + 2), title, fill=(195, 200, 218))
    sheet.save(path)


def main() -> int:
    _utf8_stdout()
    parser = argparse.ArgumentParser(description="Entrena TELAR-GLO en GPU (CUDA/OpenCL/CPU)")
    parser.add_argument("--custom-dir", type=str, default="", help="entrena con TUS imagenes: carpeta con subcarpetas por clase (o plana = una sola clase)")
    parser.add_argument("--fit-mode", type=str, default="crop", choices=["crop", "stretch"], help="imagenes custom no cuadradas: crop=recorte central, stretch=estirar")
    parser.add_argument("--default-class", type=str, default="custom", help="nombre de clase para imagenes sueltas en --custom-dir")
    parser.add_argument("--dataset-name", type=str, default="", help="nombre del dataset custom para la galeria")
    parser.add_argument("--per-class", type=int, default=100, help="imagenes de train por clase (solo CIFAR-10; max 1000 en data_batch_1)")
    parser.add_argument("--size", type=int, default=64, help="resolucion de entrenamiento (render vectorial sirve a cualquier tamano)")
    parser.add_argument("--strokes", type=int, default=96, help="pinceladas Bezier por escena")
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-dec", type=float, default=2.2e-3)
    parser.add_argument("--lr-z", type=float, default=0.10)
    parser.add_argument("--z-noise", type=float, default=0.05, help="ruido latente en train para suavizar la variedad")
    parser.add_argument("--w-grad", type=float, default=0.06)
    parser.add_argument("--w-ms", type=float, default=0.25)
    parser.add_argument("--n-segs", type=int, default=14)
    parser.add_argument("--compile", type=str, default="auto", choices=["auto", "on", "off"],
                        help="torch.compile (Inductor/Triton) para el render PyTorch: auto=si CUDA, off=eager")
    parser.add_argument("--eval-per-class", type=int, default=2, help="imagenes de test nunca vistas para inversion latente (en --custom-dir se reservan del final; 0 = ninguna)")
    parser.add_argument("--invert-steps", type=int, default=120)
    parser.add_argument("--gen-per-class", type=int, default=3)
    parser.add_argument("--hr-size", type=int, default=256, help="tamano vectorial de alta resolucion para muestras destacadas")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "opencl", "cpu"],
                        help="auto: CUDA > OpenCL > CPU; cuda para Colab T4; opencl para Intel/AMD con pyopencl")
    parser.add_argument("--out", type=str, default="out_glo")
    parser.add_argument("--init-from", type=str, default="", help="checkpoint TELAR-GLO del que inicializar decoder y latentes")
    parser.add_argument("--save-every", type=int, default=20, help="guardar checkpoint parcial cada N epocas (0 = desactivado)")
    args = parser.parse_args()

    try:
        backend = resolve_backend(args.backend)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1
    device = torch.device("cuda" if backend == "cuda" else "cpu")
    if backend == "opencl":
        devname = gpu_info().name
        backend_desc = f"opencl ({devname})"
    elif backend == "cuda":
        devname = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        backend_desc = f"cuda ({devname}, {mem:.0f} MB)"
    else:
        devname = "CPU"
        backend_desc = "cpu (PyTorch)"
        print("AVISO: sin GPU CUDA/OpenCL; se entrena en CPU (lento).")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("== Hardware ================================================")
    print(f"  Backend: {backend_desc}")

    print("\n== Datos ===================================================")
    custom_folder: Path | None = None
    if args.custom_dir:
        custom_folder = Path(args.custom_dir)
        try:
            train_raw, test_raw, class_names = load_custom_dataset(
                custom_folder,
                size=args.size,
                eval_per_class=args.eval_per_class,
                fit_mode=args.fit_mode,
                default_class=args.default_class,
            )
        except Exception as exc:
            print(f"ERROR: {exc}")
            return 1
        dataset_name = args.dataset_name.strip() or custom_folder.name
    else:
        train_raw = load_samples("data", split="train", per_class=args.per_class, seed=args.seed, verbose=True)
        test_raw = load_samples("data", split="test", per_class=args.eval_per_class, seed=args.seed + 101, verbose=False)
        class_names = list(CLASSES)
        dataset_name = "CIFAR-10"
    N = len(train_raw)
    if N == 0:
        print("ERROR: no hay imagenes de entrenamiento.")
        return 1
    images = np.stack([resize_sample(s["image"], args.size) for s in train_raw], axis=0).astype(np.float32)
    labels = np.array([int(s["label"]) for s in train_raw], dtype=np.int64)
    if custom_folder is not None:
        shown = ", ".join(class_names[:8]) + ("..." if len(class_names) > 8 else "")
        print(f"  dataset: {dataset_name} ({custom_folder}) | {len(class_names)} clase(s): {shown}")
        print(f"  train: {N} imgs @ {args.size}x{args.size} | test: {len(test_raw)} imgs | K={args.strokes} trazos")
    else:
        print(f"  train: {N} imgs ({args.per_class}/clase) @ {args.size}x{args.size} | test: {len(test_raw)} imgs | K={args.strokes} trazos")

    decoder = BezierStrokeDecoder(
        latent_dim=args.latent_dim,
        n_classes=len(class_names),
        n_strokes=args.strokes,
        hidden=args.hidden,
        image_size=args.size,
        n_layers=args.layers,
    ).to(device)
    n_params = sum(p.numel() for p in decoder.parameters())
    print(f"  StrokeDecoder: {n_params:,} parametros -> {args.strokes} pinceladas Bezier (cero pixeles!)")

    # Latentes por imagen en la esfera de radio sqrt(latent_dim)
    z_init = rng.normal(0.0, 1.0, size=(N, args.latent_dim)).astype(np.float32)
    z_init /= np.linalg.norm(z_init, axis=1, keepdims=True) + 1e-8
    radius = math.sqrt(float(args.latent_dim))
    z_init *= radius * 0.5
    latents = torch.nn.Parameter(torch.tensor(z_init, device=device))

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        compat = (
            cfg.get("latent_dim") == args.latent_dim
            and cfg.get("n_classes") == len(class_names)
            and cfg.get("n_strokes") == args.strokes
            and cfg.get("hidden") == args.hidden
            and cfg.get("image_size") == args.size
            and cfg.get("n_layers") == args.layers
            and bool(cfg.get("anchored", False))
        )
        if not compat:
            print(
                "  AVISO: checkpoint incompatible con la arquitectura pedida; "
                "se ignora --init-from"
            )
        else:
            decoder.load_state_dict(ckpt["state_dict"])
            saved_lat = np.asarray(ckpt["latents"], dtype=np.float32)
            saved_lab = np.asarray(ckpt["labels"], dtype=np.int64)
            if saved_lat.shape == z_init.shape and np.array_equal(saved_lab, labels):
                with torch.no_grad():
                    latents.copy_(torch.tensor(saved_lat, device=device))
                print(f"  init-from: decoder + {N} latentes cargados de {args.init_from}")
            else:
                print(
                    f"  init-from: decoder cargado de {args.init_from}; "
                    "latentes nuevos (cambia el conjunto de imagenes)"
                )

    def save_partial(path: Path) -> None:
        torch.save(
            {
                "config": {
                    "latent_dim": decoder.latent_dim,
                    "n_classes": decoder.n_classes,
                    "n_strokes": decoder.n_strokes,
                    "hidden": decoder.hidden,
                    "image_size": decoder.image_size,
                    "n_layers": len(decoder.blocks),
                    "anchored": decoder.anchored,
                },
                "state_dict": {k: v.detach().cpu() for k, v in decoder.state_dict().items()},
                "latents": latents.detach().cpu().numpy().copy(),
                "labels": labels,
                "class_names": class_names,
            },
            str(path),
        )

    opt = torch.optim.Adam(decoder.parameters(), lr=args.lr_dec)
    # SparseAdam: solo actualiza los latentes del batch (Adam movia tambien el resto)
    opt_z = torch.optim.SparseAdam([latents], lr=args.lr_z)
    scheds = [
        torch.optim.lr_scheduler.CosineAnnealingLR(
            o, T_max=max(1, args.epochs), eta_min=args.lr_dec * 0.12
        )
        for o in (opt, opt_z)
    ]
    if backend == "opencl":
        renderer = OpenCLStrokeBatchRenderer(args.strokes, args.size, args.size, n_segs=args.n_segs)
        images_t = None
        print("\n== Entrenamiento TELAR-GLO (PyTorch + OpenCL GPU) ==========")
    else:
        renderer = TorchStrokeBatchRenderer(
            args.strokes, args.size, args.size, n_segs=args.n_segs, device=device,
            compile_mode=args.compile,
        )
        images_t = torch.tensor(images, dtype=torch.float32, device=device)
        print(f"\n== Entrenamiento TELAR-GLO (PyTorch {backend.upper()}: {devname}) ======")

    K = args.strokes
    n_wash = max(8, int(round(K * 0.16)))
    n_mid = max(16, int(round(K * 0.44)))
    band_gain = np.ones((1, K, 1), dtype=np.float32)
    band_gain[:, :n_wash, :] = 0.65
    band_gain[:, n_wash : n_wash + n_mid, :] = 1.65
    band_gain[:, n_wash + n_mid :, :] = 2.40
    band_gain_t = torch.tensor(band_gain, device=device)

    history = []
    max_norm = radius * 1.15
    t_train = time.time()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        perm = rng.permutation(N)
        ep_mses = []
        for start in range(0, N, args.batch_size):
            idx = perm[start : start + args.batch_size]
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            z_b = torch.nn.functional.embedding(idx_t, latents, sparse=True)
            if args.z_noise > 0.0:
                noise_scale = args.z_noise * max(0.15, 1.0 - 0.7 * (epoch / max(1, args.epochs)))
                z_b = z_b + torch.randn_like(z_b) * noise_scale
            c_b = torch.tensor(labels[idx], dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            opt_z.zero_grad(set_to_none=True)
            p_b, col_b = decoder(z_b, c_b, render_size=args.size)

            if backend == "opencl":
                tgt_b = images[idx]
                gp, gc, ms, _ = renderer.forward_and_grad(
                    p_b.detach().numpy(),
                    col_b.detach().numpy(),
                    tgt_b,
                    w_grad=args.w_grad,
                    w_ms=args.w_ms,
                )
                gp_bal = np.clip(gp * band_gain, -0.05, 0.05)
                gc_bal = np.clip(gc * band_gain, -0.08, 0.08)
                # Backprop exacto desde gradientes fisicos OpenCL hacia StrokeDecoder y z_i
                torch.autograd.backward(
                    [p_b, col_b],
                    [torch.tensor(gp_bal), torch.tensor(gc_bal)],
                )
            else:
                tgt_b = images_t[idx_t]
                img_b = renderer.render(p_b, col_b)  # (B, H, W, 3) diferenciable
                with torch.no_grad():
                    ms = (img_b - tgt_b).pow(2).mean(dim=(1, 2, 3)).cpu().numpy()
                loss = telar_loss_torch(
                    img_b, tgt_b, w_grad=args.w_grad, w_ms=args.w_ms
                ).sum()
                # Gradiente fisico exacto via autograd PyTorch (CUDA/CPU)
                gp, gc = torch.autograd.grad(loss, (p_b, col_b))
                # Boost suave en trazos finos/medios para que los washes grandes no los acallen
                gp_bal = torch.clamp(gp * band_gain_t, -0.05, 0.05)
                gc_bal = torch.clamp(gc * band_gain_t, -0.08, 0.08)
                torch.autograd.backward([p_b, col_b], [gp_bal, gc_bal])
                del img_b, loss, gp, gc

            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 10.0)
            opt.step()
            opt_z.step()

            # Proyeccion real (sin bug de copia por advanced indexing) a la esfera
            with torch.no_grad():
                zb_upd = latents.data[idx_t]
                nrm = zb_upd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                scale = torch.clamp(max_norm / nrm, max=1.0)
                latents.data[idx_t] = zb_upd * scale

            ep_mses.extend(ms.tolist())

        for sched in scheds:
            sched.step()
        mean_mse = float(np.mean(ep_mses))
        ep_psnr = float(psnr(mean_mse))
        ep_secs = time.time() - t_ep
        history.append({"epoch": epoch, "mse": mean_mse, "psnr": ep_psnr, "secs": ep_secs})
        if args.save_every > 0 and epoch % args.save_every == 0 and epoch < args.epochs:
            save_partial(out / "telar_glo_last.pt")
        if epoch == 1 or epoch % max(1, args.epochs // 12) == 0 or epoch == args.epochs:
            elapsed = time.time() - t_train
            eta = (elapsed / epoch) * (args.epochs - epoch)
            print(
                f"  ep {epoch:>3}/{args.epochs} | MSE {mean_mse:.5f} | PSNR {ep_psnr:5.2f} dB "
                f"| {ep_secs:4.2f}s/ep | ETA {eta:5.1f}s"
            )

    train_secs = time.time() - t_train
    model = TelarGLOModel(
        decoder, latents.detach().cpu().numpy(), labels, class_names,
        backend=backend, device=device,
    )
    ckpt_path = out / "telar_glo.pt"
    model.save(ckpt_path)

    print("\n== 1. Reconstrucciones de train (2 por clase) ==============")
    tr_psnrs, tr_ssims = [], []
    eval_train_imgs, eval_train_names = [], []
    for cls in range(len(class_names)):
        cidx = np.where(labels == cls)[0]
        # Medir muestra de hasta 10/clase para reporte solido rapido
        for j, i in enumerate(cidx[: min(10, len(cidx))]):
            img, _ = model.render_latent(model.latents[i], cls, render_size=args.size, n_segs=24)
            loss = mse(img, images[i])
            tr_psnrs.append(float(psnr(loss)))
            tr_ssims.append(float(ssim_score(img, images[i])))
            if j < 2:
                eval_train_imgs.append(images[i])
                eval_train_names.append(f"real {class_names[cls]}")
                eval_train_imgs.append(img)
                eval_train_names.append(f"GLO {psnr(loss):.1f}dB")
    contact_sheet(eval_train_imgs, eval_train_names, out / "train_real_vs_glo.png", cols=4, cell=96)
    print(f"  TRAIN (muestra {len(tr_psnrs)} imgs): PSNR {np.mean(tr_psnrs):.2f} dB | SSIM {np.mean(tr_ssims):.4f}")

    print("\n== 2. Inversion latente en TEST (nunca vistas) =============")
    test_rows = []
    t_imgs, t_names = [], []
    if test_raw:
        for i, s in enumerate(test_raw):
            tgt = resize_sample(s["image"], args.size)
            cls = int(s["label"])
            _, inv_img, p_db, ss = model.invert_image(
                tgt, cls, steps=args.invert_steps, w_grad=args.w_grad, w_ms=args.w_ms
            )
            test_rows.append({"i": i, "name": s["name"], "psnr": p_db, "ssim": ss})
            if i < 10:
                t_imgs.append(tgt)
                t_names.append(f"test {s['name'][:16]}")
                t_imgs.append(inv_img)
                t_names.append(f"inv {p_db:.1f}dB")
            print(f"  [{i + 1:>2}/{len(test_raw)}] {s['name']:<8} PSNR {p_db:5.2f} dB | SSIM {ss:.3f}")
        contact_sheet(t_imgs, t_names, out / "test_inversion.png", cols=4, cell=96)
        test_psnr = float(np.mean([r["psnr"] for r in test_rows]))
        test_ssim = float(np.mean([r["ssim"] for r in test_rows]))
        print(f"  TEST MEDIA ({len(test_rows)} imgs): PSNR {test_psnr:.2f} dB | SSIM {test_ssim:.4f}")
    else:
        test_psnr = None
        test_ssim = None
        print("  (sin imagenes de test: usa --eval-per-class 0 o clases con >= 2 imagenes)")

    print("\n== 3. Generacion NUEVA por clase (+ vecino mas cercano) ====")
    gen_imgs, gen_names = [], []
    nn_imgs, nn_names = [], []
    hr_saved = []
    for cls, cname in enumerate(class_names):
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", cname).strip("_") or f"clase{cls}"
        for j in range(args.gen_per_class):
            mode = "local_manifold" if j < args.gen_per_class - 1 else "gaussian"
            z_new, nn_idx = model.sample_novel_latent(rng, cls, mode=mode, shrink=0.72)
            img, _ = model.render_latent(z_new, cls, render_size=args.size, n_segs=24)
            gen_imgs.append(img)
            tag = "local" if mode == "local_manifold" else "gauss"
            gen_names.append(f"{cname} {tag}")
            if j == 0:
                nn_imgs.append(img)
                nn_names.append(f"gen {cname}")
                nn_imgs.append(images[nn_idx])
                nn_names.append("vecino train")
                # Render vectorial de alta resolucion (256x256 o --hr-size)
                hr_img, _ = model.render_latent(z_new, cls, render_size=args.hr_size, n_segs=30)
                hr_path = out / f"generada_hd_{safe_name}.png"
                save_png(hr_img, str(hr_path))
                hr_saved.append(str(hr_path))
    if gen_imgs:
        contact_sheet(gen_imgs, gen_names, out / "generadas_por_clase.png", cols=max(3, args.gen_per_class * 2), cell=112)
        contact_sheet(nn_imgs, nn_names, out / "novedad_vs_vecino_train.png", cols=4, cell=96)
    # Hoja de muestras HD
    if hr_saved:
        from PIL import Image
        hd_arrs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in hr_saved]
        contact_sheet(hd_arrs, [c for c in class_names[: len(hd_arrs)]], out / "generadas_hd_256.png", cols=5, cell=140)

    print("\n== 4. Morphs suaves en espacio de pinceladas ===============")
    morph_pairs = []
    for cls in range(len(class_names)):
        cidx = np.where(labels == cls)[0]
        if len(cidx) >= 2:
            morph_pairs.append((int(cidx[0]), cls, int(cidx[1]), cls, class_names[cls]))
        if len(morph_pairs) >= 5:
            break
    # Un morph entre clases distintas si hay >= 2 clases
    if len(class_names) >= 2:
        idx0 = np.where(labels == 0)[0]
        idx1 = np.where(labels == 1)[0]
        if len(idx0) and len(idx1):
            morph_pairs.append((int(idx0[0]), 0, int(idx1[0]), 1, f"{class_names[0]}->{class_names[1]}"))
    if morph_pairs:
        save_morph_strip(model, morph_pairs, out / "morphs_latentes.png", steps=8, render_size=96)

    report = {
        "model": f"TELAR-GLO (BezierStrokeDecoder + {backend.upper()})",
        "backend": backend_desc,
        "dataset": dataset_name,
        "custom_dir": str(custom_folder) if custom_folder is not None else None,
        "classes": class_names,
        "config": vars(args),
        "n_params": int(n_params),
        "train_count": N,
        "train_secs": float(train_secs),
        "train_psnr_sample_mean": float(np.mean(tr_psnrs)),
        "train_ssim_sample_mean": float(np.mean(tr_ssims)),
        "test_inversion": test_rows,
        "test_psnr_mean": test_psnr,
        "test_ssim_mean": test_ssim,
        "history": history,
        "checkpoint": str(ckpt_path),
        "total_secs": float(time.time() - t_all),
    }
    (out / "metricas_glo.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if custom_folder is not None:
        src_desc = f"{N} imagenes propias ({dataset_name}, {len(class_names)} clase(s))"
    else:
        src_desc = f"{N} imagenes reales de CIFAR-10"
    if test_psnr is not None:
        test_desc = f"Test inversion PSNR {test_psnr:.2f} dB."
    else:
        test_desc = "Sin test de inversion (eval-per-class=0 o <2 imgs/clase)."
    html = build_gallery(
        out,
        title="TELAR-GLO / Generador de Pinceladas de Luz",
        subtitle=(
            f"Variedad latente conjunta aprendida sobre {src_desc} "
            f"en {backend_desc}: {args.strokes} pinceladas Bezier vectoriales "
            f"por escena, sin difusion, sin GAN, sin VAE y sin decodificador de pixeles. "
            f"Train PSNR {report['train_psnr_sample_mean']:.2f} dB (SSIM {report['train_ssim_sample_mean']:.3f}) | "
            f"{test_desc}"
        ),
    )
    print(f"\nCheckpoint: {ckpt_path.resolve()}")
    print(f"Metricas:   {(out / 'metricas_glo.json').resolve()}")
    print(f"Galeria:    {html.resolve()}")
    print(f"Tiempo total: {report['total_secs']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
