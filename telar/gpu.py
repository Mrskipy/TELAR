"""Aceleracion GPU via OpenCL para TELAR (compatible con Intel Iris Xe / AMD / NVIDIA).

Implementa el mismo paradigma fisico de TELAR —exposicion aditiva de trazos
de luz sobre lienzo negro— usando capsulas gaussianas suaves a lo largo de
curvas de Bezier cubicas:

    imagen(x, y) = clip( sum_k  exp(-0.5 * d(x, y, Bezier_k)^2 / sigma_k^2) * color_k, 0, 1 )

Ventajas frente al splat discreto en CPU:
1. Brillo uniforme a lo largo de toda la curva (sin puntos brillantes ni huecos).
2. Gradientes analiticos exactos (teorema de la envolvente) para p0..p3, sigma y color.
3. Evaluacion paralela de cientos/miles de candidatos en GPU (matching pursuit).
4. Refinamiento Adam completo en GPU (forward + perdida multi-escala/bordes + backward + Adam).

Si OpenCL no esta disponible, `HAS_GPU` es False y los llamadores pueden
caer limpiamente al motor CPU.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .brush import Stroke, edge_cdf, gradient_maps, jitter_stroke, resize_target
from .engine import mse, psnr, residual_cdf

try:
    import pyopencl as cl

    HAS_OPENCL = True
except Exception:  # pragma: no cover
    cl = None  # type: ignore
    HAS_OPENCL = False


_CL_SOURCE = r"""
#define MAX_SEGS 32
#define WG_SIZE 64

inline void eval_bezier(
    float p0x, float p0y, float p1x, float p1y,
    float p2x, float p2y, float p3x, float p3y,
    float t, float *ox, float *oy
) {
    float mt = 1.0f - t;
    float b0 = mt * mt * mt;
    float b1 = 3.0f * mt * mt * t;
    float b2 = 3.0f * mt * t * t;
    float b3 = t * t * t;
    *ox = b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x;
    *oy = b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y;
}

inline void build_poly_and_bbox(
    __global const float *params, // (N, 9)
    int idx,
    int n_segs,
    int H, int W,
    float pad_sigmas,
    __local float *qx,
    __local float *qy,
    int *x0, int *x1, int *y0, int *y1,
    float *sigma_out
) {
    int base = idx * 9;
    float p0x = params[base + 0], p0y = params[base + 1];
    float p1x = params[base + 2], p1y = params[base + 3];
    float p2x = params[base + 4], p2y = params[base + 5];
    float p3x = params[base + 6], p3y = params[base + 7];
    float sigma = fmax(params[base + 8], 0.30f);
    *sigma_out = sigma;

    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
    float inv_s = 1.0f / (float)n_segs;
    for (int i = 0; i <= n_segs; ++i) {
        float px, py;
        eval_bezier(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, (float)i * inv_s, &px, &py);
        qx[i] = px;
        qy[i] = py;
        minx = fmin(minx, px);
        maxx = fmax(maxx, px);
        miny = fmin(miny, py);
        maxy = fmax(maxy, py);
    }
    float pad = ceil(pad_sigmas * sigma);
    *x0 = max(0, (int)floor(minx - pad));
    *x1 = min(W - 1, (int)ceil(maxx + pad));
    *y0 = max(0, (int)floor(miny - pad));
    *y1 = min(H - 1, (int)ceil(maxy + pad));
}

// -------------------------------------------------------------------------
// 1. Evaluacion paralela de candidatos (Matching Pursuit): 1 WG por candidato
// -------------------------------------------------------------------------
__kernel void eval_candidates(
    __global const float *cand_params, // (N, 9)
    __global const float *residual,    // (H*W*3)
    const int H,
    const int W,
    const int n_segs,
    __global float *out_gain,          // (N)
    __global float *out_proj           // (N, 3)
) {
    int cid = get_group_id(0);
    int lid = get_local_id(0);

    __local float qx[MAX_SEGS + 1];
    __local float qy[MAX_SEGS + 1];
    __local int bounds[4];
    __local float l_sigma;

    if (lid == 0) {
        int x0, x1, y0, y1;
        float sig;
        build_poly_and_bbox(cand_params, cid, n_segs, H, W, 3.0f, qx, qy, &x0, &x1, &y0, &y1, &sig);
        bounds[0] = x0; bounds[1] = x1; bounds[2] = y0; bounds[3] = y1;
        l_sigma = sig;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int x0 = bounds[0], x1 = bounds[1], y0 = bounds[2], y1 = bounds[3];
    float sigma = l_sigma;
    float inv2s2 = 0.5f / (sigma * sigma);

    float denom = 0.0f;
    float nr = 0.0f, ng = 0.0f, nb = 0.0f;

    if (x0 <= x1 && y0 <= y1) {
        int bw = x1 - x0 + 1;
        int bh = y1 - y0 + 1;
        int total = bw * bh;
        for (int p = lid; p < total; p += WG_SIZE) {
            int dy = p / bw;
            int dx = p - dy * bw;
            float fx = (float)(x0 + dx);
            float fy = (float)(y0 + dy);

            float best_d2 = 1e20f;
            for (int s = 0; s < n_segs; ++s) {
                float ax = qx[s], ay = qy[s];
                float abx = qx[s + 1] - ax;
                float aby = qy[s + 1] - ay;
                float apx = fx - ax;
                float apy = fy - ay;
                float ab2 = abx * abx + aby * aby;
                float u = (ab2 > 1e-10f) ? clamp((apx * abx + apy * aby) / ab2, 0.0f, 1.0f) : 0.0f;
                float dxp = apx - u * abx;
                float dyp = apy - u * aby;
                float d2 = dxp * dxp + dyp * dyp;
                best_d2 = fmin(best_d2, d2);
            }
            float m = exp(-best_d2 * inv2s2);
            if (m > 1e-4f) {
                int off = ((y0 + dy) * W + (x0 + dx)) * 3;
                denom += m * m;
                nr += m * residual[off + 0];
                ng += m * residual[off + 1];
                nb += m * residual[off + 2];
            }
        }
    }

    __local float s_den[WG_SIZE];
    __local float s_nr[WG_SIZE];
    __local float s_ng[WG_SIZE];
    __local float s_nb[WG_SIZE];
    s_den[lid] = denom;
    s_nr[lid] = nr;
    s_ng[lid] = ng;
    s_nb[lid] = nb;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = WG_SIZE / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            s_den[lid] += s_den[lid + stride];
            s_nr[lid] += s_nr[lid + stride];
            s_ng[lid] += s_ng[lid + stride];
            s_nb[lid] += s_nb[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        float d = s_den[0];
        if (d > 1e-9f) {
            float pr = fmax(0.0f, s_nr[0] / d);
            float pg = fmax(0.0f, s_ng[0] / d);
            float pb = fmax(0.0f, s_nb[0] / d);
            out_proj[cid * 3 + 0] = pr;
            out_proj[cid * 3 + 1] = pg;
            out_proj[cid * 3 + 2] = pb;
            out_gain[cid] = (pr * pr + pg * pg + pb * pb) * d;
        } else {
            out_proj[cid * 3 + 0] = 0.0f;
            out_proj[cid * 3 + 1] = 0.0f;
            out_proj[cid * 3 + 2] = 0.0f;
            out_gain[cid] = 0.0f;
        }
    }
}

// -------------------------------------------------------------------------
// 1b. Resta exacta de un trazo elegido del residuo directamente en GPU
// -------------------------------------------------------------------------
__kernel void subtract_stroke(
    __global const float *best_p, // (9)
    __global const float *best_c, // (3)
    const int H,
    const int W,
    const int n_segs,
    __global float *residual      // (H*W*3) in-place
) {
    int pix = get_global_id(0);
    if (pix >= H * W) return;

    __local float qx[MAX_SEGS + 1];
    __local float qy[MAX_SEGS + 1];
    __local int bounds[4];
    __local float l_sigma;
    if (get_local_id(0) == 0) {
        int x0, x1, y0, y1;
        float sig;
        build_poly_and_bbox(best_p, 0, n_segs, H, W, 3.5f, qx, qy, &x0, &x1, &y0, &y1, &sig);
        bounds[0] = x0; bounds[1] = x1; bounds[2] = y0; bounds[3] = y1;
        l_sigma = sig;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int y = pix / W;
    int x = pix - y * W;
    if (x < bounds[0] || x > bounds[1] || y < bounds[2] || y > bounds[3]) return;

    float sigma = l_sigma;
    float inv2s2 = 0.5f / (sigma * sigma);
    float fx = (float)x, fy = (float)y;
    float best_d2 = 1e20f;
    for (int s = 0; s < n_segs; ++s) {
        float ax = qx[s], ay = qy[s];
        float abx = qx[s + 1] - ax;
        float aby = qy[s + 1] - ay;
        float apx = fx - ax;
        float apy = fy - ay;
        float ab2 = abx * abx + aby * aby;
        float u = (ab2 > 1e-10f) ? clamp((apx * abx + apy * aby) / ab2, 0.0f, 1.0f) : 0.0f;
        float dxp = apx - u * abx;
        float dyp = apy - u * aby;
        best_d2 = fmin(best_d2, dxp * dxp + dyp * dyp);
    }
    float m = exp(-best_d2 * inv2s2);
    if (m > 1e-5f) {
        int off = pix * 3;
        residual[off + 0] -= m * best_c[0];
        residual[off + 1] -= m * best_c[1];
        residual[off + 2] -= m * best_c[2];
    }
}

// -------------------------------------------------------------------------
// 2. Precomputo de polilineas y bounding boxes de los K trazos activos
// -------------------------------------------------------------------------
__kernel void precompute_strokes(
    __global const float *params, // (K, 9)
    const int K,
    const int H,
    const int W,
    const int n_segs,
    const float pad_sigmas,
    __global float *poly_xy,      // (K, n_segs+1, 2)
    __global int *bboxes          // (K, 4) = x0, x1, y0, y1
) {
    int k = get_global_id(0);
    if (k >= K) return;
    int base = k * 9;
    float p0x = params[base + 0], p0y = params[base + 1];
    float p1x = params[base + 2], p1y = params[base + 3];
    float p2x = params[base + 4], p2y = params[base + 5];
    float p3x = params[base + 6], p3y = params[base + 7];
    float sigma = fmax(params[base + 8], 0.30f);

    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
    float inv_s = 1.0f / (float)n_segs;
    int stride = (n_segs + 1) * 2;
    for (int i = 0; i <= n_segs; ++i) {
        float px, py;
        eval_bezier(p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, (float)i * inv_s, &px, &py);
        poly_xy[k * stride + i * 2 + 0] = px;
        poly_xy[k * stride + i * 2 + 1] = py;
        minx = fmin(minx, px);
        maxx = fmax(maxx, px);
        miny = fmin(miny, py);
        maxy = fmax(maxy, py);
    }
    float pad = ceil(pad_sigmas * sigma);
    bboxes[k * 4 + 0] = max(0, (int)floor(minx - pad));
    bboxes[k * 4 + 1] = min(W - 1, (int)ceil(maxx + pad));
    bboxes[k * 4 + 2] = max(0, (int)floor(miny - pad));
    bboxes[k * 4 + 3] = min(H - 1, (int)ceil(maxy + pad));
}

// -------------------------------------------------------------------------
// 3. Renderizado de mascaras (K, H, W) para solve_colors / visualizacion
// -------------------------------------------------------------------------
__kernel void render_masks(
    __global const float *params,  // (K, 9)
    __global const float *poly_xy, // (K, n_segs+1, 2)
    __global const int *bboxes,    // (K, 4)
    const int K,
    const int H,
    const int W,
    const int n_segs,
    __global float *masks          // (K, H*W)
) {
    int pix = get_global_id(0);
    int k = get_global_id(1);
    if (pix >= H * W || k >= K) return;
    int y = pix / W;
    int x = pix - y * W;
    int x0 = bboxes[k * 4 + 0], x1 = bboxes[k * 4 + 1];
    int y0 = bboxes[k * 4 + 2], y1 = bboxes[k * 4 + 3];
    if (x < x0 || x > x1 || y < y0 || y > y1) {
        masks[k * H * W + pix] = 0.0f;
        return;
    }
    float sigma = fmax(params[k * 9 + 8], 0.30f);
    float inv2s2 = 0.5f / (sigma * sigma);
    int stride = (n_segs + 1) * 2;
    float fx = (float)x, fy = (float)y;
    float best_d2 = 1e20f;
    for (int s = 0; s < n_segs; ++s) {
        float ax = poly_xy[k * stride + s * 2 + 0];
        float ay = poly_xy[k * stride + s * 2 + 1];
        float abx = poly_xy[k * stride + (s + 1) * 2 + 0] - ax;
        float aby = poly_xy[k * stride + (s + 1) * 2 + 1] - ay;
        float apx = fx - ax;
        float apy = fy - ay;
        float ab2 = abx * abx + aby * aby;
        float u = (ab2 > 1e-10f) ? clamp((apx * abx + apy * aby) / ab2, 0.0f, 1.0f) : 0.0f;
        float dxp = apx - u * abx;
        float dyp = apy - u * aby;
        best_d2 = fmin(best_d2, dxp * dxp + dyp * dyp);
    }
    masks[k * H * W + pix] = exp(-best_d2 * inv2s2);
}

// -------------------------------------------------------------------------
// 4. Render forward (1 thread por pixel) con culling por bounding box
// -------------------------------------------------------------------------
__kernel void render_forward(
    __global const float *params,  // (K, 9)
    __global const float *colors,  // (K, 3)
    __global const float *poly_xy, // (K, n_segs+1, 2)
    __global const int *bboxes,    // (K, 4)
    const int K,
    const int H,
    const int W,
    const int n_segs,
    __global float *img            // (H*W*3)
) {
    int pix = get_global_id(0);
    if (pix >= H * W) return;
    int y = pix / W;
    int x = pix - y * W;
    float fx = (float)x, fy = (float)y;
    int stride = (n_segs + 1) * 2;

    float rr = 0.0f, gg = 0.0f, bb = 0.0f;
    for (int k = 0; k < K; ++k) {
        int x0 = bboxes[k * 4 + 0], x1 = bboxes[k * 4 + 1];
        int y0 = bboxes[k * 4 + 2], y1 = bboxes[k * 4 + 3];
        if (x < x0 || x > x1 || y < y0 || y > y1) continue;

        float sigma = fmax(params[k * 9 + 8], 0.30f);
        float inv2s2 = 0.5f / (sigma * sigma);
        float best_d2 = 1e20f;
        int pbase = k * stride;
        for (int s = 0; s < n_segs; ++s) {
            float ax = poly_xy[pbase + s * 2 + 0];
            float ay = poly_xy[pbase + s * 2 + 1];
            float abx = poly_xy[pbase + (s + 1) * 2 + 0] - ax;
            float aby = poly_xy[pbase + (s + 1) * 2 + 1] - ay;
            float apx = fx - ax;
            float apy = fy - ay;
            float ab2 = abx * abx + aby * aby;
            float u = (ab2 > 1e-10f) ? clamp((apx * abx + apy * aby) / ab2, 0.0f, 1.0f) : 0.0f;
            float dxp = apx - u * abx;
            float dyp = apy - u * aby;
            best_d2 = fmin(best_d2, dxp * dxp + dyp * dyp);
        }
        float m = exp(-best_d2 * inv2s2);
        rr += m * colors[k * 3 + 0];
        gg += m * colors[k * 3 + 1];
        bb += m * colors[k * 3 + 2];
    }
    int off = pix * 3;
    img[off + 0] = rr;
    img[off + 1] = gg;
    img[off + 2] = bb;
}

// -------------------------------------------------------------------------
// 5. Gradiente de la perdida multi-escala (MSE + bordes + pools 2x/4x)
//    en el espacio de imagen dL/dI directamente en GPU.
// -------------------------------------------------------------------------
__kernel void compute_dI_loss(
    __global const float *img,     // (H*W*3)
    __global const float *target,  // (H*W*3)
    const int H,
    const int W,
    const float w_grad,
    const float w_ms,
    __global float *dI,            // (H*W*3)
    __global float *pix_se         // (H*W) squared error for MSE tracking
) {
    int pix = get_global_id(0);
    if (pix >= H * W) return;
    int y = pix / W;
    int x = pix - y * W;
    int off = pix * 3;

    float inv_n = 1.0f / (float)(H * W * 3);
    float inv_gx = 1.0f / (float)(H * max(1, W - 1) * 3);
    float inv_gy = 1.0f / (float)(max(1, H - 1) * W * 3);

    float se = 0.0f;
    for (int c = 0; c < 3; ++c) {
        float val = img[off + c];
        float tgt = target[off + c];
        float diff = val - tgt;
        se += diff * diff;
        float g = 2.0f * inv_n * diff;

        // Gradiente horizontal (diferencias finitas)
        if (w_grad > 0.0f && W > 1) {
            float dg = 0.0f;
            if (x > 0) {
                int lo = (pix - 1) * 3 + c;
                dg += (val - img[lo]) - (tgt - target[lo]);
            }
            if (x < W - 1) {
                int ro = (pix + 1) * 3 + c;
                dg -= (img[ro] - val) - (target[ro] - tgt);
            }
            g += 2.0f * w_grad * inv_gx * dg;

            // Gradiente vertical
            dg = 0.0f;
            if (y > 0) {
                int uo = (pix - W) * 3 + c;
                dg += (val - img[uo]) - (tgt - target[uo]);
            }
            if (y < H - 1) {
                int doff = (pix + W) * 3 + c;
                dg -= (img[doff] - val) - (target[doff] - tgt);
            }
            g += 2.0f * w_grad * inv_gy * dg;
        }

        // Termino multi-escala 2x2 y 4x4 (box pool exacto)
        if (w_ms > 0.0f && H >= 32 && W >= 32) {
            int bx2 = (x / 2) * 2;
            int by2 = (y / 2) * 2;
            if (bx2 + 1 < W && by2 + 1 < H) {
                float s2 = 0.0f;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        int p2 = ((by2 + dy) * W + (bx2 + dx)) * 3 + c;
                        s2 += img[p2] - target[p2];
                    }
                }
                float mean2 = s2 * 0.25f;
                int n2 = (H / 2) * (W / 2) * 3;
                g += w_ms * (2.0f / (float)n2) * mean2 * 0.25f;
            }
            if (H >= 64 && W >= 64) {
                int bx4 = (x / 4) * 4;
                int by4 = (y / 4) * 4;
                if (bx4 + 3 < W && by4 + 3 < H) {
                    float s4 = 0.0f;
                    for (int dy = 0; dy < 4; ++dy) {
                        for (int dx = 0; dx < 4; ++dx) {
                            int p4 = ((by4 + dy) * W + (bx4 + dx)) * 3 + c;
                            s4 += img[p4] - target[p4];
                        }
                    }
                    float mean4 = s4 * (1.0f / 16.0f);
                    int n4 = (H / 4) * (W / 4) * 3;
                    g += 0.5f * w_ms * (2.0f / (float)n4) * mean4 * (1.0f / 16.0f);
                }
            }
        }
        dI[off + c] = g;
    }
    pix_se[pix] = se * (1.0f / 3.0f);
}

// -------------------------------------------------------------------------
// 6. Backprop exacto por trazo (1 WG por trazo k, cero atomicos globales!)
// -------------------------------------------------------------------------
__kernel void render_backward(
    __global const float *params,  // (K, 9)
    __global const float *colors,  // (K, 3)
    __global const float *poly_xy, // (K, n_segs+1, 2)
    __global const int *bboxes,    // (K, 4)
    __global const float *dI,      // (H*W*3)
    const int K,
    const int H,
    const int W,
    const int n_segs,
    const float w_bend,
    __global float *grad_params,   // (K, 9)
    __global float *grad_colors    // (K, 3)
) {
    int k = get_group_id(0);
    int lid = get_local_id(0);
    if (k >= K) return;

    __local float qx[MAX_SEGS + 1];
    __local float qy[MAX_SEGS + 1];
    int stride = (n_segs + 1) * 2;
    for (int i = lid; i <= n_segs; i += WG_SIZE) {
        qx[i] = poly_xy[k * stride + i * 2 + 0];
        qy[i] = poly_xy[k * stride + i * 2 + 1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int x0 = bboxes[k * 4 + 0], x1 = bboxes[k * 4 + 1];
    int y0 = bboxes[k * 4 + 2], y1 = bboxes[k * 4 + 3];
    float raw_sigma = params[k * 9 + 8];
    float sigma = fmax(raw_sigma, 0.30f);
    float sig2 = sigma * sigma;
    float inv2s2 = 0.5f / sig2;
    float inv_s2 = 1.0f / sig2;
    float inv_s3 = inv_s2 / sigma;
    float cr = colors[k * 3 + 0];
    float cg = colors[k * 3 + 1];
    float cb = colors[k * 3 + 2];
    float inv_n = 1.0f / (float)n_segs;

    float g0x = 0.0f, g0y = 0.0f, g1x = 0.0f, g1y = 0.0f;
    float g2x = 0.0f, g2y = 0.0f, g3x = 0.0f, g3y = 0.0f;
    float gsig = 0.0f;
    float gcr = 0.0f, gcg = 0.0f, gcb = 0.0f;

    if (x0 <= x1 && y0 <= y1) {
        int bw = x1 - x0 + 1;
        int bh = y1 - y0 + 1;
        int total = bw * bh;
        for (int p = lid; p < total; p += WG_SIZE) {
            int dy = p / bw;
            int dx = p - dy * bw;
            int x = x0 + dx;
            int y = y0 + dy;
            float fx = (float)x, fy = (float)y;

            float best_d2 = 1e20f;
            int best_s = 0;
            float best_u = 0.0f;
            float best_dx = 0.0f, best_dy = 0.0f;
            for (int s = 0; s < n_segs; ++s) {
                float ax = qx[s], ay = qy[s];
                float abx = qx[s + 1] - ax;
                float aby = qy[s + 1] - ay;
                float apx = fx - ax;
                float apy = fy - ay;
                float ab2 = abx * abx + aby * aby;
                float u = (ab2 > 1e-10f) ? clamp((apx * abx + apy * aby) / ab2, 0.0f, 1.0f) : 0.0f;
                float dxp = apx - u * abx;
                float dyp = apy - u * aby;
                float d2 = dxp * dxp + dyp * dyp;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_s = s;
                    best_u = u;
                    best_dx = dxp;
                    best_dy = dyp;
                }
            }
            float m = exp(-best_d2 * inv2s2);
            if (m > 1e-5f) {
                int off = (y * W + x) * 3;
                float dr = dI[off + 0];
                float dg = dI[off + 1];
                float db = dI[off + 2];
                gcr += dr * m;
                gcg += dg * m;
                gcb += db * m;

                float dm = dr * cr + dg * cg + db * cb;
                float factor = dm * m * inv_s2;
                float gx_d = factor * best_dx;
                float gy_d = factor * best_dy;

                float t0 = (float)best_s * inv_n;
                float t1 = (float)(best_s + 1) * inv_n;
                float mt0 = 1.0f - t0;
                float mt1 = 1.0f - t1;
                float wu0 = 1.0f - best_u;
                float wu1 = best_u;

                float w0 = wu0 * (mt0 * mt0 * mt0) + wu1 * (mt1 * mt1 * mt1);
                float w1 = wu0 * (3.0f * mt0 * mt0 * t0) + wu1 * (3.0f * mt1 * mt1 * t1);
                float w2 = wu0 * (3.0f * mt0 * t0 * t0) + wu1 * (3.0f * mt1 * t1 * t1);
                float w3 = wu0 * (t0 * t0 * t0) + wu1 * (t1 * t1 * t1);

                g0x += w0 * gx_d; g0y += w0 * gy_d;
                g1x += w1 * gx_d; g1y += w1 * gy_d;
                g2x += w2 * gx_d; g2y += w2 * gy_d;
                g3x += w3 * gx_d; g3y += w3 * gy_d;
                gsig += dm * m * best_d2 * inv_s3;
            }
        }
    }

    __local float red[12 * WG_SIZE];
    red[0 * WG_SIZE + lid] = g0x;
    red[1 * WG_SIZE + lid] = g0y;
    red[2 * WG_SIZE + lid] = g1x;
    red[3 * WG_SIZE + lid] = g1y;
    red[4 * WG_SIZE + lid] = g2x;
    red[5 * WG_SIZE + lid] = g2y;
    red[6 * WG_SIZE + lid] = g3x;
    red[7 * WG_SIZE + lid] = g3y;
    red[8 * WG_SIZE + lid] = gsig;
    red[9 * WG_SIZE + lid] = gcr;
    red[10 * WG_SIZE + lid] = gcg;
    red[11 * WG_SIZE + lid] = gcb;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int st = WG_SIZE / 2; st > 0; st >>= 1) {
        if (lid < st) {
            for (int j = 0; j < 12; ++j) {
                red[j * WG_SIZE + lid] += red[j * WG_SIZE + lid + st];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        for (int j = 0; j < 9; ++j) {
            grad_params[k * 9 + j] = red[j * WG_SIZE];
        }
        for (int j = 0; j < 3; ++j) {
            grad_colors[k * 3 + j] = red[(9 + j) * WG_SIZE];
        }
        // Regularizacion suave de curvatura: evita garabatos/bucles en zonas lisas
        if (w_bend > 0.0f) {
            float p0x = params[k * 9 + 0], p0y = params[k * 9 + 1];
            float p1x = params[k * 9 + 2], p1y = params[k * 9 + 3];
            float p2x = params[k * 9 + 4], p2y = params[k * 9 + 5];
            float p3x = params[k * 9 + 6], p3y = params[k * 9 + 7];
            float inv_hw = 1.0f / (float)(H * W);
            float wb = 2.0f * w_bend * inv_hw;
            grad_params[k * 9 + 2] += wb * (p1x - (0.666667f * p0x + 0.333333f * p3x));
            grad_params[k * 9 + 3] += wb * (p1y - (0.666667f * p0y + 0.333333f * p3y));
            grad_params[k * 9 + 4] += wb * (p2x - (0.333333f * p0x + 0.666667f * p3x));
            grad_params[k * 9 + 5] += wb * (p2y - (0.333333f * p0y + 0.666667f * p3y));
        }
    }
}

// -------------------------------------------------------------------------
// 7. Paso Adam directamente en GPU (sin round-trip por iteracion)
// -------------------------------------------------------------------------
__kernel void adam_step(
    __global float *params,
    __global float *m_p,
    __global float *v_p,
    __global const float *g_p,
    __global float *colors,
    __global float *m_c,
    __global float *v_c,
    __global const float *g_c,
    const int K,
    const float lr_xy,
    const float lr_sig,
    const float lr_c,
    const float b1,
    const float b2,
    const float bc1,
    const float bc2,
    const float lo_xy,
    const float hi_xy,
    const float min_sig,
    const float max_sig,
    const float max_c
) {
    int i = get_global_id(0);
    int total_p = K * 9;
    int total_c = K * 3;
    float eps = 1e-8f;
    if (i < total_p) {
        int col = i % 9;
        float lr = (col == 8) ? lr_sig : lr_xy;
        float g = g_p[i];
        float m = b1 * m_p[i] + (1.0f - b1) * g;
        float v = b2 * v_p[i] + (1.0f - b2) * g * g;
        m_p[i] = m;
        v_p[i] = v;
        float mh = m / bc1;
        float vh = v / bc2;
        float val = params[i] - lr * mh / (sqrt(vh) + eps);
        if (col == 8) {
            val = clamp(val, min_sig, max_sig);
        } else {
            val = clamp(val, lo_xy, hi_xy);
        }
        params[i] = val;
    }
    if (i < total_c) {
        float g = g_c[i];
        float m = b1 * m_c[i] + (1.0f - b1) * g;
        float v = b2 * v_c[i] + (1.0f - b2) * g * g;
        m_c[i] = m;
        v_c[i] = v;
        float mh = m / bc1;
        float vh = v / bc2;
        colors[i] = clamp(colors[i] - lr_c * mh / (sqrt(vh) + eps), 0.0f, max_c);
    }
}
"""


@dataclass
class GPUInfo:
    available: bool
    name: str
    vendor: str
    mem_mb: int
    compute_units: int


class _OpenCLEngine:
    def __init__(self) -> None:
        self.device = None
        self.ctx = None
        self.queue = None
        self.prg = None
        self.info = GPUInfo(False, "none", "none", 0, 0)
        if not HAS_OPENCL:
            return
        try:
            best = None
            for plat in cl.get_platforms():
                for dev in plat.get_devices():
                    if dev.type & cl.device_type.GPU:
                        best = dev
                        break
                if best is not None:
                    break
            if best is None:
                return
            self.device = best
            self.ctx = cl.Context([best])
            self.queue = cl.CommandQueue(self.ctx)
            self.prg = cl.Program(self.ctx, _CL_SOURCE).build(options=["-cl-fast-relaxed-math"])
            # Pre-instanciar kernels para evitar warnings de pyopencl y overhead
            self.k_eval = cl.Kernel(self.prg, "eval_candidates")
            self.k_sub = cl.Kernel(self.prg, "subtract_stroke")
            self.k_poly = cl.Kernel(self.prg, "precompute_strokes")
            self.k_masks = cl.Kernel(self.prg, "render_masks")
            self.k_fwd = cl.Kernel(self.prg, "render_forward")
            self.k_dI = cl.Kernel(self.prg, "compute_dI_loss")
            self.k_bwd = cl.Kernel(self.prg, "render_backward")
            self.k_adam = cl.Kernel(self.prg, "adam_step")
            self.info = GPUInfo(
                available=True,
                name=best.name.strip(),
                vendor=best.vendor.strip(),
                mem_mb=int(best.global_mem_size // (1024 * 1024)),
                compute_units=int(best.max_compute_units),
            )
        except Exception as exc:  # pragma: no cover
            print(f"  [gpu] OpenCL no pudo inicializarse: {exc}")
            self.info = GPUInfo(False, "none", "none", 0, 0)


_ENGINE: _OpenCLEngine | None = None


def get_gpu_engine() -> _OpenCLEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = _OpenCLEngine()
    return _ENGINE


def gpu_available() -> bool:
    return get_gpu_engine().info.available


def gpu_info() -> GPUInfo:
    return get_gpu_engine().info


def _params_from_strokes(strokes: list[Stroke]) -> tuple[np.ndarray, np.ndarray]:
    if not strokes:
        return np.zeros((0, 9), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    P = np.stack([st.to_row() for st in strokes], axis=0).astype(np.float32)
    C = np.stack([np.asarray(st.color, dtype=np.float32) for st in strokes], axis=0)
    return P, C


def render_strokes_gpu(
    strokes: list[Stroke],
    shape: tuple[int, int],
    n_segs: int = 24,
    pad_sigmas: float = 3.5,
) -> np.ndarray:
    """Renderiza pinceladas Bezier con capsula gaussiana suave en GPU."""
    eng = get_gpu_engine()
    if not eng.info.available:
        raise RuntimeError("OpenCL GPU no disponible")
    H, W = int(shape[0]), int(shape[1])
    if not strokes:
        return np.zeros((H, W, 3), dtype=np.float32)
    P, C = _params_from_strokes(strokes)
    K = P.shape[0]
    n_segs = int(min(32, max(4, n_segs)))
    mf = cl.mem_flags
    d_p = cl.Buffer(eng.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=P)
    d_c = cl.Buffer(eng.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=C)
    d_poly = cl.Buffer(eng.ctx, mf.READ_WRITE, K * (n_segs + 1) * 2 * 4)
    d_bb = cl.Buffer(eng.ctx, mf.READ_WRITE, K * 4 * 4)
    d_img = cl.Buffer(eng.ctx, mf.WRITE_ONLY, H * W * 3 * 4)

    eng.k_poly(
        eng.queue, (K,), None,
        d_p, np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs),
        np.float32(pad_sigmas), d_poly, d_bb,
    )
    eng.k_fwd(
        eng.queue, (H * W,), None,
        d_p, d_c, d_poly, d_bb,
        np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs), d_img,
    )
    img = np.empty((H, W, 3), dtype=np.float32)
    cl.enqueue_copy(eng.queue, img, d_img).wait()
    return img


def render_masks_gpu(
    params: np.ndarray,
    shape: tuple[int, int],
    n_segs: int = 20,
    pad_sigmas: float = 3.5,
) -> np.ndarray:
    """Devuelve mascaras (K, H, W) float32 en GPU."""
    eng = get_gpu_engine()
    H, W = int(shape[0]), int(shape[1])
    P = np.ascontiguousarray(params, dtype=np.float32)
    K = P.shape[0]
    if K == 0:
        return np.zeros((0, H, W), dtype=np.float32)
    n_segs = int(min(32, max(4, n_segs)))
    mf = cl.mem_flags
    d_p = cl.Buffer(eng.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=P)
    d_poly = cl.Buffer(eng.ctx, mf.READ_WRITE, K * (n_segs + 1) * 2 * 4)
    d_bb = cl.Buffer(eng.ctx, mf.READ_WRITE, K * 4 * 4)
    d_masks = cl.Buffer(eng.ctx, mf.WRITE_ONLY, K * H * W * 4)

    eng.k_poly(
        eng.queue, (K,), None,
        d_p, np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs),
        np.float32(pad_sigmas), d_poly, d_bb,
    )
    eng.k_masks(
        eng.queue, (H * W, K), None,
        d_p, d_poly, d_bb,
        np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs), d_masks,
    )
    masks = np.empty((K, H, W), dtype=np.float32)
    cl.enqueue_copy(eng.queue, masks, d_masks).wait()
    return masks


def solve_colors_fast(masks: np.ndarray, target: np.ndarray, iters: int = 180) -> np.ndarray:
    """Actualizacion multiplicativa no negativa Lee-Seung vectorizada."""
    K = masks.shape[0]
    if K == 0:
        return np.zeros((0, 3), dtype=np.float32)
    M = masks.reshape(K, -1).astype(np.float64)
    T = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    G = M @ M.T + 1e-6 * np.eye(K)
    B = np.maximum(0.0, M @ T)
    C = np.full((K, 3), 0.25, dtype=np.float64)
    for _ in range(iters):
        C *= B / (G @ C + 1e-9)
        np.clip(C, 0.0, 4.0, out=C)
    return C.astype(np.float32)


def _sample_candidates_batch(
    rng: np.random.Generator,
    n_cand: int,
    shape: tuple[int, int],
    final_size: int,
    cdf: np.ndarray | None,
    e_cdf: np.ndarray | None,
    e_angle: np.ndarray | None,
    prior_params: np.ndarray | None = None,
    prior_ratio: float = 0.0,
    allow_washes: bool = True,
) -> np.ndarray:
    """Genera (N, 9) candidatos vectorizados en NumPy (ultra rapido)."""
    H, W = int(shape[0]), int(shape[1])
    size = float(min(H, W))
    scale_ratio = size / float(final_size)

    mode = rng.random(n_cand)
    # 4 escalas de luz: washes amplios (fondo/cielo/suelo), medios, finos y detalles
    length = np.empty(n_cand, dtype=np.float32)
    sigma_final = np.empty(n_cand, dtype=np.float32)
    bend_span = np.empty(n_cand, dtype=np.float32)

    if allow_washes:
        m_wash = mode < 0.14
        m_long = (mode >= 0.14) & (mode < 0.34)
        m_med = (mode >= 0.34) & (mode < 0.70)
        m_fine = mode >= 0.70

        n_w = int(m_wash.sum())
        if n_w:
            length[m_wash] = rng.uniform(0.45, 1.05, n_w) * size
            sigma_final[m_wash] = rng.uniform(5.0, 18.0, n_w) * (final_size / 96.0)
            bend_span[m_wash] = 0.12
    else:
        m_long = mode < 0.18
        m_med = (mode >= 0.18) & (mode < 0.58)
        m_fine = mode >= 0.58

    n_l = int(m_long.sum())
    if n_l:
        length[m_long] = rng.uniform(0.35, 0.85, n_l) * size
        sigma_final[m_long] = rng.uniform(1.8, 5.2, n_l) * (final_size / 96.0)
        bend_span[m_long] = 0.18

    n_m = int(m_med.sum())
    if n_m:
        length[m_med] = rng.uniform(0.16, 0.48, n_m) * size
        sigma_final[m_med] = rng.uniform(0.9, 2.8, n_m) * (final_size / 96.0)
        bend_span[m_med] = 0.28

    n_f = int(m_fine.sum())
    if n_f:
        length[m_fine] = rng.uniform(0.05, 0.24, n_f) * size
        sigma_final[m_fine] = rng.uniform(0.45, 1.6, n_f) * (final_size / 96.0)
        bend_span[m_fine] = 0.34

    sigma = np.clip(sigma_final * scale_ratio, 0.35, max(8.0, 0.24 * size)).astype(np.float32)

    # Centros guiados por residuo / bordes
    cx = rng.uniform(0.06, 0.94, n_cand).astype(np.float32) * W
    cy = rng.uniform(0.06, 0.94, n_cand).astype(np.float32) * H
    angle = rng.uniform(0.0, 2.0 * np.pi, n_cand).astype(np.float32)

    if cdf is not None:
        u = rng.random(n_cand)
        # 80% guiado por residuo, 20% uniforme (evita atascarse en bordes)
        use_res = rng.random(n_cand) < 0.82
        idx = np.searchsorted(cdf, u)
        idx = np.clip(idx, 0, H * W - 1)
        ry = (idx // W).astype(np.float32) + rng.normal(0.0, 0.02 * H, n_cand).astype(np.float32)
        rx = (idx % W).astype(np.float32) + rng.normal(0.0, 0.02 * W, n_cand).astype(np.float32)
        cx = np.where(use_res, np.clip(rx, 0.0, W - 1.0), cx)
        cy = np.where(use_res, np.clip(ry, 0.0, H - 1.0), cy)

    if e_cdf is not None and e_angle is not None:
        use_edge = rng.random(n_cand) < 0.40
        if use_edge.any():
            ue = rng.random(n_cand)
            ie = np.clip(np.searchsorted(e_cdf, ue), 0, H * W - 1)
            ey = (ie // W).astype(np.int32)
            ex = (ie % W).astype(np.int32)
            ea = e_angle[ey, ex].astype(np.float32) + rng.normal(0.0, 0.28, n_cand).astype(np.float32)
            cx = np.where(use_edge, np.clip(ex + rng.normal(0.0, 0.012 * W, n_cand), 0.0, W - 1.0), cx)
            cy = np.where(use_edge, np.clip(ey + rng.normal(0.0, 0.012 * H, n_cand), 0.0, H - 1.0), cy)
            angle = np.where(use_edge, ea, angle)

    # Mezcla opcional de formas canonicas del vocabulario colocadas sobre el residuo/borde
    # (en lugar de tirar trazos fijos en coordenadas absolutas sin alinear!).
    if prior_params is not None and len(prior_params) > 0 and prior_ratio > 0.0:
        n_pr = int(round(n_cand * prior_ratio))
        if n_pr > 0:
            pick = rng.integers(0, len(prior_params), size=n_pr)
            motif = prior_params[pick].copy()  # canonico normalizado en coords locales (centrado en 0, angulo 0)
            # `prior_params` esta en coordenadas canonicas normalizadas por `size` (ver canonicalize_stroke_row).
            sc = rng.uniform(0.65, 1.35, n_pr).astype(np.float32) * size
            ang_p = angle[:n_pr] + rng.normal(0.0, 0.22, n_pr).astype(np.float32)
            ca, sa = np.cos(ang_p), np.sin(ang_p)
            out_pr = np.empty((n_pr, 9), dtype=np.float32)
            for j in range(4):
                lx = motif[:, j * 2 + 0] * sc
                ly = motif[:, j * 2 + 1] * sc
                out_pr[:, j * 2 + 0] = cx[:n_pr] + lx * ca - ly * sa
                out_pr[:, j * 2 + 1] = cy[:n_pr] + lx * sa + ly * ca
            out_pr[:, 8] = np.clip(motif[:, 8] * sc * rng.uniform(0.85, 1.20, n_pr), 0.35, max(8.0, 0.24 * size))

    dirx = np.cos(angle)
    diry = np.sin(angle)
    perpx = -diry
    perpy = dirx
    half = 0.5 * length
    bend = rng.uniform(-1.0, 1.0, n_cand).astype(np.float32) * bend_span * length
    bend2 = bend * rng.uniform(0.55, 1.35, n_cand).astype(np.float32) + rng.normal(0.0, 0.05, n_cand).astype(np.float32) * length

    out = np.empty((n_cand, 9), dtype=np.float32)
    out[:, 0] = cx - dirx * half
    out[:, 1] = cy - diry * half
    out[:, 2] = cx - dirx * half * 0.35 + perpx * bend
    out[:, 3] = cy - diry * half * 0.35 + perpy * bend
    out[:, 4] = cx + dirx * half * 0.35 + perpx * bend2
    out[:, 5] = cy + diry * half * 0.35 + perpy * bend2
    out[:, 6] = cx + dirx * half
    out[:, 7] = cy + diry * half
    out[:, 8] = sigma

    if prior_params is not None and len(prior_params) > 0 and prior_ratio > 0.0:
        n_pr = int(round(n_cand * prior_ratio))
        if n_pr > 0:
            out[:n_pr] = out_pr

    return np.ascontiguousarray(out, dtype=np.float32)


def ssim_score(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM simple por ventanas locales 8x8 (rapido, sin scipy)."""
    x = np.clip(np.asarray(a, dtype=np.float64), 0.0, 1.0)
    y = np.clip(np.asarray(b, dtype=np.float64), 0.0, 1.0)
    if x.ndim == 3:
        x = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        y = 0.299 * y[..., 0] + 0.587 * y[..., 1] + 0.114 * y[..., 2]
    H, W = x.shape
    blk = 8 if min(H, W) >= 32 else 4
    bh, bw = H // blk, W // blk
    xb = x[: bh * blk, : bw * blk].reshape(bh, blk, bw, blk)
    yb = y[: bh * blk, : bw * blk].reshape(bh, blk, bw, blk)
    mx = xb.mean(axis=(1, 3))
    my = yb.mean(axis=(1, 3))
    vx = xb.var(axis=(1, 3))
    vy = yb.var(axis=(1, 3))
    cxy = ((xb - mx[:, None, :, None]) * (yb - my[:, None, :, None])).mean(axis=(1, 3))
    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mx * my + c1) * (2.0 * cxy + c2)
    den = (mx * mx + my * my + c1) * (vx + vy + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def canonicalize_stroke_row(row: np.ndarray, size: float) -> np.ndarray:
    """Convierte (p0..p3, sigma) a forma canonica centrada y rotada a angulo 0."""
    r = np.asarray(row, dtype=np.float64).ravel()
    pts = r[:8].reshape(4, 2)
    cx, cy = pts.mean(axis=0)
    dx, dy = pts[3, 0] - pts[0, 0], pts[3, 1] - pts[0, 1]
    ang = math.atan2(dy, dx)
    ca, sa = math.cos(-ang), math.sin(-ang)
    rel = pts - np.array([[cx, cy]])
    rx = rel[:, 0] * ca - rel[:, 1] * sa
    ry = rel[:, 0] * sa + rel[:, 1] * ca
    scale = max(1e-6, float(size))
    out = np.empty(9, dtype=np.float64)
    out[0:8:2] = rx / scale
    out[1:8:2] = ry / scale
    out[8] = r[8] / scale
    return out


def _respawn_weak_strokes(
    eng: _OpenCLEngine,
    P: np.ndarray,
    C: np.ndarray,
    target_f: np.ndarray,
    n_segs: int,
    pad_sigmas: float,
    rng: np.random.Generator,
    max_respawn: int = 4,
    dead_thresh: float = 0.035,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Re-siembra trazos apagados directamente sobre el mayor error residual."""
    strength = C.max(axis=1)
    dead = np.where(strength < dead_thresh)[0]
    if dead.size == 0:
        return P, C, 0
    dead = dead[np.argsort(strength[dead])[:max_respawn]]
    H, W = target_f.shape[:2]
    size = int(min(H, W))
    masks = render_masks_gpu(P, (H, W), n_segs=n_segs, pad_sigmas=pad_sigmas)
    img = np.einsum("khw,kc->hwc", masks, C)
    residual = (target_f - img).astype(np.float32)
    mag, angle = gradient_maps(target_f)
    e_cdf = edge_cdf(mag)
    mf = cl.mem_flags
    n_cand = 256
    d_gain = cl.Buffer(eng.ctx, mf.WRITE_ONLY, n_cand * 4)
    d_proj = cl.Buffer(eng.ctx, mf.WRITE_ONLY, n_cand * 3 * 4)
    d_res = cl.Buffer(eng.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=residual)
    gains = np.empty(n_cand, dtype=np.float32)
    projs = np.empty((n_cand, 3), dtype=np.float32)
    P_new = P.copy()
    C_new = C.copy()
    for idx in dead:
        # Devolver la luz del trazo muerto al residuo antes de re-muestrear
        residual = residual + masks[idx][..., None] * C_new[idx]
        cl.enqueue_copy(eng.queue, d_res, residual)
        cdf = residual_cdf(residual)
        cands = _sample_candidates_batch(
            rng, n_cand, (H, W), size,
            cdf=cdf, e_cdf=e_cdf, e_angle=angle,
            allow_washes=False,
        )
        d_cands = cl.Buffer(eng.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=cands)
        eng.k_eval(
            eng.queue, (n_cand * 64,), (64,),
            d_cands, d_res, np.int32(H), np.int32(W),
            np.int32(n_segs), d_gain, d_proj,
        )
        cl.enqueue_copy(eng.queue, gains, d_gain)
        cl.enqueue_copy(eng.queue, projs, d_proj)
        eng.queue.finish()
        best_i = int(np.argmax(gains))
        P_new[idx] = cands[best_i]
        C_new[idx] = np.clip(projs[best_i], 0.0, 2.5)
        nm = render_masks_gpu(P_new[idx : idx + 1], (H, W), n_segs=n_segs, pad_sigmas=pad_sigmas)[0]
        residual = residual - nm[..., None] * C_new[idx]
    return P_new, C_new, int(len(dead))


class GpuBrushSculptor:
    """Escultor TELAR por resonancia codiciosa acelerado en OpenCL GPU."""

    def __init__(
        self,
        target: np.ndarray,
        size: int | None = None,
        max_strokes: int = 64,
        seed: int = 0,
        candidates: int | None = None,
        prior_motifs: np.ndarray | None = None,
        prior_ratio: float = 0.45,
        allow_washes: bool = True,
        verbose: bool = False,
        n_segs: int = 16,
    ) -> None:
        eng = get_gpu_engine()
        if not eng.info.available:
            raise RuntimeError("OpenCL GPU no disponible")
        self.eng = eng
        target = np.asarray(target, dtype=np.float64)
        if target.ndim == 2:
            target = np.repeat(target[..., None], 3, axis=2)
        self.size = int(size or target.shape[0])
        self.target = np.clip(resize_target(target, self.size), 0.0, 1.0).astype(np.float32)
        self.max_strokes = int(max_strokes)
        self.rng = np.random.default_rng(seed)
        self.fixed_candidates = candidates
        self.prior_motifs = (
            np.asarray(prior_motifs, dtype=np.float32)
            if prior_motifs is not None and len(prior_motifs) > 0
            else None
        )
        self.prior_ratio = float(prior_ratio)
        self.allow_washes = bool(allow_washes)
        self.verbose = verbose
        self.n_segs = int(min(32, max(6, n_segs)))

        self.scales = self._make_scales(self.size)
        self.counts = self._make_counts(self.max_strokes, len(self.scales))
        self.strokes: list[Stroke] = []
        self.history: list[dict] = []
        self.elapsed = 0.0

    @staticmethod
    def _make_scales(size: int) -> list[int]:
        if size >= 160:
            raw = [max(32, size // 3), max(64, int(size * 0.6)), size]
        elif size >= 80:
            raw = [max(32, size // 2), size]
        else:
            raw = [size]
        out: list[int] = []
        for s in raw:
            s = int(min(size, max(24, s)))
            if not out or s > out[-1]:
                out.append(s)
        if out[-1] != size:
            out.append(size)
        return out

    @staticmethod
    def _make_counts(k: int, levels: int) -> list[int]:
        if levels >= 3:
            raw = [max(4, int(0.32 * k)), max(8, int(0.65 * k)), k]
        elif levels == 2:
            raw = [max(4, int(0.45 * k)), k]
        else:
            raw = [k]
        for i in range(1, len(raw)):
            raw[i] = max(raw[i], raw[i - 1])
        return [min(k, max(3, v)) for v in raw]

    def _n_candidates(self, scale: int) -> int:
        if self.fixed_candidates:
            return int(self.fixed_candidates)
        # En GPU podemos evaluar muchos mas candidatos en pocos milisegundos!
        return int(np.clip(round(640.0 * (128.0 / scale) ** 0.25), 384, 1024))

    def fit(self) -> list[Stroke]:
        t0 = time.time()
        eng = self.eng
        mf = cl.mem_flags
        prev_s: int | None = None
        params = np.zeros((0, 9), dtype=np.float32)
        colors = np.zeros((0, 3), dtype=np.float32)

        for level, scale in enumerate(self.scales):
            target_s = resize_target(self.target, scale).astype(np.float32)
            shape = (scale, scale)
            mag, angle = gradient_maps(target_s)
            e_cdf = edge_cdf(mag)

            if prev_s is not None and scale != prev_s and len(params) > 0:
                fac = np.float32(scale / float(prev_s))
                params = params * fac
                params[:, 8] = np.clip(params[:, 8], 0.35, max(8.0, 0.24 * scale))

            if len(params) > 0:
                masks = render_masks_gpu(params, shape, n_segs=self.n_segs, pad_sigmas=3.5)
                colors = solve_colors_fast(masks, target_s, iters=120)
                img = np.einsum("khw,kc->hwc", masks, colors)
                residual = (target_s - img).astype(np.float32)
            else:
                residual = target_s.copy()

            n_cand = self._n_candidates(scale)
            d_gain = cl.Buffer(eng.ctx, mf.WRITE_ONLY, n_cand * 4)
            d_proj = cl.Buffer(eng.ctx, mf.WRITE_ONLY, n_cand * 3 * 4)
            d_res = cl.Buffer(eng.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=residual)
            d_cands = cl.Buffer(eng.ctx, mf.READ_ONLY, n_cand * 9 * 4)
            d_best_p = cl.Buffer(eng.ctx, mf.READ_ONLY, 9 * 4)
            d_best_c = cl.Buffer(eng.ctx, mf.READ_ONLY, 3 * 4)
            gains = np.empty(n_cand, dtype=np.float32)
            projs = np.empty((n_cand, 3), dtype=np.float32)
            # Redondear global size a multiplo de 64 para subtract_stroke
            npix = scale * scale
            npix_g = ((npix + 63) // 64) * 64

            n_add = max(0, self.counts[level] - len(params))
            for step_idx in range(n_add):
                # Refrescar residuo CPU solo para la CDF cada 2 trazos (el match en GPU usa residuo exacto!)
                if step_idx > 0 and (step_idx % 2 == 0 or n_add <= 12):
                    cl.enqueue_copy(eng.queue, residual, d_res).wait()
                cdf = residual_cdf(residual)
                cands = _sample_candidates_batch(
                    self.rng, n_cand, shape, self.size,
                    cdf=cdf, e_cdf=e_cdf, e_angle=angle,
                    prior_params=self.prior_motifs,
                    prior_ratio=self.prior_ratio,
                    allow_washes=self.allow_washes,
                )
                cl.enqueue_copy(eng.queue, d_cands, cands)
                eng.k_eval(
                    eng.queue, (n_cand * 64,), (64,),
                    d_cands, d_res, np.int32(scale), np.int32(scale),
                    np.int32(self.n_segs), d_gain, d_proj,
                )
                cl.enqueue_copy(eng.queue, gains, d_gain)
                cl.enqueue_copy(eng.queue, projs, d_proj).wait()

                best_i = int(np.argmax(gains))
                best_p = np.ascontiguousarray(cands[best_i : best_i + 1], dtype=np.float32)
                best_c = np.ascontiguousarray(np.clip(projs[best_i : best_i + 1], 0.0, 2.5), dtype=np.float32)

                # Restar exactamente en GPU (cero allocs!)
                cl.enqueue_copy(eng.queue, d_best_p, best_p)
                cl.enqueue_copy(eng.queue, d_best_c, best_c)
                eng.k_sub(
                    eng.queue, (npix_g,), (64,),
                    d_best_p, d_best_c, np.int32(scale), np.int32(scale),
                    np.int32(self.n_segs), d_res,
                )

                params = np.vstack([params, best_p]) if len(params) else best_p.copy()
                colors = np.vstack([colors, best_c]) if len(colors) else best_c.copy()
            eng.queue.finish()

            # Mezcla no negativa + poda de trazos muertos
            masks = render_masks_gpu(params, shape, n_segs=self.n_segs, pad_sigmas=3.5)
            colors = solve_colors_fast(masks, target_s, iters=180)
            strength = colors.max(axis=1)
            keep = np.where(strength > 0.012)[0]
            if keep.size < min(3, len(params)):
                keep = np.sort(np.argsort(strength)[-min(3, len(params)) :])
            params = params[keep]
            colors = colors[keep]
            masks = masks[keep]
            img = np.einsum("khw,kc->hwc", masks, colors)
            loss = mse(np.clip(img, 0.0, 1.0), target_s)
            self.history.append({
                "scale": scale,
                "strokes": int(len(params)),
                "mse": float(loss),
                "psnr": float(psnr(loss)),
            })
            if self.verbose:
                print(
                    f"  [gpu] nivel {scale:>3}px | pinceladas {len(params):>3} "
                    f"| MSE {loss:.5f} | PSNR {psnr(loss):5.2f} dB"
                )
            prev_s = scale

        self.strokes = [Stroke.from_row(params[i], colors[i]) for i in range(len(params))]
        self.elapsed = time.time() - t0
        return self.strokes


def refine_strokes_gpu(
    strokes: list[Stroke],
    target: np.ndarray,
    steps: int = 200,
    n_segs: int = 20,
    w_grad: float = 0.08,
    w_ms: float = 0.25,
    w_bend: float = 0.0,
    lr_xy: float | None = None,
    lr_sig: float | None = None,
    lr_c: float = 0.04,
    pad_sigmas: float = 3.5,
    max_sigma_frac: float = 0.24,
    respawn: bool = True,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[list[Stroke], dict]:
    """Refinamiento Adam 100% en OpenCL GPU con gradientes analiticos exactos."""
    eng = get_gpu_engine()
    if not eng.info.available:
        return strokes, {"skipped": True, "reason": "no_gpu"}
    if not strokes:
        return strokes, {"skipped": True, "reason": "empty"}

    t0 = time.time()
    target_f = np.ascontiguousarray(np.clip(target, 0.0, 1.0), dtype=np.float32)
    H, W = target_f.shape[:2]
    size = float(min(H, W))
    n_segs = int(min(32, max(6, n_segs)))

    # Escalar LR de coordenadas al tamano de la imagen (calibrado por ablacion: 0.0115*size)
    lr_xy_val = float(lr_xy if lr_xy is not None else 0.0115 * size)
    lr_sig_val = float(lr_sig if lr_sig is not None else 0.025 * (size / 96.0))
    max_sig = float(max(8.0, max_sigma_frac * size))
    lo_xy = float(-0.25 * size)
    hi_xy = float(1.25 * size)

    P, C = _params_from_strokes(strokes)
    P = np.ascontiguousarray(P, dtype=np.float32)
    C = np.ascontiguousarray(C, dtype=np.float32)
    K = P.shape[0]
    mf = cl.mem_flags

    d_p = cl.Buffer(eng.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=P)
    d_c = cl.Buffer(eng.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=C)
    d_tgt = cl.Buffer(eng.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target_f)
    d_poly = cl.Buffer(eng.ctx, mf.READ_WRITE, K * (n_segs + 1) * 2 * 4)
    d_bb = cl.Buffer(eng.ctx, mf.READ_WRITE, K * 4 * 4)
    d_img = cl.Buffer(eng.ctx, mf.READ_WRITE, H * W * 3 * 4)
    d_dI = cl.Buffer(eng.ctx, mf.READ_WRITE, H * W * 3 * 4)
    d_se = cl.Buffer(eng.ctx, mf.WRITE_ONLY, H * W * 4)
    d_gp = cl.Buffer(eng.ctx, mf.READ_WRITE, K * 9 * 4)
    d_gc = cl.Buffer(eng.ctx, mf.READ_WRITE, K * 3 * 4)

    zeros_p = np.zeros_like(P)
    zeros_c = np.zeros_like(C)
    d_mp = cl.Buffer(eng.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zeros_p)
    d_vp = cl.Buffer(eng.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zeros_p)
    d_mc = cl.Buffer(eng.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zeros_c)
    d_vc = cl.Buffer(eng.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zeros_c)

    se_host = np.empty(H * W, dtype=np.float32)
    b1, b2 = 0.9, 0.999
    best_mse = float("inf")
    best_P = P.copy()
    best_C = C.copy()
    n_adam = max(K * 9, K * 3)
    rng = np.random.default_rng(seed)
    respawn_at = int(steps * 0.45) if (respawn and steps >= 140) else -1
    respawned = 0

    check_every = max(1, min(25, steps // 8))
    for step in range(int(steps)):
        if step == respawn_at:
            cl.enqueue_copy(eng.queue, best_P, d_p)
            cl.enqueue_copy(eng.queue, best_C, d_c)
            eng.queue.finish()
            P_r, C_r, n_r = _respawn_weak_strokes(
                eng, best_P, best_C, target_f, n_segs=n_segs,
                pad_sigmas=pad_sigmas, rng=rng,
                max_respawn=max(2, K // 10),
            )
            if n_r > 0:
                respawned = n_r
                cl.enqueue_copy(eng.queue, d_p, P_r)
                cl.enqueue_copy(eng.queue, d_c, C_r)
                cl.enqueue_copy(eng.queue, d_mp, zeros_p)
                cl.enqueue_copy(eng.queue, d_vp, zeros_p)
                cl.enqueue_copy(eng.queue, d_mc, zeros_c)
                cl.enqueue_copy(eng.queue, d_vc, zeros_c)
                eng.queue.finish()

        t_step = step + 1
        # Cosine annealing de learning rate
        cos_f = 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        scale_lr = 0.12 + 0.88 * cos_f
        bc1 = 1.0 - b1 ** t_step
        bc2 = 1.0 - b2 ** t_step

        eng.k_poly(
            eng.queue, (K,), None,
            d_p, np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs),
            np.float32(pad_sigmas), d_poly, d_bb,
        )
        eng.k_fwd(
            eng.queue, (H * W,), None,
            d_p, d_c, d_poly, d_bb,
            np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs), d_img,
        )
        eng.k_dI(
            eng.queue, (H * W,), None,
            d_img, d_tgt, np.int32(H), np.int32(W),
            np.float32(w_grad), np.float32(w_ms), d_dI, d_se,
        )
        eng.k_bwd(
            eng.queue, (K * 64,), (64,),
            d_p, d_c, d_poly, d_bb, d_dI,
            np.int32(K), np.int32(H), np.int32(W), np.int32(n_segs),
            np.float32(w_bend), d_gp, d_gc,
        )
        eng.k_adam(
            eng.queue, (n_adam,), None,
            d_p, d_mp, d_vp, d_gp,
            d_c, d_mc, d_vc, d_gc,
            np.int32(K),
            np.float32(lr_xy_val * scale_lr),
            np.float32(lr_sig_val * scale_lr),
            np.float32(lr_c * scale_lr),
            np.float32(b1), np.float32(b2),
            np.float32(bc1), np.float32(bc2),
            np.float32(lo_xy), np.float32(hi_xy),
            np.float32(0.32), np.float32(max_sig), np.float32(4.0),
        )

        if step == 0 or (step + 1) % check_every == 0 or step == steps - 1:
            cl.enqueue_copy(eng.queue, se_host, d_se).wait()
            raw = float(se_host.mean())
            if raw < best_mse:
                best_mse = raw
                cl.enqueue_copy(eng.queue, best_P, d_p)
                cl.enqueue_copy(eng.queue, best_C, d_c)
                eng.queue.finish()
            if verbose and (step == 0 or (step + 1) % max(1, steps // 4) == 0 or step == steps - 1):
                print(
                    f"  [gpu-refine] paso {step + 1:>3}/{steps} | MSE {raw:.5f} "
                    f"| PSNR {psnr(raw):5.2f} dB"
                )

    # Reajuste NNLS final exacto en GPU (si mejora MSE)
    masks = render_masks_gpu(best_P, (H, W), n_segs=n_segs, pad_sigmas=pad_sigmas)
    img_adam = np.clip(np.einsum("khw,kc->hwc", masks, best_C), 0.0, 1.0)
    loss_adam = mse(img_adam, target_f)
    c_nnls = solve_colors_fast(masks, target_f, iters=200)
    img_nnls = np.clip(np.einsum("khw,kc->hwc", masks, c_nnls), 0.0, 1.0)
    loss_nnls = mse(img_nnls, target_f)
    if loss_nnls <= loss_adam:
        final_C = c_nnls
        final_mse = loss_nnls
    else:
        final_C = best_C
        final_mse = loss_adam

    new_strokes = [
        Stroke.from_row(best_P[i], np.clip(final_C[i], 0.0, 4.0))
        for i in range(K)
    ]
    secs = time.time() - t0
    return new_strokes, {
        "skipped": False,
        "backend": "opencl",
        "mse_raw": float(best_mse),
        "mse": float(final_mse),
        "psnr": float(psnr(final_mse)),
        "respawned": int(respawned),
        "secs": float(secs),
    }
