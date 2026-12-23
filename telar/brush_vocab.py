"""Vocabulario de pinceladas de luz aprendido de un dataset.

Ajustar TELAR (pinceladas Bezier) a muchas imagenes produce familias de
trazos recurrentes: washes de fondo, horizontes, bordes, arcos y detalles.
k-means++ (tecnica existente) agrupa esas geometrias en dos representaciones:

1. `motifs` (canonicos): formas centradas en (0, 0) y alineadas a angulo 0.
   Son verdaderas "palabras" geometricas invariantes a traslacion y rotacion
   que el escultor coloca sobre los picos del residuo y los bordes.
2. `class_atoms` (espacio-cromaticos por clase): distribucion aprendida de
   donde, con que escala, orientacion y color aparecen los trazos de cada
   clase, separada en tres bandas (washes, medios, finos). Permite generar
   imagenes nuevas y coherentes sin copiar imagenes de entrenamiento.

Todo sigue siendo puramente TELAR: curvas aditivas de luz, sin difusion,
sin GAN, sin VAE y sin autoregresion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .brush import Stroke, jitter_stroke
from .gpu import canonicalize_stroke_row
from .vocabulary import kmeans

STROKE_WEIGHTS = np.array(
    [1.0, 1.0, 1.2, 1.2, 1.2, 1.2, 1.0, 1.0, 1.4], dtype=np.float64
)
MOTIF_WEIGHTS = np.array(
    [1.2, 1.2, 1.3, 1.3, 1.3, 1.3, 1.2, 1.2, 1.8], dtype=np.float64
)
# Atributos espacio-cromaticos por trazo (normalizados respecto a `size`):
# [cx, cy, p0x-cx, p0y-cy, p1x-cx, p1y-cy, p2x-cx, p2y-cy, p3x-cx, p3y-cy, sigma, r, g, b]
ATOM_WEIGHTS = np.array(
    [1.8, 1.8, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0, 0.9, 0.9, 2.2, 1.3, 1.3, 1.3],
    dtype=np.float64,
)


def stroke_features(strokes: list[Stroke], size: int) -> np.ndarray:
    rows = []
    inv = 1.0 / max(1e-6, float(size))
    for st in strokes:
        rows.append(
            [
                st.p0x * inv,
                st.p0y * inv,
                st.p1x * inv,
                st.p1y * inv,
                st.p2x * inv,
                st.p2y * inv,
                st.p3x * inv,
                st.p3y * inv,
                st.sigma * inv,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def features_to_stroke(row: np.ndarray, size: int) -> Stroke:
    r = np.asarray(row, dtype=np.float64)
    return Stroke(
        p0x=float(r[0] * size),
        p0y=float(r[1] * size),
        p1x=float(r[2] * size),
        p1y=float(r[3] * size),
        p2x=float(r[4] * size),
        p2y=float(r[5] * size),
        p3x=float(r[6] * size),
        p3y=float(r[7] * size),
        sigma=float(np.clip(r[8] * size, 0.35, max(8.0, 0.28 * size))),
    )


def stroke_atom_vector(st: Stroke, size: int) -> np.ndarray:
    inv = 1.0 / max(1e-6, float(size))
    pts = np.array(
        [[st.p0x, st.p0y], [st.p1x, st.p1y], [st.p2x, st.p2y], [st.p3x, st.p3y]],
        dtype=np.float64,
    )
    c = pts.mean(axis=0)
    rel = (pts - c[None, :]) * inv
    col = np.clip(np.asarray(st.color, dtype=np.float64), 0.0, 2.5)
    return np.array(
        [
            c[0] * inv,
            c[1] * inv,
            rel[0, 0], rel[0, 1],
            rel[1, 0], rel[1, 1],
            rel[2, 0], rel[2, 1],
            rel[3, 0], rel[3, 1],
            st.sigma * inv,
            col[0], col[1], col[2],
        ],
        dtype=np.float64,
    )


def atom_vector_to_stroke(vec: np.ndarray, size: int) -> Stroke:
    v = np.asarray(vec, dtype=np.float64)
    cx, cy = v[0] * size, v[1] * size
    return Stroke(
        p0x=float(cx + v[2] * size),
        p0y=float(cy + v[3] * size),
        p1x=float(cx + v[4] * size),
        p1y=float(cy + v[5] * size),
        p2x=float(cx + v[6] * size),
        p2y=float(cy + v[7] * size),
        p3x=float(cx + v[8] * size),
        p3y=float(cy + v[9] * size),
        sigma=float(np.clip(v[10] * size, 0.35, max(8.0, 0.28 * size))),
        color=np.clip(v[11:14], 0.0, 2.5).copy(),
    )


def _kmeans_safe(
    X: np.ndarray,
    k: int,
    seed: int = 0,
    iters: int = 40,
    max_samples: int = 6000,
) -> tuple[np.ndarray, np.ndarray, float]:
    if len(X) == 0:
        return np.zeros((0, X.shape[1])), np.zeros(0, dtype=np.int64), 0.0
    rng = np.random.default_rng(seed)
    if len(X) > max_samples:
        idx = rng.choice(len(X), size=max_samples, replace=False)
        X_fit = X[idx]
    else:
        X_fit = X
    k = int(max(1, min(k, len(X_fit))))
    return kmeans(X_fit, k=k, seed=seed, iters=iters)


@dataclass
class StrokeVocabulary:
    strokes: list[Stroke]
    colors: np.ndarray
    size: int
    k: int
    inertia: float
    motifs: np.ndarray = field(default_factory=lambda: np.zeros((0, 9), dtype=np.float32))
    motif_inertia: float = 0.0
    class_atoms: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    class_palettes: dict[str, np.ndarray] = field(default_factory=dict)
    class_modes: dict[str, list[dict[str, np.ndarray]]] = field(default_factory=dict)

    def sample(
        self,
        rng: np.random.Generator,
        n: int,
        size: int | None = None,
        color_jitter: float = 0.08,
    ) -> list[Stroke]:
        """Muestreo global heredado (compatible con versiones previas)."""
        size = int(size or self.size)
        factor = size / float(self.size)
        shape = (size, size)
        out: list[Stroke] = []
        for _ in range(n):
            base = self.strokes[int(rng.integers(len(self.strokes)))]
            st = base.scaled(factor)
            st = jitter_stroke(st, rng, shape)
            st.sigma = float(np.clip(st.sigma, 0.35, max(8.0, 0.28 * size)))
            if len(self.colors):
                color = self.colors[int(rng.integers(len(self.colors)))].copy()
                gain = rng.uniform(0.82, 1.08, 3)
                color = np.clip(color * gain + rng.normal(0.0, color_jitter, 3), 0.0, 2.5)
            else:
                color = np.ones(3)
            st.color = color
            out.append(st)
        return out

    def sample_class_scene(
        self,
        rng: np.random.Generator,
        class_name: str,
        n_strokes: int = 64,
        size: int | None = None,
        palette_mix: float = 0.25,
    ) -> list[Stroke]:
        """Genera una escena nueva de una clase usando modos de escena y atomos espacio-cromaticos.

        Si existen `class_modes`, elige primero un modo visual coherente (ej. cielo azul /
        avion rojo vs nublado / avion blanco) para no mezclar fondos incompatibles.
        """
        size = int(size or self.size)
        if class_name in self.class_modes and len(self.class_modes[class_name]) > 0:
            modes = self.class_modes[class_name]
            mode = modes[int(rng.integers(len(modes)))]
            bands = mode
            anchor = None
            if class_name in self.class_palettes and len(self.class_palettes[class_name]) > 0:
                pals = self.class_palettes[class_name]
                anchor = np.clip(pals[int(rng.integers(len(pals)))], 0.05, 1.5)
        elif class_name in self.class_atoms:
            bands = self.class_atoms[class_name]
            pals = self.class_palettes.get(class_name, np.zeros((0, 3)))
            anchor = None
            if len(pals) > 0:
                p1 = pals[int(rng.integers(len(pals)))]
                p2 = pals[int(rng.integers(len(pals)))]
                alpha = float(rng.uniform(0.25, 0.75))
                anchor = np.clip(alpha * p1 + (1.0 - alpha) * p2, 0.05, 1.5)
        else:
            return self.sample(rng, n_strokes, size=size)

        wash = bands.get("wash", np.zeros((0, 14)))
        mid = bands.get("mid", np.zeros((0, 14)))
        fine = bands.get("fine", np.zeros((0, 14)))
        if len(wash) + len(mid) + len(fine) == 0:
            return self.sample(rng, n_strokes, size=size)

        n_wash = max(4, int(round(n_strokes * 0.18)))
        n_mid = max(8, int(round(n_strokes * 0.44)))
        n_fine = max(4, n_strokes - n_wash - n_mid)

        plan = [(wash, n_wash, 0.022, 0.16), (mid, n_mid, 0.028, 0.13), (fine, n_fine, 0.032, 0.11)]
        out: list[Stroke] = []
        # 1. Luz ambiente suave en el centro para evitar "agujero negro" cuando los
        #    atomos aprendidos se concentran en bordes/esquinas (dist_center ~ 0.43).
        if len(wash) > 0:
            w_col = np.clip(np.median(wash[:, 11:14], axis=0), 0.06, 0.65)
            for _ in range(3):
                cx_a = float(np.clip(rng.normal(0.50, 0.16), 0.18, 0.82))
                cy_a = float(np.clip(rng.normal(0.50, 0.16), 0.18, 0.82))
                ang_a = float(rng.uniform(0.0, np.pi))
                hl = float(rng.uniform(0.24, 0.36))
                dx_a, dy_a = math.cos(ang_a) * hl, math.sin(ang_a) * hl
                amb = np.array([
                    cx_a, cy_a,
                    -dx_a, -dy_a,
                    -0.33 * dx_a, -0.33 * dy_a,
                    0.33 * dx_a, 0.33 * dy_a,
                    dx_a, dy_a,
                    float(rng.uniform(0.18, 0.24)),
                    float(w_col[0] * rng.uniform(0.26, 0.42)),
                    float(w_col[1] * rng.uniform(0.26, 0.42)),
                    float(w_col[2] * rng.uniform(0.26, 0.42)),
                ], dtype=np.float64)
                out.append(atom_vector_to_stroke(amb, size))

        for pool_idx, (pool, count, pos_jit, col_jit_scale) in enumerate(plan):
            if len(pool) == 0:
                continue
            # Muestreo estratificado: dividir en 4 zonas (centro vs bordes/arriba/abajo)
            # para distribuir la exposicion equilibradamente en toda la escena.
            dist_c = np.hypot(pool[:, 0] - 0.5, pool[:, 1] - 0.5)
            inner = np.where(dist_c < 0.36)[0]
            outer = np.where(dist_c >= 0.36)[0]
            for s_i in range(count):
                if len(inner) > 0 and len(outer) > 0:
                    use_inner = (s_i % 2 == 0)
                    src = inner if use_inner else outer
                    i = int(src[int(rng.integers(len(src)))])
                else:
                    i = int(rng.integers(len(pool)))
                vec = pool[i].copy()
                # Si es muy cerca del borde, acercar ligeramente el trazo al interior
                if float(np.hypot(vec[0] - 0.5, vec[1] - 0.5)) > 0.52 and rng.random() < 0.55:
                    vec[0] = 0.5 + (vec[0] - 0.5) * float(rng.uniform(0.55, 0.80))
                    vec[1] = 0.5 + (vec[1] - 0.5) * float(rng.uniform(0.55, 0.80))
                if len(pool) > 3 and rng.random() < 0.30:
                    j = int(rng.integers(len(pool)))
                    d = float(np.linalg.norm(pool[j, :2] - vec[:2]))
                    if d < 0.28:
                        w = float(rng.uniform(0.15, 0.35))
                        vec = (1.0 - w) * vec + w * pool[j]
                vec[0] = float(np.clip(vec[0] + rng.normal(0.0, pos_jit), 0.0, 1.0))
                vec[1] = float(np.clip(vec[1] + rng.normal(0.0, pos_jit), 0.0, 1.0))
                ang = float(rng.normal(0.0, 0.14))
                ca, sa = math.cos(ang), math.sin(ang)
                sc = float(rng.uniform(0.88, 1.14))
                for p_idx in range(4):
                    rx, ry = vec[2 + p_idx * 2], vec[3 + p_idx * 2]
                    vec[2 + p_idx * 2] = (rx * ca - ry * sa) * sc
                    vec[3 + p_idx * 2] = (rx * sa + ry * ca) * sc
                vec[10] = float(np.clip(vec[10] * rng.uniform(0.88, 1.15), 0.004, 0.24))
                # Recorte suave de brillos extremos (evita que 1 trazo de lum=2.5 oscurezca la escena)
                c = np.clip(vec[11:14], 0.0, 1.05) * float(rng.uniform(0.84, 1.12))
                if pool_idx == 0:
                    c = c * 0.58  # washes mas suaves para no quemar bordes
                if anchor is not None and palette_mix > 0.0:
                    mix = float(rng.uniform(0.0, palette_mix * 0.45))
                    c = (1.0 - mix) * c + mix * anchor
                c = c + rng.normal(0.0, col_jit_scale * 0.16, 3)
                vec[11:14] = np.clip(c, 0.0, 1.15)
                out.append(atom_vector_to_stroke(vec, size))
        return out

    def save(self, path: str | Path) -> None:
        params = np.stack([st.to_row() for st in self.strokes], axis=0)
        payload: dict[str, np.ndarray] = {
            "params": params,
            "colors": np.asarray(self.colors, dtype=np.float64),
            "size": np.int64(self.size),
            "k": np.int64(self.k),
            "inertia": np.float64(self.inertia),
            "motifs": np.asarray(self.motifs, dtype=np.float32),
            "motif_inertia": np.float64(self.motif_inertia),
            "class_names": np.asarray(sorted(self.class_atoms.keys()), dtype=str),
        }
        for cname, bands in self.class_atoms.items():
            for bname, arr in bands.items():
                payload[f"atom__{cname}__{bname}"] = np.asarray(arr, dtype=np.float32)
            if cname in self.class_palettes:
                payload[f"pal__{cname}"] = np.asarray(self.class_palettes[cname], dtype=np.float32)
            if cname in self.class_modes:
                payload[f"nmodes__{cname}"] = np.int64(len(self.class_modes[cname]))
                for m_idx, mbands in enumerate(self.class_modes[cname]):
                    for bname, arr in mbands.items():
                        payload[f"mode__{cname}__{m_idx}__{bname}"] = np.asarray(arr, dtype=np.float32)
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "StrokeVocabulary":
        z = np.load(path, allow_pickle=False)
        params = np.asarray(z["params"], dtype=np.float64)
        size = int(z["size"])
        colors = np.asarray(z["colors"], dtype=np.float64)
        strokes = [
            Stroke.from_row(params[i], colors[i % len(colors)] if len(colors) else np.ones(3))
            for i in range(len(params))
        ]
        motifs = (
            np.asarray(z["motifs"], dtype=np.float32)
            if "motifs" in z
            else np.zeros((0, 9), dtype=np.float32)
        )
        motif_inertia = float(z["motif_inertia"]) if "motif_inertia" in z else 0.0
        class_atoms: dict[str, dict[str, np.ndarray]] = {}
        class_palettes: dict[str, np.ndarray] = {}
        class_modes: dict[str, list[dict[str, np.ndarray]]] = {}
        if "class_names" in z:
            for cname in [str(c) for c in z["class_names"]]:
                bands: dict[str, np.ndarray] = {}
                for bname in ("wash", "mid", "fine"):
                    key = f"atom__{cname}__{bname}"
                    if key in z:
                        bands[bname] = np.asarray(z[key], dtype=np.float32)
                class_atoms[cname] = bands
                pkey = f"pal__{cname}"
                if pkey in z:
                    class_palettes[cname] = np.asarray(z[pkey], dtype=np.float32)
                nmkey = f"nmodes__{cname}"
                if nmkey in z:
                    n_m = int(z[nmkey])
                    mlist: list[dict[str, np.ndarray]] = []
                    for m_idx in range(n_m):
                        mb: dict[str, np.ndarray] = {}
                        for bname in ("wash", "mid", "fine"):
                            mk = f"mode__{cname}__{m_idx}__{bname}"
                            if mk in z:
                                mb[bname] = np.asarray(z[mk], dtype=np.float32)
                        if mb:
                            mlist.append(mb)
                    class_modes[cname] = mlist
        return cls(
            strokes=strokes,
            colors=colors,
            size=size,
            k=int(z["k"]),
            inertia=float(z["inertia"]),
            motifs=motifs,
            motif_inertia=motif_inertia,
            class_atoms=class_atoms,
            class_palettes=class_palettes,
            class_modes=class_modes,
        )


def build_stroke_vocabulary(
    strokes: list[Stroke],
    size: int,
    k: int = 96,
    seed: int = 0,
    verbose: bool = True,
    max_samples: int = 6000,
    strokes_by_class: dict[str, list[Stroke]] | None = None,
    image_records_by_class: dict[str, list[tuple[np.ndarray, list[Stroke]]]] | None = None,
    atoms_per_band: int = 48,
    modes_per_class: int = 5,
) -> StrokeVocabulary:
    if not strokes:
        raise ValueError("no hay pinceladas para construir el vocabulario")
    colors_all = np.stack([np.asarray(st.color, dtype=np.float64) for st in strokes])
    # Guardar muestra compacta de colores si hay decenas de miles de pinceladas
    rng = np.random.default_rng(seed)
    if len(colors_all) > 8000:
        cidx = rng.choice(len(colors_all), size=8000, replace=False)
        colors_store = colors_all[cidx]
    else:
        colors_store = colors_all

    # 1. Vocabulario global heredado (coordenadas absolutas)
    X = stroke_features(strokes, size)
    Xw = X * STROKE_WEIGHTS[None, :]
    centers, _, inertia = _kmeans_safe(Xw, k=k, seed=seed, max_samples=max_samples)
    centers = centers / STROKE_WEIGHTS[None, :]
    vocab_strokes = [features_to_stroke(c, size) for c in centers]
    for st in vocab_strokes:
        st.color = np.ones(3, dtype=np.float64)

    # 2. Motivos canonicos (invariantes a traslacion y rotacion)
    canon_rows = np.stack(
        [canonicalize_stroke_row(st.to_row(), size) for st in strokes], axis=0
    )
    Mc = canon_rows * MOTIF_WEIGHTS[None, :]
    m_centers, _, m_inertia = _kmeans_safe(Mc, k=k, seed=seed + 13, max_samples=max_samples)
    motifs = (m_centers / MOTIF_WEIGHTS[None, :]).astype(np.float32)

    # 3. Atomos espacio-cromaticos por clase y banda de escala (wash / mid / fine)
    class_atoms: dict[str, dict[str, np.ndarray]] = {}
    class_palettes: dict[str, np.ndarray] = {}
    if strokes_by_class:
        for cname, c_strokes in sorted(strokes_by_class.items()):
            if not c_strokes:
                continue
            vecs = np.stack([stroke_atom_vector(st, size) for st in c_strokes], axis=0)
            sig_rel = vecs[:, 10]
            wash_v = vecs[sig_rel >= 0.055]
            mid_v = vecs[(sig_rel >= 0.020) & (sig_rel < 0.055)]
            fine_v = vecs[sig_rel < 0.020]
            bands: dict[str, np.ndarray] = {}
            for bname, arr, kb in (
                ("wash", wash_v, max(8, atoms_per_band // 2)),
                ("mid", mid_v, atoms_per_band),
                ("fine", fine_v, atoms_per_band),
            ):
                if len(arr) >= 4:
                    Aw = arr * ATOM_WEIGHTS[None, :]
                    det_seed = seed + sum(ord(ch) for ch in (cname + bname)) % 997
                    ac, _, _ = _kmeans_safe(Aw, k=kb, seed=det_seed, max_samples=3000)
                    bands[bname] = (ac / ATOM_WEIGHTS[None, :]).astype(np.float32)
                elif len(arr) > 0:
                    bands[bname] = arr.astype(np.float32)
            class_atoms[cname] = bands
            # Paletas dominantes de la clase (8 modos RGB)
            cols = np.clip(vecs[:, 11:14], 0.0, 1.5)
            p_centers, _, _ = _kmeans_safe(cols, k=min(8, len(cols)), seed=seed + 31, max_samples=3000)
            class_palettes[cname] = p_centers.astype(np.float32)

    # 4. Modos de escena por clase (agrupa imagenes con layout RGB 4x4 similar)
    class_modes: dict[str, list[dict[str, np.ndarray]]] = {}
    if image_records_by_class:
        for cname, recs in sorted(image_records_by_class.items()):
            if len(recs) < 4:
                continue
            layouts = np.stack([r[0].ravel() for r in recs], axis=0).astype(np.float64)
            k_m = min(modes_per_class, max(2, len(recs) // 8))
            det_seed = seed + sum(ord(ch) for ch in cname) % 991
            _, labels, _ = kmeans(layouts, k=k_m, seed=det_seed, iters=30)
            modes_list: list[dict[str, np.ndarray]] = []
            for m_idx in range(k_m):
                m_strokes: list[Stroke] = []
                for r_i, (_, sts) in enumerate(recs):
                    if labels[r_i] == m_idx:
                        m_strokes.extend(sts)
                if len(m_strokes) < 12:
                    continue
                vecs = np.stack([stroke_atom_vector(st, size) for st in m_strokes], axis=0)
                sig_rel = vecs[:, 10]
                wash_v = vecs[sig_rel >= 0.055]
                mid_v = vecs[(sig_rel >= 0.020) & (sig_rel < 0.055)]
                fine_v = vecs[sig_rel < 0.020]
                mbands: dict[str, np.ndarray] = {}
                for bname, arr, kb in (
                    ("wash", wash_v, 16),
                    ("mid", mid_v, 36),
                    ("fine", fine_v, 36),
                ):
                    if len(arr) >= 4:
                        Aw = arr * ATOM_WEIGHTS[None, :]
                        ac, _, _ = _kmeans_safe(Aw, k=kb, seed=det_seed + m_idx * 17, max_samples=2000)
                        mbands[bname] = (ac / ATOM_WEIGHTS[None, :]).astype(np.float32)
                    elif len(arr) > 0:
                        mbands[bname] = arr.astype(np.float32)
                if mbands:
                    modes_list.append(mbands)
            if modes_list:
                class_modes[cname] = modes_list

    vocab = StrokeVocabulary(
        strokes=vocab_strokes,
        colors=colors_store,
        size=size,
        k=len(vocab_strokes),
        inertia=float(inertia),
        motifs=motifs,
        motif_inertia=float(m_inertia),
        class_atoms=class_atoms,
        class_palettes=class_palettes,
        class_modes=class_modes,
    )
    if verbose:
        n_modes_total = sum(len(v) for v in class_modes.values())
        print(
            f"  vocabulario: {vocab.k} resonancias, {len(motifs)} motivos canonicos "
            f"y {n_modes_total} modos de escena de {len(strokes)} pinceladas "
            f"(inercia {inertia:.4f} | motivos {m_inertia:.4f} | clases {len(class_atoms)})"
        )
    return vocab
