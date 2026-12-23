# TELAR — imágenes como exposiciones largas de luz

[![GitHub](https://img.shields.io/badge/GitHub-Mrskipy%2FTELAR-181717?logo=github)](https://github.com/Mrskipy/TELAR)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mrskipy/TELAR/blob/main/TELAR_Colab_T4.ipynb)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Backends](https://img.shields.io/badge/backends-CUDA%20(T4)%20%7C%20OpenCL%20(Iris%20Xe)%20%7C%20CPU-orange.svg)](#backends-de-render)

**TELAR** (*Trazado de Estelas Luminosas Aprendidas por Resonancia*) genera y entrena
imágenes sin difusión, sin GAN, sin VAE y sin autoregresión.

La idea central: una imagen es una **exposición larga** sobre un lienzo negro donde
se depositan, de forma **aditiva**, trazos de luz. No hay píxeles "denoised" ni un
decodificador que prediga la imagen: hay un **fotómetro** que sumó luz.

```
imagen(x, y) = clip( Σ_k  máscara_k(x, y) · color_k , 0, 1 )
```

Cada `máscara_k` es la estela gaussiana de una curva (un hilo o una pincelada) y
`color_k` es su intensidad RGB no negativa.

**Repositorio:** https://github.com/Mrskipy/TELAR · **Notebook Colab T4:** [`TELAR_Colab_T4.ipynb`](TELAR_Colab_T4.ipynb) · [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mrskipy/TELAR/blob/main/TELAR_Colab_T4.ipynb)

---

## TELAR Studio (Gradio): entrena y genera con tus imágenes

**TELAR Studio** (`telar_gradio.py`) es una interfaz **Gradio** que reúne todo el flujo TELAR-GLO sin tocar código:

| Pestaña | Qué hace |
|---|---|
| 🏋️ **Entrenar con mis imágenes** | Sube tus fotos sueltas y/o un **ZIP con una subcarpeta por clase** (`flores/`, `nubes/`…), ajusta hiperparámetros (tamaño, pinceladas, latente, MLP, épocas, batch, lr…) y entrena en **CUDA / OpenCL / CPU** con barra de progreso, PSNR/MSE/ETA, reconstrucciones en vivo, botón de parada y descarga del checkpoint `.pt`. |
| ✨ **Generar** | Imágenes nuevas por clase a 64–512 px (256×256 por defecto) desde cualquier checkpoint (`custom_models/`, `checkpoints/`, `out_glo*/`), con muestreo de variedad local, mezcla de escenas o gaussiana; descarga en ZIP. |
| 🌊 **Morph** | Transición suave entre dos clases del modelo activo (interpolación esférica de latentes + embeddings de clase). |
| 🎨 **Ajustar 1 imagen** | Inversión latente TELAR-GLO (rápida en GPU) o escultura directa de pinceladas (OpenCL GPU, o refinamiento PyTorch CUDA/CPU) sobre una foto tuya. |

Cada dataset subido se guarda en `custom_datasets/<dataset>/<clase>/`, los modelos en `custom_models/<modelo>/telar_glo.pt` (con `metricas_glo.json`) y los resultados/descargas en `outputs/`. El backend se elige solo (`auto` → CUDA → OpenCL → CPU).

### En Colab T4 (recomendado)

Abre [`TELAR_Colab_T4.ipynb`](TELAR_Colab_T4.ipynb) en Colab:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mrskipy/TELAR/blob/main/TELAR_Colab_T4.ipynb)

1. `Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU`.
2. Ejecuta **solo 2 celdas**:

| Celda | Qué hace |
|---|---|
| 1. Preparar entorno | Comprueba la GPU T4 (`nvidia-smi`, `torch.cuda`), clona/actualiza el repositorio e instala Gradio (~30 s) |
| 2. Abrir TELAR Studio | `telar_gradio.launch_in_colab(port=7860, height=1000, backend="auto", share=True)`: muestra la interfaz Gradio dentro del notebook (iframe de Colab) y un enlace público temporal `*.gradio.live`; con `auto` usa **CUDA en la T4** |

Todo lo demás (subir tus imágenes o un ZIP por clases, entrenar, generar a 256×256, morphs, ajustar 1 imagen) se hace desde la interfaz: **no hay que ejecutar más celdas**. El notebook incluye además una sección opcional por CLI para reproducir el entrenamiento CIFAR-10 de 5.000 imágenes (`train_glo.py --backend cuda ...`, 160 pinceladas, 100 épocas) y ver/descargar sus resultados.

### En local

```bash
pip install "gradio>=4.44,<6"
python telar_gradio.py                      # http://127.0.0.1:7860 (abre el navegador)
python telar_gradio.py --backend cuda       # fuerza CUDA (GPU NVIDIA)
python telar_gradio.py --backend opencl     # fuerza GPU Intel/AMD/NVIDIA vía OpenCL
python telar_gradio.py --backend cpu        # fuerza CPU
python telar_gradio.py --port 7861 --no-browser
python telar_gradio.py --share              # enlace público temporal *.gradio.live
```

También sigue disponible la interfaz web clásica sin dependencias extra (`python telar_ui.py --port 7860 --backend auto`), con subida de imágenes y entrenamiento en CUDA/OpenCL/CPU, y `train_glo.py --custom-dir ...` para entrenar tus propias imágenes por línea de comandos.

#### Backends de render

| Backend | Módulo | Hardware | Notas |
|---|---|---|---|
| **CUDA** (PyTorch) | `telar/torch_render.py` | GPU NVIDIA (Colab T4, etc.) | `torch.autograd.Function` con backward analítico exacto; `torch.compile` opcional con fallback a eager; sin `pyopencl` |
| **OpenCL** | `telar/gpu.py` | Intel Iris Xe / AMD / NVIDIA con `pyopencl` | Renderizador original de TELAR-GLO; también usado por `train_dataset.py` y TELAR Studio |
| **CPU** | `telar/torch_render.py` | Cualquier CPU | Lento, útil para pruebas y smoke tests |

Los tres backends implementan **la misma matemática** (polilínea Bézier uniforme de `n_segs` segmentos, cápsula gaussiana sobre el segmento más cercano, gradientes analíticos por el teorema de la envolvente, pérdida multi-escala MSE + bordes + pools 2×2/4×4) y **los checkpoints son portables** entre ellos: un `telar_glo.pt` entrenado en OpenCL se carga en CUDA/CPU y viceversa.

---

## Las dos primitivas de luz

| Primitiva | Módulo | Geometría | Papel |
|---|---|---|---|
| **Hilo** | `telar/engine.py` | Lissajous amortiguado (13 parámetros) | Primitiva original. Excelente para patrones, órbitas y texturas luminosas. |
| **Pincelada** | `telar/brush.py` / `telar/gpu.py` | Curva de Bézier cúbica (4 puntos de control + ancho gaussiano) | Añadida después (técnica gráfica existente) para que el ajuste pueda seguir bordes, arcos y rectas de fotos reales sin dejar bucles. En GPU OpenCL/CUDA se evalúa como **cápsula gaussiana suave** (brillo uniforme y gradientes analíticos exactos). |

Ambas son arcos continuos de luz, no parches ni tokens.

## Cómo se entrena

### 1. Ajuste por imagen (escultor por resonancia)

El escultor (`ResonanceSculptor` / `BrushSculptor`) ajusta cada imagen real sin retropropagación en la fase de resonancia:

1. **Tejido piramidal coarse-to-fine**: ajusta a baja resolución, reescala los trazos
   y añade detalle en la resolución siguiente.
2. **Resonancia codiciosa** (matching pursuit): muestrea cientos de trazos candidatos,
   se queda con el que maximiza la proyección de energía sobre el residuo y le asigna
   el color óptimo por mínimos cuadrados no negativos. Los candidatos se sesgan con la
   CDF del residuo (más probabilidad donde la imagen falla) y, en pinceladas, con el
   mapa de bordes para alinear los trazos con los contornos.
3. **Mezcla no negativa de colores**: actualizaciones multiplicativas tipo Lee–Seung
   para resolver todos los colores a la vez (`solve_colors`).
4. **Pulido por coordenadas**: perturbaciones locales de cada trazo que se aceptan
   solo si reducen el error.
5. **Refinamiento por gradientes** (`telar/gpu.py`, `telar/refine.py`, `telar/refine_brush.py`):
   en **GPU OpenCL** (`telar/gpu.py`, compatible con Intel Iris Xe / AMD / NVIDIA) se
   ejecutan matching pursuit paralelo, resta exacta `subtract_stroke`, render forward,
   pérdida multi-escala (MSE + bordes + promedios 2× y 4×), backprop analítico (teorema
   de la envolvente), re-siembra birth-death de trazos muertos y paso Adam directamente en
   GPU. En el fallback CPU se usa PyTorch (`refine_brush.py` / `refine.py`).

### 2. TELAR-GLO: modelo latente conjunto de pinceladas

`train_glo.py` + `telar/glo.py` entrenan un `BezierStrokeDecoder` (~2.78 M parámetros, 3 capas × 512) que mapea `(z, clase)` → `K` pinceladas Bézier ancladas elásticamente a una cuadrícula multi-escala (`wash` / `mid` / `fine`), más un vector latente `z_i` por imagen de train. El entrenamiento usa los gradientes analíticos exactos del renderizador físico (OpenCL en local, PyTorch CUDA/T4 en Colab o PyTorch CPU) con Adam, ruido latente y proyección a la esfera. La generación muestrea nuevos `z` dentro de la variedad latente aprendida de cada clase (ancla + vecinos cercanos: `local_manifold`), y los renderiza vectorialmente a 256×256 o más.

### Qué es propio y qué es técnica existente

- **Propio / original**: el paradigma de imagen como exposición aditiva de trazos de
  luz; la resonancia codiciosa guiada por residuo y bordes; el vocabulario de
  resonancias como "palabras" que son curvas de luz; el emparejamiento
  trazo↔residuo como mecanismo de aprendizaje; TELAR-GLO como variedad latente cuyas
  salidas son pinceladas de luz y no píxeles.
- **Técnicas existentes añadidas para mejorar** (pedido explícito del usuario):
  curvas de Bézier, descenso por gradientes con Adam, k-means++, reescalado LANCZOS,
  dataset CIFAR-10, `torch.compile` (Inductor/Triton) para fusionar kernels en CUDA.

## Dataset real: CIFAR-10

`telar/dataset.py` descarga CIFAR-10 desde la URL oficial de Toronto
(`cifar-10-python.tar.gz`, ~170 MB), extrae solo `data_batch_1` (train) y `test_batch`
(test) y borra el tar. **Train** se usa para ajustar imágenes reales y aprender el
vocabulario; **test** (imágenes nunca vistas) se usa para evaluar.

`telar/brush_vocab.py` aprende un **vocabulario de resonancias** con k-means++:

- **`motifs` canónicos**: formas geométricas centradas en `(0, 0)` y alineadas a ángulo 0
  (invariantes a traslación y rotación), que el escultor coloca sobre picos del residuo
  y bordes como prior.
- **`class_atoms` y `class_modes`**: átomos espacio-cromáticos por clase en tres bandas
  (`wash`, `mid`, `fine`) agrupados por **modos de escena** (clustering k-means++ de
  layouts 4×4 RGB) para evitar mezclar fondos incompatibles al generar.
- **Generación equilibrada**: muestreo estratificado (centro vs bordes), luz ambiente
  suave en el centro y curva de película suave (Reinhard-lite) para que la suma aditiva
  no queme las esquinas ni oscurezca el sujeto.

## Uso

```bash
# Requisitos: Python 3.12, numpy, Pillow, torch (opcional pero muy recomendado)
pip install -r requirements.txt
# En local con GPU Intel/AMD/NVIDIA por OpenCL, además:
pip install pyopencl

# TELAR Studio (Gradio): entrena y genera con tus imágenes
pip install "gradio>=4.44,<6"
python telar_gradio.py                      # http://127.0.0.1:7860 (abre el navegador)
python telar_gradio.py --backend cuda       # fuerza CUDA (GPU NVIDIA)
python telar_gradio.py --backend opencl     # fuerza GPU Intel/AMD/NVIDIA vía OpenCL
python telar_gradio.py --backend cpu        # fuerza CPU
python telar_gradio.py --share              # enlace público temporal *.gradio.live

# Interfaz web clásica TELAR Studio (sin dependencias extra)
python telar_ui.py --port 7860

# Demo con objetivos sintéticos (galaxia, amanecer, esferas, ondas)
python demo.py all --size 256 --threads 96
python demo.py galaxia --size 128 --threads 48 --out out_galaxia
python demo.py random --n 3 --threads 48
python demo.py improvise --state out_dataset/train_00_avion.npz --n 4
python demo.py galaxia --engine threads --size 128 --threads 48   # primitiva original

# Pipeline completo con CIFAR-10 en GPU OpenCL (600 train, 30 test, 80 trazos)
python train_dataset.py --per-class 60 --size 96 --strokes 80 --k 128 \
    --train-steps 260 --eval-per-class 3 --eval-steps 260 \
    --gen-per-class 2 --gen-global 6 --gen-strokes 96 --out out_dataset_gpu

# TELAR-GLO con GPU OpenCL local (Intel Iris Xe): 1,000 train, 160 pinceladas, HD 256
python train_glo.py --per-class 100 --size 64 --strokes 160 --latent-dim 64 \
    --hidden 512 --epochs 90 --batch-size 25 --lr-dec 2.4e-3 --lr-z 0.12 \
    --z-noise 0.05 --eval-per-class 2 --invert-steps 100 \
    --gen-per-class 3 --hr-size 256 --out out_glo_1k

# TELAR-GLO en GPU NVIDIA (CUDA, p. ej. Colab T4 o PC con NVIDIA): corrida de referencia 5k
python train_glo.py --backend cuda --per-class 500 --size 64 --strokes 160 \
    --latent-dim 64 --hidden 512 --layers 3 --epochs 100 --batch-size 25 \
    --lr-dec 2.4e-3 --lr-z 0.12 --z-noise 0.05 --w-grad 0.06 --w-ms 0.25 \
    --n-segs 14 --eval-per-class 2 --invert-steps 100 --gen-per-class 3 \
    --hr-size 256 --seed 7 --save-every 20 --out out_glo_5k
# --backend auto elige CUDA > OpenCL > CPU. Opciones útiles:
#   --compile off         desactiva torch.compile (eager)
#   --init-from ruta.pt   continúa desde un checkpoint TELAR-GLO
#   --backend cpu         prueba en CPU

# Entrenar con tus propias imágenes (CLI, CUDA/OpenCL/CPU)
python train_glo.py --backend auto --custom-dir custom_datasets/mi_dataset \
    --fit-mode crop --size 64 --strokes 128 --latent-dim 32 \
    --hidden 384 --layers 3 --epochs 120 --batch-size 16 \
    --eval-per-class 2 --gen-per-class 4 --hr-size 256 --save-every 20 \
    --out out_glo_mi_dataset

# Forzar CPU si no hay OpenCL GPU
python train_dataset.py --cpu --per-class 1 --size 96 --strokes 48 --k 48 --out out_dataset

# Verificación del renderizador PyTorch (gradcheck + comparación con OpenCL)
python tests/test_torch_render.py
```

Salidas principales de `train_glo.py` en `--out`:

- `telar_glo.pt` — checkpoint portable (decoder + latentes + nombres de clase).
- `telar_glo_last.pt` — checkpoint parcial cada `--save-every` épocas (reanudable con `--init-from`).
- `train_real_vs_glo.png` — imagen real vs reconstrucción TELAR-GLO en train.
- `test_inversion.png` — objetivo real de test vs inversión latente (20 imágenes nunca vistas).
- `generadas_por_clase.png`, `generada_hd_<clase>.png`, `generadas_hd_256.png` — generaciones nuevas por clase y en HD 256×256.
- `novedad_vs_vecino_train.png` — generación nueva frente a su vecino más cercano en train.
- `morphs_latentes.png` — interpolaciones suaves en espacio latente de pinceladas.
- `metricas_glo.json` y `galeria.html` — métricas e informe navegable.

Salidas principales de `train_dataset.py` en `--out`:

- `dataset_train.png` — hoja de contactos de las imágenes reales usadas.
- `train_XX_<clase>_cmp.png` — objetivo real | reconstrucción TELAR.
- `vocabulario.npz` y `vocabulario_motivos.png` — resonancias aprendidas.
- `test_XX_<clase>_objetivo.png`, `..._libre.png`, `..._vocab.png` — evaluación en test.
- `generada_XX.png` — imágenes nuevas generadas desde el vocabulario.
- `metricas.json` y `galeria.html` — métricas y galería navegable.

## Resultados reales

### Ajuste por imagen (CIFAR-10, 96×96 px)

Hardware GPU probado: **Intel(R) Iris(R) Xe Graphics** (80 CUs, 5157 MB, OpenCL via `pyopencl`).

| Corrida | Backend | Imágenes train | Trazos totales | Config | PSNR train | SSIM train | s/img | Test libre | Test vocab | Tiempo total |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `out_dataset` | CPU (PyTorch) | 10 (1/clase) | 480 | 48 trazos, 80 pasos | 25.45 dB | — | 57.3 s | 24.90 dB (n=4) | 24.69 dB (n=4) | 1,092.5 s |
| `out_bench_gpu` | OpenCL GPU | 10 (1/clase) | 480 | 48 trazos, 220 pasos | 31.88 dB | 0.8773 | 0.49 s | 29.19 dB (n=10) | 29.11 dB (n=10) | 15.6 s |
| **`out_dataset_gpu`** | **OpenCL GPU** | **600 (60/clase)** | **47,899** | **80 trazos, 260 pasos** | **33.86 dB** | **0.9420** | **0.75 s** | **33.83 dB (n=30)** | **33.76 dB (n=30)** | **517.2 s** |

Mejora respecto al baseline CPU:
- **+8.41 dB** en train (25.45 → 33.86 dB), **+8.93 dB** en test libre (24.90 → 33.83 dB) y **+9.07 dB** en test con vocabulario (24.69 → 33.76 dB).
- **~117× más rápido** en el mismo presupuesto (48 trazos: 57.3 s → 0.49 s/img) y **~76× más rápido** incluso con 80 trazos y 3.25× pasos Adam (0.75 s/img).
- Máximos observados en `out_dataset_gpu`: `rana` train **43.5 dB**, `barco` train **41.8 dB**, `pajaro` test **40.23 dB** (vocab).
- En la ablación de curvatura se confirmó que `w_bend > 0` degradaba Adam (−1.78 dB con `w_bend=0.02`), por lo que quedó en `w_bend=0.0`, con `lr_xy=0.0115·size`.

#### PSNR medio por clase en train (`out_dataset_gpu`, n=60/clase)

| Clase | PSNR (dB) | SSIM | Clase | PSNR (dB) | SSIM |
|---|---:|---:|---|---:|---:|
| avion | 35.22 | 0.9475 | perro | 34.13 | 0.9450 |
| barco | 35.09 | 0.9526 | gato | 34.11 | 0.9444 |
| pajaro | 34.72 | 0.9423 | caballo | 33.23 | 0.9390 |
| ciervo | 34.19 | 0.9393 | rana | 32.69 | 0.9323 |
| auto | 32.61 | 0.9415 | camion | 32.56 | 0.9364 |

### TELAR-GLO: generación latente conjunta de pinceladas (`telar/glo.py`, `train_glo.py`)

Para superar la generación por muestreo independiente de átomos, **TELAR-GLO** entrena un
`BezierStrokeDecoder` (sin píxeles, sin difusión, sin GAN y sin VAE) que mapea `(z, clase)`
a `K` pinceladas Bézier **ancladas elásticamente** a una cuadrícula multi-escala (`wash` /
`mid` / `fine`), optimizando conjuntamente el decodificador y los latentes `z_i` usando los
gradientes analíticos exactos del renderizador físico (OpenCL en local, PyTorch CUDA en T4).

| Corrida | Backend | Imágenes train | Trazos `K` | Anclaje | Épocas | Train PSNR / SSIM | Test inversión PSNR / SSIM | Tiempo |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `out_glo_pilot` | OpenCL | 200 (20/clase) | 96 | Libre | 15 | 15.47 dB / 0.2835 | 14.91 dB / 0.2736 (n=10) | 17.4 s |
| `out_glo_probe3` | OpenCL | 200 (20/clase) | 128 | Libre | 120 | 17.70 dB / 0.3550 | 15.31 dB / 0.2676 (n=10) | 172.1 s |
| `out_glo_anchored` | OpenCL | 200 (20/clase) | 128 | **Elástico** | 120 | **21.46 dB / 0.5736** | 15.62 dB / 0.2583 (n=10) | 146.2 s |
| `out_glo_1k` | OpenCL | 1,000 (100/clase) | 160 | Elástico | 90 | 19.85 dB / 0.4763 | 17.38 dB / 0.3259 (n=20) | 622.7 s |
| **`out_glo_5k`** | **OpenCL (Iris Xe)** | **5,000 (500/clase)** | **160** | **Elástico** | **100** | **21.35 dB / 0.5674** | **19.13 dB / 0.4350 (n=20)** | **1918.2 s (1881 s train)** |

Hallazgos clave:
- El **anclaje elástico multi-escala** eliminó la ambigüedad de permutación de trazos: **+3.76 dB** y **+0.2186 SSIM** en train con las mismas 200 imágenes y 120 épocas.
- Escalar a **1,000 imágenes** con regularización `z_noise=0.05` elevó la generalización en test nunca visto (**inversión latente**): **15.62 → 17.38 dB (+1.76 dB)** y **0.2583 → 0.3259 SSIM (+0.0676)**, con picos de **22.03 dB** (`ciervo`), **20.98 dB** (`rana`) y **20.88 dB** (`avion`).
- El muestreo local de variedad (`local_manifold`: ancla + vecinos cercanos en espacio latente) produce siluetas, horizontes y paletas por clase coherentes y distintas de su vecino más cercano en train, renderizables vectorialmente a **256×256** sin pixelación.
- El run de referencia **5k** (5.000 imágenes, 160 pinceladas, 100 épocas; 1918.2 s totales en Iris Xe, de ellos 1881.4 s de entrenamiento) alcanza **21.35 dB / 0.5674** en train y **19.13 dB / 0.4350** de inversión en test nunca visto: **+1.75 dB** y **+0.1091 SSIM** respecto a `out_glo_1k` (misma arquitectura, 5× más datos y 10 épocas más). Mejores clases en test: `ciervo` 23.28 dB, `avion` 22.78 dB, `rana` 22.48 dB. El checkpoint resultante está en `checkpoints/telar_glo_5k.pt`.

#### Verificación numérica del renderizador PyTorch/CUDA

`python tests/test_torch_render.py` comprueba en cada ejecución:

- `torch.autograd.gradcheck` en doble precisión: **OK** para render y pérdida multi-escala (B=1 y B=2), con el backward analítico propio.
- PyTorch CPU vs renderizador OpenCL de referencia (misma escena, B=2, K=10, 64×64): diferencia máxima de imagen **9.5e-7**, de MSE **≈1e-5**, de gradientes de parámetros **≈1.8e-5** y de color **≈6.6e-6**.
- Checkpoint `telar_glo_1k.pt` renderizado con ambos backends a 64 px: **77.66 dB PSNR** entre ellos (0.0011 de diferencia máxima, 0.00006 media); a 256 px la diferencia media es 0.00009.

### Imágenes de ejemplo

Generaciones nuevas HD 256×256 por clase (run de referencia `out_glo_5k`):

![Generaciones HD 256](docs/glo5k_generadas_hd_256.png)

Train real vs reconstrucción TELAR-GLO (`out_glo_5k`):

![Train real vs GLO](docs/glo5k_train_real_vs_glo.png)

Inversión latente en imágenes de test nunca vistas (`out_glo_5k`):

![Inversión en test](docs/glo5k_test_inversion.png)

Generación nueva vs su vecino más cercano en train (`out_glo_5k`):

![Novedad vs vecino](docs/glo5k_novedad_vs_vecino_train.png)

Morphs en espacio latente de pinceladas (`out_glo_5k`):

![Morphs](docs/glo5k_morphs_latentes.png)

Ajuste por imagen con pinceladas (CIFAR-10 96×96, `out_dataset_gpu`):

![Ajuste por imagen](docs/dataset_generadas_por_clase.png)

Ver `docs/` para más figuras (también las del run `out_glo_1k` con prefijo `glo_`) y los JSON de métricas (`docs/metricas_dataset_gpu.json`, `docs/metricas_glo_1k.json`, `docs/metricas_glo_5k.json`).

## Estructura

```
telar/
  gpu.py           motor OpenCL GPU (cápsulas Bézier, matching pursuit, Adam, birth-death, SSIM)
  torch_render.py  renderizador TELAR-GLO en PyTorch (CUDA/CPU): autograd analítico + torch.compile opcional
  glo.py           TELAR-GLO: BezierStrokeDecoder anclado + selección de backend + inversión + muestreo
  engine.py        hilos de Lissajous, splat gaussiano, CDF de residuo, render
  brush.py         pinceladas Bézier (CPU), escultor por resonancia, bordes
  brush_vocab.py   vocabulario k-means++: motivos canónicos, class_atoms y class_modes
  refine.py        refinamiento Adam de hilos (PyTorch CPU)
  refine_brush.py  refinamiento Adam de pinceladas (PyTorch CPU)
  train.py         escultor de hilos + guardado/carga
  vocabulary.py    k-means++ y vocabulario de hilos (primitiva original)
  dataset.py       descarga/parseo CIFAR-10 y hojas de contactos
  improvise.py     variaciones de estados y arte aleatorio
  targets.py       objetivos sintéticos
  gallery.py       galería HTML
tests/
  test_torch_render.py  gradcheck + comparación PyTorch vs OpenCL
docs/              figuras de muestra y métricas JSON
checkpoints/       checkpoints TELAR-GLO preentrenados (portables entre backends)
demo.py            CLI de demo
telar_ui.py        interfaz web local TELAR Studio (generar, entrenar custom, ajustar 1 imagen)
train_dataset.py   pipeline CIFAR-10 completo (GPU OpenCL por defecto, --cpu fallback)
train_glo.py       entrenamiento TELAR-GLO (auto: CUDA > OpenCL > CPU), inversión en test, morphs y HD
TELAR_Colab_T4.ipynb  notebook de entrenamiento en Colab con GPU T4 (CUDA)
telar/ui.html      frontend web oscuro (sin dependencias externas)
requirements.txt   dependencias (pyopencl opcional)
data/              caché de CIFAR-10 (no versionada; se descarga sola)
```

## Límites honestos

- TELAR-GLO **no es difusión, ni GAN, ni VAE, ni autoregresión**: es un decodificador de
  pinceladas Bézier condicionado por `(z, clase)` más un latente por imagen de train.
  No hay encoder ni probabilidad explícita; generar es muestrear o interpolar en la
  variedad latente aprendida y renderizar los trazos como luz aditiva.
- No se entrena con millones de imágenes: CIFAR-10 es 32×32 y se reescala a 64×64
  (train_glo) o 96×96 (train_dataset) con LANCZOS; no hay más información real.
- El resultado es **impresionista** (color, composición y silueta reconocibles), no
  fotorrealista; con 160 pinceladas a 64 px el detalle fino (texto, caras pequeñas) se
  pierde. Más imágenes, épocas y pinceladas mejoran el detalle.
- El ajuste por imagen con vocabulario (128 motivos canónicos y 50 modos de escena sobre
  47,899 pinceladas) mejora la coherencia de color y atmósfera en generación, pero como
  prior en test empata con el ajuste libre (`delta -0.08 dB`) porque la búsqueda guiada
  por residuo + Adam en GPU ya converge muy cerca del óptimo local.
- El renderizador PyTorch (`telar/torch_render.py`) está verificado con `gradcheck` en
  doble precisión y contra el renderizador OpenCL en la misma máquina (CPU vs OpenCL);
  la ruta CUDA + `torch.compile` está pensada para Colab T4 y, si Inductor/Triton
  fallara, cae automáticamente a eager (la ejecución en T4 no se ha medido localmente
  porque esta máquina no tiene GPU NVIDIA).
- Los objetivos sintéticos (`galaxia`, etc.) son pruebas controladas, no dataset.

## Licencia

MIT — ver [LICENSE](LICENSE).
