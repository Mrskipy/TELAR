"""Galeria HTML estatica para revisar resultados."""

from __future__ import annotations

from pathlib import Path


def build_gallery(
    out_dir: str | Path,
    title: str = "TELAR / galeria",
    subtitle: str = (
        "Imagenes generadas como exposiciones largas de hilos de luz. "
        "Entrenadas por resonancia codiciosa, mezcla no negativa, pulido por "
        "coordenadas y refinamiento por gradientes. Sin difusion, sin GAN, "
        "sin VAE, sin autoregresion."
    ),
    pattern: str = "*.png",
) -> Path:
    out_dir = Path(out_dir)
    files = sorted(out_dir.glob(pattern), key=lambda p: p.name.lower())
    cards = []
    for f in files:
        caption = f.stem.replace("_", " ")
        cards.append(
            f'<figure><img src="{f.name}" alt="{caption}" loading="lazy">'
            f"<figcaption>{caption}</figcaption></figure>"
        )
    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 48px 28px; background: #07080d; color: #e8e8ef;
    font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif;
  }}
  header {{ max-width: 1200px; margin: 0 auto 34px; }}
  h1 {{ font-size: clamp(28px, 5vw, 54px); margin: 0 0 8px; letter-spacing: -0.03em; }}
  h1 span {{ color: #ffb86b; }}
  p {{ color: #9aa0b4; max-width: 74ch; line-height: 1.55; margin: 0; }}
  .grid {{
    max-width: 1200px; margin: 0 auto; display: grid; gap: 22px;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  }}
  figure {{
    margin: 0; background: #0e1018; border: 1px solid #1c2030;
    border-radius: 14px; overflow: hidden;
  }}
  img {{ display: block; width: 100%; height: auto; }}
  figcaption {{
    padding: 10px 12px; font-size: 12px; color: #8d93a8;
    text-transform: uppercase; letter-spacing: 0.08em;
  }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p>{subtitle}</p>
</header>
<div class="grid">
{''.join(cards)}
</div>
</body>
</html>
"""
    path = out_dir / "galeria.html"
    path.write_text(html, encoding="utf-8")
    return path
