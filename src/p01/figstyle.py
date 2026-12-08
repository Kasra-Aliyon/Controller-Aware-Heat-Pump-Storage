"""P01 figure style: Times New Roman, the v9 look, Energy-ready output.

Usage in every S6 figure script:
    from figstyle import apply, save, WIDTH, INK, MUTED, GRID, BLUE, ORANGE, GREEN, PURPLE
    apply()
    fig, ax = plt.subplots(figsize=(WIDTH["double"], 3.4))
    ...
    save(fig, OUT / "Figure_3")   # writes .pdf .eps .svg .tif .png and checks them

Widths follow Elsevier artwork sizes: single column 90 mm, 1.5 column 140 mm,
double column 190 mm. Draw at the final printed width so 8-9 pt text stays 8-9 pt.
"""
from __future__ import annotations

from pathlib import Path
import base64
import os

import matplotlib
from matplotlib import font_manager
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STYLE = HERE / "p01_energy.mplstyle"
FONT_DIR = Path(os.environ.get("P01_FONT_DIR", "/System/Library/Fonts/Supplemental"))
FONT_FILES = ["Times New Roman.ttf", "Times New Roman Bold.ttf",
              "Times New Roman Italic.ttf", "Times New Roman Bold Italic.ttf"]
MM = 1 / 25.4
WIDTH = {"single": 90 * MM, "onehalf": 140 * MM, "double": 190 * MM}
RASTER_DPI = 1000  # Elsevier: line art >= 1000 dpi, combination >= 500, halftone >= 300

# v9 palette (render_figures_v9.py): ink, muted axes, light grid, four series colours.
INK, MUTED, GRID = "#1C2833", "#5D6D7E", "#D5DDE3"
BLUE, ORANGE, GREEN, PURPLE = "#2a6fb0", "#d0662a", "#1f9d7a", "#8a62c9"


def apply() -> None:
    """Register Times New Roman and load the style. Fail loudly if the font is missing."""
    for name in FONT_FILES:
        path = FONT_DIR / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    found = font_manager.findfont("Times New Roman", fallback_to_default=False)
    if "Times New Roman" not in Path(found).name:
        raise RuntimeError(f"Times New Roman not found (got {found}); figures must not fall back")
    plt.style.use(str(STYLE))


def panel(ax, letter: str, title: str = "") -> None:
    """v9 panel label: '(a) Title', left-aligned above the axes."""
    ax.set_title(f"({letter}) {title}".rstrip(), loc="left")


def save(fig, stem: Path, formats=("pdf", "eps", "svg", "tif", "png")) -> list[Path]:
    """Write vector (PDF/EPS/SVG, fonts embedded as TrueType) and 1000 dpi raster files, then check them."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        path = stem.with_suffix(f".{ext}")
        kw = {}
        if ext in ("png", "tif"):
            kw["dpi"] = RASTER_DPI
        if ext == "tif":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        # Preserve the final printed width; crop-to-content would change it.
        with matplotlib.rc_context({"savefig.bbox": None}):
            fig.savefig(path, **kw)
        if ext == "svg":
            # Keep searchable text and embed the actual font files for portability.
            faces = []
            for name in FONT_FILES:
                encoded = base64.b64encode((FONT_DIR / name).read_bytes()).decode("ascii")
                weight = "bold" if "Bold" in name else "normal"
                italic = "italic" if "Italic" in name else "normal"
                faces.append("@font-face {font-family:'Times New Roman';"
                             f"font-weight:{weight};font-style:{italic};"
                             f"src:url(data:font/ttf;base64,{encoded}) format('truetype');}}")
            svg = path.read_text()
            svg = svg.replace("<defs>", "<defs><style type=\"text/css\">" + "\n".join(faces) + "</style>", 1)
            path.write_text(svg)
        written.append(path)
    plt.close(fig)
    check(written)
    return written


def check(paths) -> None:
    """Raise if a vector file lacks Times New Roman or a raster file is below RASTER_DPI."""
    for path in map(Path, paths):
        if path.suffix in (".pdf", ".eps"):
            data = path.read_bytes()
            if b"TimesNewRoman" not in data:
                raise RuntimeError(f"{path.name}: Times New Roman not embedded")
            if b"DejaVu" in data:
                raise RuntimeError(f"{path.name}: DejaVu fallback font present")
            if path.suffix == ".pdf":
                from pypdf import PdfReader
                for page in PdfReader(path).pages:
                    fonts = page["/Resources"].get("/Font", {})
                    for font in fonts.get_object().values():
                        if "TimesNewRoman" not in str(font.get_object().get("/BaseFont", "")):
                            raise RuntimeError(f"{path.name}: non-Times font embedded")
        elif path.suffix == ".svg":
            svg = path.read_text(errors="ignore")
            if "Times New Roman" not in svg or svg.count("data:font/ttf;base64,") != 4:
                raise RuntimeError(f"{path.name}: Times New Roman faces not embedded")
        elif path.suffix in (".png", ".tif"):
            from PIL import Image
            with Image.open(path) as im:
                dpi = im.info.get("dpi", (0, 0))[0]
            if round(dpi) < RASTER_DPI:
                raise RuntimeError(f"{path.name}: {dpi:.0f} dpi < {RASTER_DPI}")
