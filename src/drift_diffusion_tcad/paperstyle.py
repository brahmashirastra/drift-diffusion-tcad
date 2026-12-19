"""Figure settings shared by the suite's process repos.

The same file sits in the oxidation and the implant package (as
``paperstyle.py``), so the two repos' figures match. Keep the copies
identical. Importing this module does not import matplotlib.

Text is set in Computer Modern. When a LaTeX installation with cm-super is
on the machine, matplotlib's ``text.usetex`` mode is used, so labels are
typeset by LaTeX. Otherwise the figures fall back to
matplotlib's own Computer Modern fonts (``mathtext.fontset = "cm"``), which
needs nothing installed; CI uses this fallback. Label strings are written
so they render in both modes: math goes between dollar signs, and plain
text that may hold underscores or percent signs goes through ``text()``;
parameter-set names go through ``setname()``.

Set the environment variable ``PAPERSTYLE_USETEX=0`` to force the fallback
(or ``=1`` to insist on LaTeX).
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess

# Figure widths in inches: one column and the full page width.
SINGLE = 3.4
ONEHALF = 5.0
DOUBLE = 7.0
GOLDEN = 0.618

# Colour-blind-aware palette: blue and green from Okabe-Ito
# (Wong, Nature Methods 8, 441, 2011), magenta and violet from the IBM design
# palette, sky blue, grey. Lines also differ in dash pattern, so a figure still
# reads in greyscale. Names: BLUE, MAGENTA, GREEN, VIOLET, SKY, GREY.
PALETTE = ["#0072B2", "#D81B60", "#009E73", "#785EF0", "#56B4E9", "#555555"]
SKY = PALETTE[4]
CMAP = "viridis"                   # perceptually uniform fallback map
RAMP = ["#f2f8fc", PALETTE[4], PALETTE[0], PALETTE[3], PALETTE[1]]   # white, sky, blue, violet, magenta


def ramp_cmap(name: str = "paper_ramp"):
    """Sequential colour map through the palette (light sky to magenta), for maps and temperature series."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, RAMP)
DASHES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1))]
MARKERS = ["o", "s", "^", "D", "v", "x"]
DATA_MARKER = dict(linestyle="none", markerfacecolor="white", markeredgewidth=0.6,
                   markersize=3.0)
LW = 0.8                           # data lines; reference lines use LW_THIN
LW_THIN = 0.5


def tint(color: str, f: float) -> str:
    """``color`` mixed with white: f = 1 keeps the colour, f = 0 gives white."""
    c = color.lstrip("#")
    rgb = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(255 - f * (255 - v)):02x}" for v in rgb)


BASE = {
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.titleweight": "normal",
    "axes.titlelocation": "center",
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.45,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": False,
    "lines.linewidth": LW,
    "lines.markersize": 3.0,
    "patch.linewidth": 0.45,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.major.width": 0.45,
    "ytick.major.width": 0.45,
    "xtick.minor.width": 0.32,
    "ytick.minor.width": 0.32,
    "legend.frameon": False,
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "black",
    "legend.borderpad": 0.4,
    "legend.handlelength": 2.2,
    "hatch.linewidth": 0.4,
    "image.cmap": CMAP,
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),
    "pdf.fonttype": 42,
}

USETEX = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{textcomp}",
}

FALLBACK = {
    "text.usetex": False,
    "font.family": "serif",
    "font.serif": ["cmr10", "CMU Serif", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
}

_STATE = {"usetex": False}


@functools.lru_cache(maxsize=1)
def latex_available() -> bool:
    """True when LaTeX and the cm-super fonts matplotlib needs are installed."""
    if not (shutil.which("latex") and shutil.which("kpsewhich")):
        return False
    try:
        out = subprocess.run(["kpsewhich", "type1ec.sty"], capture_output=True,
                             text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.stdout.strip())


def apply(usetex: bool | None = None) -> bool:
    """Reset matplotlib to its defaults, then apply the paper style.

    ``usetex=None`` uses LaTeX when it is installed. Returns whether LaTeX
    text is on.
    """
    import matplotlib

    matplotlib.rcdefaults()
    matplotlib.rcParams.update(BASE)
    matplotlib.rcParams["axes.prop_cycle"] = matplotlib.cycler(color=PALETTE)
    if usetex is None:
        env = os.environ.get("PAPERSTYLE_USETEX", "").strip()
        usetex = latex_available() if env not in ("0", "1") else env == "1"
    on = bool(usetex)
    matplotlib.rcParams.update(USETEX if on else FALLBACK)
    _STATE["usetex"] = on
    return on


def usetex() -> bool:
    """Whether the style applied last uses LaTeX for text."""
    return _STATE["usetex"]


_ESCAPES = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&",
            "#": r"\#"}


def text(s: str) -> str:
    """Plain text that may hold _ % & #, made safe for the current mode.

    Only the parts outside $...$ are escaped, so math in the string still
    renders.
    """
    parts = s.split("$")
    for i in range(0, len(parts), 2):
        if usetex():
            parts[i] = "".join(_ESCAPES.get(c, c) for c in parts[i])
        else:
            # The cmr10 text font has no underscore glyph; take it from math.
            parts[i] = parts[i].replace("_", r"$\_$")
    return "$".join(parts)


def setname(name: str) -> str:
    """A parameter-set or model name as code prints it, in typewriter type."""
    if usetex():
        return r"\texttt{" + text(name) + "}"
    return r"$\mathtt{" + name.replace("_", r"\_") + "}$"


def figsize(width: float = SINGLE, ratio: float = GOLDEN) -> tuple[float, float]:
    """(width, height) in inches for a figure of the given width."""
    return (width, width * ratio)


def panel_label(ax, letter: str, x: float = 0.03, y: float = 0.95) -> None:
    """Put '(a)', '(b)', ... in the upper-left corner inside an axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top")


def save(fig, stem: str, outdir) -> list:
    """Write ``<stem>.png`` (300 dpi) to outdir and ``<stem>.pdf`` (vector) to outdir/pdf/.

    The PDF carries no creation date. With LaTeX on, the embedded font
    subsets get new random tags on each run, so the PDF bytes still change;
    the PNG and the figure report do not.
    """
    import logging
    from pathlib import Path

    # fontTools warns about the old timestamps inside the cmr10 font files.
    logging.getLogger("fontTools").setLevel(logging.ERROR)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "pdf").mkdir(exist_ok=True)
    paths = [outdir / "pdf" / f"{stem}.pdf", outdir / f"{stem}.png"]
    fig.savefig(paths[0], metadata={"CreationDate": None, "ModDate": None,
                                    "Producer": None, "Creator": None})
    fig.savefig(paths[1], metadata={"Software": None})
    return paths
