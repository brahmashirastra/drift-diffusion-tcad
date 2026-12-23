"""Building blocks of ``views.py``: plain dictionaries that the live page (site/) draws and that a script can read.

A view is a function that takes plain control values and returns one JSON-ready dictionary (no plotting library). The
file is byte-identical in the three packages of the suite, as are the page files in site/; no package imports another.

Keys of a view: ``title``; ``plots`` (see `plot`); ``result`` (``value``, ``unit``, ``label``); ``tables`` (see
`rows` and `grid`); ``datasets`` (tables whose rows select a data set) and ``points`` (one wide table) on validation
views; ``validity`` and ``sources`` (lists of sentences); ``notes`` (package warnings). A combination the package
refuses returns ``{"refusal": reason}`` instead of raising.

Text may carry ``*x*`` for italics and ``_{ox}`` for a subscript; nothing else is interpreted.
"""
from __future__ import annotations

import functools
import inspect
import math
import warnings

import numpy as np

from .paperstyle import PALETTE, RAMP

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
ROLES = ("model", "suprem", "measured", "measured_other", "faint", "reference", "c1", "c2", "c3", "c4", "c5")
KINDS = ("line", "points", "bars", "image")


# -------------------------------------------------------------------------------------------------------- colours
MAGENTA = PALETTE[1]


def ramp(f):
    """Colour at f (0 to 1) along the README figures' map: white, sky, blue, violet, magenta."""
    f = min(max(float(f), 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(f), len(RAMP) - 2)
    a, b = ([int(c[k:k + 2], 16) for k in (1, 3, 5)] for c in RAMP[i:i + 2])
    return "#" + "".join(f"{round(p + (f - i) * (q - p)):02x}" for p, q in zip(a, b))


# ------------------------------------------------------------------------------------------------- numbers as text
def num(v, digits=1, sign=False):
    """Fixed-point text with a true minus sign; ``n/a`` for None or a non-finite value."""
    if v is None or not math.isfinite(float(v)):
        return "n/a"
    text = f"{abs(float(v)):.{digits}f}"
    zero = float(text) == 0.0
    return ("−" if v < 0 and not zero else "+" if sign and v > 0 and not zero else "") + text


def sci(v, digits=3):
    """``4.82 × 10⁻³``; plain text for magnitudes from 1 to 10."""
    if v is None or not math.isfinite(float(v)):
        return "n/a"
    m, e = f"{float(v):.{digits - 1}e}".split("e")
    m = m.replace("-", "−")
    return m if int(e) == 0 else f"{m} × 10{str(int(e)).translate(_SUP)}"


def power(v):
    """A doping or dose as ``10¹⁵`` when it is a power of ten, else as `sci`."""
    e = math.log10(float(v))
    return "10" + str(int(round(e))).translate(_SUP) if abs(e - round(e)) < 1e-9 else sci(v)


def sig(v, digits=3):
    """Fixed-point text with `digits` significant figures for magnitudes from 0.001 to 100000, else `sci`."""
    if v is None or not math.isfinite(float(v)):
        return "n/a"
    a = abs(float(v))
    if a == 0.0:
        return "0"
    if not 1e-3 <= a < 1e5:
        return sci(v, digits)
    return num(v, max(0, digits - 1 - math.floor(math.log10(a))))


def median_abs(values):
    """Median of the absolute values, NaN for an empty list."""
    v = np.abs(np.asarray(list(values), dtype=float))
    return float(np.median(v)) if v.size else math.nan


def largest(values):
    """The value of largest magnitude with its sign, NaN for an empty list."""
    v = np.asarray(list(values), dtype=float)
    return float(v[np.argmax(np.abs(v))]) if v.size else math.nan


# ------------------------------------------------------------------------------------------------------ plots
def _clean(values):
    out = []
    for v in np.asarray(values, dtype=float).ravel():
        out.append(float(f"{v:.6g}") if math.isfinite(v) else None)
    return out


def axis(label, lo, hi, scale="linear"):
    if scale not in ("linear", "log"):
        raise ValueError(f"unknown axis scale {scale!r}")
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and (scale == "linear" or lo > 0)):
        raise ValueError(f"bad axis limits {lo!r}, {hi!r} for {label!r}")
    return {"label": label, "min": lo, "max": hi, "scale": scale}


def line(x, y, role="model", label=None, tag=None, color=None):
    """A curve. ``label`` puts it in the legend and names its CSV column; ``tag`` is written at its right end;
    ``color`` replaces the colour of its role."""
    return _series("line", x, y, role, label, tag, color)


def points(x, y, role="measured", label=None, color=None):
    return _series("points", x, y, role, label, None, color)


def bars(edges, heights, role="model", label=None):
    """A histogram: one more edge than heights."""
    s = {"kind": "bars", "role": role, "label": label, "x": _clean(edges), "y": _clean(heights)}
    if len(s["x"]) != len(s["y"]) + 1:
        raise ValueError("bars need one more edge than heights")
    return s


def image(x, y, z, label):
    """A map of values from 0 to 1, rows along y, on uniform axes."""
    z = np.asarray(z, dtype=float)
    if z.shape != (len(y), len(x)):
        raise ValueError(f"image shape {z.shape} does not match axes {(len(y), len(x))}")
    return {"kind": "image", "role": "model", "label": label, "x": _clean([x[0], x[-1]]), "y": _clean([y[0], y[-1]]),
            "z": np.round(np.clip(z, 0.0, 1.0), 3).tolist()}


def _series(kind, x, y, role, label, tag, color):
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    s = {"kind": kind, "role": role, "label": label, "x": _clean(x), "y": _clean(y)}
    if len(s["x"]) != len(s["y"]):
        raise ValueError(f"series {label!r}: {len(s['x'])} x values, {len(s['y'])} y values")
    if tag is not None:
        s["tag"] = str(tag)
    if color is not None:
        s["color"] = color
    return s


def plot(title, x, y, series, *, size="main", note=None, mark=None, vlines=(), hlines=(), bands=()):
    """One set of axes. ``size`` is ``main``, ``sub`` (a low strip under it) or ``half`` (two side by side). ``mark``
    is {x, y, text}; ``vlines`` and ``hlines`` are {at, label}; ``bands`` are {from, to, label} along x."""
    if size not in ("main", "sub", "half"):
        raise ValueError(f"unknown plot size {size!r}")
    return {"title": title, "x": x, "y": y, "series": [s for s in series if s], "size": size, "note": note,
            "mark": mark, "vlines": list(vlines), "hlines": list(hlines), "bands": list(bands)}


# ------------------------------------------------------------------------------------------------------ tables
def rows(title, *items):
    """A list of (quantity, value, unit)."""
    return {"title": title, "rows": [[str(a), str(b), str(c)] for a, b, c in items]}


def grid(title, head, body, note=None):
    """A table with a header row."""
    body = [[str(c) for c in r] for r in body]
    if any(len(r) != len(head) for r in body):
        raise ValueError(f"table {title!r}: a row does not match its header")
    return {"title": title, "head": list(head), "body": body, "note": note}


def dataset_table(title, head, body):
    """A table whose rows select a data set: body is a list of (key or None, cells)."""
    if any(len(c) != len(head) for _, c in body):
        raise ValueError(f"table {title!r}: a row does not match its header")
    return {"title": title, "head": list(head), "body": [{"key": k, "cells": [str(v) for v in c]} for k, c in body]}


def number(name, value, lo, hi, unit=""):
    """float(value) inside [lo, hi], or a refusal that names the range."""
    v = float(value)
    if not (math.isfinite(v) and lo <= v <= hi):
        raise ValueError(f"{name} {value} is outside the range {lo:g} to {hi:g} {unit}".rstrip() + " of this view")
    return v


def choice(name, value, options):
    if value not in options:
        raise ValueError(f"unknown {name} {value!r}; accepted: {', '.join(map(str, options))}")
    return value


def make_view(*refused):
    """Decorator for a view function: package warnings become ``notes`` and the exceptions in `refused` become
    ``{"refusal": reason}``. A wrong call signature still raises."""
    def decorate(fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            signature.bind(*args, **kwargs)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    out = fn(*args, **kwargs)
                except refused as exc:
                    text = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
                    return {"refusal": str(text)}
            notes = list(out.get("notes", []))
            for w in caught:
                if issubclass(w.category, (DeprecationWarning, RuntimeWarning)):
                    continue
                if str(w.message) not in notes:
                    notes.append(str(w.message))
            return {**out, "notes": notes}
        return wrapper
    return decorate
