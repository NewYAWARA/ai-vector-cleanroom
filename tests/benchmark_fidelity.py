"""Designer fidelity metrics: is the output the shape, paint and structure a designer would draw?

Compare a truth SVG (256-unit benchmark canvas, one ``object-NN`` group per
designed object) with the handoff ``working.svg`` that a designer opens
(input pixel space). Masks are rendered with the product renderer at a
supersampled width, like ``_selection_masks``: one unit at a time, except that
output elements whose padded bounding boxes are far apart share one render and
are cut apart again (a render that spills outside those boxes is redone one
element at a time). All distances and areas are reported in input px of the
converted raster.

Visible masks (later elements occlude earlier ones) decide ownership and the
visual rows. Full masks (an object, or an object's elements, rendered alone)
decide whether an object is its true shape, so a lower shape traced only where
it shows is not mistaken for the whole shape.

Click counts follow the documented Illustrator Selection-tool behaviour (a
click selects the outermost group below the root). They are machine
estimates, not an Illustrator run and not measured human edit time.
"""
from __future__ import annotations

import copy
import hashlib
import math
import operator
from pathlib import Path
import re
import statistics
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from svg_renderer import render_svg_reference

SCHEMA = "designer-fidelity/v1"
SUMMARY_SCHEMA = "designer-fidelity-summary/v1"
METRIC_REVISION = 2            # 2: full-mask shape class, split/cover/reveal rules, truth baselines
EXACT_PX = 1.0                 # max boundary deviation for a "true shape" (input px)
SUPERSAMPLE = 4
ALPHA_THRESHOLD = 128
OWNERSHIP_SHARE = 0.5
DEVIATION_FLAG_PX = 1.5
DISTINGUISHABLE_PX = 1.5
STRAIGHT_TOLERANCE_PX = 0.05
NEAR_AXIS_MIN_LENGTH_PX = 3.0
NEAR_AXIS_DEGREES = (1e-6, 1.0)
TOLERANCE_PX = EXACT_PX        # outline tolerance for revealed areas, split elements and hairline ownership
REVEAL_COVERAGE = 0.9
REVEAL_MIN_AREA_PX = 0.25      # hidden area (input px^2) left after the tolerance that is still checked
SPLIT_SHARE = 0.1              # an element painting this share of another object's area must be split
SPLIT_MIN_AREA_PX = 1.0        # ... and at least this much (input px^2)
DEBRIS_AREA_PX = 1.0           # extra elements showing less (input px^2) are debris, ignored by selection
COLOUR_JND = 2.3               # CIE76; closer truth paints cannot be told apart, so not "merged"
AXIS_ALIGNED_DEGREES = 0.01
MAX_OUTPUT_DRAWABLES = 5000
MAX_RENDERS = 400              # output renders per raster (about 40 s at 384 px input)
BATCH_RENDERS = True
BATCH_MARGIN = 2               # render px around a drawable's conservative bounding box
BATCH_CELL = 16                # render px per occupancy cell when batching
TRUTH_UNITS = 256.0

DRAWABLE = {"path", "circle", "ellipse", "rect", "line", "polyline", "polygon"}
RESOURCES = {"defs", "clipPath", "mask", "pattern", "symbol", "marker"}
NATIVE_TARGETS = {"circle", "ellipse", "rect", "round_rect"}
NATIVE_FORBIDDEN = {"circle", "ellipse", "rect", "round_rect", "axis_aligned_rect"}
SHAPE_CLASSES = ("native", "true_path", "irregular", "fragmented", "missing")
OBJECT_CLASSES = SHAPE_CLASSES + ("not_measured",)
TASK_CATEGORIES = ("direct", "extra_selection", "redraw_needed")
TASK_KINDS = ("recolor", "edit_radius", "move", "delete")
SUITE_ORDER = ("standard", "adversarial", "composite", "counterexamples")
VARIANT_ORDER = ("clean", "jpeg75", "blur", "offwhite", "upscaled")
MISSING_VERDICTS = ("object_missing", "pair_member_missing")

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_NUM_RE = re.compile(_NUMBER)
_LENGTH_RE = re.compile(r"\s*(" + _NUMBER + r")\s*(px|pt|pc|mm|cm|in)?\s*")
_UNITS = {None: 1.0, "px": 1.0, "pt": 96 / 72, "pc": 16.0, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96.0}
_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", re.I)
_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7}
_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_NAMED = {"black": "#000000", "white": "#ffffff", "red": "#ff0000", "lime": "#00ff00", "green": "#008000",
          "blue": "#0000ff", "yellow": "#ffff00", "cyan": "#00ffff", "aqua": "#00ffff", "magenta": "#ff00ff",
          "fuchsia": "#ff00ff", "gray": "#808080", "grey": "#808080", "silver": "#c0c0c0", "maroon": "#800000",
          "olive": "#808000", "purple": "#800080", "teal": "#008080", "navy": "#000080", "orange": "#ffa500"}


def _local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _style(node):
    result = {}
    for field in (node.get("style") or "").split(";"):
        if ":" in field:
            key, value = field.split(":", 1)
            result[key.strip().lower()] = value.strip()
    return result


def _prop(node, name):
    """Specified value on one node: a style declaration beats the presentation attribute."""
    style = _style(node)
    value = style[name] if name in style else node.get(name)
    return None if value is None else value.split("!", 1)[0].strip()


def _length(value, default=None):
    match = _LENGTH_RE.fullmatch(str(value)) if value is not None else None
    if not match:
        return default
    result = float(match.group(1)) * _UNITS[match.group(2)]
    return result if math.isfinite(result) else default


def _length_or_percent(value, reference, default):
    text = str(value).strip() if value is not None else ""
    if text.endswith("%"):
        try:
            result = float(text[:-1]) * reference / 100.0
        except ValueError:
            return default
        return result if math.isfinite(result) else default
    return _length(text, default) if text else default


def _round(value, digits=4):
    return None if value is None else round(float(value), digits)


# --- transforms (a, b, c, d, e, f): x' = a x + c y + e, y' = b x + d y + f ---

def _mul(m, n):
    a1, b1, c1, d1, e1, f1 = m
    a2, b2, c2, d2, e2, f2 = n
    return (a1 * a2 + c1 * b2, b1 * a2 + d1 * b2, a1 * c2 + c1 * d2, b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1)


def _apply(m, x, y):
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _parse_transform(text):
    matrix = _IDENTITY
    for name, arguments in _TRANSFORM_RE.findall(text or ""):
        v = [float(value) for value in _NUM_RE.findall(arguments)]
        name = name.lower()
        if name == "matrix" and len(v) == 6:
            step = tuple(v)
        elif name == "translate" and v:
            step = (1.0, 0.0, 0.0, 1.0, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale" and v:
            step = (v[0], 0.0, 0.0, v[1] if len(v) > 1 else v[0], 0.0, 0.0)
        elif name == "rotate" and v:
            angle = math.radians(v[0])
            step = (math.cos(angle), math.sin(angle), -math.sin(angle), math.cos(angle), 0.0, 0.0)
            if len(v) >= 3:
                step = _mul(_mul((1.0, 0.0, 0.0, 1.0, v[1], v[2]), step), (1.0, 0.0, 0.0, 1.0, -v[1], -v[2]))
        elif name == "skewx" and v:
            step = (1.0, 0.0, math.tan(math.radians(v[0])), 1.0, 0.0, 0.0)
        elif name == "skewy" and v:
            step = (1.0, math.tan(math.radians(v[0])), 0.0, 1.0, 0.0, 0.0)
        else:
            continue
        matrix = _mul(matrix, step)
    return matrix


def _view_box(node):
    box = [float(value) for value in _NUM_RE.findall(node.get("viewBox") or "")]
    return box if len(box) == 4 and box[2] > 0 and box[3] > 0 else None


def _box_fit(box, width, height, aspect):
    """viewBox -> viewport mapping (sx, sy, tx, ty) under preserveAspectRatio."""
    vx, vy, vw, vh = box
    fields = (aspect or "xMidYMid meet").split()
    align = fields[0] if fields else "xMidYMid"
    if align == "none":
        sx, sy = width / vw, height / vh
        return sx, sy, -vx * sx, -vy * sy
    sx = sy = (max if len(fields) > 1 and fields[1] == "slice" else min)(width / vw, height / vh)
    tx = (width - vw * sx) * {"xMin": 0.0, "xMax": 1.0}.get(align[:4], 0.5) - vx * sx
    ty = (height - vh * sy) * {"YMin": 0.0, "YMax": 1.0}.get(align[4:], 0.5) - vy * sy
    return sx, sy, tx, ty


def _root_matrix(root, width_px):
    """Root user units -> input px for a render ``width_px`` input px wide, and the root's user viewport."""
    box = _view_box(root)
    width, height = _length(root.get("width")), _length(root.get("height"))
    if not width or not height:
        if box is None:
            raise ValueError("SVG needs width/height or a viewBox")
        width, height = box[2], box[3]
    scale = width_px / width
    if box is None:
        return (scale, 0.0, 0.0, scale, 0.0, 0.0), (width, height)
    sx, sy, tx, ty = _box_fit(box, width, height, root.get("preserveAspectRatio"))
    return (scale * sx, 0.0, 0.0, scale * sy, scale * tx, scale * ty), (box[2], box[3])


def _nested_viewport(node, parent):
    """A nested <svg>: its user units -> the parent's (x/y offset, viewBox, preserveAspectRatio)."""
    x = _length_or_percent(node.get("x"), parent[0], 0.0)
    y = _length_or_percent(node.get("y"), parent[1], 0.0)
    width = _length_or_percent(node.get("width"), parent[0], parent[0])
    height = _length_or_percent(node.get("height"), parent[1], parent[1])
    box = _view_box(node)
    if box is None or not width or not height or width <= 0 or height <= 0:
        return (1.0, 0.0, 0.0, 1.0, x, y), (width or parent[0], height or parent[1])
    sx, sy, tx, ty = _box_fit(box, width, height, node.get("preserveAspectRatio"))
    return (sx, 0.0, 0.0, sy, x + tx, y + ty), (box[2], box[3])


# --- path data ---

def _path_commands(data):
    """(command, values) with implicit repetition; stops at the first error like a renderer."""
    commands, pos, size, command = [], 0, len(data), None
    while True:
        while pos < size and data[pos] in " \t\r\n\f,":
            pos += 1
        if pos >= size:
            return commands, False
        char = data[pos]
        if char.isalpha():
            if char.upper() not in "MZLHVCSQTA":
                return commands, True
            pos += 1
            if char in "Zz":
                commands.append((char, ()))
                command = None
                continue
            command = char
        elif command is None:
            return commands, True
        kind, values = command.upper(), []
        for slot in range(_ARITY[kind]):
            while pos < size and data[pos] in " \t\r\n\f,":
                pos += 1
            if kind == "A" and slot in (3, 4):
                # Arc flags are single characters and may be written without separators.
                if pos < size and data[pos] in "01":
                    values.append(float(data[pos]))
                    pos += 1
                    continue
                return commands, True
            match = _NUM_RE.match(data, pos)
            if not match:
                return commands, True
            values.append(float(match.group()))
            pos = match.end()
        commands.append((command, tuple(values)))
        if kind == "M":
            command = "l" if command == "m" else "L"


def _subpaths(data):
    """Absolute segments per subpath: L/C/Q/A/Z tuples (kind, start, ..., end)."""
    commands, error = _path_commands(data or "")
    if commands and commands[0][0] not in "Mm":
        return [], True
    subpaths, current = [], None
    x = y = sx = sy = 0.0
    previous = None  # (kind, control) of the last curve, for S/T reflection
    for command, values in commands:
        kind = command.upper()
        ox, oy = (x, y) if command.islower() else (0.0, 0.0)
        if kind == "M":
            x, y = values[0] + ox, values[1] + oy
            sx, sy = x, y
            current = {"start": (x, y), "segments": [], "closed": False}
            subpaths.append(current)
            previous = None
            continue
        if current["closed"]:
            # A command after closepath starts a new subpath at the same initial point.
            current = {"start": (x, y), "segments": [], "closed": False}
            subpaths.append(current)
        start = (x, y)
        if kind == "Z":
            current["segments"].append(("Z", start, (sx, sy)))
            current["closed"] = True
            x, y, previous = sx, sy, None
            continue
        if kind == "L":
            segment = ("L", start, (values[0] + ox, values[1] + oy))
        elif kind == "H":
            segment = ("L", start, (values[0] + ox, y))
        elif kind == "V":
            segment = ("L", start, (x, values[0] + oy))
        elif kind in "CS":
            if kind == "C":
                first, rest = (values[0] + ox, values[1] + oy), values[2:]
            else:
                first = ((2 * x - previous[1][0], 2 * y - previous[1][1])
                         if previous and previous[0] == "C" else start)
                rest = values
            segment = ("C", start, first, (rest[0] + ox, rest[1] + oy), (rest[2] + ox, rest[3] + oy))
        elif kind in "QT":
            if kind == "Q":
                control, end = (values[0] + ox, values[1] + oy), (values[2] + ox, values[3] + oy)
            else:
                control = ((2 * x - previous[1][0], 2 * y - previous[1][1])
                           if previous and previous[0] == "Q" else start)
                end = (values[0] + ox, values[1] + oy)
            segment = ("Q", start, control, end)
        else:
            segment = ("A", start, abs(values[0]), abs(values[1]), values[2], values[3] != 0, values[4] != 0,
                       (values[5] + ox, values[6] + oy))
        current["segments"].append(segment)
        previous = ("C", segment[3]) if segment[0] == "C" else ("Q", segment[2]) if segment[0] == "Q" else None
        x, y = segment[-1]
    return subpaths, error


def _arc_geometry(segment):
    """Centre parameterisation (cx, cy, rx, ry, phi, sweep degrees signed), or None for a straight or empty arc."""
    _, (x1, y1), rx, ry, angle, large, sweep, (x2, y2) = segment
    if (x1, y1) == (x2, y2) or rx == 0 or ry == 0:
        return None
    phi = math.radians(angle)
    cos, sin = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    px, py = cos * dx + sin * dy, -sin * dx + cos * dy
    excess = (px / rx) ** 2 + (py / ry) ** 2
    if excess > 1:
        rx, ry = rx * math.sqrt(excess), ry * math.sqrt(excess)
    numerator = rx * rx * ry * ry - rx * rx * py * py - ry * ry * px * px
    denominator = rx * rx * py * py + ry * ry * px * px
    factor = math.sqrt(max(0.0, numerator / denominator)) if denominator else 0.0
    if large == sweep:
        factor = -factor
    cx, cy = factor * rx * py / ry, -factor * ry * px / rx
    ux, uy = (px - cx) / rx, (py - cy) / ry
    vx, vy = (-px - cx) / rx, (-py - cy) / ry
    delta = math.degrees(math.atan2(ux * vy - uy * vx, ux * vx + uy * vy))
    if sweep and delta < 0:
        delta += 360.0
    elif not sweep and delta > 0:
        delta -= 360.0
    return (cos * cx - sin * cy + (x1 + x2) / 2, sin * cx + cos * cy + (y1 + y2) / 2, rx, ry, phi, delta)


def _arc_sweep(segment):
    """Arc sweep in degrees (SVG endpoint parameterisation); 0 when omitted, None when straight."""
    if segment[1] == segment[-1]:
        return 0.0
    geometry = _arc_geometry(segment)
    return None if geometry is None else abs(geometry[-1])


def _straight_coded(points):
    """Control points within the tolerance of the chord line and between its ends (input px)."""
    (x0, y0), (x1, y1) = points[0], points[-1]
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return False
    for px, py in points[1:-1]:
        along = ((px - x0) * dx + (py - y0) * dy) / length
        offset = abs((px - x0) * dy - (py - y0) * dx) / length
        if offset > STRAIGHT_TOLERANCE_PX or along < -STRAIGHT_TOLERANCE_PX or along > length + STRAIGHT_TOLERANCE_PX:
            return False
    return True


def _near_axis(start, end):
    dx, dy = abs(end[0] - start[0]), abs(end[1] - start[1])
    if math.hypot(dx, dy) < NEAR_AXIS_MIN_LENGTH_PX:
        return 0
    angle = math.degrees(math.atan2(dy, dx))
    return int(NEAR_AXIS_DEGREES[0] < min(angle, 90.0 - angle) < NEAR_AXIS_DEGREES[1])


def _path_economics(data, matrix=_IDENTITY):
    """Designer anchors and straight-segment defects of one path; lengths in input px.

    Anchors are on-curve points; a closing point that repeats the start is not
    counted twice. An arc counts one anchor per started 90 degrees of sweep, the
    usual Bezier conversion on import (an assumption, not an Illustrator run).
    """
    subpaths, error = _subpaths(data)
    anchors = straight_curves = near_axis = 0
    for subpath in subpaths:
        segments = subpath["segments"]
        count, last = (1 if segments else 0), subpath["start"]
        for segment in segments:
            kind = segment[0]
            start, end = _apply(matrix, *segment[1]), _apply(matrix, *segment[-1])
            if kind == "Z":
                near_axis += _near_axis(start, end)
                continue
            if kind == "A":
                sweep = _arc_sweep(segment)
                if sweep == 0.0:
                    continue
                last = segment[-1]
                if sweep is None:
                    count += 1
                    near_axis += _near_axis(start, end)
                else:
                    count += max(1, math.ceil(sweep / 90.0 - 1e-6))
                continue
            count += 1
            last = segment[-1]
            if kind == "L":
                near_axis += _near_axis(start, end)
            elif _straight_coded([_apply(matrix, *point) for point in segment[1:]]):
                straight_curves += 1
                near_axis += _near_axis(start, end)
        if subpath["closed"] and count > 1 and math.dist(_apply(matrix, *last), _apply(matrix, *subpath["start"])) <= 1e-3:
            count -= 1
        anchors += count
    return {"anchors": anchors, "straight_coded_as_curve": straight_curves,
            "near_axis_misaligned": near_axis, "parse_error": error}


def _point_list(node):
    values = [float(value) for value in _NUM_RE.findall(node.get("points") or "")]
    return list(zip(values[0::2], values[1::2]))


def _path_data(node):
    """Path data of a path, line, polyline or polygon (None for the native primitives)."""
    tag = _local(node.tag)
    if tag == "path":
        return node.get("d") or ""
    if tag == "line":
        x1, y1, x2, y2 = (_length(node.get(name), 0.0) for name in ("x1", "y1", "x2", "y2"))
        return f"M{x1!r} {y1!r} L{x2!r} {y2!r}"
    if tag in ("polyline", "polygon"):
        points = _point_list(node)
        if not points:
            return ""
        return "M" + " L".join(f"{x!r} {y!r}" for x, y in points) + (" Z" if tag == "polygon" else "")
    return None


def _economics(node, matrix):
    data = _path_data(node)
    return None if data is None else _path_economics(data, matrix)


# --- native primitives ---

def _rect_params(node):
    x, y = _length(node.get("x"), 0.0), _length(node.get("y"), 0.0)
    width, height = _length(node.get("width")), _length(node.get("height"))
    if not width or not height or width <= 0 or height <= 0:
        return None
    rx, ry = _length(node.get("rx")), _length(node.get("ry"))
    rx = None if rx is None or rx < 0 else rx
    ry = None if ry is None or ry < 0 else ry
    rx = (ry if ry is not None else 0.0) if rx is None else rx
    ry = rx if ry is None else ry
    rx, ry = min(rx, width / 2), min(ry, height / 2)
    if rx <= 0 or ry <= 0:
        rx = ry = 0.0
    return x, y, width, height, rx, ry


def _ellipse_radii(node):
    if _local(node.tag) == "circle":
        radius = _length(node.get("r"))
        return (radius, radius) if radius and radius > 0 else None
    rx, ry = _length(node.get("rx")), _length(node.get("ry"))
    rx, ry = (ry if rx is None else rx), (rx if ry is None else ry)
    return (rx, ry) if rx and ry and rx > 0 and ry > 0 else None


def _zero_area(node):
    """True when a fill cannot paint anything: a line, or a path/polyline whose points are collinear."""
    tag = _local(node.tag)
    if tag == "line":
        return True
    if tag in ("polyline", "polygon"):
        points = _point_list(node)
    elif tag == "path":
        points = []
        for subpath in _subpaths(node.get("d"))[0]:
            points.append(subpath["start"])
            for segment in subpath["segments"]:
                if segment[0] != "A":
                    points.extend(segment[2:])
                elif _arc_sweep(segment):
                    return False  # a curved arc always encloses area
                else:
                    points.append(segment[-1])
    else:
        return False
    if len(points) < 3:
        return True
    (x0, y0) = points[0]
    far = max(points, key=lambda point: (point[0] - x0) ** 2 + (point[1] - y0) ** 2)
    dx, dy = far[0] - x0, far[1] - y0
    length = math.hypot(dx, dy)
    return length == 0 or all(abs((x - x0) * dy - (y - y0) * dx) / length <= 1e-9 for x, y in points)


def _anchor_count(node, matrix):
    """Designer anchors: circle/ellipse 4, rect 4, rounded rect 8, line 2, path on-curve points."""
    economics = _economics(node, matrix)
    if economics is not None:
        return economics["anchors"]
    tag = _local(node.tag)
    if tag in ("circle", "ellipse"):
        return 4 if _ellipse_radii(node) else 0
    if tag == "rect":
        params = _rect_params(node)
        return 0 if params is None else 8 if params[4] > 0 else 4
    return 0


def _local_box(node):
    """Bounding box of a drawable's geometry in its own user units (controls included); None when empty."""
    tag = _local(node.tag)
    points = []
    if tag in ("circle", "ellipse"):
        radii = _ellipse_radii(node)
        if radii:
            cx, cy = _length(node.get("cx"), 0.0), _length(node.get("cy"), 0.0)
            points = [(cx - radii[0], cy - radii[1]), (cx + radii[0], cy + radii[1])]
    elif tag == "rect":
        params = _rect_params(node)
        if params:
            points = [params[:2], (params[0] + params[2], params[1] + params[3])]
    else:
        for subpath in _subpaths(_path_data(node))[0]:
            points.append(subpath["start"])
            for segment in subpath["segments"]:
                if segment[0] != "A":
                    points.extend(segment[2:])
                    continue
                points.append(segment[-1])
                arc = _arc_geometry(segment)
                if arc:
                    cx, cy, rx, ry, phi = arc[:5]
                    half_x = math.hypot(rx * math.cos(phi), ry * math.sin(phi))
                    half_y = math.hypot(rx * math.sin(phi), ry * math.cos(phi))
                    points += [(cx - half_x, cy - half_y), (cx + half_x, cy + half_y)]
    if not points:
        return None
    xs, ys = [point[0] for point in points], [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _native_geometry(node, matrix):
    """A circle/ellipse/rect after its full transform, in input px."""
    tag = _local(node.tag)
    a, b, c, d = matrix[:4]
    if tag in ("circle", "ellipse"):
        radii = _ellipse_radii(node)
        if radii is None:
            return None
        center = _apply(matrix, _length(node.get("cx"), 0.0), _length(node.get("cy"), 0.0))
        u, s, _ = np.linalg.svd(np.array([[a, c], [b, d]]) @ np.diag(radii))
        return {"type": "ellipse", "center": center, "axes": (float(s[0]), float(s[1])),
                "angle": math.degrees(math.atan2(u[1, 0], u[0, 0])) % 180.0}
    if tag == "rect":
        params = _rect_params(node)
        if params is None:
            return None
        x, y, w, h, rx, ry = params
        corners = [_apply(matrix, px, py) for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
        return {"type": "rect", "corners": corners, "rx": rx * math.hypot(a, b), "ry": ry * math.hypot(c, d)}
    return None


def _native_kinds(node, matrix):
    """Kinds a native element counts as for counterexample checks."""
    geometry = _native_geometry(node, matrix)
    if geometry is None:
        return set()
    if geometry["type"] == "ellipse":
        major, minor = geometry["axes"]
        kinds = {"ellipse"} if _local(node.tag) == "ellipse" else set()
        return kinds | ({"circle"} if major - minor <= 1e-6 * max(1.0, major) else {"ellipse"})
    kinds = {"rect"} | ({"round_rect"} if geometry["rx"] > 0 else set())
    corners = geometry["corners"]
    aligned = True
    for first, second in ((corners[0], corners[1]), (corners[1], corners[2])):
        angle = math.degrees(math.atan2(abs(second[1] - first[1]), abs(second[0] - first[0])))
        aligned &= min(angle, 90.0 - angle) < AXIS_ALIGNED_DEGREES
    return kinds | ({"axis_aligned_rect"} if aligned else set())


def _param_error(truth, output):
    """Max abs difference of centre / radii / position / size / corner radius (input px)."""
    if truth is None or output is None or truth["type"] != output["type"]:
        return None
    if truth["type"] == "ellipse":
        (tx, ty), (ox, oy) = truth["center"], output["center"]
        (ta, tb), (oa, ob) = truth["axes"], output["axes"]
        errors = [abs(tx - ox), abs(ty - oy), abs(ta - oa), abs(tb - ob)]
        if ta - tb >= EXACT_PX:
            # Orientation only exists for a visibly elongated ellipse: major-axis end displacement.
            turn = abs(truth["angle"] - output["angle"]) % 180.0
            errors.append(2 * ta * math.sin(math.radians(min(turn, 180.0 - turn)) / 2))
        return max(errors)
    truth_corners, output_corners = truth["corners"], output["corners"]
    shift, order = min((max(math.dist(truth_corners[i], output_corners[(offset + step * i) % 4]) for i in range(4)),
                        [(offset + step * i) % 4 for i in range(4)])
                       for step in (1, -1) for offset in range(4))
    width_t, height_t = math.dist(truth_corners[0], truth_corners[1]), math.dist(truth_corners[1], truth_corners[2])
    width_o = math.dist(output_corners[order[0]], output_corners[order[1]])
    height_o = math.dist(output_corners[order[1]], output_corners[order[2]])
    x_edge = {order[0], order[1]} in ({0, 1}, {2, 3})
    rx_o, ry_o = (output["rx"], output["ry"]) if x_edge else (output["ry"], output["rx"])
    return max(shift, abs(width_t - width_o), abs(height_t - height_o),
               abs(truth["rx"] - rx_o), abs(truth["ry"] - ry_o))


# --- paint ---

def _hex_colour(value):
    text = (value or "").strip().lower() if isinstance(value, str) else ""
    if text in _NAMED:
        return _NAMED[text]
    match = re.fullmatch(r"#([0-9a-f]{3,8})", text)
    if match:
        digits = match.group(1)
        if len(digits) in (3, 4):
            return "#" + "".join(char * 2 for char in digits[:3])
        return "#" + digits[:6] if len(digits) in (6, 8) else None
    match = re.fullmatch(r"rgba?\(([^)]*)\)", text)
    if match:
        parts = [part for part in re.split(r"[\s,/]+", match.group(1).strip()) if part]
        try:
            channels = [float(p[:-1]) * 2.55 if p.endswith("%") else float(p) for p in parts[:3]]
        except ValueError:
            return None
        if len(channels) == 3:
            return "#" + "".join(f"{max(0, min(255, round(value))):02x}" for value in channels)
    return None


def _lab(colour):
    """CIE Lab (D65) of an sRGB hex colour."""
    linear = []
    for index in (1, 3, 5):
        value = int(colour[index:index + 2], 16) / 255
        linear.append(value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4)
    r, g, b = linear
    xyz = ((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
           0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
           (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883)
    fx, fy, fz = (t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29 for t in xyz)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _delta_e(first, second):
    """CIE76 colour difference."""
    return math.dist(_lab(first), _lab(second))


def _paint_key(paint):
    if not paint:
        return None
    return paint[1] if paint[0] == "solid" else f"{paint[0]}:{paint[1]}"


def _meta_paint(paint):
    """Manifest paint field: solid hex string, or {'gradient': kind}."""
    if not paint:
        return None
    if paint[0] == "solid":
        return paint[1]
    if paint[0] == "gradient":
        return {"gradient": "linear" if paint[2] == "linearGradient" else "radial"}
    return None


# --- scene ---

class _Scene:
    """Parsed SVG and the drawables a designer would see, in document order."""

    def __init__(self, path, width_px):
        payload = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        root = ET.fromstring(payload)
        parents = {child: parent for parent in root.iter() for child in parent}
        # Raster references and handoff helpers are never artwork; they are not rendered either.
        for node in list(root.iter()):
            parent = parents.get(node)
            if parent is not None and (_local(node.tag) == "image" or node.get("data-handoff-role") is not None):
                parent.remove(node)
        self.root = root
        self.parents = {child: parent for parent in root.iter() for child in parent}
        self.ids = {node.get("id"): node for node in root.iter() if node.get("id")}
        self.matrix, self.viewport = _root_matrix(root, width_px)
        self.drawables = [node for node in root.iter()
                          if _local(node.tag) in DRAWABLE and not self._excluded(node)]
        # Instances are not measured; hide them in every unit render so they cannot leak into masks.
        self.uses = [node for node in root.iter() if _local(node.tag) == "use" and not self._excluded(node)]
        self._zero_area_cache = {}
        self.warnings = []
        if self.uses:
            self.warnings.append("use_elements_not_measured")
        if any(_local(node.tag) == "style" for node in root.iter()):
            self.warnings.append("css_style_sheet_not_resolved")

    def _excluded(self, node):
        item = node
        while item is not None:
            if _local(item.tag) in RESOURCES or (_prop(item, "display") or "").lower() == "none":
                return True
            item = self.parents.get(item)
        return self.resolved(node, "visibility", "visible").lower() in ("hidden", "collapse")

    def resolved(self, node, name, default=None):
        """Inherited computed value; 'inherit' defers to the parent."""
        item = node
        while item is not None:
            value = _prop(item, name)
            if value and value.lower() != "inherit":
                return value
            item = self.parents.get(item)
        return default

    def ctm(self, node):
        """User units of ``node`` -> input px, through transforms and nested <svg> viewports."""
        chain, item = [], node
        while item is not None and item is not self.root:
            chain.append(item)
            item = self.parents.get(item)
        matrix, viewport = self.matrix, self.viewport
        for item in reversed(chain):
            if _local(item.tag) == "svg":
                step, viewport = _nested_viewport(item, viewport)
                matrix = _mul(matrix, step)
            else:
                matrix = _mul(matrix, _parse_transform(item.get("transform")))
        return matrix

    def click_unit(self, node):
        """Illustrator Selection tool: the outermost group below the root, else the drawable."""
        unit, item = node, self.parents.get(node)
        while item is not None and item is not self.root:
            if _local(item.tag) == "g":
                unit = item
            item = self.parents.get(item)
        return unit

    def paint(self, node, channel):
        """('solid', hex) | ('gradient', id, tag) | ('other', text) | None for fill or stroke."""
        text = self.resolved(node, channel, "black" if channel == "fill" else "none").strip()
        if text.lower() == "none":
            return None
        if channel == "fill":
            if id(node) not in self._zero_area_cache:
                self._zero_area_cache[id(node)] = _zero_area(node)
            if self._zero_area_cache[id(node)]:
                return None
        if (_length(self.resolved(node, channel + "-opacity", "1"), 1.0) or 0.0) <= 0:
            return None
        if channel == "stroke" and (_length(self.resolved(node, "stroke-width", "1"), 1.0) or 0.0) <= 0:
            return None
        match = re.fullmatch(r"url\(\s*['\"]?#([^'\")\s]+)['\"]?\s*\)\s*(.*)", text, re.S)
        if match:
            target = self.ids.get(match.group(1))
            if target is not None:
                tag = _local(target.tag)
                return ("gradient", match.group(1), tag) if tag in ("linearGradient", "radialGradient") else ("other", text)
            text = match.group(2).strip()
            if not text or text.lower() == "none":
                return None
        if text.lower() == "currentcolor":
            text = self.resolved(node, "color", "black")
        colour = _hex_colour(text)
        return ("solid", colour) if colour else ("other", text)

    def render_box(self, node, scale):
        """Conservative (x0, y0, x1, y1) in render px of what ``node`` can paint.

        "empty" when it has no geometry; None when unknown (filters, markers,
        non-scaling strokes, unreadable stroke widths), so it is rendered alone.
        """
        item = node
        while item is not None:
            if (_prop(item, "filter") or "none").lower() != "none":
                return None
            item = self.parents.get(item)
        for name in ("marker-start", "marker-mid", "marker-end", "marker", "vector-effect"):
            if (self.resolved(node, name, "none") or "none").lower() != "none":
                return None
        local = _local_box(node)
        if local is None:
            return "empty"
        matrix = self.ctm(node)
        corners = [_apply(matrix, x, y) for x, y in ((local[0], local[1]), (local[2], local[1]),
                                                       (local[2], local[3]), (local[0], local[3]))]
        margin = 0.0
        if self.paint(node, "stroke") is not None:
            width = _length(self.resolved(node, "stroke-width", "1"))
            if width is None:
                return None
            join = (self.resolved(node, "stroke-linejoin", "miter") or "miter").lower()
            limit = _length(self.resolved(node, "stroke-miterlimit", "4"), 4.0) or 4.0
            reach = max(math.sqrt(2.0), limit if join.startswith("miter") or join == "arcs" else 1.0)
            stretch = float(np.linalg.norm(np.array([[matrix[0], matrix[2]], [matrix[1], matrix[3]]]), 2))
            margin = abs(width) / 2 * reach * stretch
        box = (min(x for x, _ in corners) - margin, min(y for _, y in corners) - margin,
               max(x for x, _ in corners) + margin, max(y for _, y in corners) + margin)
        if not all(math.isfinite(value) for value in box):
            return None
        return tuple(value * scale for value in box)

    def object_groups(self):
        groups = [node for node in self.root.iter()
                  if _local(node.tag) == "g" and (node.get("id") or "").startswith("object-")]
        chosen = set(groups)
        result = []
        for group in groups:
            item = self.parents.get(group)
            while item is not None and item not in chosen:
                item = self.parents.get(item)
            if item is None:
                result.append(group)
        return result


# --- masks (supersampled booleans; crops are (y0, x0, array)) ---

def _hide(node):
    declarations = [field for field in (node.get("style") or "").split(";")
                    if field.strip() and field.split(":", 1)[0].strip().lower() != "display"]
    if declarations:
        node.set("style", ";".join(declarations))
    elif "style" in node.attrib:
        del node.attrib["style"]
    node.set("display", "none")


def _render_alone(scene, keep_sets, folder, prefix, width_px):
    """Yield one alpha mask per keep set with every other drawable hidden (cf. _selection_masks)."""
    folder.mkdir(parents=True, exist_ok=True)
    position = {id(node): index for index, node in enumerate(scene.root.iter())}
    for index, keep in enumerate(keep_sets):
        kept = {id(node) for node in keep}
        clone = copy.deepcopy(scene.root)
        nodes = list(clone.iter())
        for node in scene.drawables + scene.uses:
            if id(node) not in kept:
                _hide(nodes[position[id(node)]])
        svg, png = folder / f"{prefix}-{index:03d}.svg", folder / f"{prefix}-{index:03d}.png"
        svg.write_text(ET.tostring(clone, encoding="unicode"), encoding="utf-8")
        render_svg_reference(svg, png, width=width_px, background=None)
        with Image.open(png) as image:
            yield np.asarray(image.convert("RGBA"))[:, :, 3] >= ALPHA_THRESHOLD


def _plan_renders(scene, shape):
    """Group drawables into renders: each group's padded boxes lie in disjoint occupancy cells.

    Returns (batches, windows): batches are lists of drawable indices in
    document order; windows[i] is (y0, x0, y1, x1) inside ``shape``, () when the
    drawable paints nothing inside it, or None when it must be rendered alone.
    """
    windows = []
    for node in scene.drawables:
        box = scene.render_box(node, SUPERSAMPLE) if BATCH_RENDERS else None
        if box is None or box == "empty":
            windows.append(None if box is None else ())
            continue
        y0, x0 = max(0, math.floor(box[1]) - BATCH_MARGIN), max(0, math.floor(box[0]) - BATCH_MARGIN)
        y1, x1 = min(shape[0], math.ceil(box[3]) + BATCH_MARGIN), min(shape[1], math.ceil(box[2]) + BATCH_MARGIN)
        windows.append((y0, x0, y1, x1) if y1 > y0 and x1 > x0 else ())
    cells = (shape[0] // BATCH_CELL + 2, shape[1] // BATCH_CELL + 2)
    batches, occupied = [], []
    for index, window in enumerate(windows):
        if window is None:
            batches.append([index])
            occupied.append(None)
            continue
        if window:
            # One guard pixel on each side: windows of one batch are at least two pixels apart.
            span = (slice(max(0, window[0] - 1) // BATCH_CELL, window[2] // BATCH_CELL + 1),
                    slice(max(0, window[1] - 1) // BATCH_CELL, window[3] // BATCH_CELL + 1))
        for batch, grid in zip(batches, occupied):
            if grid is not None and not (window and grid[span].any()):
                break
        else:
            batch, grid = [], np.zeros(cells, dtype=bool)
            batches.append(batch)
            occupied.append(grid)
        batch.append(index)
        if window:
            grid[span] = True
    return batches, windows


def _render_planned(scene, plan, folder, width_px, shape):
    """Full-mask crop of every drawable from the planned renders; returns (fulls, renders, spilled)."""
    batches, windows = plan
    fulls, redo = [None] * len(scene.drawables), []
    keep_sets = [[scene.drawables[index] for index in batch] for batch in batches]
    for batch, mask in zip(batches, _render_alone(scene, keep_sets, folder / "output", "batch", width_px)):
        mask = _fit(mask, shape)
        if len(batch) == 1:
            fulls[batch[0]] = _crop(mask)
            continue
        inside = np.zeros(shape, dtype=bool)
        for index in batch:
            if windows[index]:
                y0, x0, y1, x1 = windows[index]
                inside[y0:y1, x0:x1] = True
        if np.any(mask & ~inside):
            redo += batch  # a box was not conservative: render these drawables one by one
            continue
        for index in batch:
            if windows[index]:
                y0, x0, y1, x1 = windows[index]
                fulls[index] = _crop(mask[y0:y1, x0:x1], y0, x0)
    masks = _render_alone(scene, [[scene.drawables[index]] for index in redo], folder / "output", "alone", width_px)
    for index, mask in zip(redo, masks):
        fulls[index] = _crop(_fit(mask, shape))
    return fulls, len(batches) + len(redo), bool(redo)


def _fit(mask, shape):
    if mask.shape == shape:
        return mask
    fitted = np.zeros(shape, dtype=bool)
    rows, cols = min(shape[0], mask.shape[0]), min(shape[1], mask.shape[1])
    fitted[:rows, :cols] = mask[:rows, :cols]
    return fitted


def _crop(mask, y0=0, x0=0):
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return (y0 + top, x0 + left, mask[top:bottom, left:right].copy())


def _count(crop):
    return 0 if crop is None else int(np.count_nonzero(crop[2]))


def _window(full, crop):
    y0, x0, array = crop
    return full[y0:y0 + array.shape[0], x0:x0 + array.shape[1]]


def _overlap(crop, full):
    return 0 if crop is None or full is None else int(np.count_nonzero(crop[2] & _window(full, crop)))


def _paste(crops, shape):
    full = np.zeros(shape, dtype=bool)
    for crop in crops:
        if crop is not None:
            _window(full, crop)[...] |= crop[2]
    return full


def _erode(array, steps):
    for _ in range(steps):
        padded = np.pad(array, 1)
        array = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
                 & padded[1:-1, :-2] & padded[1:-1, 2:])
    return array


def _disk(array, radius, *, grow=False):
    """Erode (or with ``grow`` dilate) by a Euclidean disk of ``radius`` px; outside the array is empty."""
    if radius <= 0:
        return array.copy()
    height, width = array.shape
    padded = np.pad(array, radius)
    combine = np.logical_or if grow else np.logical_and
    spans = [padded[:, radius:radius + width]]  # spans[w]: combined over horizontal offsets -w..w
    for step in range(1, radius + 1):
        spans.append(combine(combine(spans[-1], padded[:, radius - step:radius - step + width]),
                             padded[:, radius + step:radius + step + width]))
    result = np.full((height, width), not grow)
    for dy in range(-radius, radius + 1):
        result = combine(result, spans[math.isqrt(radius * radius - dy * dy)][radius + dy:radius + dy + height])
    return result


def _grow(crop, radius, shape):
    """Dilate a crop by a disk of ``radius`` px, clipped to the canvas ``shape``."""
    if crop is None:
        return None
    y0, x0, array = crop
    top, left = max(0, y0 - radius), max(0, x0 - radius)
    bottom = min(shape[0], y0 + array.shape[0] + radius)
    right = min(shape[1], x0 + array.shape[1] + radius)
    canvas = np.zeros((bottom - top, right - left), dtype=bool)
    canvas[y0 - top:y0 - top + array.shape[0], x0 - left:x0 - left + array.shape[1]] = array
    return (top, left, _disk(canvas, radius, grow=True))


def _spread_rows(reach, open_):
    """Extend ``reach`` along each row through runs of ``open_`` pixels."""
    flat = open_.ravel()
    starts = flat.copy()
    starts[1:] &= ~flat[:-1]
    starts.reshape(open_.shape)[:, 0] = flat.reshape(open_.shape)[:, 0]
    runs = np.cumsum(starts) * flat
    hit = np.zeros(int(runs.max()) + 1 if runs.size else 1, dtype=bool)
    hit[runs[reach.ravel() & flat]] = True
    hit[0] = False
    return hit[runs].reshape(open_.shape)


def _filled(crop):
    """The crop with every enclosed background region (hole, 4-connected) filled in."""
    y0, x0, array = crop
    open_ = ~np.pad(array, 1)
    reach = np.zeros_like(open_)
    reach[[0, -1], :] = True
    reach[:, [0, -1]] = True
    count = -1
    while True:
        reach = _spread_rows(reach, open_)
        reach = _spread_rows(reach.T, open_.T).T
        now = int(np.count_nonzero(reach))
        if now == count:
            return (y0, x0, ~reach[1:-1, 1:-1])
        count = now


def _boundary_points(mask):
    """4-neighbour boundary pixels: (rows, float cols, boundary crop), or None when empty."""
    crop = _crop(mask)
    if crop is None:
        return None
    y0, x0, array = crop
    edge = array & ~_erode(array, 1)
    rows, cols = np.nonzero(edge)
    return rows + y0, (cols + x0).astype(np.float64), (y0, x0, edge)


def _nearest(target, rows, cols):
    """Exact distance (supersampled px) from query pixel centres to the nearest target pixel.

    A vertical pass gives, per target column, the distance to its nearest
    target pixel; the query minimum over columns adds the horizontal offset.
    Query columns may be fractional (mirrored points).
    """
    y0, x0, array = target
    height, width = array.shape
    index = np.arange(height, dtype=np.int64)[:, None]
    far = np.int64(1 << 40)
    above = np.maximum.accumulate(np.where(array, index, -far), axis=0)
    below = np.minimum.accumulate(np.where(array, index, far)[::-1], axis=0)[::-1]
    vertical = np.minimum(index - above, below - index).astype(np.float64)
    local = rows.astype(np.int64) - y0
    clamped = np.clip(local, 0, height - 1)
    extra = np.abs(local - clamped).astype(np.float64)
    columns = np.arange(x0, x0 + width, dtype=np.float64)
    result = np.empty(rows.shape[0], dtype=np.float64)
    step = max(1, 2_000_000 // width)
    for start in range(0, rows.shape[0], step):
        stop = start + step
        v = vertical[clamped[start:stop]] + extra[start:stop, None]
        h = cols[start:stop, None] - columns[None, :]
        result[start:stop] = np.sqrt(np.min(v * v + h * h, axis=1))
    return result


def _deviation(truth, output):
    """Symmetric boundary distances (input px): max and 95th percentile."""
    if truth is None or output is None:
        return None, None
    first, second = _boundary_points(truth), _boundary_points(output)
    if first is None or second is None:
        return None, None
    distances = np.concatenate([_nearest(second[2], first[0], first[1]),
                                _nearest(first[2], second[0], second[1])]) / SUPERSAMPLE
    return float(distances.max()), float(np.percentile(distances, 95))


def _mirror_deviation(first, second, axis_px, horizontal=False):
    """Max distance between ``first`` mirrored about the axis and ``second`` (both ways, input px)."""
    if first is None or second is None:
        return None
    if horizontal:
        first, second = first.T, second.T
    a, b = _boundary_points(first), _boundary_points(second)
    if a is None or b is None:
        return None
    pivot = 2.0 * axis_px * SUPERSAMPLE - 1.0  # pixel c mirrors to pivot - c
    forward = _nearest(b[2], a[0], pivot - a[1])
    backward = _nearest(a[2], b[0], pivot - b[1])
    return float(max(forward.max(), backward.max())) / SUPERSAMPLE


# --- case and raster records ---

def _per_object(record, key, object_id):
    """Per-object raster value: {id: value}, [{id, key}], scalar, or nested under objects/counterexamples."""
    value = record.get(key)
    if isinstance(value, dict):
        return value.get(object_id)
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and object_id in (item.get("id"), item.get("object")):
                return item.get(key, item.get("value"))
        return None
    if value is not None:
        return value
    for container in ("objects", "counterexamples"):
        nested = record.get(container)
        if isinstance(nested, dict) and isinstance(nested.get(object_id), dict):
            return nested[object_id].get(key)
        if isinstance(nested, list):
            for item in nested:
                if isinstance(item, dict) and object_id in (item.get("id"), item.get("object")):
                    return item.get(key)
    return None


def _derived_meta(scene, group, members):
    """Object metadata from the truth SVG when the case record carries none."""
    kind = "group" if len(members) > 1 else "path"
    paint = scene.paint(members[0], "fill") if members else None
    if len(members) == 1:
        node = members[0]
        tag = _local(node.tag)
        stroke = scene.paint(node, "stroke")
        open_shape = tag in ("line", "polyline") or (tag == "path" and not re.search(r"[zZ]", node.get("d") or ""))
        if stroke is not None and (paint is None or open_shape):
            kind, paint = "stroke", stroke
        elif tag in ("circle", "ellipse"):
            kind = tag
        elif tag == "rect":
            params = _rect_params(node)
            kind = "round_rect" if params and params[4] > 0 else "rect"
    elif members and paint is None:
        paint = scene.paint(members[0], "stroke")
    return {"id": group.get("id"), "kind": kind, "params": {}, "paint": _meta_paint(paint),
            "regular_target": kind if kind in NATIVE_TARGETS else None, "counterexample": None,
            "metadata_source": "derived_from_truth_svg"}


def _element_ref(element):
    return {"index": element["index"], "tag": element["tag"], "id": element["id"]}


# --- evaluation ---

class _Evaluation:
    def __init__(self, truth, width, case, raster):
        self.truth, self.width, self.case, self.raster = truth, width, case, raster
        metadata = {item.get("id"): item for item in case.get("objects") or [] if isinstance(item, dict)}
        drawable_ids = {id(node) for node in truth.drawables}
        self.objects = []
        for group in truth.object_groups():
            members = [node for node in group.iter() if id(node) in drawable_ids]
            meta = dict(metadata.get(group.get("id")) or _derived_meta(truth, group, members))
            if "regular_target" not in meta:
                meta["regular_target"] = meta.get("kind") if meta.get("kind") in NATIVE_TARGETS else None
            matrices = [truth.ctm(node) for node in members]
            economics = [item for item in (_economics(node, m) for node, m in zip(members, matrices)) if item]
            self.objects.append({"id": group.get("id"), "meta": meta, "members": members, "matrices": matrices,
                                 "truth_anchors": sum(_anchor_count(node, m) for node, m in zip(members, matrices)),
                                 "truth_economics": economics})
        self.missing_metadata = sorted(set(metadata) - {obj["id"] for obj in self.objects})
        self.warnings, self._appearance = [], None

    def render_truth(self, folder):
        size = self.width * SUPERSAMPLE
        self.truth_full = list(_render_alone(self.truth, [obj["members"] for obj in self.objects],
                                             folder / "truth", "object", size))
        self.shape = self.truth_full[0].shape if self.truth_full else (size, size)
        later = np.zeros(self.shape, dtype=bool)
        self.truth_visible = [None] * len(self.truth_full)
        for index in range(len(self.truth_full) - 1, -1, -1):
            self.truth_visible[index] = self.truth_full[index] & ~later
            later |= self.truth_full[index]
        self.truth_area = [int(np.count_nonzero(mask)) for mask in self.truth_visible]

    def render_output(self, output, plan, folder):
        self.output = output
        fulls, self.output_renders, spilled = _render_planned(output, plan, folder, self.width * SUPERSAMPLE, self.shape)
        if spilled:
            self.warnings.append("render_batch_spill_rerendered")
        visible, later = [None] * len(fulls), np.zeros(self.shape, dtype=bool)
        for index in range(len(fulls) - 1, -1, -1):
            if fulls[index] is not None:
                window = _window(later, fulls[index])
                visible[index] = _crop(fulls[index][2] & ~window, fulls[index][0], fulls[index][1])
                window |= fulls[index][2]
        self.elements = []
        for index, node in enumerate(output.drawables):
            matrix = output.ctm(node)
            self.elements.append({"index": index, "node": node, "tag": _local(node.tag), "id": node.get("id"),
                                  "matrix": matrix, "full": fulls[index], "visible": visible[index],
                                  "area": _count(visible[index]), "unit": output.click_unit(node),
                                  "paints": {channel: output.paint(node, channel) for channel in ("fill", "stroke")},
                                  "economics": _economics(node, matrix)})

    def assign(self):
        count = len(self.objects)
        self.overlaps = np.zeros((len(self.elements), count), dtype=np.int64)
        for i, element in enumerate(self.elements):
            for k in range(count):
                self.overlaps[i, k] = _overlap(element["visible"], self.truth_visible[k])
            element["owner"], element["share"], element["assignment"] = None, 0.0, None
            if element["area"] and count:
                best = int(np.argmax(self.overlaps[i]))  # the earlier object wins an exact tie
                element["share"] = float(self.overlaps[i, best]) / element["area"]
                if element["share"] >= OWNERSHIP_SHARE:
                    element["owner"], element["assignment"] = best, "visible_share"
        self._rescue()
        self.assigned = [[e for e in self.elements if e["owner"] == k] for k in range(count)]
        self.output_visible = [_paste([e["visible"] for e in group], self.shape) if group else None
                               for group in self.assigned]
        self.output_full = [_paste([e["full"] for e in group], self.shape) if group else None
                            for group in self.assigned]
        self.extras = [e for e in self.elements if e["owner"] is None]
        for element in self.elements:
            element["debris"] = element["owner"] is None and element["area"] < DEBRIS_AREA_PX * SUPERSAMPLE ** 2
        self.units = {}
        for element in self.elements:
            self.units.setdefault(id(element["unit"]), []).append(element)
        self.dominant = []
        for k in range(count):
            weights = {}
            for i, element in enumerate(self.elements):
                key = _paint_key(element["paints"]["fill"] or element["paints"]["stroke"])
                if self.overlaps[i, k] and key:
                    weights[key] = weights.get(key, 0) + int(self.overlaps[i, k])
            self.dominant.append(min(weights, key=lambda key: (-weights[key], key)) if weights else None)
        self._foreign_paint()

    def _rescue(self):
        """A missing object takes unowned elements that lie within the outline tolerance of its visible area.

        A thin stroke misregistered by a fraction of a pixel would otherwise lose
        its only element to 'extra'. Objects that already own an element are
        left alone, so debris along an outline stays extra.
        """
        owned = {element["owner"] for element in self.elements}
        missing = [k for k in range(len(self.objects)) if k not in owned and self.truth_area[k]]
        loose = [element for element in self.elements if element["owner"] is None and element["area"]]
        if not missing or not loose:
            return
        radius = round(TOLERANCE_PX * SUPERSAMPLE)
        grown = {k: _paste([_grow(_crop(self.truth_visible[k]), radius, self.shape)], self.shape) for k in missing}
        for element in loose:
            share, negative = max((_overlap(element["visible"], grown[k]) / element["area"], -k) for k in missing)
            if share >= OWNERSHIP_SHARE:
                element["owner"], element["assignment"], element["tolerance_share"] = -negative, "within_tolerance", share

    def _foreign_paint(self):
        """foreign[i, k]: visible pixels of element i (not owned by k) on k's visible area away from k's own output.

        Pixels within the outline tolerance of k's own output are a registration
        error, not paint that belongs to k.
        """
        radius = round(TOLERANCE_PX * SUPERSAMPLE)
        self.foreign = np.zeros(self.overlaps.shape, dtype=np.int64)
        for k in range(len(self.objects)):
            exposed = self.truth_visible[k]
            if self.output_full[k] is not None:
                exposed = exposed & ~_paste([_grow(_crop(self.output_full[k]), radius, self.shape)], self.shape)
            for i, element in enumerate(self.elements):
                if element["owner"] != k and self.overlaps[i, k]:
                    self.foreign[i, k] = _overlap(element["visible"], exposed)

    def _significant(self, amount, k):
        return (amount >= SPLIT_MIN_AREA_PX * SUPERSAMPLE ** 2 and self.truth_area[k]
                and amount >= SPLIT_SHARE * self.truth_area[k])

    def split(self, k):
        """Other objects this object's elements paint, and paint on this object from other elements."""
        scale2 = SUPERSAMPLE ** 2
        paints, painted = [], []
        for j, obj in enumerate(self.objects):
            if j == k:
                continue
            amount = int(sum(self.foreign[e["index"], j] for e in self.assigned[k]))
            if self._significant(amount, j):
                paints.append({"object": obj["id"], "share_of_object": _round(amount / self.truth_area[j], 4),
                               "area_px": _round(amount / scale2, 2)})
            amount = int(sum(self.foreign[e["index"], k] for e in self.assigned[j]))
            if self._significant(amount, k):
                painted.append({"object": obj["id"], "share": _round(amount / self.truth_area[k], 4),
                                "area_px": _round(amount / scale2, 2)})
        amount = int(sum(self.foreign[e["index"], k] for e in self.extras))
        if self._significant(amount, k):
            painted.append({"object": None, "elements": [e["index"] for e in self.extras if self.foreign[e["index"], k]],
                            "share": _round(amount / self.truth_area[k], 4), "area_px": _round(amount / scale2, 2)})
        return paints, painted

    def appearance(self):
        """Per object: extra elements inside its outline or holes (e.g. a cover faking a hole).

        Moving or deleting the object must take them along. Each goes to the
        topmost object whose filled outline holds most of its visible area.
        """
        if self._appearance is None:
            self._appearance = [[] for _ in self.objects]
            filled = {}
            for element in self.extras:
                if not element["area"] or element["debris"]:
                    continue
                for k in range(len(self.objects) - 1, -1, -1):
                    if k not in filled:
                        crop = _crop(self.truth_full[k])
                        filled[k] = None if crop is None else _paste([_filled(crop)], self.shape)
                    if filled[k] is not None and 2 * _overlap(element["visible"], filled[k]) >= element["area"]:
                        self._appearance[k].append(element)
                        break
        return self._appearance

    def selection(self, members):
        """(select_clicks, isolation_needed, click_units) to select exactly ``members``; debris is ignored."""
        unit_ids = list(dict.fromkeys(id(e["unit"]) for e in members))
        chosen = {id(e) for e in members}
        isolation = any(id(other) not in chosen and not other["debris"] for uid in unit_ids for other in self.units[uid])
        return (len(members) + 1 if isolation else len(unit_ids)), isolation, len(unit_ids)

    def object_result(self, k):
        obj, meta, assigned = self.objects[k], self.objects[k]["meta"], self.assigned[k]
        scale2 = SUPERSAMPLE * SUPERSAMPLE
        truth_area = self.truth_area[k]
        output_area = intersection = 0
        dev_max = dev_p95 = shape_max = shape_p95 = None
        if assigned:
            union = self.output_visible[k]
            output_area = int(np.count_nonzero(union))
            intersection = int(np.count_nonzero(union & self.truth_visible[k]))
            dev_max, dev_p95 = _deviation(self.truth_visible[k], union)
            shape_max, shape_p95 = _deviation(self.truth_full[k], self.output_full[k])
        target = meta.get("regular_target")
        truth_geometry = None
        if len(obj["members"]) == 1:
            truth_geometry = _native_geometry(obj["members"][0], obj["matrices"][0])
        native, param_error = False, None
        if len(assigned) == 1 and target in NATIVE_TARGETS:
            element = assigned[0]
            if target == "circle":
                native = element["tag"] == "circle"
            elif target == "ellipse":
                axes = truth_geometry["axes"] if truth_geometry is not None else None
                round_truth = (truth_geometry is not None and truth_geometry["type"] == "ellipse"
                               and axes[0] - axes[1] <= 1e-6 * max(1.0, axes[0]))
                native = element["tag"] == "ellipse" or (element["tag"] == "circle" and round_truth)
            elif element["tag"] == "rect":
                params = _rect_params(element["node"])
                native = params is not None and (params[4] > 0) == (target == "round_rect")
            if native:
                param_error = _param_error(truth_geometry, _native_geometry(element["node"], element["matrix"]))
        # A truth object drawn with several drawables (eight rays) may be output as that many elements.
        limit = max(1, len(obj["members"]))
        true_shape = bool(assigned) and len(assigned) <= limit and shape_max is not None and shape_max <= EXACT_PX
        if not assigned:
            shape_class = "missing"
        elif len(assigned) > limit:
            shape_class = "fragmented"
        elif not true_shape:
            shape_class = "irregular"
        else:
            shape_class = "native" if native else "true_path"
        economics = [e["economics"] for e in assigned if e["economics"]]
        clicks, isolation, units = self.selection(assigned)
        paints, painted = self.split(k)
        return {"id": obj["id"], "kind": meta.get("kind"), "regular_target": target,
                "truth_drawables": len(obj["members"]),
                "truth_visible_area_px": _round(truth_area / scale2, 2),
                "truth_area_px": _round(np.count_nonzero(self.truth_full[k]) / scale2, 2),
                "elements": [{**_element_ref(e), **({"assignment": e["assignment"]}
                                                    if e["assignment"] != "visible_share" else {})} for e in assigned],
                "output_visible_area_px": _round(output_area / scale2, 2),
                "visible_coverage": _round(intersection / truth_area, 6) if truth_area else 0.0,
                "visible_precision": _round(intersection / output_area, 6) if output_area else None,
                "boundary_dev_max_px": _round(dev_max), "boundary_dev_p95_px": _round(dev_p95),
                "shape_dev_max_px": _round(shape_max), "shape_dev_p95_px": _round(shape_p95),
                "native_same_kind": native, "param_error_px": _round(param_error),
                "true_shape": true_shape, "shape_class": shape_class,
                "anchors": sum(e["economics"]["anchors"] if e["economics"] else _anchor_count(e["node"], e["matrix"])
                               for e in assigned),
                "truth_anchors": obj["truth_anchors"],
                "straight_coded_as_curve": sum(item["straight_coded_as_curve"] for item in economics),
                "truth_straight_coded_as_curve": sum(item["straight_coded_as_curve"] for item in obj["truth_economics"]),
                "near_axis_misaligned": sum(item["near_axis_misaligned"] for item in economics),
                "truth_near_axis_misaligned": sum(item["near_axis_misaligned"] for item in obj["truth_economics"]),
                "path_parse_errors": sum(item["parse_error"] for item in economics),
                "colour": self.colour(k),
                "select_clicks": clicks, "isolation_needed": isolation, "click_units": units,
                "paints_other_objects": paints, "painted_by_others": painted, "split_needed": bool(paints or painted)}

    def colour(self, k):
        paint = self.objects[k]["meta"].get("paint")
        truth_solid = _hex_colour(paint) if isinstance(paint, str) else None
        used = [p for e in self.assigned[k] for p in e["paints"].values() if p]
        solid = sorted({p[1] for p in used if p[0] == "solid"})
        result = {"truth_paint": paint, "output_paints": solid, "n_paints": len(solid),
                  "max_delta_e": _round(max(_delta_e(truth_solid, value) for value in solid), 3)
                  if truth_solid and solid else None,
                  "output_gradient_refs": len({p[1] for p in used if p[0] == "gradient"})}
        if isinstance(paint, dict) and paint.get("gradient"):
            result["gradient_flattened"] = bool(self.assigned[k]) and result["output_gradient_refs"] == 0
        other = sorted({p[1] for p in used if p[0] == "other"})
        if other:
            result["unresolved_paints"] = other
        return result

    def symmetry(self):
        spec = self.case.get("symmetry")
        if not isinstance(spec, dict):
            return None
        axis = str(spec.get("axis") or "vertical").lower()
        horizontal = axis == "horizontal"
        units = float(spec.get("y" if horizontal else "x", TRUTH_UNITS / 2))
        axis_px = units * self.width / TRUTH_UNITS
        index = {obj["id"]: k for k, obj in enumerate(self.objects)}

        def measure(a, b):
            output, truth = self.output_visible, self.truth_visible
            return {"mirror_dev_max_px": _round(_mirror_deviation(output[a], output[b], axis_px, horizontal)),
                    "truth_mirror_dev_max_px": _round(_mirror_deviation(truth[a], truth[b], axis_px, horizontal)),
                    "missing_output": output[a] is None or output[b] is None}
        pairs = [{"objects": [pair[0], pair[1]], **measure(index[pair[0]], index[pair[1]])}
                 for pair in spec.get("pairs") or []
                 if isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] in index and pair[1] in index]
        selfs = [{"object": name, **measure(index[name], index[name])}
                 for name in spec.get("self") or [] if name in index]
        values = [item["mirror_dev_max_px"] for item in pairs + selfs if item["mirror_dev_max_px"] is not None]
        return {"axis": axis, "axis_units": units, "axis_px": _round(axis_px), "intended": bool(spec.get("intended", True)),
                "pairs": pairs, "self": selfs, "max_mirror_dev_px": max(values) if values else None,
                "missing_outputs": sum(item["missing_output"] for item in pairs + selfs)}

    def _absorbed_by_other_paint(self, k, meta, paint_basis, flag):
        """Ids of objects with a visibly different truth paint whose elements paint at least half of object k."""
        if paint_basis and flag is not None and not flag:
            return []
        own = _hex_colour(meta.get("paint")) if isinstance(meta.get("paint"), str) else None
        if not own:
            return []
        _paints, painted = self.split(k)
        absorbed = []
        for item in painted:
            j = next((index for index, obj in enumerate(self.objects) if obj["id"] == item["object"]), None)
            if j is None or item["share"] < 0.5:
                continue
            other = self.objects[j]["meta"].get("paint")
            other = _hex_colour(other) if isinstance(other, str) else None
            if other and other != own and _delta_e(own, other) >= COLOUR_JND:
                absorbed.append(item["object"])
        return absorbed

    def counterexample(self, k, symmetry):
        obj, meta = self.objects[k], self.objects[k]["meta"]
        spec = meta.get("counterexample")
        if not isinstance(spec, dict):
            return None
        forbidden = [str(kind) for kind in spec.get("must_not_become") or []]
        units = spec.get("distinction_units")
        distinction = _per_object(self.raster, "distinction_px", obj["id"])
        if distinction is None and units is not None:
            distinction = float(units) * self.width / TRUTH_UNITS
        flag = _per_object(self.raster, "distinguishable", obj["id"])
        # The raster flag is about paint when the record says so (merged_paint only), else about outline.
        paint_basis = spec.get("distinction_basis") == "paint" or forbidden == ["merged_paint"]
        distinguishable = bool(flag) if flag is not None and not paint_basis else (
            distinction is not None and distinction >= DISTINGUISHABLE_PX)
        # The object-level flag follows the smallest forbidden kind, which can hide a kind that is
        # plainly visible (a squircle is near a round rect but far from a circle).  Judge each
        # outline kind by its own raster flag and distance when the record has them.
        kind_flags = _per_object(self.raster, "distinguishable_by_kind", obj["id"])
        kind_flags = kind_flags if isinstance(kind_flags, dict) else {}
        kind_px = _per_object(self.raster, "distinction_px_by_kind", obj["id"])
        kind_px = kind_px if isinstance(kind_px, dict) else {}

        def visible(kind):
            own = kind_flags.get(kind)
            return bool(own) if own is not None and not paint_basis else distinguishable
        result = {"must_not_become": forbidden, "distinction_units": units, "distinction_px": _round(distinction),
                  "distinguishable": bool(flag) if flag is not None else distinguishable,
                  "distinction_basis": "paint" if paint_basis else "outline"}
        if kind_flags and not paint_basis:
            result["distinguishable_by_kind"] = {kind: bool(value) for kind, value in kind_flags.items()}
        assigned = self.assigned[k]
        if not assigned:
            absorbed = self._absorbed_by_other_paint(k, meta, paint_basis, flag) if "merged_paint" in forbidden else []
            if absorbed:
                # Merged into a neighbour of another truth paint: that element took this object's area
                # with its own single paint, which is exactly the merge this counterexample forbids.
                result.update(judged=True, matched=["merged_paint"], merged_with=absorbed, absorbed=True,
                              forbidden_kind_used=True)
                return result
            result.update(judged=False, matched=[], forbidden_kind_used="object_missing")
            return result
        found, judgeable = [], {}
        kinds = _native_kinds(assigned[0]["node"], assigned[0]["matrix"]) if len(assigned) == 1 else set()
        for kind in forbidden:
            if kind in NATIVE_FORBIDDEN:
                judgeable[kind] = visible(kind)
                if kind in kinds:
                    found.append(kind)
        partner_missing = False
        if "mirror_of_pair" in forbidden:
            pair = next((item for item in (symmetry or {}).get("pairs", []) if obj["id"] in item["objects"]), None)
            value = pair["mirror_dev_max_px"] if pair else None
            partner_missing = bool(pair and pair["missing_output"])
            mirror_px = kind_px.get("mirror_of_pair")
            mirror_px = float(mirror_px) if isinstance(mirror_px, (int, float)) else distinction
            limit = max(0.5, (mirror_px or 0.0) - 1.5)
            result.update(mirror_dev_max_px=value, mirror_limit_px=_round(limit))
            judgeable["mirror_of_pair"] = visible("mirror_of_pair") and value is not None
            if value is not None and value < limit:
                found.append("mirror_of_pair")
        if "merged_paint" in forbidden:
            # Judged on paint, not outline: against other objects whose truth paint differs by a JND or more
            # (the raster record's paint flag, when present, decides whether this object is judged at all).
            own = _hex_colour(meta.get("paint")) if isinstance(meta.get("paint"), str) else None
            deltas = {}
            for j, item in enumerate(self.objects):
                other = _hex_colour(item["meta"].get("paint")) if isinstance(item["meta"].get("paint"), str) else None
                if j != k and own and other and other != own:
                    deltas[j] = _delta_e(own, other)
            partners = [j for j, delta in deltas.items() if delta >= COLOUR_JND]
            if paint_basis and flag is not None and not flag:
                partners = []
            if paint_basis and flag is None:
                result["distinguishable"] = bool(partners)
            merged = [self.objects[j]["id"] for j in partners if self.dominant[k] and self.dominant[j] == self.dominant[k]]
            judgeable["merged_paint"] = bool(partners)
            result.update(truth_paint_delta_e=_round(min(deltas.values()), 3) if deltas else None,
                          dominant_output_paint=self.dominant[k], merged_with=merged)
            if merged:
                found.append("merged_paint")
        judged = any(judgeable.values())
        counted = [kind for kind in found if judgeable.get(kind)]
        if judged:
            verdict = bool(counted)
        elif partner_missing and visible("mirror_of_pair"):
            verdict = "pair_member_missing"
        else:
            verdict = "ambiguous_at_this_resolution"
        result.update(judged=judged, matched=found, forbidden_kind_used=verdict)
        return result

    def revealed(self, k):
        """Lower objects this object hides: how much of that hidden area their output covers.

        The occluder's own outline is used as drawn, so thin occluders count.
        Only the hidden area deeper than the outline tolerance inside the lower
        object (and away from objects in between) is checked: a lower output
        within that tolerance of its outline is complete.
        """
        radius, minimum = round(TOLERANCE_PX * SUPERSAMPLE), REVEAL_MIN_AREA_PX * SUPERSAMPLE ** 2
        visible, blocked, found = self.truth_visible[k], np.zeros(self.shape, dtype=bool), []
        for j in range(k - 1, -1, -1):
            region = _crop(self.truth_full[j] & visible & ~blocked)
            if region is not None:
                y0, x0, array = region
                top, left = max(0, y0 - radius - 1), max(0, x0 - radius - 1)
                bottom = min(self.shape[0], y0 + array.shape[0] + radius + 1)
                right = min(self.shape[1], x0 + array.shape[1] + radius + 1)
                support = self.truth_full[j][top:bottom, left:right] & ~blocked[top:bottom, left:right]
                deep = _disk(support, radius)[y0 - top:y0 - top + array.shape[0], x0 - left:x0 - left + array.shape[1]]
                core = (y0, x0, array & deep)
                area = _count(core)
                if area >= minimum:
                    found.append({"object": self.objects[j]["id"],
                                  "hidden_area_px": _round(_count(region) / SUPERSAMPLE ** 2, 2),
                                  "checked_area_px": _round(area / SUPERSAMPLE ** 2, 2),
                                  "output_coverage": _round(_overlap(core, self.output_full[j]) / area, 4)})
            blocked |= self.truth_full[j]
        return found

    def tasks(self, results):
        index = {obj["id"]: k for k, obj in enumerate(self.objects)}
        records = []
        for task in self.case.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            kind, k = task.get("kind"), index.get(task.get("object"))
            record = {"id": task.get("id"), "kind": kind, "object": task.get("object")}
            if k is None:
                records.append({**record, "select_clicks": 0, "isolation_needed": False,
                                "category": "unknown", "reason": "object is not in the truth SVG"})
                continue
            result, assigned = results[k], self.assigned[k]
            clicks, isolation = result["select_clicks"], result["isolation_needed"]
            if kind == "edit_radius":
                circle = "circle" in (result["kind"], result["regular_target"])
                ok = result["shape_class"] == "native" or (circle and result["shape_class"] == "true_path")
                category, reasons = ("direct" if ok else "redraw_needed"), [f"shape_class {result['shape_class']}"]
            elif kind not in ("recolor", "delete", "move"):
                category, reasons = "unknown", ["unknown task kind"]
            elif not assigned:
                category, reasons = "redraw_needed", ["no output element is assigned to this object"]
            else:
                covers = [] if kind == "recolor" else self.appearance()[k]
                if covers:
                    record["moves_with"] = [_element_ref(e) for e in covers]
                clicks, isolation, units = self.selection(assigned + covers)
                what = "this object and the extra elements inside its outline" if covers else "this object"
                if isolation:
                    category, reasons = "extra_selection", ["a click unit also holds other objects or extra elements; "
                                                            "isolation or Direct Selection needed"]
                elif clicks == 1:
                    category, reasons = "direct", [f"one click selects exactly {what}"]
                else:
                    category, reasons = "extra_selection", [f"{units} click units hold {what}"]
                redraw = [f"its elements also paint {item['object']} ({item['share_of_object']:.0%} of it); "
                          "split them first" for item in result["paints_other_objects"]]
                redraw += [f"{item['object'] or 'extra elements'} paint {item['share']:.0%} of this object; "
                           "split them first" for item in result["painted_by_others"]]
                if kind != "recolor":
                    record["revealed"] = self.revealed(k)
                    redraw += [f"{item['object']} output covers {item['output_coverage']:.0%} of the area this "
                               "object hides" for item in record["revealed"] if item["output_coverage"] < REVEAL_COVERAGE]
                if redraw:
                    category, reasons = "redraw_needed", redraw
            records.append({**record, "select_clicks": clicks, "isolation_needed": isolation,
                            "category": category, "reason": "; ".join(reasons)})
        return records

    def case_level(self):
        def paints(scene, nodes):
            found = [scene.paint(node, channel) for node in nodes for channel in ("fill", "stroke")]
            return (sorted({p[1] for p in found if p and p[0] == "solid"}),
                    len({p[1] for p in found if p and p[0] == "gradient"}))
        truth_solid, truth_gradients = paints(self.truth, self.truth.drawables)
        output_solid, output_gradients = paints(self.output, self.output.drawables)
        by_paint = {}
        for k, obj in enumerate(self.objects):
            paint = obj["meta"].get("paint")
            colour = _hex_colour(paint) if isinstance(paint, str) else None
            if colour:
                by_paint.setdefault(colour, []).append(k)
        groups = []
        for colour, members in sorted(by_paint.items(), key=lambda item: item[1][0]):
            if len(members) < 2:
                continue
            used = sorted({_paint_key(p) for k in members for e in self.assigned[k] for p in e["paints"].values() if p})
            coherent = (all(self.assigned[k] for k in members) and len(used) == 1
                        and not used[0].startswith(("gradient:", "other:")))
            groups.append({"paint": colour, "objects": [self.objects[k]["id"] for k in members],
                           "output_paints": used, "coherent": coherent})
        return {"truth_drawables": len(self.truth.drawables), "output_drawables": len(self.output.drawables),
                "truth_solid_paints": truth_solid, "output_solid_paints": output_solid,
                "truth_solid_paint_count": len(truth_solid), "output_solid_paint_count": len(output_solid),
                "truth_gradients": truth_gradients, "output_gradients": output_gradients,
                "extra_elements": len(self.extras), "debris_elements": sum(e["debris"] for e in self.extras),
                "extra_visible_area_px": _round(sum(e["area"] for e in self.extras) / SUPERSAMPLE ** 2, 2),
                "palette_groups": groups, "palette_group_count": len(groups),
                "palette_coherent_groups": sum(group["coherent"] for group in groups)}

    def extra_elements(self):
        inside = {id(e): self.objects[k]["id"] for k, items in enumerate(self.appearance()) for e in items}
        extras = []
        for element in self.extras:
            i = element["index"]
            best = int(np.argmax(self.overlaps[i])) if self.objects and self.overlaps[i].any() else None
            extras.append({**_element_ref(element), "visible_area_px": _round(element["area"] / SUPERSAMPLE ** 2, 2),
                           "best_object": self.objects[best]["id"] if best is not None else None,
                           "share": _round(element["share"], 4), "debris": element["debris"],
                           "inside_object": inside.get(id(element))})
        return extras

    def unmeasured(self, row, status, **fields):
        """Row for an output that could not be measured: its objects are not measured, its tasks need a redraw.

        Counting these keeps a failure from looking better than a poor result.
        """
        index = {obj["id"] for obj in self.objects}
        objects = [{"id": obj["id"], "kind": obj["meta"].get("kind"), "regular_target": obj["meta"].get("regular_target"),
                    "truth_drawables": len(obj["members"]), "truth_anchors": obj["truth_anchors"], "elements": [],
                    "shape_class": "not_measured"} for obj in self.objects]
        tasks = []
        for task in self.case.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            known = task.get("object") in index and task.get("kind") in TASK_KINDS
            tasks.append({"id": task.get("id"), "kind": task.get("kind"), "object": task.get("object"),
                          "select_clicks": 0, "isolation_needed": False,
                          "category": "redraw_needed" if known else "unknown",
                          "reason": f"output not measured ({status})" if known else "object or task kind unknown"})
        drawables = fields.get("output_drawables")
        level = {"truth_drawables": len(self.truth.drawables), "output_drawables": drawables,
                 # Unmeasured drawables count as extras: emitting more debris must not improve the totals.
                 "extra_elements": drawables or 0, "debris_elements": 0, "extra_visible_area_px": None,
                 "palette_group_count": 0, "palette_coherent_groups": 0}
        return {**row, "status": status, **fields, "objects": objects, "tasks": tasks, "case_level": level}


def evaluate_raster(truth_svg, output_svg, *, width, case, raster, scratch=None):
    """Designer fidelity of one converted raster against its truth (schema designer-fidelity/v1).

    ``output_svg`` is the handoff working.svg. ``case``/``raster`` are the
    truth-manifest records. Intermediate renders go to ``scratch`` when given,
    else to a temporary folder that is removed afterwards (use one scratch folder per concurrent call).
    """
    try:
        width = None if isinstance(width, bool) else operator.index(width)
    except TypeError:
        width = None
    if width is None or width <= 0:
        raise ValueError("width must be a positive integer")
    if scratch is not None:
        return _evaluate(Path(truth_svg), Path(output_svg), width, case or {}, raster or {}, Path(scratch))
    with tempfile.TemporaryDirectory(prefix="avc-fidelity-") as folder:
        return _evaluate(Path(truth_svg), Path(output_svg), width, case or {}, raster or {}, Path(folder))


def _evaluate(truth_path, output_path, width, case, raster, folder):
    truth = _Scene(truth_path, width)
    row = {"schema": SCHEMA, "metric_revision": METRIC_REVISION, "status": "measured",
           "suite": case.get("suite") or raster.get("suite"), "case": case.get("id"), "width": width,
           "variant": raster.get("variant") or "clean", "raster": raster.get("path"), "supersample": SUPERSAMPLE,
           "exact_px": EXACT_PX, "units": "input_px", "truth_svg_sha256": truth.sha256}
    evaluation = _Evaluation(truth, width, case, raster)
    try:
        output = _Scene(output_path, width)
    except (ET.ParseError, ValueError, OSError) as exc:
        return evaluation.unmeasured(row, "output_unreadable", error=str(exc)[:300])
    row["output_svg_sha256"] = output.sha256
    drawables = len(output.drawables)
    evaluation.render_truth(folder)
    plan = _plan_renders(output, evaluation.shape) if drawables <= MAX_OUTPUT_DRAWABLES else None
    if plan is None or len(plan[0]) > MAX_RENDERS:
        return evaluation.unmeasured(row, "not_measured_too_many_drawables", output_drawables=drawables,
                                     renders_needed=len(plan[0]) if plan else None)
    try:
        evaluation.render_output(output, plan, folder)
    except ValueError as exc:
        return evaluation.unmeasured(row, "render_failed", error=str(exc)[:300], output_drawables=drawables)
    evaluation.assign()
    objects = [evaluation.object_result(k) for k in range(len(evaluation.objects))]
    symmetry = evaluation.symmetry()
    for k, result in enumerate(objects):
        result["counterexample"] = evaluation.counterexample(k, symmetry)
    row.update(objects=objects, extra_elements=evaluation.extra_elements(), tasks=evaluation.tasks(objects),
               symmetry=symmetry, case_level=evaluation.case_level(), output_renders=evaluation.output_renders,
               scope="machine estimate; Illustrator Selection-tool click model from documented behaviour, "
                     "not an Illustrator run; no human edit time")
    if evaluation.missing_metadata:
        row["metadata_objects_missing_in_truth"] = evaluation.missing_metadata
    warnings = output.warnings + evaluation.warnings
    if warnings:
        row["warnings"] = warnings
    return row


# --- aggregation ---

def _aggregate(rows):
    metrics = {"rasters": len(rows), "not_measured": 0, "not_measured_by_status": {},
               "objects": 0, "object_shape_class": {name: 0 for name in OBJECT_CLASSES},
               "regular_objects": 0, "shape_class": {name: 0 for name in OBJECT_CLASSES},
               "objects_dev_over_1_5px_or_missing": 0, "objects_shape_dev_over_1_5px": 0,
               "median_boundary_dev_max_px": None, "objects_split_needed": 0,
               "straight_coded_as_curve": 0, "truth_straight_coded_as_curve": 0, "straight_coded_as_curve_excess": 0,
               "near_axis_misaligned": 0, "truth_near_axis_misaligned": 0, "near_axis_misaligned_excess": 0,
               "anchors": 0, "truth_anchors": 0,
               "counterexamples": 0, "counterexample_judged": 0, "counterexample_violations": 0,
               "counterexample_ambiguous": 0, "counterexample_missing_output": 0,
               "multi_paint_objects": 0, "max_delta_e": None, "gradient_objects": 0, "gradient_objects_flattened": 0,
               "palette_groups": 0, "palette_coherent_groups": 0,
               "extra_elements": 0, "debris_elements": 0, "extra_area_px": 0.0,
               "tasks": {name: 0 for name in TASK_CATEGORIES}, "task_count": 0, "select_clicks": 0,
               "max_mirror_dev_px_intended": None, "symmetry_missing_intended": 0}
    statuses, deviations, delta_es, mirrors = {}, [], [], []
    for row in rows:
        status = str(row.get("status") or "unknown")
        if status != "measured":
            metrics["not_measured"] += 1
            statuses[status] = statuses.get(status, 0) + 1
        for obj in row.get("objects") or []:
            metrics["objects"] += 1
            shape = obj.get("shape_class") or "missing"
            metrics["object_shape_class"][shape] = metrics["object_shape_class"].get(shape, 0) + 1
            if obj.get("regular_target"):
                metrics["regular_objects"] += 1
                metrics["shape_class"][shape] = metrics["shape_class"].get(shape, 0) + 1
            dev = obj.get("boundary_dev_max_px")
            if dev is not None:
                deviations.append(dev)
            # A missing object is the worst deviation: dropping it must not improve this row.
            metrics["objects_dev_over_1_5px_or_missing"] += (shape in ("missing", "not_measured")
                                                             or (dev is not None and dev > DEVIATION_FLAG_PX))
            shape_dev = obj.get("shape_dev_max_px")
            metrics["objects_shape_dev_over_1_5px"] += shape_dev is not None and shape_dev > DEVIATION_FLAG_PX
            metrics["objects_split_needed"] += bool(obj.get("split_needed"))
            for name in ("straight_coded_as_curve", "near_axis_misaligned"):
                output, truth = obj.get(name) or 0, obj.get("truth_" + name) or 0
                metrics[name] += output
                metrics["truth_" + name] += truth
                metrics[name + "_excess"] += max(0, output - truth)
            if obj.get("elements"):
                metrics["anchors"] += obj.get("anchors") or 0
                metrics["truth_anchors"] += obj.get("truth_anchors") or 0
            colour = obj.get("colour") or {}
            if isinstance(colour.get("truth_paint"), str):
                metrics["multi_paint_objects"] += (colour.get("n_paints") or 0) > 1
                if colour.get("max_delta_e") is not None:
                    delta_es.append(colour["max_delta_e"])
            elif isinstance(colour.get("truth_paint"), dict) and obj.get("elements"):
                metrics["gradient_objects"] += 1
                metrics["gradient_objects_flattened"] += bool(colour.get("gradient_flattened",
                                                                         colour.get("output_gradient_refs") == 0))
            counter = obj.get("counterexample")
            if counter:
                metrics["counterexamples"] += 1
                if counter.get("judged"):
                    metrics["counterexample_judged"] += 1
                    metrics["counterexample_violations"] += counter.get("forbidden_kind_used") is True
                elif counter.get("forbidden_kind_used") in MISSING_VERDICTS:
                    metrics["counterexample_missing_output"] += 1
                else:
                    metrics["counterexample_ambiguous"] += 1
        level = row.get("case_level") or {}
        metrics["palette_groups"] += level.get("palette_group_count") or 0
        metrics["palette_coherent_groups"] += level.get("palette_coherent_groups") or 0
        metrics["extra_elements"] += level.get("extra_elements") or 0
        metrics["debris_elements"] += level.get("debris_elements") or 0
        metrics["extra_area_px"] += level.get("extra_visible_area_px") or 0.0
        for task in row.get("tasks") or []:
            metrics["task_count"] += 1
            category = task.get("category") or "unknown"
            metrics["tasks"][category] = metrics["tasks"].get(category, 0) + 1
            metrics["select_clicks"] += task.get("select_clicks") or 0
        symmetry = row.get("symmetry") or {}
        if symmetry.get("intended"):
            items = symmetry.get("pairs", []) + symmetry.get("self", [])
            mirrors += [item["mirror_dev_max_px"] for item in items if item.get("mirror_dev_max_px") is not None]
            metrics["symmetry_missing_intended"] += sum(bool(item.get("missing_output")) for item in items)
    metrics["not_measured_by_status"] = dict(sorted(statuses.items()))
    metrics["median_boundary_dev_max_px"] = _round(statistics.median(deviations)) if deviations else None
    metrics["max_delta_e"] = _round(max(delta_es), 3) if delta_es else None
    metrics["max_mirror_dev_px_intended"] = _round(max(mirrors)) if mirrors else None
    metrics["extra_area_px"] = _round(metrics["extra_area_px"], 2)
    return metrics


def _ordered(names, preferred):
    return [name for name in preferred if name in names] + sorted(name for name in names if name not in preferred)


def _degradation(rows):
    """Each degraded variant next to the clean rasters of the same suite, case and width."""
    def key(row):
        return (str(row.get("suite")), str(row.get("case")), str(row.get("width")))
    clean, degraded = {}, {}
    for row in rows:
        variant = str(row.get("variant") or "clean")
        if variant == "clean":
            clean.setdefault(key(row), []).append(row)
        else:
            degraded.setdefault(variant, []).append(row)
    if not degraded:
        return None
    variants, union, key_sets = {}, set(), []
    for name in _ordered(degraded, VARIANT_ORDER):
        matched = [row for row in degraded[name] if key(row) in clean]
        keys = sorted({key(row) for row in matched})
        union.update(keys)
        key_sets.append(tuple(keys))
        variants[name] = {"matched_rasters": len(matched), "unmatched_rasters": len(degraded[name]) - len(matched),
                          "degraded": _aggregate(matched),
                          "clean": _aggregate([row for item in keys for row in clean[item]])}
    return {"basis": "clean rasters with the same suite, case and width as the degraded rasters",
            "same_rasters_for_every_variant": len(set(key_sets)) == 1,
            "clean_matched": _aggregate([row for item in sorted(union) for row in clean[item]]),
            "variants": variants}


def summarize(rows):
    """Aggregate evaluate_raster rows overall, per suite, per variant and per degraded variant vs matched clean."""
    rows = list(rows)
    suites, variants = {}, {}
    for row in rows:
        suites.setdefault(str(row.get("suite") or "unknown"), []).append(row)
        variants.setdefault(str(row.get("variant") or "clean"), []).append(row)
    return {"schema": SUMMARY_SCHEMA, "metric_revision": METRIC_REVISION, "row_count": len(rows),
            "exact_px": EXACT_PX, "deviation_flag_px": DEVIATION_FLAG_PX, "all": _aggregate(rows),
            "suites": {name: _aggregate(suites[name]) for name in _ordered(suites, SUITE_ORDER)},
            "variants": {name: _aggregate(variants[name]) for name in _ordered(variants, VARIANT_ORDER)},
            "degradation": _degradation(rows)}


_STATUS_LABELS = {"output_unreadable": "output unreadable", "render_failed": "render failed",
                  "not_measured_too_many_drawables": "too many drawables"}
# (label, path, shown only when some column or the baseline is nonzero); "statuses" expands per status.
_TABLE = (("rasters measured", lambda m: m["rasters"] - m["not_measured"], False),
          ("rasters not measured", ("not_measured",), False),
          ("", "statuses", False),
          ("objects", ("objects",), False),
          ("  native", ("object_shape_class", "native"), False),
          ("  true path", ("object_shape_class", "true_path"), False),
          ("  irregular", ("object_shape_class", "irregular"), False),
          ("  fragmented", ("object_shape_class", "fragmented"), False),
          ("  missing", ("object_shape_class", "missing"), False),
          ("  not measured", ("object_shape_class", "not_measured"), True),
          ("regular-target objects", ("regular_objects",), False),
          ("  native", ("shape_class", "native"), False),
          ("  true path", ("shape_class", "true_path"), False),
          ("  irregular", ("shape_class", "irregular"), False),
          ("  fragmented", ("shape_class", "fragmented"), False),
          ("  missing", ("shape_class", "missing"), False),
          ("  not measured", ("shape_class", "not_measured"), True),
          ("objects dev > 1.5 px or missing", ("objects_dev_over_1_5px_or_missing",), False),
          ("median dev max px", ("median_boundary_dev_max_px",), False),
          ("objects needing a split", ("objects_split_needed",), False),
          ("straight-coded curves over truth", ("straight_coded_as_curve_excess",), False),
          ("near-axis misaligned over truth", ("near_axis_misaligned_excess",), False),
          ("anchors", ("anchors",), False),
          ("truth anchors", ("truth_anchors",), False),
          ("counterexample violations", ("counterexample_violations",), False),
          ("counterexamples judged", ("counterexample_judged",), False),
          ("counterexamples ambiguous", ("counterexample_ambiguous",), False),
          ("counterexamples missing output", ("counterexample_missing_output",), False),
          ("multi-paint objects", ("multi_paint_objects",), False),
          ("max delta E", ("max_delta_e",), False),
          ("gradient objects flattened", ("gradient_objects_flattened",), False),
          ("coherent palette groups", ("palette_coherent_groups",), False),
          ("palette groups", ("palette_groups",), False),
          ("extra elements", ("extra_elements",), False),
          ("  debris < 1 px2", ("debris_elements",), False),
          ("extra area px2", ("extra_area_px",), False),
          ("tasks direct", ("tasks", "direct"), False),
          ("tasks extra selection", ("tasks", "extra_selection"), False),
          ("tasks redraw needed", ("tasks", "redraw_needed"), False),
          ("select clicks", ("select_clicks",), False),
          ("max mirror dev px (intended)", ("max_mirror_dev_px_intended",), False),
          ("symmetry members missing (intended)", ("symmetry_missing_intended",), False))


def _metric(metrics, path):
    if not metrics:
        return None
    if callable(path):
        try:
            return path(metrics)
        except (KeyError, TypeError):
            return None
    value = metrics
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _cell(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _change(value, base):
    if value is None and base is None:
        return ""
    if value is None or base is None:
        return "n/a"
    delta = value - base
    if delta == 0:
        return "0"
    return f"{delta:+d}" if isinstance(delta, int) else f"{delta:+.2f}"


def _status_metric(name):
    def read(metrics):
        return (metrics.get("not_measured_by_status") or {}).get(name, 0)
    return read


def _table_rows(sources):
    for label, path, optional in _TABLE:
        if path == "statuses":
            names = sorted({name for metrics in sources for name in (metrics or {}).get("not_measured_by_status") or {}})
            for name in names:
                yield "  " + _STATUS_LABELS.get(name, name.replace("_", " ")), _status_metric(name)
        elif not optional or any(_metric(metrics, path) for metrics in sources):
            yield label, path


def _table(columns, base=None, *, delta=False):
    header = ["metric"] + [name for name, _ in columns] + (["delta all"] if delta else [])
    body = []
    for label, path in _table_rows([metrics for _, metrics in columns] + ([base] if delta else [])):
        values = [_metric(metrics, path) for _, metrics in columns]
        cells = [label] + [_cell(value) for value in values]
        if delta:
            cells.append(_change(values[0], _metric(base, path)))
        body.append(cells)
    widths = [max(len(row[i]) for row in [header] + body) for i in range(len(header))]

    def line(cells):
        return "| " + " | ".join(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
                                 for i, cell in enumerate(cells)) + " |"
    rule = "|" + "|".join(":" + "-" * (width + 1) if i == 0 else "-" * (width + 1) + ":"
                          for i, width in enumerate(widths)) + "|"
    return "\n".join([line(header), rule] + [line(cells) for cells in body])


def format_table(summary, baseline=None):
    """Markdown: metrics x (all, per suite) with a delta column vs a baseline summary.

    When the rows include degraded variants, a second table compares each with
    the clean rasters of the same suite, case and width.
    """
    columns = [("all", summary.get("all") or {})] + list((summary.get("suites") or {}).items())
    text = _table(columns, (baseline or {}).get("all") or {}, delta=baseline is not None)
    degradation = summary.get("degradation")
    if degradation and degradation.get("variants"):
        columns = [("clean (matched)", degradation.get("clean_matched") or {})]
        columns += [(name, item.get("degraded") or {}) for name, item in degradation["variants"].items()]
        note = "" if degradation.get("same_rasters_for_every_variant", True) else (
            " (variants cover different rasters; see summary['degradation'] for per-variant clean aggregates)")
        text += ("\n\nDegraded variants vs the clean rasters of the same suite, case and width" + note + "\n"
                 + _table(columns))
    return text
