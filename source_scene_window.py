# -*- coding: utf-8 -*-
"""Windowed and final source-scene checks for the opt-in shape regularization.

Stage-only helpers for ``shape_regularization_stage``.  ``source_scene_guard``
is not modified: every accept/reject decision below is its unchanged
``validate_source_scene_arrays`` on native-resolution arrays.

* ``window_render`` returns the native render of one window.  It renders
  only the top-left part of the canvas that holds the window, through the
  root viewport, when that part gives the full render's pixels by
  construction (``viewport_render_plan``); otherwise it crops a full native
  render.  A plain viewport over the window is not enough: resvg clips and
  re-flattens a curve that crosses the viewport edge, and a translated
  viewport changes the single-precision numbers resvg splits curves with,
  either of which can change antialiasing along that curve.
* ``screen_window`` runs the guard on window crops surrounded by a one-pixel
  ring: the full canvas's paper colour in the source, alpha 0 in the renders
  and in the processed reference.  Paper inference then sees the same paper
  as on the full canvas and classifies every pixel the same way (up to the
  rounding of a median paper colour that falls between two integers).  Hole
  topology and exterior connectivity of regions that cross the window border
  are judged locally, so the screen is a filter, not the final authority.
* ``final_scene_check`` is the exact full-canvas check: one global guard call
  plus the ROI cost non-regression of every accepted transaction, with the
  ROI cost formula of the guard.
"""
from __future__ import annotations

import io
import math
import re
import xml.etree.ElementTree as ET

import numpy as np


SCHEMA = "ai-vector-cleanroom.source-scene-window/v1"
PAPER_RING_PX = 1
ROI_COST_EPSILON = 1e-6
# tiny-skia draws a pixmap wider or taller than this in translated tiles,
# so a smaller canvas would no longer share the full render's coordinates.
RENDERER_UNTILED_MAXIMUM_SIDE_PX = 8191
# Safety margin around every drawable's bound beyond its own antialias row.
BOUNDS_MARGIN_PX = 1.0
DEFAULT_STROKE_MITER_LIMIT = 4.0
MAXIMUM_REPORTED_DEFECTS = 20

_SVG_NS = "http://www.w3.org/2000/svg"
_SHAPES = frozenset({"path", "rect", "circle", "ellipse", "line", "polyline",
                     "polygon"})
# Elements a viewport render may contain.  Anything else (use, image, text,
# clipPath, mask, pattern, marker, symbol, filter, style, switch, ...) can
# draw through layers, references or CSS, so the plan falls back to a crop.
_VIEWPORT_ELEMENTS = _SHAPES | {"svg", "g", "defs", "linearGradient",
                                "radialGradient", "stop", "title", "desc",
                                "metadata"}
_INHERITED_STYLE = frozenset({
    "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width",
    "stroke-opacity", "stroke-linecap", "stroke-linejoin",
    "stroke-miterlimit", "stroke-dasharray", "stroke-dashoffset", "color",
    "display", "visibility", "shape-rendering", "stop-color", "stop-opacity",
})
# Attributes that create layers or change the coordinate system.
_LAYER_ATTRIBUTES = ("transform", "clip-path", "mask", "filter", "style",
                     "mix-blend-mode", "isolation")
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_LENGTH = re.compile(
    r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(px)?\s*")


def _local(tag):
    return str(tag).rsplit("}", 1)[-1]


def native_size(mapping):
    """Return the native canvas ``(width, height)`` of a mapping record."""
    width, height = mapping["source_size"]
    return int(width), int(height)


def full_render(svg_text, mapping):
    """Render the whole native canvas exactly as the source-scene guard does."""
    from source_scene_guard import _render_native_payload

    width, height = native_size(mapping)
    return _render_native_payload(svg_text.encode("utf-8"), width, height)


def crop(array, window):
    """Return a contiguous copy of one native ``(x0, y0, x1, y1)`` window."""
    x0, y0, x1, y1 = (int(value) for value in window)
    return np.ascontiguousarray(array[y0:y1, x0:x1])


def _window_tuple(window, width, height):
    if (not isinstance(window, (list, tuple)) or len(window) != 4 or any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
            for value in window)):
        raise ValueError("source_scene_window_requires_native_integer_xyxy")
    x0, y0, x1, y1 = (int(value) for value in window)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("source_scene_window_outside_native_canvas")
    return x0, y0, x1, y1


# --------------------------------------------------------------------------
# Conservative native bounds of drawables.
# --------------------------------------------------------------------------

def _path_tokens(data):
    """Yield commands and numbers of SVG path data; flags are split later."""
    index, length = 0, len(data)
    while index < length:
        char = data[index]
        if char.isspace() or char == ",":
            index += 1
            continue
        if char.isalpha():
            if char not in "MmLlHhVvCcSsQqTtAaZz":
                raise ValueError(f"unsupported path command {char!r}")
            yield char
            index += 1
            continue
        match = _NUMBER.match(data, index)
        if not match:
            raise ValueError("invalid path number")
        yield match.group(0)
        index = match.end()


def _arc_numbers(tokens, start):
    """Split compact arc flags such as ``0110`` into separate values."""
    values, index = [], start
    while index < len(tokens) and not tokens[index].isalpha():
        values.append(tokens[index])
        index += 1
    numbers, position = [], 0
    pending = list(values)
    while pending:
        slot = position % 7
        token = pending.pop(0)
        if slot in (3, 4):
            if token[:1] not in "01" or token[:1] == "":
                raise ValueError("invalid arc flag")
            numbers.append(float(token[0]))
            rest = token[1:]
            if rest:
                pending.insert(0, rest)
        else:
            numbers.append(float(token))
        position += 1
    return numbers, index


def _arc_radius_scale(start, end, rx, ry, rotation):
    """``Lambda`` of the SVG arc implementation notes (F.6.6).

    When it exceeds 1 the radii are too small for the chord, and the
    renderer multiplies both by its square root.  Squares are products, so
    an overflow gives infinity rather than an exception.
    """
    phi = math.radians(rotation)
    half_x = (start[0] - end[0]) / 2.0
    half_y = (start[1] - end[1]) / 2.0
    x1 = (math.cos(phi) * half_x + math.sin(phi) * half_y) / rx
    y1 = (-math.sin(phi) * half_x + math.cos(phi) * half_y) / ry
    return x1 * x1 + y1 * y1


def path_points(data):
    """Return every end and control point of path data, plus arc extents.

    The control-point hull contains every Bezier segment.  An arc lies on an
    ellipse through both end points, so it stays within that ellipse's
    diameter, twice its larger radius, of either end point.  Radii too small
    for the chord are first scaled up as the renderer scales them (SVG arc
    notes F.6.6): both by one factor, which can make an anisotropic ellipse
    far wider than either given radius or half the chord.
    """
    tokens = list(_path_tokens(data or ""))
    points = []
    index = 0
    command = None
    current = (0.0, 0.0)
    start = (0.0, 0.0)
    last_cubic = None
    last_quad = None
    while index < len(tokens):
        token = tokens[index]
        if token.isalpha():
            command = token
            index += 1
            if command in "Zz":
                current = start
                points.append(current)
                last_cubic = last_quad = None
                continue
        elif command is None:
            raise ValueError("path data must start with a command")
        relative = command.islower()
        upper = command.upper()
        base = current if relative else (0.0, 0.0)
        if upper == "A":
            numbers, index = _arc_numbers(tokens, index)
            if not numbers or len(numbers) % 7:
                raise ValueError("invalid arc arguments")
            for offset in range(0, len(numbers), 7):
                rx, ry, rotation, _large, _sweep, x, y = numbers[offset:offset + 7]
                base = current if relative else (0.0, 0.0)
                end = (base[0] + x, base[1] + y)
                radius = max(abs(rx), abs(ry))
                if radius > 0:
                    chord = math.hypot(end[0] - current[0], end[1] - current[1])
                    reach = 2.0 * max(radius, chord / 2.0)
                    if rx and ry:
                        scale = _arc_radius_scale(current, end, rx, ry, rotation)
                        if scale > 1.0:
                            reach = max(reach, 2.0 * radius * math.sqrt(scale))
                    for anchor in (current, end):
                        points.append((anchor[0] - reach, anchor[1] - reach))
                        points.append((anchor[0] + reach, anchor[1] + reach))
                points.append(end)
                current = end
            last_cubic = last_quad = None
            continue
        arity = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4,
                 "T": 2}[upper]
        values = []
        while len(values) < arity:
            if index >= len(tokens) or tokens[index].isalpha():
                raise ValueError("path command has too few numbers")
            values.append(float(tokens[index]))
            index += 1
        if upper == "M":
            current = (base[0] + values[0], base[1] + values[1])
            start = current
            points.append(current)
            command = "l" if relative else "L"
            last_cubic = last_quad = None
        elif upper == "L":
            current = (base[0] + values[0], base[1] + values[1])
            points.append(current)
            last_cubic = last_quad = None
        elif upper == "H":
            current = ((current[0] if relative else 0.0) + values[0], current[1])
            points.append(current)
            last_cubic = last_quad = None
        elif upper == "V":
            current = (current[0], (current[1] if relative else 0.0) + values[0])
            points.append(current)
            last_cubic = last_quad = None
        elif upper == "C":
            first = (base[0] + values[0], base[1] + values[1])
            second = (base[0] + values[2], base[1] + values[3])
            end = (base[0] + values[4], base[1] + values[5])
            points.extend((first, second, end))
            last_cubic, last_quad, current = second, None, end
        elif upper == "S":
            first = ((2 * current[0] - last_cubic[0], 2 * current[1] - last_cubic[1])
                     if last_cubic else current)
            second = (base[0] + values[0], base[1] + values[1])
            end = (base[0] + values[2], base[1] + values[3])
            points.extend((first, second, end))
            last_cubic, last_quad, current = second, None, end
        elif upper == "Q":
            control = (base[0] + values[0], base[1] + values[1])
            end = (base[0] + values[2], base[1] + values[3])
            points.extend((control, end))
            last_cubic, last_quad, current = None, control, end
        else:  # T
            control = ((2 * current[0] - last_quad[0], 2 * current[1] - last_quad[1])
                       if last_quad else current)
            end = (base[0] + values[0], base[1] + values[1])
            points.extend((control, end))
            last_cubic, last_quad, current = None, control, end
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError("non-finite path coordinate")
    return points


def _length(raw, default=None):
    if raw is None:
        return default
    match = _LENGTH.fullmatch(str(raw))
    if not match:
        raise ValueError(f"unsupported length {raw!r}")
    value = float(match.group(1))
    if not math.isfinite(value):
        raise ValueError("non-finite length")
    return value


def _style_declarations(node):
    declarations = {}
    for item in (node.get("style") or "").split(";"):
        if ":" in item:
            key, value = item.split(":", 1)
            declarations[key.strip()] = value.strip()
    return declarations


def _resolved(node, ancestors, name):
    """Resolve one inherited presentation property (style before attribute)."""
    for owner in [node, *reversed(ancestors)]:
        style = _style_declarations(owner)
        if name in style:
            return style[name]
        if owner.get(name) is not None:
            return owner.get(name)
    return None


def element_user_points(node):
    """Return the user-space points bounding one shape element's geometry."""
    tag = _local(node.tag)
    if tag == "path":
        return path_points(node.get("d") or "")
    if tag == "rect":
        x, y = _length(node.get("x"), 0.0), _length(node.get("y"), 0.0)
        width, height = _length(node.get("width"), 0.0), _length(node.get("height"), 0.0)
        return [(x, y), (x + width, y + height)]
    if tag == "circle":
        cx, cy = _length(node.get("cx"), 0.0), _length(node.get("cy"), 0.0)
        radius = abs(_length(node.get("r"), 0.0))
        return [(cx - radius, cy - radius), (cx + radius, cy + radius)]
    if tag == "ellipse":
        cx, cy = _length(node.get("cx"), 0.0), _length(node.get("cy"), 0.0)
        rx, ry = abs(_length(node.get("rx"), 0.0)), abs(_length(node.get("ry"), 0.0))
        return [(cx - rx, cy - ry), (cx + rx, cy + ry)]
    if tag == "line":
        return [(_length(node.get("x1"), 0.0), _length(node.get("y1"), 0.0)),
                (_length(node.get("x2"), 0.0), _length(node.get("y2"), 0.0))]
    if tag in ("polyline", "polygon"):
        numbers = [float(value) for value in _NUMBER.findall(node.get("points") or "")]
        return [(numbers[i], numbers[i + 1]) for i in range(0, len(numbers) - 1, 2)]
    raise ValueError(f"no geometry bound for <{tag}>")


def _stroke_reach(node, ancestors):
    """Return how far a stroke can reach beyond the geometry's box, in user units.

    An undashed rect, circle or ellipse stroke stays inside the box grown by
    half the stroke width: a closed smooth outline has no joins or caps, and
    the miter tips of a rect's right-angled corners are the corners of that
    grown box.  Any other stroke allows for miter joins (miterlimit * width
    / 2) and square caps, also at dash ends (sqrt(2) * width / 2).
    """
    stroke = _resolved(node, ancestors, "stroke")
    if stroke is None or stroke.strip().lower() in ("none", "transparent"):
        return 0.0
    width = abs(_length(_resolved(node, ancestors, "stroke-width"), 1.0))
    dashes = (_resolved(node, ancestors, "stroke-dasharray") or "none").strip()
    if (_local(node.tag) in ("rect", "circle", "ellipse")
            and dashes.lower() in ("none", "")):
        return width / 2.0
    miter = _length(_resolved(node, ancestors, "stroke-miterlimit"),
                    DEFAULT_STROKE_MITER_LIMIT)
    return width / 2.0 * max(miter, math.sqrt(2.0), 1.0)


def element_native_bounds(node, ancestors, mapping):
    """Conservative native ``(x0, y0, x1, y1)`` float bounds of one shape.

    Returns ``None`` when the element or an ancestor carries a transform or
    another construct this bound does not model; the caller then treats the
    element as unbounded.  The bound holds the geometry, any stroke and a
    one-pixel margin beyond the antialias row.
    """
    for owner in [node, *ancestors]:
        if owner.get("transform") is not None:
            return None
    try:
        points = element_user_points(node)
        reach = _stroke_reach(node, ancestors)
    except (ValueError, TypeError, IndexError):
        return None
    if not points:
        return None
    scale = float(mapping["scale"])
    tx, ty = (float(value) for value in mapping["translate"])
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    margin = reach * scale + BOUNDS_MARGIN_PX
    return (min(xs) * scale + tx - margin, min(ys) * scale + ty - margin,
            max(xs) * scale + tx + margin, max(ys) * scale + ty + margin)


def round_out(bounds):
    """Integer box that contains a float box."""
    x0, y0, x1, y1 = bounds
    return (int(math.floor(x0)), int(math.floor(y0)),
            int(math.ceil(x1)), int(math.ceil(y1)))


def _intersects(first, second):
    return (first[0] < second[2] and second[0] < first[2]
            and first[1] < second[3] and second[1] < first[3])


def _contains(outer, inner):
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def _walk(node, ancestors, skip_tags=("metadata",)):
    """Yield ``(node, ancestors)`` in document order, skipping some subtrees."""
    yield node, ancestors
    if _local(node.tag) in skip_tags:
        return
    for child in node:
        yield from _walk(child, ancestors + [node], skip_tags)


def _opacity_is_one(value):
    if value is None:
        return True
    try:
        return float(value) == 1.0
    except ValueError:
        return False


def viewport_render_plan(svg_text, mapping, window):
    """Return ``(region, reason)`` for an exact partial render of ``window``.

    ``region`` is ``(0, 0, x1, y1)``: the top-left part of the native canvas
    that contains the window and, fully, every drawable whose bound reaches
    into the window.  Rendering only that part through the root viewport
    keeps the full render's identity user-to-device transform, so every
    drawable that can touch the window is rasterized from the same
    single-precision device coordinates and lies inside the clip of both
    canvases; its pixels are the same, and nothing else reaches the window.
    A viewport translated onto the window would not do: the translation is
    exact, but resvg then splits curves with other single-precision numbers,
    which can move one antialiasing sample (C0 measurement M2).

    ``region`` is ``None`` when any condition cannot be shown: a scaled or
    offset mapping, a canvas the renderer draws in tiles, layers (opacity,
    masks, clips, filters, transforms), CSS, references, unbounded
    drawables, paint servers on drawables that reach the window, or such a
    drawable outside the canvas; also when the region is the whole canvas.
    The caller then crops a full render.  Any smaller region is used, since
    a render costs about its share of the canvas.
    """
    width, height = native_size(mapping)
    window = _window_tuple(window, width, height)
    if float(mapping["scale"]) != 1.0 or [float(v) for v in mapping["translate"]] != [0.0, 0.0]:
        return None, "mapping_not_unit_scale"
    if max(width, height) > RENDERER_UNTILED_MAXIMUM_SIDE_PX:
        return None, "canvas_drawn_in_tiles"
    root = ET.fromstring(svg_text)
    viewbox = [float(value) for value in re.split(
        r"[\s,]+", (root.get("viewBox") or "").strip()) if value]
    if viewbox != [0.0, 0.0, float(width), float(height)]:
        return None, "viewbox_not_native_canvas"
    bounded = []
    for node, ancestors in _walk(root, []):
        tag = _local(node.tag)
        if any(_local(owner.tag) == "metadata" for owner in ancestors):
            continue
        if tag not in _VIEWPORT_ELEMENTS or (tag == "svg" and ancestors):
            # A nested <svg> is a new clipped viewport with its own transform.
            return None, f"element_{tag}"
        if tag == "metadata":
            continue
        for name in _LAYER_ATTRIBUTES:
            if node.get(name) is not None and not (
                    name == "style" and set(_style_declarations(node))
                    <= _INHERITED_STYLE):
                return None, f"attribute_{name}"
        if not _opacity_is_one(node.get("opacity")):
            return None, "attribute_opacity"
        if tag not in _SHAPES:
            continue
        if any(_local(owner.tag) == "defs" for owner in ancestors):
            continue
        bounds = element_native_bounds(node, ancestors, mapping)
        paints = [_resolved(node, ancestors, name) for name in ("fill", "stroke")]
        server = any(value is not None and "url(" in value for value in paints)
        bounded.append((bounds, server))
    canvas = (0, 0, width, height)
    x1, y1 = window[2], window[3]
    for bounds, server in bounded:
        if bounds is None:
            return None, "drawable_without_bound"
        box = round_out(bounds)
        if not _intersects(box, window):
            # Its pixels stay outside the window even where the smaller
            # canvas clips it.
            continue
        if not _contains(canvas, box):
            return None, "drawable_outside_canvas"
        if server:
            return None, "paint_server_in_region"
        x1, y1 = max(x1, box[2]), max(y1, box[3])
    if (x1, y1) == (width, height):
        return None, "region_is_whole_canvas"
    return (0, 0, x1, y1), None


def _viewport_render(svg_text, region):
    """Render the top-left ``region`` of the canvas at the identity transform."""
    from svg_renderer import _validated_svg
    import resvg_py
    from PIL import Image

    x0, y0, x1, y1 = region
    if (x0, y0) != (0, 0):
        raise ValueError("source_scene_window_region_must_start_at_origin")
    svg, _width, _height = _validated_svg(svg_text.encode("utf-8"))
    root = ET.fromstring(svg)
    root.set("width", str(x1))
    root.set("height", str(y1))
    root.set("viewBox", f"0 0 {x1} {y1}")
    png = resvg_py.svg_to_bytes(
        svg_string=ET.tostring(root, encoding="unicode"), width=x1,
        height=y1, background=None, skip_system_fonts=True,
        log_information=False, shape_rendering="geometric_precision")
    with Image.open(io.BytesIO(png)) as image:
        if image.mode != "RGBA" or image.size != (x1, y1):
            raise ValueError("source_scene_window_rgba_render_required")
        return np.asarray(image).copy()


def rendered_pixels(plan, mapping):
    """Native pixels one window render draws under ``plan``.

    ``plan`` is ``viewport_render_plan``'s ``(region, reason)``: a partial
    render draws its region, a full crop the whole native canvas.  This lets
    a caller charge a render before it is made.
    """
    region, _reason = plan
    if region is None:
        width, height = native_size(mapping)
        return width * height
    x0, y0, x1, y1 = region
    return (x1 - x0) * (y1 - y0)


def window_render(svg_text, mapping, window, *, info=None, plan=None):
    """Native RGBA render of one window, byte-identical to a full-render crop.

    ``info`` (a dict, optional) receives ``mode`` (``viewport`` for a
    partial render of the canvas, or ``full_crop``), the rendered ``region``
    and, for a full crop, the full render itself under ``full``, so a caller
    can reuse it.  ``plan`` is the ``viewport_render_plan`` result of these
    same ``svg_text``, ``mapping`` and ``window`` when the caller already
    holds it.
    """
    width, height = native_size(mapping)
    window = _window_tuple(window, width, height)
    region, reason = (viewport_render_plan(svg_text, mapping, window)
                      if plan is None else plan)
    if region is not None:
        result = crop(_viewport_render(svg_text, region), window)
        if info is not None:
            info.update(mode="viewport", region=list(region), fallback_reason=None)
        return result
    full = full_render(svg_text, mapping)
    if info is not None:
        info.update(mode="full_crop", region=[0, 0, width, height],
                    fallback_reason=reason, full=full)
    return crop(full, window)


# --------------------------------------------------------------------------
# Windowed strict screen and the exact final check.
# --------------------------------------------------------------------------

def paper_ring_rgb(source, reference):
    """Integer paper colour of the full canvas, or ``None`` when not confident."""
    from source_scene_guard import _source_masks

    _foreground, _background, evidence, paper = _source_masks(source, reference)
    if not evidence.get("confident") or paper is None:
        return None
    return [int(value) for value in np.clip(np.rint(np.asarray(paper)), 0, 255)]


def _ring(array, rgba):
    ring = PAPER_RING_PX
    padded = np.empty((array.shape[0] + 2 * ring, array.shape[1] + 2 * ring, 4),
                      dtype=np.uint8)
    padded[...] = np.asarray(rgba, dtype=np.uint8)
    padded[ring:-ring, ring:-ring] = array
    return padded


def summarize_scene_result(result, *, limit=MAXIMUM_REPORTED_DEFECTS):
    """Compact, JSON-safe summary of one source-scene guard result."""
    defects = []
    for item in (result.get("localized_defects") or [])[:limit]:
        defects.append({"kind": item.get("kind"),
                        "alpha_threshold": item.get("alpha_threshold"),
                        "pixels": item.get("pixels"),
                        "bbox_xyxy": item.get("bbox_xyxy")})
    metrics = result.get("metrics") or {}
    return {
        "accepted": bool(result.get("accepted")),
        "status": result.get("status"),
        "reasons": list(result.get("reasons") or []),
        "defect_totals": list(result.get("defect_totals") or [])[:limit],
        "localized_defects": defects,
        "localized_defect_count": len(result.get("localized_defects") or []),
        "metrics": {key: metrics[key] for key in (
            "white_composite_rgb_mae_before", "white_composite_rgb_mae_after",
            "global_color_nonregression", "roi_xyxy", "roi_rgb_mae_before",
            "roi_rgb_mae_after", "roi_color_nonregression") if key in metrics},
        "holes": [{"alpha_threshold": row.get("alpha_threshold"),
                   "holes_before": row.get("holes_before"),
                   "holes_after": row.get("holes_after")}
                  for row in result.get("multi_alpha") or []],
    }


def screen_window(before, after, source, reference, window, roi, *,
                  paper_rgb=None):
    """Strict source-scene screen of one window (PLAN F19).

    ``before`` and ``after`` are native window renders; ``source`` and
    ``reference`` are the full native arrays.  ``roi`` is a native box inside
    the window.  Returns the unchanged guard's result on the padded crops,
    with window coordinates mapped back onto the canvas in ``window``.
    """
    source = np.asarray(source)
    reference = np.asarray(reference)
    height, width = source.shape[:2]
    x0, y0, x1, y1 = _window_tuple(window, width, height)
    roi = _window_tuple(roi, width, height)
    if not _contains((x0, y0, x1, y1), roi):
        raise ValueError("source_scene_window_roi_outside_window")
    before = np.asarray(before)
    after = np.asarray(after)
    if before.shape != (y1 - y0, x1 - x0, 4) or after.shape != before.shape:
        raise ValueError("source_scene_window_render_size_mismatch")
    if paper_rgb is None:
        paper_rgb = paper_ring_rgb(source, reference)
    if paper_rgb is None:
        raise ValueError("source_scene_window_requires_confident_paper")
    from source_scene_guard import validate_source_scene_arrays

    clear = (0, 0, 0, 0)
    ring = PAPER_RING_PX
    padded_roi = [roi[0] - x0 + ring, roi[1] - y0 + ring,
                  roi[2] - x0 + ring, roi[3] - y0 + ring]
    result = validate_source_scene_arrays(
        _ring(before, clear), _ring(after, clear),
        _ring(crop(source, (x0, y0, x1, y1)), [*paper_rgb, 255]),
        processed_reference_rgba=_ring(crop(reference, (x0, y0, x1, y1)), clear),
        roi_xyxy=padded_roi)
    result["window"] = {
        "schema": SCHEMA, "window_xyxy": [x0, y0, x1, y1],
        "roi_xyxy": list(roi), "paper_ring_px": ring,
        "paper_ring_rgb": list(paper_rgb),
        "offset_xy": [x0 - ring, y0 - ring],
        "scope": "padded_window_screen_full_canvas_check_is_authoritative"}
    return result


def roi_cost(rgba, source_rgba, roi):
    """ROI cost exactly as ``validate_source_scene_arrays`` computes it.

    The composite is elementwise, so compositing the slice gives the same
    values as slicing the full composite, and the difference is the same
    contiguous array the guard reduces.
    """
    from source_scene_guard import _composite

    x0, y0, x1, y1 = roi
    section = np.s_[y0:y1, x0:x1]
    return float(np.mean(np.abs(_composite(np.asarray(rgba)[section])
                                - _composite(np.asarray(source_rgba)[section]))))


def final_scene_check(original, final, source, reference, rois):
    """Exact full-canvas check of the delivered document (PLAN G3).

    One global ``validate_source_scene_arrays(original, final, source,
    processed_reference_rgba=reference)`` plus, from the same composites,
    every ROI's cost non-regression with the guard's ROI formula.  For a
    strict chain this gives the decision of ``validate_source_scene_chain``'s
    final checks: a ROI whose mean error rose by more than 1e-6 always holds
    a worse pixel, which the chain's local check reports as
    ``source_color_error_increased``.  Unlike the chain, every failing ROI is
    named, not only the first.
    """
    from source_scene_guard import validate_source_scene_arrays

    result = validate_source_scene_arrays(
        original, final, source, processed_reference_rgba=reference)
    rows = []
    if result.get("status") != "unverified_fail_closed":
        height, width = np.asarray(source).shape[:2]
        for index, roi in enumerate(rois or ()):
            box = _window_tuple(list(roi), width, height)
            before = roi_cost(original, source, box)
            after = roi_cost(final, source, box)
            rows.append({"index": index, "roi_xyxy": list(box),
                         "before": before, "after": after,
                         "nonregression": after <= before + ROI_COST_EPSILON})
    failing = [row for row in rows if not row["nonregression"]]
    reasons = list(result.get("reasons") or [])
    if failing and "source_color_error_increased" not in reasons:
        reasons.append("source_color_error_increased")
    accepted = bool(result.get("accepted")) and not failing
    return {
        "schema": SCHEMA,
        "accepted": accepted,
        "status": ("accepted" if accepted else
                   result.get("status") if not result.get("accepted")
                   else "rejected_source_contradiction"),
        "reasons": reasons,
        "global": result,
        "roi_costs": rows,
        "failing_rois": [row["roi_xyxy"] for row in failing],
        "roi_cost_epsilon": ROI_COST_EPSILON,
        "scope": "one_global_check_plus_every_transaction_roi",
    }


__all__ = [
    "PAPER_RING_PX", "ROI_COST_EPSILON", "SCHEMA", "crop",
    "element_native_bounds", "element_user_points", "final_scene_check",
    "full_render", "native_size", "paper_ring_rgb", "path_points",
    "rendered_pixels", "roi_cost", "round_out", "screen_window",
    "summarize_scene_result", "viewport_render_plan", "window_render",
]
