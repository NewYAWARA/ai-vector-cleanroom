"""shape_regularization_stage: the C1 evidence engine, generator and claims.

PLAN 2.3-2.5 (edge points, displacement profile, decision, snapping) is
judged on synthetic truths rendered at native size.  The traced input is
simulated: a +-0.3 px cubic wobble through resampled anchors, written the
way the engine writes its paths, a bare ``<path d>`` inside a layer
``<g fill=... fill-rule="evenodd">``.  ``calibration_cases`` is the C1
calibration matrix (PLAN 3, C1 tests); CalibrationMatrixTests holds the
shipped constants to it under both PROTECT_SUBTAU_SYSTEMATIC settings.

The generator tests run the whole stage (``RectFamilyGenerator`` through
the transaction engine, with its own G2 screen and G3 check and the real
G7 DOM check; G4-G6 are bound by vector_cleanroom and accept here) on the
same matrix, and on the accept cases box-filtered from a larger render (a
second antialiasing filter), then check eligibility, seams, the emission
contract (PLAN 2.7), hints, the designer_quality shape-regularity gate, the
handoff reasons and the claim strip of local_refine and auto_prepare.
"""
import io
import json
import math
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageFilter

import shape_regularization_stage as stage


# --------------------------------------------------------------------------
# Synthetic fixtures.
# --------------------------------------------------------------------------

DENSE_STEP_PX = 0.05
TRACE_WOBBLE_PX = 0.3
TRACE_ANCHOR_SPACING_PX = 6.0
TRACE_CORNER_DEGREES = 30.0


def _fmt(value):
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


class Shape:
    """One truth object: SVG markup, dense outline, fill and regular truth.

    ``outlines`` are closed native polylines (one per subpath); ``truth`` is
    ``(kind, params)`` for a rect-family truth, else ``None``.
    """

    def __init__(self, markup, outlines, fill, truth=None, ident=None):
        self.markup = markup
        self.outlines = [np.asarray(item, dtype=np.float64) for item in outlines]
        self.fill = fill
        self.truth = truth
        self.ident = ident


def rect_shape(x0, y0, x1, y1, r=0.0, fill="#2a6f97", kind=None, ident=None):
    """A rect-family truth; ``kind`` defaults from the radius."""
    params = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "r": float(r)}
    if kind is None:
        kind = ("rect" if r == 0 else "stadium"
                if abs(r - min(x1 - x0, y1 - y0) / 2) < 1e-12 else "round_rect")
    radius = f' rx="{_fmt(r)}" ry="{_fmt(r)}"' if r else ""
    markup = (f'<rect x="{_fmt(x0)}" y="{_fmt(y0)}" width="{_fmt(x1 - x0)}" '
              f'height="{_fmt(y1 - y0)}"{radius} fill="{fill}"/>')
    outline = stage.rect_family_outline(params, DENSE_STEP_PX)
    return Shape(markup, [outline], fill, (kind, params), ident)


def _polygon_markup(outlines, fill):
    data = " ".join("M" + " L".join(f"{_fmt(x)} {_fmt(y)}" for x, y in outline) + " Z"
                    for outline in outlines)
    return f'<path fill-rule="evenodd" d="{data}" fill="{fill}"/>'


def polygon_shape(outlines, fill, ident=None):
    """A non-regular truth from dense closed outlines."""
    return Shape(_polygon_markup(outlines, fill), outlines, fill, None, ident)


def superellipse(cx, cy, a, exponent=4.0, step=DENSE_STEP_PX):
    """``|x/a|^n + |y/a|^n = 1`` around ``(cx, cy)``, densely sampled."""
    count = max(64, int(math.ceil(2 * math.pi * a * 1.2 / step)))
    theta = 2 * math.pi * np.arange(count) / count
    c, s = np.cos(theta), np.sin(theta)
    x = cx + a * np.sign(c) * np.abs(c) ** (2.0 / exponent)
    y = cy + a * np.sign(s) * np.abs(s) ** (2.0 / exponent)
    return np.column_stack((x, y))


def mixed_radii_outline(x0, y0, x1, y1, radii, step=DENSE_STEP_PX):
    """Rect with corner radii (top-left, top-right, bottom-right, bottom-left)."""
    tl, tr, br, bl = radii
    pieces = []

    def line(start, end):
        count = max(1, int(math.ceil(math.dist(start, end) / step)))
        f = np.arange(count) / count
        pieces.append(np.column_stack((start[0] + f * (end[0] - start[0]),
                                       start[1] + f * (end[1] - start[1]))))

    def arc(cx, cy, r, start):
        if r <= 0:
            return
        count = max(1, int(math.ceil(0.5 * math.pi * r / step)))
        a = start + 0.5 * math.pi * np.arange(count) / count
        pieces.append(np.column_stack((cx + r * np.cos(a), cy + r * np.sin(a))))

    line((x0 + tl, y0), (x1 - tr, y0))
    arc(x1 - tr, y0 + tr, tr, -0.5 * math.pi)
    line((x1, y0 + tr), (x1, y1 - br))
    arc(x1 - br, y1 - br, br, 0.0)
    line((x1 - br, y1), (x0 + bl, y1))
    arc(x0 + bl, y1 - bl, bl, 0.5 * math.pi)
    line((x0, y1 - bl), (x0, y0 + tl))
    arc(x0 + tl, y0 + tl, tl, math.pi)
    return np.vstack(pieces)


def rotated(outline, degrees, cx, cy):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    shifted = outline - [cx, cy]
    return np.column_stack((cx + c * shifted[:, 0] - s * shifted[:, 1],
                            cy + s * shifted[:, 0] + c * shifted[:, 1]))


def bowed_rect_outline(x0, y0, x1, y1, bow, step=DENSE_STEP_PX):
    """Rect whose top side bows outward by ``bow`` at its middle (parabola)."""
    count = max(2, int(math.ceil((x1 - x0) / step)))
    t = np.arange(count) / count
    top = np.column_stack((x0 + t * (x1 - x0), y0 - bow * 4 * t * (1 - t)))
    rest = stage.rect_family_outline({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "r": 0},
                                     step)
    keep = ~((np.abs(rest[:, 1] - y0) < 1e-9) & (rest[:, 0] < x1 - 1e-9))
    rest = rest[keep]
    start = int(np.argmin(np.hypot(rest[:, 0] - x1, rest[:, 1] - y0)))
    return np.vstack((top, np.roll(rest, -start, axis=0)))


def spiky_rect_outline(x0, y0, x1, y1, spikes, step=DENSE_STEP_PX):
    """Rect with 1 px wide rectangular spikes on the top side.

    ``spikes`` maps an integer x to a height (positive outward, negative a
    notch).
    """
    corners = [(x0, y0)]
    for x in sorted(spikes):
        h = spikes[x]
        corners += [(x, y0), (x, y0 - h), (x + 1, y0 - h), (x + 1, y0)]
    corners += [(x1, y0), (x1, y1), (x0, y1)]
    dense = []
    for index, start in enumerate(corners):
        end = corners[(index + 1) % len(corners)]
        count = max(1, int(math.ceil(math.dist(start, end) / step)))
        f = np.arange(count) / count
        dense.append(np.column_stack((start[0] + f * (end[0] - start[0]),
                                      start[1] + f * (end[1] - start[1]))))
    return np.vstack(dense)


def circle_outline(cx, cy, r, step=DENSE_STEP_PX, clockwise=True):
    count = max(32, int(math.ceil(2 * math.pi * r / step)))
    a = 2 * math.pi * np.arange(count) / count
    outline = np.column_stack((cx + r * np.cos(a), cy + r * np.sin(a)))
    return outline if clockwise else outline[::-1]


def chord_cut_circle(cx, cy, r, x_cut, step=DENSE_STEP_PX):
    """The part of a circle left of ``x = x_cut`` (a circle notched flat)."""
    half = math.sqrt(r * r - (x_cut - cx) ** 2)
    start = math.atan2(-half, x_cut - cx)
    stop = math.atan2(half, x_cut - cx)
    sweep = (start - stop) % (2 * math.pi)
    count = max(16, int(math.ceil(sweep * r / step)))
    a = start - sweep * np.arange(count + 1) / count
    arc = np.column_stack((cx + r * np.cos(a), cy + r * np.sin(a)))
    chord_count = max(2, int(math.ceil(2 * half / step)))
    f = np.arange(1, chord_count) / chord_count
    chord = np.column_stack((np.full(len(f), x_cut), cy + half - f * 2 * half))
    return np.vstack((arc, chord)), (x_cut, cy - half), (x_cut, cy + half)


def truth_svg(width, height, shapes, paper="#ffffff"):
    body = "".join(shape.markup for shape in shapes)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}"><rect width="{width}" height="{height}" '
            f'fill="{paper}"/>{body}</svg>')


def render_truth(svg_text, width, height):
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_string=svg_text, width=width, height=height,
                                background=None, skip_system_fonts=True,
                                log_information=False, shape_rendering="geometric_precision")
    with Image.open(io.BytesIO(png)) as image:
        return image.convert("RGB")


def degrade(image, kind):
    if kind is None:
        return image
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(0.6))
    if kind == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    raise ValueError(kind)


def _corner_flags(outline, degrees=TRACE_CORNER_DEGREES):
    before = outline - np.roll(outline, 1, axis=0)
    after = np.roll(outline, -1, axis=0) - outline
    angle = np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
                              (before * after).sum(1)))
    return angle > math.radians(degrees)


def simulated_trace(outline, rng, *, scale=1.0, translate=(0.0, 0.0),
                    wobble=TRACE_WOBBLE_PX, spacing=TRACE_ANCHOR_SPACING_PX):
    """Path data of one simulated trace of a closed native outline.

    Anchors are resampled along the outline in working units (about
    ``spacing`` apart, random phase) and kept at its sharp corners; each is
    moved by up to ``wobble`` working px (along the normal, corners in both
    axes) and the anchors are joined by Catmull-Rom cubics, straight next
    to a corner.  Coordinates have two decimals, as the engine writes them.
    """
    working = (np.asarray(outline, dtype=np.float64) - np.asarray(translate)) / scale
    corners = _corner_flags(working)
    closed = np.vstack((working, working[:1]))
    lengths = np.hypot(*np.diff(closed, axis=0).T)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = cumulative[-1]
    corner_positions = cumulative[:-1][corners]
    if len(corner_positions):
        breaks = list(corner_positions) + [corner_positions[0] + total]
    else:
        phase = rng.uniform(0, spacing)
        breaks = [phase, phase + total]
    positions, flags = [], []
    for start, stop in zip(breaks[:-1], breaks[1:]):
        count = max(1, int(round((stop - start) / spacing)))
        for k in range(count):
            positions.append((start + (stop - start) * k / count) % total)
            flags.append(k == 0 and bool(len(corner_positions)))
    positions = np.asarray(positions)
    anchors = np.column_stack((np.interp(positions, cumulative, closed[:, 0]),
                               np.interp(positions, cumulative, closed[:, 1])))
    tangent_ahead = np.column_stack((np.interp((positions + 0.5) % total, cumulative, closed[:, 0]),
                                     np.interp((positions + 0.5) % total, cumulative, closed[:, 1])))
    tangent = tangent_ahead - anchors
    tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-12)[:, None]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    moved = anchors.copy()
    for index, corner in enumerate(flags):
        if corner:
            moved[index] += rng.uniform(-wobble, wobble, 2) * 0.7
        else:
            moved[index] += normal[index] * rng.uniform(-wobble, wobble)
    count = len(moved)
    parts = [f"M{_fmt(round(moved[0, 0], 2))} {_fmt(round(moved[0, 1], 2))}"]
    for index in range(count):
        a, b = moved[index], moved[(index + 1) % count]
        if flags[index]:
            out = (b - a) / 3
        else:
            out = (b - moved[index - 1]) / 6
        following = (index + 1) % count
        if flags[following]:
            into = (b - a) / 3
        else:
            into = (moved[(index + 2) % count] - a) / 6
        c1, c2 = a + out, b - into
        parts.append("C" + " ".join(f"{_fmt(round(v, 2))}" for v in (*c1, *c2, *b)))
    return " ".join(parts) + " Z"


def traced_svg(width, height, layers):
    """``layers``: ``(fill, [(ident, path data), ...])`` in stacking order."""
    body = []
    for fill, paths in layers:
        items = "".join(f'<path id="{ident}" d="{data}"/>' for ident, data in paths)
        body.append(f'<g fill="{fill}" fill-rule="evenodd">{items}</g>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_fmt(width)}" '
            f'height="{_fmt(height)}" viewBox="0 0 {_fmt(width)} {_fmt(height)}">'
            + "".join(body) + "</svg>")


def build_document(folder, source_image, traced):
    """A stage Document for one source image and one traced SVG text."""
    from trace_engine import _prepare_image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    source_png = folder / "source.png"
    source_image.convert("RGBA").save(source_png)
    reference, _size, _removed = _prepare_image(source_png, 0, "auto", 220, 12)
    reference_png = folder / "reference.png"
    reference.save(reference_png)
    svg_bytes = traced.encode("utf-8")
    mapping = stage.native_mapping_record(svg_bytes, source_image.size)
    report = {}
    reason, source, processed, paper = stage._document_applicability(
        svg_bytes, source_png, reference_png, mapping, report)
    if reason is not None:
        raise AssertionError(f"fixture not applicable: {reason}")
    return stage.Document(svg_bytes, mapping, source, processed, paper)


def element_key(document, ident):
    return next(key for key, node in enumerate(document.nodes) if node.get("id") == ident)


def outline_hausdorff(first, second):
    """Symmetric largest distance between two rect-family parameter sets."""
    a = stage.rect_family_outline(first, 0.1)
    b = stage.rect_family_outline(second, 0.1)
    _arc, ab, _total = stage._project_closed(a, b)
    _arc, ba, _total = stage._project_closed(b, a)
    return float(max(np.abs(ab).max(), np.abs(ba).max()))


def outcome(result, truth):
    """``truth``, ``near`` (<= 0.5 px), ``wrong``, ``converted`` or ``unchanged``."""
    selected = result["selected"]
    if selected is None or selected.get("circle_class"):
        return "unchanged"
    if truth is None:
        return "converted"
    kind, params = truth
    final = selected["final"]
    if selected["kind"] == kind and all(
            abs(final[name] - params[name]) <= 1e-9 for name in ("x0", "y0", "x1", "y1", "r")):
        return "truth"
    return "near" if outline_hausdorff(final, params) <= 0.5 else "wrong"


class Scene:
    """Truth shapes on paper, their rendered source and a simulated trace."""

    def __init__(self, width, height, shapes, *, paper="#ffffff", degradation=None,
                 upscale=1, working=None, seed=7, extra_trace=()):
        self.width, self.height = width, height
        self.shapes = shapes
        self.paper = paper
        self.degradation = degradation
        self.upscale = upscale
        self.working = working or (width, height)
        self.seed = seed
        self.extra_trace = extra_trace

    def source(self):
        if self.upscale != 1:
            small = [scaled_shape(shape, 1.0 / self.upscale) for shape in self.shapes]
            low = render_truth(truth_svg(self.width // self.upscale, self.height // self.upscale,
                                         small, self.paper),
                               self.width // self.upscale, self.height // self.upscale)
            image = low.resize((self.width, self.height), Image.BICUBIC)
        else:
            image = render_truth(truth_svg(self.width, self.height, self.shapes, self.paper),
                                 self.width, self.height)
        return degrade(image, self.degradation)

    def traced(self):
        from source_edge_reconstruction import _native_mapping
        scale, translate = _native_mapping(self.working, (self.width, self.height))
        rng = np.random.default_rng(self.seed)
        layers = []
        for index, shape in enumerate(self.shapes):
            data = " ".join(simulated_trace(outline, rng, scale=scale, translate=translate)
                            for outline in shape.outlines)
            layers.append((shape.fill, [(shape.ident or f"o{index + 1}", data)]))
        layers.extend(self.extra_trace)
        return traced_svg(self.working[0], self.working[1], layers)

    def document(self, folder):
        return build_document(folder, self.source(), self.traced())


def scaled_shape(shape, factor):
    """The same truth at another raster scale (for the upscale degradation)."""
    if shape.truth is None:
        return polygon_shape([outline * factor for outline in shape.outlines], shape.fill,
                             shape.ident)
    kind, params = shape.truth
    return rect_shape(*(params[name] * factor for name in ("x0", "y0", "x1", "y1")),
                      params["r"] * factor, shape.fill, kind, shape.ident)


def box_filtered_source(scene, factor=4):
    """A clean source through a second antialiasing filter: ``scene``'s
    truth rendered at ``factor`` times its size, then box-filtered down
    (``Image.reduce``).  For scenes without upscale or degradation."""
    width, height = scene.width * factor, scene.height * factor
    shapes = [scaled_shape(shape, factor) for shape in scene.shapes]
    return render_truth(truth_svg(width, height, shapes, scene.paper),
                        width, height).reduce(factor)


def assess(document, ident):
    evidence = stage.edge_points(document, element_key(document, ident))
    return evidence, stage.assess_rect_family(evidence)


# --------------------------------------------------------------------------
# The C1 calibration matrix (PLAN 3, C1 tests).  Every case names the rule
# its assessment must satisfy; ``judge`` applies it.
# --------------------------------------------------------------------------

RULE_TRUTH = "truth"                          # the exact truth parameters
RULE_TRUTH_OR_UNCHANGED = "truth_or_unchanged"
RULE_UNCHANGED = "unchanged"
RULE_POLICY = "policy"        # round rect unprotected, unchanged protected
RULE_NOT_SYSTEMATIC = "deviation_not_systematic"
RULE_INSUFFICIENT = "insufficient_edge_evidence"
RULE_SAME_AS = "same_as"                      # the partner's verdicts
RULE_WITHIN = "within"                        # within ``limit`` of truth


class Case:
    """One calibration case: a scene, the judged element and its rule."""

    def __init__(self, name, group, scene, rule, ident="o1", partner=None,
                 limit=None):
        self.name, self.group, self.scene, self.rule = name, group, scene, rule
        self.ident, self.partner, self.limit = ident, partner, limit

    @property
    def truth(self):
        for index, shape in enumerate(self.scene.shapes):
            if (shape.ident or f"o{index + 1}") == self.ident:
                return shape.truth
        raise KeyError(self.ident)


def calibration_cases():
    """The matrix: accept, degraded, ink-ink, counterexample, policy,
    undecidable and scale cases, all synthetic and public."""
    R = rect_shape
    cases = []

    def add(name, group, scene, rule, **options):
        cases.append(Case(name, group, scene, rule, **options))

    # Accept: integer and 0.5-grid edges at both scales, rounded rects with
    # r on the 0.5 grid, stadiums, and a c10-like grid of rounded tiles.
    add("A1 rect integer @128", "accept", Scene(128, 128, [R(24, 34, 104, 94)]), RULE_TRUTH)
    add("A2 rect half grid @128", "accept",
        Scene(128, 128, [R(24.5, 33.5, 103.5, 94.5)]), RULE_TRUTH)
    add("A3 rect integer @384", "accept", Scene(384, 384, [R(60, 102, 324, 282)]), RULE_TRUTH)
    add("A4 rect half grid @384", "accept",
        Scene(384, 384, [R(60.5, 101.5, 323.5, 282.5)]), RULE_TRUTH)
    add("A5 round rect r6.5 @128", "accept",
        Scene(128, 128, [R(20, 31, 108, 97, 6.5, "#bd583a")]), RULE_TRUTH)
    add("A6 round rect r36 @384", "accept",
        Scene(384, 384, [R(60, 93, 324, 291, 36, "#bd583a")]), RULE_TRUTH)
    add("A7 stadium @128", "accept",
        Scene(128, 128, [R(10, 42, 118, 86, 22, "#2b4c7e")]), RULE_TRUTH)
    add("A8 stadium @384", "accept",
        Scene(384, 384, [R(30, 126, 354, 258, 66, "#2b4c7e")]), RULE_TRUTH)
    tiles = [R(20, 20, 60, 60, 7, "#264653", ident="g1"),
             R(68, 20, 108, 60, 7, "#2a9d8f", ident="g2"),
             R(20, 68, 60, 108, 7, "#2a9d8f", ident="g3"),
             R(68, 68, 108, 108, 7, "#e9c46a", ident="g4")]
    for ident in ("g1", "g2", "g3", "g4"):
        add(f"A9 grid tile {ident} @128", "accept", Scene(128, 128, tiles), RULE_TRUTH,
            ident=ident)
    # Degraded inputs: commit the truth or leave the element unchanged.  The
    # shapes keep 16 px from the canvas border (one JPEG chroma block), so
    # the paper stays confident.
    base = {"rect": R(24, 34, 104, 94), "round rect": R(20, 31, 108, 97, 6.5, "#bd583a"),
            "stadium": R(18, 44, 110, 84, 20, "#2b4c7e")}
    for label, shape in base.items():
        for degradation in ("blur", "jpeg"):
            add(f"D {degradation} {label} @128", "degraded",
                Scene(128, 128, [shape], degradation=degradation), RULE_TRUTH_OR_UNCHANGED)
        add(f"D off-white {label} @128", "degraded",
            Scene(128, 128, [shape], paper="#f6f3ec"), RULE_TRUTH_OR_UNCHANGED)
        add(f"D upscale3 {label} @384", "degraded",
            Scene(384, 384, [scaled_shape(shape, 3)], upscale=3), RULE_TRUTH_OR_UNCHANGED)
    for degradation in ("blur", "jpeg"):
        add(f"D {degradation} round rect r36 @384", "degraded",
            Scene(384, 384, [R(60, 93, 324, 291, 36, "#bd583a")], degradation=degradation),
            RULE_TRUTH_OR_UNCHANGED)
    # Ink-ink cases: unchanged, or committed on paper evidence alone.
    for label, (left_fill, right_fill) in (("far", ("#23695a", "#d39533")),
                                           ("near", ("#2f6b55", "#3a7660"))):
        pair = [R(18, 26, 64, 102, 0, left_fill, ident="L"),
                R(64, 26, 110, 102, 0, right_fill, ident="R")]
        for ident in ("L", "R"):
            add(f"I touching rects {label} {ident}", "ink", Scene(128, 128, pair),
                RULE_TRUTH_OR_UNCHANGED, ident=ident)
    notched, _top, _bottom = chord_cut_circle(44, 64, 34, 62)
    add("I round rect against notched circle", "ink",
        Scene(128, 128, [polygon_shape([notched], "#397d9d", "C"),
                         R(62, 18, 112, 110, 8, "#ba533b", ident="P")]),
        RULE_TRUTH_OR_UNCHANGED, ident="P")
    centre = 192
    ring_out, ring_in = circle_outline(centre, centre, 130.5), circle_outline(centre, centre, 121.5)
    plate = stage.rect_family_outline({"x0": 84, "y0": 162, "x1": 300, "y1": 222, "r": 15},
                                      DENSE_STEP_PX)
    capsule = R(108, 183, 276, 201, 9, "#1f5f8b", ident="S")
    add("I stadium in a badge (c01-like)", "ink",
        Scene(384, 384, [polygon_shape([circle_outline(centre, centre, 150), ring_out],
                                       "#1f5f8b", "B1"),
                         polygon_shape([ring_out, ring_in], "#f2c14e", "Y1"),
                         polygon_shape([ring_in, plate], "#1f5f8b", "B2"),
                         polygon_shape([plate, capsule.outlines[0]], "#f2c14e", "Y2"),
                         capsule]),
        RULE_TRUTH_OR_UNCHANGED, ident="S")
    # Counterexamples: must stay paths.
    add("C squircle 1 px @384", "counter",
        Scene(384, 384, [polygon_shape([superellipse(192, 192, 132)], "#7b2cbf")]),
        RULE_UNCHANGED)
    add("C mixed radii @128", "counter",
        Scene(128, 128, [polygon_shape([mixed_radii_outline(20, 30, 108, 98, (3, 9, 16, 24))],
                                       "#bc4749")]), RULE_UNCHANGED)
    tilted = stage.rect_family_outline({"x0": 72, "y0": 114, "x1": 312, "y1": 270, "r": 0},
                                       DENSE_STEP_PX)
    add("C tilted 3 px @384", "counter",
        Scene(384, 384, [polygon_shape([rotated(tilted, 1.5, 192, 192)], "#588157")]),
        RULE_UNCHANGED)
    tilted = stage.rect_family_outline({"x0": 24, "y0": 38, "x1": 104, "y1": 90, "r": 0},
                                       DENSE_STEP_PX)
    add("C tilted 1 px @128", "counter",
        Scene(128, 128, [polygon_shape([rotated(tilted, 1.5, 64, 64)], "#588157")]),
        RULE_UNCHANGED)
    add("C bow 1.2 px @128", "counter",
        Scene(128, 128, [polygon_shape([bowed_rect_outline(24, 34, 104, 94, 1.2)],
                                       "#2a6f97")]), RULE_UNCHANGED)
    corner = 10 + 1.5 / (math.sqrt(2) - 1)
    add("C one corner 1.5 px off @128", "counter",
        Scene(128, 128, [polygon_shape([mixed_radii_outline(20, 31, 108, 97,
                                                            (10, corner, 10, 10))],
                                       "#bd583a")]), RULE_UNCHANGED)
    # Policy case tied to U2: a sub-tau squircle.
    add("P squircle 0.34 px @128", "policy",
        Scene(128, 128, [polygon_shape([superellipse(64, 64, 44)], "#7b2cbf")]), RULE_POLICY)
    # Undecidable.  Noise of +-1 px in 3 px runs, traced: the evidence sees
    # it (the trace stays within the prefilter) but no run holds above tau.
    spikes = {}
    for start in (36, 56, 76):
        spikes.update({start + k: 1.0 for k in range(3)})
        spikes.update({start + 3 + k: -1.0 for k in range(3)})
    add("U spikes without a run", "undecidable",
        Scene(128, 128, [polygon_shape([spiky_rect_outline(24, 34, 104, 94, spikes)],
                                       "#2a6f97")]), RULE_NOT_SYSTEMATIC)
    add("U 25 % against a third colour", "undecidable",
        Scene(128, 128, [R(24, 34, 104, 94), R(34, 20, 104, 34, 0, "#e07a1f", ident="bar")]),
        RULE_INSUFFICIENT)
    # Scale.
    bowed = bowed_rect_outline(40, 60, 216, 196, 0.8)
    add("S bow 0.8 px at s=1", "scale",
        Scene(256, 256, [polygon_shape([bowed], "#2a6f97")]), RULE_SAME_AS,
        partner="S bow 0.8 px at s=2")
    add("S bow 0.8 px at s=2", "scale",
        Scene(256, 256, [polygon_shape([bowed], "#2a6f97")], working=(128, 128)),
        RULE_SAME_AS, partner="S bow 0.8 px at s=1")
    add("S 300x200 traced at 205x137", "scale",
        Scene(300, 200, [R(40.5, 30, 260.5, 170, 20, "#bd583a")], working=(205, 137)),
        RULE_WITHIN, limit=0.15)
    return cases


def verdicts(result):
    """``(kind, verdict, reason)`` of every decided candidate."""
    return [(row["kind"], row["decision"]["verdict"], row["decision"]["reason"])
            for row in result["candidates"] if "decision" in row]


def judge(case, result, truth, partner_result=None):
    """``(ok, outcome)`` of one case's assessment under its rule."""
    got = outcome(result, truth)
    if case.rule == RULE_TRUTH:
        return got == "truth", got
    if case.rule == RULE_TRUTH_OR_UNCHANGED:
        return got in ("truth", "unchanged"), got
    if case.rule == RULE_UNCHANGED:
        return got == "unchanged", got
    if case.rule == RULE_POLICY:
        selected = result["selected"]
        if stage.PROTECT_SUBTAU_SYSTEMATIC:
            return got == "unchanged", got
        return (selected is not None and selected["kind"] == "round_rect"
                and got == "converted"), got
    if case.rule in (RULE_NOT_SYSTEMATIC, RULE_INSUFFICIENT):
        # The sharp rectangle, the shape these cases are made of, is
        # undecidable for the named reason; nothing is converted.
        rect = [row for row in verdicts(result) if row[0] == "rect"]
        return (got == "unchanged"
                and rect == [("rect", stage.VERDICT_UNDECIDABLE, case.rule)]), got
    if case.rule == RULE_SAME_AS:
        return (partner_result is not None and verdicts(result) == verdicts(partner_result)
                and got == outcome(partner_result, truth)), got
    if case.rule == RULE_WITHIN:
        selected = result["selected"]
        if selected is None or selected.get("circle_class"):
            return False, got
        kind, params = truth
        return (selected["kind"] == kind
                and outline_hausdorff(selected["final"], params) <= case.limit), got
    raise ValueError(case.rule)


def synthetic_evidence(params, offset=None, band=None, spacing=0.5, spread=float("nan")):
    """EdgeEvidence of points on a rect-family outline, without rendering.

    Each point sits ``offset(arc)`` px outside the outline (along its
    outward normal) and carries the band class ``band(arc)``; arc length
    starts at the left end of the top side and runs clockwise on screen.
    ``offset`` may return NaN to drop a point.
    """
    outline = stage.rect_family_outline(params, spacing)
    tangent = np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0)
    tangent /= np.hypot(tangent[:, 0], tangent[:, 1])[:, None]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    steps = np.hypot(*np.diff(np.vstack((outline, outline[:1])), axis=0).T)
    arc = np.concatenate(([0.0], np.cumsum(steps)[:-1]))
    moved = np.zeros(len(arc)) if offset is None else np.array([offset(s) for s in arc])
    keep = ~np.isnan(moved)
    classes = (np.full(len(arc), stage.BAND_PAPER) if band is None
               else np.array([band(s) for s in arc]))
    return stage.EdgeEvidence(
        key=0, roi=(0, 0, 1, 1), window=(0, 0, 1, 1), traced=(outline,),
        points=(outline + normal * np.nan_to_num(moved)[:, None])[keep],
        classes=classes[keep], spreads=np.full(int(keep.sum()), spread),
        ink_ink=stage.INK_INK_BINS, summary={})


def runs(start, width, height, groups=3, gap=20):
    """``offset`` of alternating +-``height`` runs of ``width`` px on the top side."""
    def offset(arc):
        for index in range(groups):
            first = start + index * gap
            if first <= arc < first + width:
                return height
            if first + width <= arc < first + 2 * width:
                return -height
        return 0.0
    return offset


SIDE = {"x0": 20.0, "y0": 30.0, "x1": 100.0, "y1": 90.0, "r": 0.0}


def parent_side_medians(points):
    """The parent's four side lines of ``_roundrect`` (before C1), verbatim."""
    left = float(np.median(points[points[:, 0] <= np.quantile(points[:, 0], .1), 0]))
    right = float(np.median(points[points[:, 0] >= np.quantile(points[:, 0], .9), 0]))
    top = float(np.median(points[points[:, 1] <= np.quantile(points[:, 1], .1), 1]))
    bottom = float(np.median(points[points[:, 1] >= np.quantile(points[:, 1], .9), 1]))
    return left, right, top, bottom


def parent_sides_and_radius(points, pixel_size, radius_override=None):
    """The parent's inline side, support and radius lines of ``_roundrect``
    (source_gradient_primitive.py before C1), verbatim, with their values
    returned under the names ``_roundrect_sides_and_radius`` uses."""
    left, right, top, bottom = parent_side_medians(points)
    width, height = right - left, bottom - top
    epsilon = max(pixel_size * .02, min(width, height) * .001)
    supports = [int(np.count_nonzero(np.abs(points[:, axis] - value) < epsilon))
                for axis, value in ((0, left), (0, right), (1, top), (1, bottom))]
    if min(supports) < 4:
        raise ValueError("source_gradient_roundrect_four_straight_sides_missing")
    u = np.minimum(points[:, 0] - left, right - points[:, 0])
    v = np.minimum(points[:, 1] - top, bottom - points[:, 1])
    corner = ((u > epsilon) & (v > epsilon)
              & (u < min(width, height) * .4) & (v < min(width, height) * .4))
    mid = np.array([(left+right)/2, (top+bottom)/2])
    quadrants = ((points[:, 0] > mid[0]).astype(int)
                 + 2 * (points[:, 1] > mid[1]).astype(int))
    corner_supports = [int(np.count_nonzero(corner & (quadrants == q))) for q in range(4)]
    if min(corner_supports) < 3:
        raise ValueError("source_gradient_roundrect_four_round_corners_missing")
    radii = u[corner] + v[corner] + np.sqrt(2*u[corner]*v[corner])
    radius = float(np.median(radii)) if radius_override is None else float(radius_override)
    return {"left": left, "right": right, "top": top, "bottom": bottom,
            "width": width, "height": height, "radius": radius, "mid": mid,
            "flat_edge_samples": supports, "corner_samples": corner_supports}


def noisy_roundrect_points(rng):
    """Contour points of a noisy rounded-rect coverage raster, as the
    gradient route extracts them (``_coverage_contour_points``)."""
    from source_gradient_primitive import _coverage_contour_points

    height, width = (int(v) for v in rng.integers(40, 100, 2))
    x0, y0 = rng.uniform(3, 9, 2)
    x1, y1 = width - rng.uniform(3, 9), height - rng.uniform(3, 9)
    radius = rng.uniform(2.5, min(x1 - x0, y1 - y0) / 2 - 2)
    yy, xx = np.mgrid[0:height, 0:width] + .5
    qx = np.abs(xx - (x0 + x1) / 2) - ((x1 - x0) / 2 - radius)
    qy = np.abs(yy - (y0 + y1) / 2) - ((y1 - y0) / 2 - radius)
    distance = (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
                + np.minimum(np.maximum(qx, qy), 0) - radius)
    coverage = np.clip(.5 - distance + rng.normal(0, .05, distance.shape), 0, 1)
    return np.asarray(_coverage_contour_points(coverage))


class HelperIdentityTests(unittest.TestCase):
    """C1 change 1: the extracted helpers compute what the inline code did."""

    def test_contour_points_match_the_inline_extraction(self):
        from source_gradient_primitive import _coverage_contour_points

        rng = np.random.default_rng(1206)
        for _ in range(5):
            height, width = (int(v) for v in rng.integers(12, 40, 2))
            yy, xx = np.mgrid[0:height, 0:width]
            radius = rng.uniform(3, min(height, width) / 2)
            coverage = np.clip(radius - np.hypot(xx + .5 - width / 2, yy + .5 - height / 2)
                               + .5 + rng.normal(0, .05, (height, width)), 0, 1)
            inline = []
            for axis in (0, 1):
                a = coverage[:-1, :] if axis == 0 else coverage[:, :-1]
                b = coverage[1:, :] if axis == 0 else coverage[:, 1:]
                y_index, x_index = np.where((a > .5) != (b > .5))
                t = (.5 - a[y_index, x_index]) / (b[y_index, x_index] - a[y_index, x_index])
                inline.extend(zip(x_index + .5 + (t if axis == 1 else 0),
                                  y_index + .5 + (t if axis == 0 else 0)))
            self.assertEqual(_coverage_contour_points(coverage), inline)
            self.assertEqual(_coverage_contour_points(coverage, np.ones_like(coverage, bool)),
                             inline)

    def test_valid_mask_drops_crossings_touching_invalid_pixels(self):
        from source_gradient_primitive import _coverage_contour_points

        coverage = np.zeros((6, 6))
        coverage[:, :3] = 1.0
        valid = np.ones((6, 6), bool)
        valid[0, 2] = False
        points = _coverage_contour_points(coverage, valid)
        self.assertEqual(len(points), 5)
        self.assertTrue(all(abs(x - 3.0) < 1e-12 and y != .5 for x, y in points))

    def test_sides_and_radius_feed_the_roundrect_fit(self):
        from source_gradient_primitive import _roundrect, _roundrect_sides_and_radius

        params = {"x0": 18.0, "y0": 28.0, "x1": 110.0, "y1": 100.0, "r": 9.0}
        points = stage.rect_family_outline(params, 0.5)
        sides = _roundrect_sides_and_radius(points, 1.0)
        for name, side in (("x0", "left"), ("y0", "top"), ("x1", "right"), ("y1", "bottom")):
            self.assertAlmostEqual(sides[side], params[name], places=6)
        self.assertAlmostEqual(sides["radius"], 9.0, delta=0.05)
        geometry, metrics = _roundrect(points, 0.5, 1.0)
        self.assertEqual((geometry["x"], geometry["y"], geometry["width"], geometry["rx"]),
                         (sides["left"], sides["top"], sides["width"], sides["radius"]))
        self.assertEqual(metrics["corner_samples"], sides["corner_samples"])
        with self.assertRaisesRegex(ValueError, "four_straight_sides_missing"):
            _roundrect_sides_and_radius(circle_outline(64, 64, 30, 0.5), 1.0)

    def test_sides_and_radius_match_the_inline_parent_lines(self):
        """The gradient route runs at every level, so the extracted helpers
        must give exactly the parent's values, and raise as it did."""
        from source_gradient_primitive import (_roundrect_side_medians,
                                               _roundrect_sides_and_radius)

        def result(function, *args):
            try:
                return function(*args)
            except ValueError as exc:
                return f"ValueError: {exc}"

        rng = np.random.default_rng(1207)
        sets = [noisy_roundrect_points(rng) for _ in range(12)]
        # Raise paths: a circle has no straight side at pixel size 1 (it
        # passes at 4), a sharp rect no round corner, and a trapezoid lacks
        # both, so it shows which check runs first.
        corners = np.array([(20, 30), (100, 30), (100, 90), (30, 90)], float)
        dense = []
        for start, end in zip(corners, np.roll(corners, -1, axis=0)):
            count = int(np.ceil(np.hypot(*(end - start)) / 0.5))
            dense.append(start + (np.arange(count) / count)[:, None] * (end - start))
        trapezoid = np.vstack(dense)
        sets += [circle_outline(64, 64, 30, 0.5), stage.rect_family_outline(SIDE, 0.5),
                 trapezoid]
        fitted = 0
        for index, points in enumerate(sets):
            self.assertEqual(_roundrect_side_medians(points), parent_side_medians(points))
            for pixel_size in (1.0, 4.0):
                for override in (None, 7.25):
                    with self.subTest(points=index, pixel_size=pixel_size,
                                      radius_override=override):
                        expected = result(parent_sides_and_radius, points, pixel_size,
                                          override)
                        got = result(_roundrect_sides_and_radius, points, pixel_size,
                                     override)
                        if isinstance(expected, str):
                            self.assertEqual(got, expected)
                            continue
                        fitted += 1
                        self.assertIsInstance(got, dict)
                        self.assertTrue(np.array_equal(got.pop("mid"), expected.pop("mid")))
                        self.assertEqual(got, expected)
        self.assertGreaterEqual(fitted, 30)
        self.assertEqual(result(parent_sides_and_radius, trapezoid, 1.0),
                         "ValueError: source_gradient_roundrect_four_straight_sides_missing")
        self.assertEqual(result(parent_sides_and_radius, sets[-2], 1.0),
                         "ValueError: source_gradient_roundrect_four_round_corners_missing")


class ToleranceAndSnapTests(unittest.TestCase):
    def test_tau_follows_spread_and_noise(self):
        self.assertAlmostEqual(stage.tolerance(stage.CRISP_EDGE_SPREAD_PX, 0.0),
                               max(stage.TAU_MINIMUM_PX, stage.TAU_BASE_PX))
        self.assertEqual(stage.tolerance(5.0, 0.0), stage.TAU_MAXIMUM_PX)
        self.assertAlmostEqual(stage.tolerance(0.29, 0.02),
                               stage.TAU_BASE_PX + stage.TAU_NOISE_FACTOR * 0.02)

    def test_snap_takes_the_coarsest_grid_within_a_quarter(self):
        self.assertEqual(stage.snap_value(57.46), (57.5, 0.5))     # PLAN 2.5 example
        self.assertEqual(stage.snap_value(57.13), (57.0, 1.0))
        self.assertEqual(stage.snap_value(57.3), (57.25, 0.25))
        self.assertEqual(stage.snap_value(10.25), (10.0, 1.0))     # g/4 is inclusive
        self.assertEqual(stage.snap_value(10.2501), (10.25, 0.25))
        self.assertEqual(stage.snap_value(10.37), (10.37, None))
        self.assertEqual(stage.snap_value(10.33456), (10.335, None))

    def test_seam_edges_use_the_integer_grid_and_stadium_radius_follows(self):
        params = {"x0": 20.46, "y0": 30.02, "x1": 40.5, "y1": 50.1, "r": 0.0}
        snapped, grids = stage.snap_rect_family("rect", params, seam_edges=("x0", "x1"))
        self.assertEqual((snapped["x0"], grids["x0"]), (20.46, None))
        self.assertEqual((snapped["x1"], grids["x1"]), (40.5, None))
        self.assertEqual((snapped["y0"], snapped["y1"], snapped["r"]), (30.0, 50.0, 0.0))
        stadium, _grids = stage.snap_rect_family(
            "stadium", {"x0": 10.02, "y0": 42.1, "x1": 117.9, "y1": 85.97, "r": 21.94})
        self.assertEqual(stadium, {"x0": 10.0, "y0": 42.0, "x1": 118.0, "y1": 86.0, "r": 22.0})


class OutlineAndMappingTests(unittest.TestCase):
    def test_outline_is_clockwise_dense_and_keeps_sharp_corners(self):
        outline = stage.rect_family_outline(SIDE, 0.25)
        closed = np.vstack((outline, outline[:1]))
        steps = np.hypot(*np.diff(closed, axis=0).T)
        self.assertLessEqual(steps.max(), 0.25 + 1e-12)
        area = 0.5 * np.sum(closed[:-1, 0] * closed[1:, 1] - closed[1:, 0] * closed[:-1, 1])
        self.assertGreater(area, 0)
        for corner in ((20, 30), (100, 30), (100, 90), (20, 90)):
            self.assertLess(np.hypot(*(outline - corner).T).min(), 1e-12)

    def test_projection_is_signed_outward(self):
        outline = stage.rect_family_outline(SIDE, 0.25)
        arc, signed, total = stage._project_closed(
            np.array([[60.0, 25.0], [60.0, 33.0], [104.0, 60.0]]), outline)
        self.assertAlmostEqual(total, 280.0)
        np.testing.assert_allclose(signed, [5.0, -3.0, 4.0], atol=1e-9)
        np.testing.assert_allclose(arc, [40.0, 40.0, 110.0], atol=1e-9)

    def test_element_outline_uses_the_native_mapping(self):
        node = stage.ET.fromstring('<rect x="10" y="10" width="20" height="10"/>')
        mapping = {"scale": 2.0, "translate": [1.0, 0.5]}
        outline = np.vstack(stage.element_outline(node, mapping))
        np.testing.assert_allclose(outline.min(axis=0), [21.0, 20.5], atol=1e-9)
        np.testing.assert_allclose(outline.max(axis=0), [61.0, 40.5], atol=1e-9)
        self.assertEqual(stage.native_length_to_user(mapping, 1.0), 0.5)


class ProfileTests(unittest.TestCase):
    """PLAN 2.4 steps 5-6 and the decision rule on points with known offsets."""

    def decide(self, evidence, params=SIDE):
        stats = stage.edge_profile(evidence, stage.rect_family_outline(params))
        return stats, stage.decide(stage.profile_evidence(stats))

    def test_points_on_the_outline_are_accepted(self):
        stats, decision = self.decide(synthetic_evidence(SIDE))
        self.assertEqual(stats["f_valid"], 1.0)
        self.assertLess(stats["max_dev"], 1e-9)
        self.assertEqual((stats["w"], stats["w_source"]),
                         (stage.CRISP_EDGE_SPREAD_PX, "crisp_default"))
        self.assertEqual(decision["verdict"], stage.VERDICT_ACCEPT)

    def test_measured_spread_widens_tau(self):
        stats, decision = self.decide(synthetic_evidence(SIDE, spread=0.4))
        self.assertEqual((stats["w"], stats["w_source"]), (0.4, "measured"))
        self.assertAlmostEqual(decision["tau"], stage.tolerance(0.4, stats["sigma"]))
        self.assertGreater(decision["tau"], stage.tolerance(stage.CRISP_EDGE_SPREAD_PX, 0.0))

    def test_alternating_noise_above_tau_is_undecidable(self):
        # 3 px at +1 then 3 px at -1: the 5-bin mean peaks at 0.6 > tau,
        # while no 3-bin run holds above 0.4.
        stats, decision = self.decide(synthetic_evidence(SIDE, runs(12, 3, 1.0)))
        self.assertAlmostEqual(stats["max_dev"], 0.6)
        self.assertAlmostEqual(stats["A3"], 0.4)
        self.assertGreater(stats["max_dev"], decision["tau"])
        self.assertEqual((decision["verdict"], decision["reason"]),
                         (stage.VERDICT_UNDECIDABLE, stage.REASON_DEVIATION_NOT_SYSTEMATIC))

    def test_a_run_above_tau_keeps_the_drawing(self):
        offset = lambda arc: 1.2 if 20 <= arc < 40 else 0.0  # noqa: E731
        stats, decision = self.decide(synthetic_evidence(SIDE, offset))
        self.assertGreater(stats["A3"], decision["tau"])
        self.assertEqual((decision["verdict"], decision["reason"]),
                         (stage.VERDICT_KEEP_DRAWN, stage.REASON_SYSTEMATIC_DEVIATION))

    def test_a_run_below_tau_follows_the_policy_flag(self):
        evidence = synthetic_evidence(SIDE, lambda arc: 0.3 if 20 <= arc < 60 else 0.0)
        with mock.patch.object(stage, "PROTECT_SUBTAU_SYSTEMATIC", True):
            stats, decision = self.decide(evidence)
            self.assertLessEqual(stats["max_dev"], decision["tau"])
            self.assertEqual(decision["verdict"], stage.VERDICT_KEEP_DRAWN)
        with mock.patch.object(stage, "PROTECT_SUBTAU_SYSTEMATIC", False):
            self.assertEqual(self.decide(evidence)[1]["verdict"], stage.VERDICT_ACCEPT)

    def test_missing_points_lower_f_valid(self):
        evidence = synthetic_evidence(SIDE, lambda arc: float("nan") if arc < 84 else 0.0)
        stats, decision = self.decide(evidence)
        self.assertAlmostEqual(stats["f_valid"], 196 / 280, delta=0.01)
        self.assertEqual((decision["verdict"], decision["reason"]),
                         (stage.VERDICT_UNDECIDABLE, stage.REASON_INSUFFICIENT_EDGE_EVIDENCE))

    def test_band_classes_follow_the_ink_ink_policy(self):
        def band(code):
            return lambda arc: code if arc < 80 else stage.BAND_PAPER

        for code, policy, expected in (
                (stage.BAND_INK, "undecidable", 200 / 280),
                (stage.BAND_INK, "model", 1.0),
                (stage.BAND_MIXED, "undecidable", 200 / 280),
                (stage.BAND_MIXED, "model", 200 / 280),
                (stage.BAND_UNKNOWN, "undecidable", 1.0)):
            with self.subTest(code=code, policy=policy), \
                    mock.patch.object(stage, "INK_INK_BINS", policy):
                stats, _decision = self.decide(synthetic_evidence(SIDE, band=band(code)))
                self.assertAlmostEqual(stats["f_valid"], expected, delta=0.01)

    def test_one_unusable_point_invalidates_its_bin(self):
        evidence = synthetic_evidence(SIDE, band=lambda arc: (
            stage.BAND_MIXED if 40.0 <= arc < 40.5 else stage.BAND_PAPER))
        stats, _decision = self.decide(evidence)
        self.assertEqual(stats["valid_bins"], stats["bins"] - 1)

    def test_unknown_policy_is_refused(self):
        with mock.patch.object(stage, "INK_INK_BINS", "guess"):
            with self.assertRaises(ValueError):
                self.decide(synthetic_evidence(SIDE))


class FitTests(unittest.TestCase):
    def test_each_kind_is_recovered_from_exact_points(self):
        for kind, params in (
                ("rect", {"x0": 10.25, "y0": 20.5, "x1": 90.75, "y1": 70.0, "r": 0.0}),
                ("round_rect", {"x0": 10.0, "y0": 20.0, "x1": 90.0, "y1": 70.0, "r": 8.5}),
                ("stadium", {"x0": 10.0, "y0": 20.0, "x1": 90.0, "y1": 50.0, "r": 15.0})):
            with self.subTest(kind=kind):
                fitted = stage.fit_rect_family(stage.rect_family_outline(params, 0.5), kind)
                for name in ("x0", "y0", "x1", "y1", "r"):
                    self.assertAlmostEqual(fitted[name], params[name], delta=1e-3)

    def test_round_rect_radius_must_leave_both_degenerate_ends(self):
        stadium = stage.rect_family_outline({"x0": 10, "y0": 20, "x1": 90, "y1": 50, "r": 15}, 0.5)
        with self.assertRaises(ValueError):
            stage.fit_rect_family(stadium, "round_rect")
        with self.assertRaisesRegex(ValueError, stage.REASON_INSUFFICIENT_EDGE_POINTS):
            stage.fit_rect_family(stadium[:10], "rect")

    def test_circle_class_is_flagged(self):
        self.assertTrue(stage.is_circle_class({"x0": 0, "y0": 0, "x1": 40, "y1": 40.3, "r": 19.8},
                                              0.5))
        self.assertFalse(stage.is_circle_class({"x0": 0, "y0": 0, "x1": 40, "y1": 30, "r": 15},
                                               0.5))


class EdgePointTests(unittest.TestCase):
    """PLAN 2.4 steps 1-4 on rendered synthetic sources."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="c1-edge-")
        self.addCleanup(self.temp.cleanup)

    def evidence(self, scene, ident="o1"):
        document = scene.document(Path(self.temp.name) / ident)
        return stage.edge_points(document, element_key(document, ident))

    def test_points_of_a_crisp_rect_lie_on_the_truth(self):
        truth = {"x0": 24, "y0": 34, "x1": 104, "y1": 94, "r": 0}
        evidence = self.evidence(Scene(128, 128, [rect_shape(24, 34, 104, 94)]))
        _arc, signed, _total = stage._project_closed(evidence.points,
                                                     stage.rect_family_outline(truth))
        self.assertGreater(len(signed), 250)
        self.assertLess(np.abs(signed).max(), 0.05)
        self.assertEqual(evidence.summary["points_by_band"]["paper"], len(signed))
        self.assertEqual(evidence.summary["ink_ink_bins"], stage.INK_INK_BINS)

    def test_contact_with_another_drawable_gives_no_paper_points(self):
        pair = [rect_shape(18, 26, 64, 102, 0, "#23695a", ident="L"),
                rect_shape(64, 26, 110, 102, 0, "#d39533", ident="R")]
        with mock.patch.object(stage, "INK_INK_BINS", "undecidable"):
            evidence = self.evidence(Scene(128, 128, pair), "L")
        # Along the whole shared edge x = 64, its ends y = 26 and 102 included.
        seam = np.abs(evidence.points[:, 0] - 64) < 1.5
        self.assertFalse(seam.any())
        self.assertGreater(evidence.summary["contact_pixels_in_roi"], 0)

    def test_transforms_are_refused(self):
        scene = Scene(128, 128, [rect_shape(24, 34, 104, 94)])
        traced = scene.traced().replace('<g fill=', '<g transform="translate(1 0)" fill=', 1)
        document = build_document(Path(self.temp.name) / "t", scene.source(), traced)
        with self.assertRaisesRegex(ValueError, "evidence_transform_unsupported"):
            stage.edge_points(document, element_key(document, "o1"))


class CalibrationMatrixTests(unittest.TestCase):
    """The C1 calibration matrix under the shipped constants, both policies."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="c1-matrix-")
        cls.cases = calibration_cases()
        cls.evidence = {}
        for index, case in enumerate(cls.cases):
            document = case.scene.document(Path(cls.temp.name) / str(index))
            cls.evidence[case.name] = stage.edge_points(document,
                                                        element_key(document, case.ident))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def judge_matrix(self, protect):
        with mock.patch.object(stage, "PROTECT_SUBTAU_SYSTEMATIC", protect):
            results = {name: stage.assess_rect_family(evidence)
                       for name, evidence in self.evidence.items()}
            for case in self.cases:
                with self.subTest(case=case.name, protect=protect):
                    ok, got = judge(case, results[case.name], case.truth,
                                    results.get(case.partner))
                    self.assertTrue(ok, f"{case.name}: {got}")
        return results

    def test_matrix_with_the_default_policy(self):
        self.assertIs(stage.PROTECT_SUBTAU_SYSTEMATIC, True)
        self.judge_matrix(True)

    def test_matrix_with_the_policy_flag_off(self):
        self.judge_matrix(False)

    def test_converted_cases_snap_to_the_truth_grid(self):
        results = self.judge_matrix(stage.PROTECT_SUBTAU_SYSTEMATIC)
        for case in self.cases:
            selected = results[case.name]["selected"]
            if case.rule == RULE_TRUTH:
                with self.subTest(case=case.name):
                    self.assertTrue(selected["snapped"])
                    self.assertLessEqual(selected["final_traced_distance_px"],
                                         stage.PREFILTER_TRACED_DISTANCE_PX + 0.25)

    def test_tau_and_f_valid_come_from_the_rendered_evidence(self):
        """PLAN 2.4 on rendered sources: tau widens with the edge spread
        measured on the raster and with the profile noise; mixed bins are
        not usable, so they lower f_valid."""
        def candidate(name, kind):
            result = stage.assess_rect_family(self.evidence[name])
            return next(row for row in result["candidates"] if row["kind"] == kind)

        blurred = candidate("D blur rect @128", "rect")
        self.assertEqual(blurred["counts"]["w_source"], "measured")
        self.assertGreater(blurred["evidence"]["w"], stage.CRISP_EDGE_SPREAD_PX)
        self.assertGreater(blurred["decision"]["tau"], stage.TAU_MINIMUM_PX)
        upscaled = candidate("D upscale3 stadium @384", "stadium")
        self.assertLess(upscaled["evidence"]["f_valid"], stage.F_VALID_MINIMUM)
        squircle = candidate("P squircle 0.34 px @128", "round_rect")
        self.assertGreater(squircle["evidence"]["sigma"], 0.0)
        self.assertGreater(squircle["decision"]["tau"], stage.TAU_BASE_PX)

    def test_scale_cases_use_the_native_mapping(self):
        case = next(case for case in self.cases if case.rule == RULE_WITHIN)
        record = stage.native_mapping_record(case.scene.traced().encode(), (300, 200))
        self.assertTrue(record["applicable"])
        self.assertAlmostEqual(record["scale"], min(300 / 205, 200 / 137))
        self.assertAlmostEqual(record["translate"][0], (300 - record["scale"] * 205) / 2)
        self.assertGreater(record["translate"][0], 0)


class PolicyRecordTests(unittest.TestCase):
    def test_calibrated_constants_stay_inside_the_allowed_ranges(self):
        ranges = stage.CALIBRATION_RANGES
        for name, value in (("tau_minimum_px", stage.TAU_MINIMUM_PX),
                            ("tau_noise_factor", stage.TAU_NOISE_FACTOR),
                            ("moving_mean_window_bins", stage.MOVING_MEAN_WINDOW_BINS),
                            ("systematic_run_bins", stage.SYSTEMATIC_RUN_BINS),
                            ("f_valid_minimum", stage.F_VALID_MINIMUM),
                            ("ink_ink_band_mad_maximum", stage.INK_INK_BAND_MAD_MAXIMUM)):
            low, high = ranges[name]
            self.assertTrue(low <= value <= high, name)
        self.assertEqual(stage.TAU_MAXIMUM_PX, 1.0)
        self.assertEqual((stage.CREDIBLE_MINIMUM_BOX_COUNT_EXCLUSIVE,
                          stage.CREDIBLE_MINIMUM_CONTRAST_SQUARED,
                          stage.CREDIBLE_MAXIMUM_RMS_RESIDUAL), (3, 2500, 12))

    def test_the_ink_ink_choice_is_reported(self):
        policy = stage.tolerance_policy()
        self.assertIn(policy["INK_INK_BINS"], stage.INK_INK_POLICIES)
        self.assertEqual(policy["INK_INK_BINS"], stage.INK_INK_BINS)
        self.assertEqual(policy["engine"]["prefilter_traced_distance_px"],
                         stage.PREFILTER_TRACED_DISTANCE_PX)


# --------------------------------------------------------------------------
# The generator through the whole stage (PLAN 3, C1 changes 2-6).
# --------------------------------------------------------------------------

REFIT_CONTRACT_ALIASES = (
    "data-avc-curve-refit", "data-avc-anchors-before", "data-avc-anchors-after",
    "data-avc-designer-anchors", "data-avc-error-budget-percent",
    "data-avc-p95-error-percent", "data-avc-error-p95-percent", "data-avc-error-p95",
    "data-avc-max-error-percent", "data-avc-error-max-percent", "data-avc-error-max")


def _local_name(node):
    return str(node.tag).rsplit("}", 1)[-1]


def stage_guards():
    """Bound guards of a stage run: G4-G6 accept (vector_cleanroom binds the
    real ones) and G7 is the real DOM check.  G2 and G3 are the engine's."""
    guards = {key: (lambda before, after: {"accepted": True})
              for key in stage.GUARD_KEYS.values()}
    guards["dom_invariants"] = lambda before, after: stage.check_dom_invariants(
        Path(before).read_bytes(), Path(after).read_bytes())
    return guards


class StageRun:
    """One run of the stage with the rect-family generator."""

    def __init__(self, folder, source, traced, *, generator=None, guards=None):
        from trace_engine import _prepare_image

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.source_png = folder / "source.png"
        source.convert("RGBA").save(self.source_png)
        reference, _size, _removed = _prepare_image(self.source_png, 0, "auto", 220, 12)
        self.reference_png = folder / "reference.png"
        reference.save(self.reference_png)
        self.svg = folder / "doc.svg"
        self.svg.write_text(traced, encoding="utf-8")
        self.before = self.svg.read_bytes()
        self.size = source.size
        self.mapping = stage.native_mapping_record(self.before, source.size)
        self.report = stage.attempt_shape_regularization(
            self.svg, self.source_png, self.reference_png, native_mapping=self.mapping,
            guards=guards or stage_guards(),
            generators=(generator or stage.RectFamilyGenerator(),))
        json.dumps(self.report, allow_nan=False)
        self.after = self.svg.read_bytes()

    @classmethod
    def of(cls, folder, scene, **options):
        return cls(folder, scene.source(), scene.traced(), **options)

    def node(self, ident, *, after=True):
        root = ET.fromstring(self.after if after else self.before)
        return next(node for node in root.iter() if node.get("id") == ident)

    def unchanged(self, ident):
        """The element is still the same path (a hint attribute may be added)."""
        before, after = self.node(ident, after=False), self.node(ident)
        return _local_name(after) == "path" and after.get("d") == before.get("d")

    def native_rect(self, ident):
        """Native ``x0, y0, x1, y1, r`` of an emitted ``<rect>``."""
        node = self.node(ident)
        scale = float(self.mapping["scale"])
        tx, ty = (float(value) for value in self.mapping["translate"])
        x, y = float(node.get("x")), float(node.get("y"))
        return {"x0": scale * x + tx, "y0": scale * y + ty,
                "x1": scale * (x + float(node.get("width"))) + tx,
                "y1": scale * (y + float(node.get("height"))) + ty,
                "r": scale * float(node.get("rx") or 0.0)}

    def committed(self, ident):
        return next((row for row in self.report["committed"] if row["id"] == ident), None)

    def transaction(self, ident):
        row = self.committed(ident)
        return None if row is None else self.report["transactions"][row["transaction"]]

    def rows(self, field, ident):
        return [row for row in self.report[field] if row.get("id") == ident]


def render_rgba(svg_bytes, width, height):
    import resvg_py

    png = resvg_py.svg_to_bytes(svg_string=svg_bytes.decode("utf-8"), width=width,
                                height=height, background=None, skip_system_fonts=True,
                                log_information=False, shape_rendering="geometric_precision")
    with Image.open(io.BytesIO(png)) as image:
        return np.asarray(image.convert("RGBA"))


class GeneratorStageMatrixTests(unittest.TestCase):
    """The calibration matrix through the whole stage, default policy."""

    @classmethod
    def setUpClass(cls):
        assert stage.PROTECT_SUBTAU_SYSTEMATIC is True
        cls.temp = tempfile.TemporaryDirectory(prefix="c1-stage-")
        cls.cases = calibration_cases()
        cls.runs = {case.name: StageRun.of(Path(cls.temp.name) / str(index), case.scene)
                    for index, case in enumerate(cls.cases)}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def group(self, name):
        cases = [case for case in self.cases if case.group == name]
        self.assertTrue(cases)
        return cases

    def assert_truth(self, run, case):
        kind, params = case.truth
        node = run.node(case.ident)
        self.assertEqual(_local_name(node), "rect")
        self.assertEqual(node.get(stage.SHAPE_CLAIM_ATTRIBUTE), stage.SHAPE_CLAIM_VALUES[kind])
        native = run.native_rect(case.ident)
        for name in ("x0", "y0", "x1", "y1", "r"):
            self.assertAlmostEqual(native[name], params[name], places=6, msg=name)

    def test_accept_cases_commit_the_exact_truth_through_the_guards(self):
        for case in self.group("accept"):
            with self.subTest(case=case.name):
                run = self.runs[case.name]
                self.assertIn(run.report["status"], stage.COMMITTED_STATUSES)
                self.assert_truth(run, case)
                attempt = run.transaction(case.ident)["attempts"][-1]
                self.assertTrue(attempt["accepted"])
                self.assertTrue(attempt["screen"]["accepted"])
                metrics = attempt["screen"]["metrics"]
                self.assertLess(metrics["white_composite_rgb_mae_after"],
                                metrics["white_composite_rgb_mae_before"])
                self.assertTrue(run.report["guards"]["G3"]["accepted"])

    def test_box_filtered_accept_cases_commit_the_truth_or_stop_at_g2(self):
        """The accept cases through a second antialiasing filter (PLAN 3).

        ``render_truth`` uses the renderer of the guards and the evidence,
        so the exact truth renders like its own source there by
        construction.  Rendered at 4x and box-filtered down, the sources
        stay clean: the evidence must still select the exact truth, and the
        stage commits exactly that truth or leaves the element unchanged
        with a G2 reason, never other geometry; the sharp rects commit.  At
        C1, A5 and tile g4 commit too, while G2 rejects the exact truth of
        A6, A7, A8 and tiles g1-g3: the PLAN section 6 stop where guard and
        evidence disagree on clean inputs, reported, not loosened here.
        """
        prepared = {}
        for index, case in enumerate(self.group("accept")):
            with self.subTest(case=case.name):
                scene = case.scene
                if id(scene.shapes) not in prepared:
                    source, traced = box_filtered_source(scene), scene.traced()
                    folder = Path(self.temp.name) / f"box-{index}"
                    prepared[id(scene.shapes)] = (
                        build_document(folder / "evidence", source, traced),
                        StageRun(folder / "stage", source, traced))
                document, run = prepared[id(scene.shapes)]
                result = stage.assess_rect_family(
                    stage.edge_points(document, element_key(document, case.ident)))
                self.assertEqual(outcome(result, case.truth), "truth")
                if run.unchanged(case.ident):
                    self.assertNotEqual(case.truth[0], "rect")
                    self.assertIsNone(run.committed(case.ident))
                    rejected = run.rows("rejected_by_guard", case.ident)
                    self.assertTrue(rejected)
                    for row in rejected:
                        self.assertEqual(row["guard"], ["G2"])
                        self.assertTrue(row["reasons"])
                else:
                    self.assertIsNotNone(run.committed(case.ident))
                    self.assert_truth(run, case)

    def test_degraded_and_ink_ink_cases_commit_the_truth_or_stay(self):
        for group in ("degraded", "ink"):
            for case in self.group(group):
                with self.subTest(case=case.name):
                    run = self.runs[case.name]
                    if not run.unchanged(case.ident):
                        self.assert_truth(run, case)

    def test_counterexamples_stay_paths(self):
        for case in self.group("counter"):
            with self.subTest(case=case.name):
                run = self.runs[case.name]
                self.assertTrue(run.unchanged(case.ident))
                self.assertEqual(run.report["committed"], [])

    def test_undecidable_cases_stay_with_a_hint_or_their_reason(self):
        spikes = self.runs["U spikes without a run"]
        self.assertTrue(spikes.unchanged("o1"))
        node = spikes.node("o1")
        self.assertEqual(node.get(stage.HINT_CLAIM_ATTRIBUTE), "rect")
        self.assertEqual(node.get(stage.SCHEMA_CLAIM_ATTRIBUTE), stage.CLAIM_SCHEMA)
        self.assertEqual([name for name in node.attrib
                          if name.startswith(stage.REGULAR_CLAIM_PREFIX)],
                         [stage.HINT_CLAIM_ATTRIBUTE, stage.SCHEMA_CLAIM_ATTRIBUTE])
        hints = spikes.rows("hints", "o1")
        self.assertEqual(len(hints), 1)
        self.assertIs(hints[0]["written"], True)
        self.assertEqual(hints[0]["text"], stage.HINT_TEXTS["rect"])
        self.assertEqual(hints[0]["reason"], stage.REASON_DEVIATION_NOT_SYSTEMATIC)
        self.assertLessEqual(hints[0]["ratio"], stage.HINT_MAXIMUM_RATIO)
        self.assertEqual((spikes.report["status"], spikes.report["reason"]),
                         ("committed", "hints_only"))
        self.assertEqual(spikes.report["committed"], [])
        third = self.runs["U 25 % against a third colour"]
        self.assertTrue(third.unchanged("o1"))
        self.assertEqual([row["reason"] for row in third.rows("undecidable", "o1")],
                         [stage.REASON_INSUFFICIENT_EDGE_EVIDENCE])

    def test_scale_cases_keep_the_verdict_and_land_on_the_truth(self):
        def outcome(run):
            return (run.unchanged("o1"),
                    sorted((row["kind"], row["reason"]) for row in run.rows("undecidable", "o1")),
                    [(row["kinds"], row["reason"]) for row in run.rows("kept_drawn", "o1")])

        first = outcome(self.runs["S bow 0.8 px at s=1"])
        self.assertTrue(first[0])
        self.assertEqual(first, outcome(self.runs["S bow 0.8 px at s=2"]))
        case = next(case for case in self.cases if case.rule == RULE_WITHIN)
        run = self.runs[case.name]
        self.assertNotEqual(float(run.mapping["scale"]), 1.0)
        self.assertEqual(_local_name(run.node("o1")), "rect")
        native = run.native_rect("o1")
        for name, value in case.truth[1].items():
            self.assertLessEqual(abs(native[name] - value), case.limit, name)

    def test_the_sub_tau_policy_case_follows_the_flag(self):
        """U2: the flag decides the evidence verdict; the guards still judge.

        Protected, the sub-tau squircle is kept drawn and never proposed.
        Unprotected, the evidence accepts it as a rounded rectangle and the
        stage proposes it; on this source the strict screen (G2) still
        rejects the change, so the element stays as drawn either way.
        """
        case = next(case for case in self.cases if case.rule == RULE_POLICY)
        protected = self.runs[case.name]
        self.assertTrue(protected.unchanged("o1"))
        kept = protected.rows("kept_drawn", "o1")
        self.assertEqual(len(kept), 1)
        self.assertIs(kept[0]["subtau_protected"], True)
        self.assertEqual(protected.report["transactions"], [])
        with mock.patch.object(stage, "PROTECT_SUBTAU_SYSTEMATIC", False):
            run = StageRun.of(Path(self.temp.name) / "policy-off", case.scene)
        self.assertEqual(run.rows("kept_drawn", "o1"), [])
        accepted = [row for row in run.rows("candidates", "o1") if row["status"] == "accepted"]
        self.assertEqual([(row["kind"], row["final_verdict"]) for row in accepted],
                         [("round_rect", stage.VERDICT_ACCEPT)])
        self.assertEqual(len(run.report["transactions"]), 1)
        self.assertIsNone(run.committed("o1"))
        self.assertTrue(run.unchanged("o1"))
        self.assertEqual([row["guard"] for row in run.rows("rejected_by_guard", "o1")],
                         [["G2"]])


def eligibility_document(body, defs=""):
    """A stage Document of one SVG body; eligibility reads the DOM only."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" '
           f'viewBox="0 0 128 128">{defs}{body}</svg>').encode("utf-8")
    return stage.Document(svg, stage.native_mapping_record(svg, (128, 128)),
                          None, None, None)


SQUARE = "M20 20 L100 20 L100 100 L20 100 Z"


class RectFamilyEligibilityTests(unittest.TestCase):
    """PLAN 2.10 plus the C1 size rule, on the DOM alone."""

    def reason(self, body, *, defs="", partial=frozenset(), ident="t"):
        document = eligibility_document(body, defs)
        key = element_key(document, ident)
        return stage.rect_family_ineligibility(
            document, key, document.nodes[key], document.ancestors(key), partial)

    def layer(self, path_attributes="", layer_attributes='fill="#2a6f97"', data=SQUARE):
        return (f'<g {layer_attributes} fill-rule="evenodd">'
                f'<path id="t" {path_attributes} d="{data}"/></g>')

    def test_inherited_paint(self):
        gradient = ('<defs><linearGradient id="g"><stop offset="0" stop-color="#000"/>'
                    '<stop offset="1" stop-color="#fff"/></linearGradient></defs>')
        cases = [
            ("layer fill", self.layer(), "", None),
            ("upper-case hex", self.layer(layer_attributes='fill="#2A6F97"'), "", None),
            ("layer fill-opacity", self.layer(
                layer_attributes='fill="#2a6f97" fill-opacity="0.8"'), "",
             stage.SKIP_TRANSLUCENT),
            ("layer gradient", self.layer(layer_attributes='fill="url(#g)"'), gradient,
             stage.SKIP_FILL_NOT_SOLID),
            ("style fill none", self.layer('style="fill:none"'), "", stage.SKIP_FILL_NOT_SOLID),
            ("layer opacity", self.layer(layer_attributes='fill="#2a6f97" opacity="0.9"'),
             "", stage.SKIP_TRANSLUCENT),
            ("default fill", f'<g fill-rule="evenodd"><path id="t" d="{SQUARE}"/></g>', "",
             stage.SKIP_FILL_UNRESOLVED),
            ("named colour", self.layer(layer_attributes='fill="red"'), "",
             stage.SKIP_FILL_NOT_SOLID),
        ]
        for label, body, defs, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.reason(body, defs=defs), expected)

    def test_skips(self):
        hole = SQUARE + " M40 40 L60 40 L60 60 L40 60 Z"
        cases = [
            ("compound path with a hole", self.layer(data=hole), stage.SKIP_COMPOUND),
            ("gradient-owned", self.layer('data-avc-gradient-object="p1"'),
             stage.SKIP_GRADIENT_OWNED),
            ("stroke", self.layer('stroke="#000000"'), stage.SKIP_STROKED),
            ("element opacity", self.layer('opacity="0.8"'), stage.SKIP_TRANSLUCENT),
            ("parent opacity", self.layer(layer_attributes='fill="#2a6f97" opacity="0.8"'),
             stage.SKIP_TRANSLUCENT),
            ("parent transform", self.layer(
                layer_attributes='fill="#2a6f97" transform="translate(1 0)"'),
             stage.SKIP_TRANSFORMED),
            ("clip", self.layer('clip-path="url(#c)"'), stage.SKIP_CLIPPED),
            ("mask", self.layer('style="mask:url(#m)"'), stage.SKIP_MASKED),
            ("filter", self.layer('filter="url(#f)"'), stage.SKIP_FILTERED),
            ("source recovery", self.layer('data-avc-source-recovery="dot"'),
             stage.SKIP_SOURCE_RECOVERY),
            ("open path", self.layer(data="M20 20 L100 20 L100 100 L20 100"),
             stage.SKIP_NOT_CLOSED),
            ("relative commands", self.layer(data="m20 20 l80 0 l0 80 l-80 0 z"),
             stage.SKIP_COMMANDS),
            ("too small", self.layer(data="M20 20 L27 20 L27 90 L20 90 Z"),
             stage.SKIP_TOO_SMALL),
            ("native rect", '<g fill="#2a6f97"><rect id="t" x="20" y="20" width="80" '
             'height="80"/></g>', stage.SKIP_NOT_PATH),
            ("unit opacities and no stroke", self.layer(
                'opacity="1" fill-opacity="100%" stroke="none" filter="none"'), None),
            ("eight pixels", self.layer(data="M20 20 L28 20 L28 90 L20 90 Z"), None),
        ]
        for label, body, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.reason(body), expected)

    def test_partial_paint_is_skipped_by_id_and_by_reference(self):
        detail = {"id": "grad-7", "candidate_id": "cand-7", "validation": {"geometry": {
            "source_paint_only": {"partial_selection": True,
                                  "drawable_records": [{"id": "t"}, {"id": "u"}]}}}}
        complete = {"id": "grad-8", "validation": {"geometry": {
            "source_paint_only": {"partial_selection": False,
                                  "drawable_records": [{"id": "v"}]}}}}
        ids = stage.partial_paint_ids([detail, complete, {"id": "plain"}, None])
        self.assertEqual(ids, frozenset({"grad-7", "cand-7", "t", "u"}))
        self.assertEqual(self.reason(self.layer(), partial=ids), stage.SKIP_PARTIAL_PAINT)
        self.assertEqual(self.reason(self.layer(layer_attributes='fill="url(#grad-7)"'),
                                     partial=ids), stage.SKIP_PARTIAL_PAINT)
        self.assertIsNone(self.reason(self.layer(), partial=frozenset({"v"})))

    def test_generator_counts_every_shape_once(self):
        body = (self.layer() + '<g fill="#000000"><rect id="r" x="1" y="1" width="9" '
                'height="9"/><path id="s" d="M1 110 L5 110 L5 114 L1 114 Z"/></g>')
        document = eligibility_document(body)
        with mock.patch.object(stage, "edge_points",
                               side_effect=ValueError("evidence_window_empty")):
            proposal = stage.RectFamilyGenerator().propose(document)
        self.assertEqual(proposal.eligible, {stage.SKIP_EVIDENCE: 1, stage.SKIP_NOT_PATH: 1,
                                             stage.SKIP_TOO_SMALL: 1})
        self.assertEqual(proposal.sub_changes, [])
        self.assertEqual([(row["id"], row["status"]) for row in proposal.candidates],
                         [("t", stage.SKIP_EVIDENCE)])


class EmitRectTests(unittest.TestCase):
    """PLAN 2.7 numbers: the shortest user decimal that maps onto the grid."""

    def test_shortest_decimals_reproduce_the_native_grid(self):
        scale = min(300 / 205, 200 / 137)        # a 300x200 source traced at 205x137
        mapping = {"scale": scale, "translate": [(300 - scale * 205) / 2, 0.0]}
        node = ET.Element("path", {"id": "p", "d": SQUARE, "data-avc-curve-refit": "x",
                                   "data-avc-regular-hint": "rect"})
        params = {"x0": 40.5, "y0": 30.0, "x1": 260.5, "y1": 170.0, "r": 20.0}
        edit = stage.emit_rect(node, "round_rect", params, mapping,
                               {"tau": 0.5, "max_dev": 0.0721})
        self.assertEqual(edit.tag, "rect")
        self.assertEqual(set(edit.remove), {"d", "data-avc-curve-refit",
                                            "data-avc-regular-hint"})
        values = edit.attributes
        scale, (tx, ty) = mapping["scale"], mapping["translate"]
        for name, native in (("x", 40.5), ("y", 30.0)):
            self.assertLessEqual(abs(scale * float(values[name])
                                     + (tx if name == "x" else ty) - native), 1e-6)
        self.assertLessEqual(abs(scale * (float(values["x"]) + float(values["width"])) + tx
                                 - 260.5), 1e-6)
        self.assertLessEqual(abs(scale * float(values["rx"]) - 20.0), 1e-6)
        self.assertEqual(values["rx"], values["ry"])
        for name in ("x", "y", "width", "height", "rx"):
            self.assertRegex(values[name], r"^-?\d+(\.\d{1,6})?$")
        self.assertEqual(values[stage.TOLERANCE_CLAIM_ATTRIBUTE], "0.500")
        self.assertEqual(values[stage.DEVIATION_CLAIM_ATTRIBUTE], "0.072")
        identity = stage.emit_rect(node, "rect", {"x0": 3, "y0": 4.5, "x1": 13, "y1": 9.25,
                                                  "r": 0}, {"scale": 1.0, "translate": [0, 0]},
                                   {"tau": 0.5, "max_dev": 0.0})
        self.assertEqual({name: identity.attributes[name] for name in
                          ("x", "y", "width", "height")},
                         {"x": "3", "y": "4.5", "width": "10", "height": "4.75"})
        self.assertNotIn("rx", identity.attributes)


class GeneratorStageCaseTests(unittest.TestCase):
    """Circle class, seams, emission, hints and the claim consumers."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="c1-cases-")
        cls.root = Path(cls.temp.name)
        scene = Scene(128, 128, [rect_shape(16, 16, 56, 52, ident="o1"),
                                 rect_shape(72, 72, 112, 112, 8, "#bd583a", ident="o2")])
        traced = scene.traced()
        data = re.search(r'<path id="o1" d="([^"]*)"/>', traced).group(1)
        traced = traced.replace(
            f'<path id="o1" d="{data}"/>',
            '<path id="o1" class="tile" data-avc-curve-refit="geometry-budgeted" '
            'data-avc-anchors-before="30" data-avc-designer-anchors="12" '
            f'd="{data}" data-tail="z"/>')
        cls.emission = StageRun(cls.root / "emission", scene.source(),
                                traced.replace('<path id="o2" ', '<path '))
        spikes = {}
        for start in (36, 56, 76):
            spikes.update({start + k: 1.0 for k in range(3)})
            spikes.update({start + 3 + k: -1.0 for k in range(3)})
        cls.hint = StageRun.of(cls.root / "hint", Scene(128, 128, [polygon_shape(
            [spiky_rect_outline(24, 34, 104, 94, spikes)], "#2a6f97")]))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_scene(self, name, scene, **options):
        return StageRun.of(self.root / name, scene, **options)

    def test_circle_class_is_deferred_without_a_hint(self):
        run = self.run_scene("circle", Scene(128, 128, [rect_shape(30, 30, 90, 90, 30)]))
        self.assertEqual(run.report["eligible"], {stage.SKIP_CIRCLE_CLASS: 1})
        self.assertTrue(run.unchanged("o1"))
        self.assertEqual(run.report["hints"], [])
        self.assertIsNone(run.node("o1").get(stage.HINT_CLAIM_ATTRIBUTE))
        rows = [row for row in run.report["candidates"]
                if row["status"] == stage.SKIP_CIRCLE_CLASS]
        self.assertEqual([row["kind"] for row in rows], ["stadium"])
        self.assertIs(rows[0]["circle_class"], True)

    def test_an_undecidable_circle_gets_no_hint(self):
        """PLAN: no hint for the circle class, undecidable ones included.
        The circle's top part lies on an earlier bar, so its circle-class
        stadium lacks paper evidence; its ratio is within the hint cap."""
        run = self.run_scene("circle-on-bar", Scene(128, 128, [
            rect_shape(20, 20, 108, 50, 0, "#e07a1f", ident="bar"),
            rect_shape(34, 34, 94, 94, 30, "#2a6f97", ident="o1")]))
        self.assertTrue(run.unchanged("o1"))
        self.assertIsNone(run.node("o1").get(stage.HINT_CLAIM_ATTRIBUTE))
        self.assertEqual(run.rows("hints", "o1"), [])
        rows = run.rows("undecidable", "o1")
        self.assertEqual([(row["kind"], row["reason"], row["hint"]) for row in rows],
                         [("stadium", stage.REASON_INSUFFICIENT_EDGE_EVIDENCE, None)])
        self.assertLessEqual(rows[0]["ratio"], stage.HINT_MAXIMUM_RATIO)
        stadium = next(row for row in run.rows("candidates", "o1") if row["kind"] == "stadium")
        self.assertIs(stadium["circle_class"], True)

    def test_hints_stop_at_the_ratio_cap(self):
        """HINT_MAXIMUM_RATIO: a bowed rect whose bottom side lies on a bar is
        undecidable; a 1.0 px bow stays under the cap and gets the hint, a
        1.2 px bow is above it and gets none."""
        for bow, hint in ((1.0, "rect"), (1.2, None)):
            with self.subTest(bow=bow):
                run = self.run_scene(f"bow-{bow}", Scene(128, 128, [
                    rect_shape(34, 94, 104, 108, 0, "#e07a1f", ident="bar"),
                    polygon_shape([bowed_rect_outline(24, 34, 104, 94, bow)], "#2a6f97",
                                  "o1")]))
                self.assertTrue(run.unchanged("o1"))
                rows = run.rows("undecidable", "o1")
                self.assertEqual([(row["kind"], row["hint"]) for row in rows], [("rect", hint)])
                self.assertEqual(run.node("o1").get(stage.HINT_CLAIM_ATTRIBUTE), hint)
                self.assertEqual([row["kind"] for row in run.rows("hints", "o1")],
                                 [hint] if hint else [])
                if hint:
                    self.assertLessEqual(rows[0]["ratio"], stage.HINT_MAXIMUM_RATIO)
                else:
                    self.assertGreater(rows[0]["ratio"], stage.HINT_MAXIMUM_RATIO)

    def test_a_kept_drawn_candidate_withholds_the_hint(self):
        """An element with a kept-drawn candidate gets no hint, even beside
        an undecidable candidate within the hint ratio."""
        node = ET.Element("path", {"id": "o1", "d": SQUARE})
        evidence = {"f_valid": 1.0, "w": 0.29, "sigma": 0.0, "max_dev": 0.9, "A3": 0.8}
        assessment = {"selected": None, "candidates": [
            {"kind": "rect", "status": "decided", "evidence": evidence, "circle_class": False,
             "decision": {"verdict": stage.VERDICT_KEEP_DRAWN, "tau": 0.5, "ratio": 1.8,
                          "reason": stage.REASON_SYSTEMATIC_DEVIATION}},
            {"kind": "round_rect", "status": "decided", "circle_class": False,
             "evidence": dict(evidence, max_dev=0.55, A3=0.35),
             "decision": {"verdict": stage.VERDICT_UNDECIDABLE, "tau": 0.5, "ratio": 1.1,
                          "reason": stage.REASON_DEVIATION_NOT_SYSTEMATIC}}]}
        proposal = stage.Proposal()
        stage.RectFamilyGenerator()._not_accepted(proposal, 0, node, assessment)
        self.assertEqual([(row["id"], row["kinds"]) for row in proposal.kept_drawn],
                         [("o1", ["rect"])])
        self.assertEqual((proposal.undecidable, proposal.hints, proposal.sub_changes),
                         ([], [], []))

    def assert_one_seam_transaction(self, run, seam_rows):
        """L and R move in one transaction as one seam-class sub-change, and
        their shared side lands on one integer coordinate with no new alpha
        hole.  Returns that coordinate."""
        left, right = run.committed("L"), run.committed("R")
        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        self.assertEqual(left["transaction"], right["transaction"])
        transaction = run.transaction("L")
        self.assertEqual(sorted(member["id"] for member in transaction["members"]), ["L", "R"])
        self.assertEqual([row["kind"] for row in transaction["sub_changes"]],
                         [stage.SEAM_CLASS_KIND])
        record = transaction["sub_changes"][0]["record"]
        self.assertEqual(record["seam_partners"], {"2": {"4": ["x1"]}, "4": {"2": ["x0"]}})
        grids = {member["id"]: member["grids"] for member in record["members"]}
        self.assertEqual((grids["L"]["x1"], grids["R"]["x0"]),
                         (stage.SEAM_GRID_PX, stage.SEAM_GRID_PX))
        shared = run.native_rect("L")["x1"]
        self.assertEqual(run.native_rect("R")["x0"], shared)
        self.assertEqual(shared, round(shared))
        # The traced seam leaks at alpha 224; the shared edge closes it.
        self.assertTrue(all(row["holes_after"] <= row["holes_before"]
                            for row in transaction["attempts"][-1]["screen"]["holes"]))
        before = render_rgba(run.before, 128, 128)[..., 3]
        after = render_rgba(run.after, 128, 128)[..., 3]
        self.assertFalse(((before == 255) & (after < 255)).any())
        self.assertTrue((after[seam_rows, 60:68] == 255).all())
        return shared

    def test_full_height_pairs_stop_at_the_prefilter(self):
        """Prefilter cases, not seam cases.  A partner covering the whole
        shared side leaves no paper evidence on it, so with the shipped
        policy each fit stops short of the seam, farther than
        PREFILTER_TRACED_DISTANCE_PX from the trace, and no seam rule runs.
        At x = 40.5 the ink-ink model stops there too."""
        scenes = [(40.5, policy) for policy in stage.INK_INK_POLICIES]
        scenes.append((64, stage.INK_INK_BINS))
        for seam, policy in scenes:
            pair = [rect_shape(18, 26, seam, 102, 0, "#23695a", ident="L"),
                    rect_shape(seam, 26, 110, 102, 0, "#d39533", ident="R")]
            with self.subTest(seam=seam, ink_ink=policy), \
                    mock.patch.object(stage, "INK_INK_BINS", policy):
                run = self.run_scene(f"prefilter-{seam}-{policy}", Scene(128, 128, pair))
                for ident in ("L", "R"):
                    self.assertTrue(run.unchanged(ident))
                    rows = run.rows("candidates", ident)
                    self.assertEqual({row["status"] for row in rows},
                                     {"prefiltered", "unavailable"})
                    rect = next(row for row in rows if row["kind"] == "rect")
                    self.assertEqual((rect["status"], rect["reason"]),
                                     ("prefiltered", stage.REASON_PREFILTER))
                    self.assertEqual(run.rows("undecidable", ident), [])
                self.assertEqual(run.report["transactions"], [])
                self.assertEqual(run.report["committed"], [])

    def test_a_half_pixel_seam_moves_neither_element(self):
        """PLAN 2.5 seams with the shipped policy.  Each partner keeps paper
        evidence on part of the shared side, so both rects are accepted
        alone; their seam x = 40.5 is not on the integer grid, so neither
        moves."""
        pair = [rect_shape(18, 26, 40.5, 102, 0, "#23695a", ident="L"),
                rect_shape(40.5, 80, 110, 120, 0, "#d39533", ident="R")]
        run = self.run_scene("seam-half", Scene(128, 128, pair))
        for ident, partner in (("L", "R"), ("R", "L")):
            self.assertTrue(run.unchanged(ident))
            self.assertEqual([row["kind"] for row in run.rows("candidates", ident)
                              if row["status"] == "accepted"], ["rect"])
            rows = run.rows("undecidable", ident)
            self.assertEqual([(row["reason"], row["hint"]) for row in rows],
                             [(stage.REASON_SEAM_GRID, None)])
            self.assertEqual([item["id"] for item in rows[0]["seam_partners"]], [partner])
        self.assertEqual(run.report["transactions"], [])
        self.assertEqual(run.report["committed"], [])

    def test_a_seam_class_commits_together_on_one_integer_coordinate(self):
        """The same partial contact on x = 64, shipped policy."""
        pair = [rect_shape(18, 26, 64, 102, 0, "#23695a", ident="L"),
                rect_shape(64, 80, 110, 120, 0, "#d39533", ident="R")]
        run = self.run_scene("seam-int", Scene(128, 128, pair))
        self.assertEqual(self.assert_one_seam_transaction(run, slice(80, 102)), 64.0)

    def test_partners_on_two_integer_coordinates_stay(self):
        """With the policy flag off (U2) a 0.6 px gap snaps to x1 = 64 and
        x0 = 65: each seam side is on the integer grid, but the partners do
        not share one coordinate, so neither moves."""
        pair = [rect_shape(18, 26, 64.2, 102, 0, "#23695a", ident="L"),
                rect_shape(64.8, 80, 110, 120, 0, "#d39533", ident="R")]
        with mock.patch.object(stage, "PROTECT_SUBTAU_SYSTEMATIC", False):
            run = self.run_scene("seam-gap", Scene(128, 128, pair))
        for ident in ("L", "R"):
            self.assertTrue(run.unchanged(ident))
            self.assertEqual([row["reason"] for row in run.rows("undecidable", ident)],
                             [stage.REASON_SEAM_SHARED])
        self.assertEqual(run.report["transactions"], [])

    def test_a_full_height_seam_commits_under_the_ink_ink_model(self):
        """INK_INK_BINS = "model" (not shipped) models the shared band, so
        the full-height pair, a prefilter case under the shipped policy,
        reaches the seam rules."""
        pair = [rect_shape(18, 26, 64, 102, 0, "#23695a", ident="L"),
                rect_shape(64, 26, 110, 102, 0, "#d39533", ident="R")]
        with mock.patch.object(stage, "INK_INK_BINS", "model"):
            run = self.run_scene("seam-int-model", Scene(128, 128, pair))
        self.assertEqual(self.assert_one_seam_transaction(run, slice(30, 98)), 64.0)

    def test_a_partner_that_stays_drawn_keeps_the_element(self):
        scene = Scene(128, 128, [rect_shape(18, 26, 64, 102, 0, "#23695a", ident="L"),
                                 polygon_shape([bowed_rect_outline(64, 26, 110, 102, 1.2)],
                                               "#d39533", "W")])
        with mock.patch.object(stage, "INK_INK_BINS", "model"):
            run = self.run_scene("seam-partner", scene)
        self.assertTrue(run.unchanged("L"))
        self.assertTrue(run.unchanged("W"))
        rows = run.rows("undecidable", "L")
        self.assertEqual([row["reason"] for row in rows], [stage.REASON_SEAM_PARTNER])
        self.assertEqual(rows[0]["seam_partners"], [{"element_index": 4, "id": "W"}])
        self.assertEqual([row["reason"] for row in run.rows("kept_drawn", "W")],
                         [stage.REASON_SYSTEMATIC_DEVIATION])

    def test_emission_keeps_identity_attributes_and_order(self):
        run = self.emission
        self.assertEqual(run.report["status"], "committed")
        before = list(ET.fromstring(run.before).iter())
        after = list(ET.fromstring(run.after).iter())
        self.assertEqual(len(before), len(after))
        generated = None
        for old, new in zip(before, after):
            if _local_name(old) != _local_name(new):
                self.assertEqual((_local_name(old), _local_name(new)), ("path", "rect"))
            if old.get("id") is None and new.get("id") is not None:
                generated = new.get("id")
            else:
                self.assertEqual(old.get("id"), new.get("id"))
        self.assertRegex(generated, r"^avc-regular-round-rect-2-[0-9a-f]{12}$")
        tile = run.node("o1")
        self.assertEqual(_local_name(tile), "rect")
        geometry = set(stage.GEOMETRY_ATTRIBUTES["rect"])
        self.assertEqual([name for name in tile.attrib if name not in geometry
                          and not name.startswith(stage.REGULAR_CLAIM_PREFIX)],
                         ["id", "class", "data-tail"])
        self.assertEqual(tile.get("class"), "tile")
        self.assertEqual(tile.get("data-tail"), "z")
        for node in (tile, run.node(generated)):
            self.assertFalse(set(node.attrib) & set(REFIT_CONTRACT_ALIASES))
            self.assertIsNone(node.get("d"))
            self.assertEqual({name for name in node.attrib
                              if name.startswith(stage.REGULAR_CLAIM_PREFIX)},
                             {stage.SHAPE_CLAIM_ATTRIBUTE, stage.TOLERANCE_CLAIM_ATTRIBUTE,
                              stage.DEVIATION_CLAIM_ATTRIBUTE, stage.SCHEMA_CLAIM_ATTRIBUTE})
            self.assertRegex(node.get(stage.TOLERANCE_CLAIM_ATTRIBUTE), r"^\d\.\d{3}$")
        self.assertEqual(run.native_rect("o1"),
                         {"x0": 16.0, "y0": 16.0, "x1": 56.0, "y1": 52.0, "r": 0.0})
        self.assertEqual(run.native_rect(generated),
                         {"x0": 72.0, "y0": 72.0, "x1": 112.0, "y1": 112.0, "r": 8.0})
        committed = {row["id"]: row for row in run.report["committed"]}
        self.assertEqual(set(committed), {"o1", generated})
        from designer_quality import regular_shape_geometry_identity
        self.assertEqual(committed["o1"]["geometry_sha256"],
                         regular_shape_geometry_identity(tile)["geometry_sha256"])
        self.assertEqual((committed["o1"]["tag_before"], committed["o1"]["tag_after"]),
                         ("path", "rect"))

    def test_handoff_reasons_follow_the_claims(self):
        from designer_handoff import build_handoff_manifest

        def reasons(run):
            manifest = build_handoff_manifest(run.svg)
            return {member: unit["reasons"] for unit in manifest["objects"]
                    for member in unit["member_ids"]}

        emitted = reasons(self.emission)
        tau = self.emission.node("o1").get(stage.TOLERANCE_CLAIM_ATTRIBUTE)
        self.assertIn(f"已依原圖證據規整為矩形（容差 {tau} 原圖像素）", emitted["o1"])
        generated = next(row["id"] for row in self.emission.report["committed"]
                         if row["id"] != "o1")
        self.assertTrue(any(text.startswith("已依原圖證據規整為圓角矩形（容差 ")
                            for text in emitted[generated]))
        hinted = reasons(self.hint)
        self.assertIn(stage.HINT_TEXTS["rect"], hinted["o1"])
        self.assertEqual(sum(text == stage.HINT_TEXTS["rect"] for text in hinted["o1"]), 1)
        unchanged = StageRun.of(self.root / "plain", Scene(128, 128, [polygon_shape(
            [superellipse(64, 64, 44)], "#7b2cbf")]))
        plain = reasons(unchanged)["o1"]
        self.assertFalse([text for text in plain if "原圖證據" in text])

    def test_claim_strip_of_local_refine_and_auto_prepare(self):
        import auto_prepare
        import designer_quality
        import local_refine

        claims = {
            stage.SHAPE_CLAIM_ATTRIBUTE: "rect", stage.EDITS_CLAIM_ATTRIBUTE: "lines:3",
            stage.TOLERANCE_CLAIM_ATTRIBUTE: "0.500",
            stage.DEVIATION_CLAIM_ATTRIBUTE: "0.100",
            stage.HINT_CLAIM_ATTRIBUTE: "rect", stage.VERDICT_CLAIM_ATTRIBUTE: "undecidable",
            stage.SCHEMA_CLAIM_ATTRIBUTE: stage.CLAIM_SCHEMA,
            "data-avc-curve-refit": "geometry-budgeted", "fill": "#123456"}
        kept = {"id", "fill", stage.HINT_CLAIM_ATTRIBUTE, stage.VERDICT_CLAIM_ATTRIBUTE,
                stage.SCHEMA_CLAIM_ATTRIBUTE}
        element = ET.Element("path", {"id": "p", **claims})
        local_refine._strip_geometry_claims(element)
        self.assertEqual(set(element.attrib), kept)
        root = ET.Element("svg")
        root.append(ET.Element("path", {"id": "p", **claims}))
        root.append(ET.Element("path", {"id": "q", **claims}))
        auto_prepare._invalidate_metadata(root, {"p"}, "0" * 64, 0.25)
        self.assertEqual(set(root[0].attrib) - {"data-local-refine-status",
                                                "data-local-refine-error-budget-percent"},
                         kept)
        self.assertEqual(root[1].attrib, {"id": "q", **claims})
        self.assertTrue(set(stage.GEOMETRY_CLAIMS) <= local_refine.GEOMETRY_CLAIMS)
        self.assertEqual(auto_prepare.REGULAR_GEOMETRY_CLAIMS, frozenset(stage.GEOMETRY_CLAIMS))
        self.assertEqual(designer_quality._REGULAR_GEOMETRY_CLAIMS, stage.GEOMETRY_CLAIMS)

    def test_designer_quality_gate_checks_every_claim(self):
        from designer_quality import audit_designer_quality

        run = self.emission

        def audit(svg_bytes, report=run.report, name="audit.svg"):
            path = self.root / name
            path.write_bytes(svg_bytes)
            proposal = {"editability_enhancements": {"stages": {
                "shape_regularization": report}}}
            return audit_designer_quality(path, proposal_metadata=proposal)

        result = audit(run.after)
        gate = result["shape_regularity_gate"]
        self.assertEqual(gate["status"], "passed", gate)
        self.assertEqual((gate["geometry_claim_elements"], gate["committed_records"]), (2, 2))
        hinted = self.hint
        hint_gate = audit(hinted.after, hinted.report, "hint.svg")["shape_regularity_gate"]
        self.assertEqual(hint_gate["status"], "passed", hint_gate)
        self.assertEqual(hint_gate["source_evidence_claim_elements"], 1)
        text = run.after.decode("utf-8")
        moved = re.sub(r'(<rect id="o1"[^>]*? x=")16(")', r"\g<1>17\2", text, count=1)
        self.assertNotEqual(moved, text)
        tampered = audit(moved.encode("utf-8"))
        self.assertEqual(tampered["shape_regularity_gate"]["status"], "manual_review")
        self.assertIn("committed_geometry_mismatch",
                      tampered["shape_regularity_gate"]["reasons"])
        self.assertNotEqual(tampered["designer_readiness_status"], "designer_ready")
        orphan = dict(run.report, committed=[row for row in run.report["committed"]
                                             if row["id"] != "o1"])
        self.assertIn("geometry_claim_without_committed_record",
                      audit(run.after, orphan)["shape_regularity_gate"]["reasons"])
        stale_hint = text.replace('<rect id="o1" ', '<rect id="o1" data-avc-regular-hint="rect" ', 1)
        self.assertIn("hint_without_report_entry",
                      audit(stale_hint.encode("utf-8"))["shape_regularity_gate"]["reasons"])
        # The digest covers width, height, rx and ry; the claim values must
        # match the record; a hint needs a hint row the stage wrote.
        generated = next(row["id"] for row in run.report["committed"] if row["id"] != "o1")
        tag = re.search(r'<rect [^>]*?id="%s"[^>]*>' % re.escape(generated), text).group(0)
        self.assertIn(' rx="8"', tag)
        self.assertIn(' ry="8"', tag)
        rounder = tag.replace(' rx="8"', ' rx="9"').replace(' ry="8"', ' ry="9"')
        tolerance = re.escape(stage.TOLERANCE_CLAIM_ATTRIBUTE)
        tamperings = {
            "width": (re.sub(r'(<rect id="o1"[^>]*? width=")40(")', r"\g<1>41\2", text,
                             count=1), "committed_geometry_mismatch"),
            "radius": (text.replace(tag, rounder, 1), "committed_geometry_mismatch"),
            "tolerance": (re.sub(r'(<rect id="o1"[^>]*? %s=")[^"]*(")' % tolerance,
                                 r"\g<1>0.999\2", text, count=1), "committed_claims_mismatch")}
        for label, (tampered_text, reason) in tamperings.items():
            with self.subTest(tampered=label):
                self.assertNotEqual(tampered_text, text)
                gate = audit(tampered_text.encode("utf-8"),
                             name=f"{label}.svg")["shape_regularity_gate"]
                self.assertEqual((gate["status"], gate["reasons"]), ("manual_review", [reason]))
        unwritten = dict(hinted.report, hints=[dict(row, written=False)
                                               for row in hinted.report["hints"]])
        gate = audit(hinted.after, unwritten, "unwritten.svg")["shape_regularity_gate"]
        self.assertEqual((gate["status"], gate["reasons"]),
                         ("manual_review", ["hint_without_report_entry"]))
        path = self.root / "plain.svg"
        path.write_bytes(run.after)
        for proposal in (None, {"editability_enhancements": {"stages": {}}}):
            with self.subTest(proposal=proposal):
                self.assertNotIn("shape_regularity_gate",
                                 audit_designer_quality(path, proposal_metadata=proposal))
        # A stage that wrote nothing adds no key (the conservative level's
        # report, PLAN T0.5); a committed record whose element lost every
        # claim still runs the gate.
        unclaimed = re.sub(r' data-avc-regular-[a-z-]+="[^"]*"', "", text).encode("utf-8")
        self.assertNotIn(b"data-avc-regular-", unclaimed)
        self.assertNotIn("shape_regularity_gate",
                         audit(unclaimed, dict(run.report, committed=[]), "empty.svg"))
        lost = audit(unclaimed, run.report, "lost.svg")["shape_regularity_gate"]
        self.assertEqual(lost["status"], "manual_review")
        self.assertIn("committed_record_without_claimed_element", lost["reasons"])


if __name__ == "__main__":
    unittest.main()
