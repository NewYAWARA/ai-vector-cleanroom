"""Deterministic design fixtures and structural benchmark evidence.

Generate references with the product's real resvg renderer. Conversion is a
separate explicit step so fixture generation never runs an older converter.
These synthetic cases measure known design structure, not human editing time.
Suites: standard and adversarial (single-concept references), composite
(multi-object designs plus degraded copies of the 384 px raster) and
counterexamples (drawn shapes a regulariser must keep). Every case records
per-object metadata, designer tasks and declared symmetry.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import copy
import csv
import functools
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import PIL
import PIL.features
from PIL import Image, ImageDraw, ImageFilter

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from svg_renderer import render_svg_reference, renderer_info

NS = "http://www.w3.org/2000/svg"
DRAWABLE = {"path", "circle", "ellipse", "rect", "line", "polyline", "polygon"}
SVG_HEAD = f'<svg xmlns="{NS}" width="256" height="256" viewBox="0 0 256 256">'
CANVAS_UNITS = 256
REGULAR_KINDS = ("circle", "ellipse", "rect", "round_rect")
TASK_KINDS = ("recolor", "edit_radius", "move", "delete")
# Degraded copies of the 384 px raster (composite suite only).
DEGRADED_BASE_WIDTH, UPSCALE_SOURCE_WIDTH = 384, 128
DEGRADED_VARIANTS = ("jpeg75", "blur", "offwhite", "upscaled")
OFFWHITE_BACKGROUND = "#f6f3ec"
DEGRADATION_STEPS = {
    "jpeg75": "clean render, Pillow JPEG quality 75, decoded and saved as RGB PNG",
    "blur": "clean render, Pillow GaussianBlur radius 0.6 px",
    "offwhite": f"rendered with background {OFFWHITE_BACKGROUND} instead of white",
    "upscaled": f"clean render at {UPSCALE_SOURCE_WIDTH} px, Pillow BICUBIC resize to {DEGRADED_BASE_WIDTH} px"}
# A forbidden replacement is visible when the outline moves at least this far.
DISTINGUISHABLE_PX = 1.5
# merged_paint is judged by colour, not outline: CIE76 just-noticeable difference.
PAINT_JND_DELTA_E76 = 2.3
# Same-paint contact check: truth visible masks at this width; gaps up to this many px (1 unit) touch.
CONTACT_WIDTH, CONTACT_GAP_PX = 512, 2


def _case(identifier, label, bodies, *, defs="", holes=0, properties=(), ambiguity="none",
          tasks=(), symmetry=None, objects=None, extra=None):
    wrapped = []
    for index, body in enumerate(bodies, 1):
        wrapped.append(f'<g id="object-{index:02d}">{body}</g>')
    case = {"id": identifier, "label": label, "svg": SVG_HEAD + defs + "".join(wrapped) + "</svg>",
            "expected_objects": len(bodies), "expected_holes": holes,
            "required_properties": list(properties), "inference_limit": ambiguity}
    case["tasks"] = []
    for number, (kind, index, note) in enumerate(tasks, 1):
        if kind not in TASK_KINDS or not 1 <= index <= len(bodies):
            raise ValueError(f"{identifier}: invalid task {kind} on object {index}")
        case["tasks"].append({"id": f"t{number}", "kind": kind, "object": f"object-{index:02d}", "note": note})
    case["symmetry"] = symmetry
    named = {f"object-{index:02d}" for index in range(1, len(bodies) + 1)}
    if symmetry and not {name for pair in symmetry["pairs"] for name in pair} | set(symmetry["self"]) <= named:
        raise ValueError(f"{identifier}: symmetry names unknown objects")
    case.update(extra or {})
    case["objects"] = object_metadata(case["svg"], objects, symmetry)
    return case


def _mirror(pairs=(), self_objects=(), *, intended=True, x=128.0):
    """Vertical mirror axis; intended=False marks symmetry that must not be enforced."""
    return {"axis": "vertical", "x": float(x),
            "pairs": [[f"object-{a:02d}", f"object-{b:02d}"] for a, b in pairs],
            "self": [f"object-{n:02d}" for n in self_objects], "intended": intended}


def _level_rect_paths(*numbers):
    """Overrides for exact axis-aligned rectangles written as paths: a regulariser should output rects."""
    return {number: {"regular_target": "rect"} for number in numbers}


def _num(value):
    text = f"{round(float(value), 3):.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _points_attr(points):
    return " ".join(f"{_num(x)},{_num(y)}" for x, y in points)


def _closed_catmull_rom(points):
    """Closed uniform Catmull-Rom spline through the points as cubic Beziers."""
    points = [np.asarray(point, dtype=float) for point in points]
    count = len(points)
    parts = [f"M{_num(points[0][0])} {_num(points[0][1])}"]
    for index in range(count):
        p0, p1, p2, p3 = points[index - 1], points[index], points[(index + 1) % count], points[(index + 2) % count]
        c1, c2 = p1 + (p2 - p0) / 6, p2 - (p3 - p1) / 6
        parts.append(f"C{_num(c1[0])} {_num(c1[1])} {_num(c2[0])} {_num(c2[1])} {_num(p2[0])} {_num(p2[1])}")
    return " ".join(parts) + " Z"


def _rotate_point(x, y, degrees, cx=128.0, cy=128.0):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return cx + c * (x - cx) - s * (y - cy), cy + s * (x - cx) + c * (y - cy)


def fixture_cases():
    """Fourteen deliberately small, independently inspectable reference designs."""
    return [
        _case("01_circle", "Circle", ['<circle cx="128" cy="128" r="78" fill="#14624d"/>'],
              properties=["one native circle", "one independently selectable object"],
              tasks=[("edit_radius", 1, "Change the circle radius.")]),
        _case("02_ellipse", "Rotated ellipse", ['<ellipse cx="128" cy="128" rx="88" ry="48" transform="rotate(-25 128 128)" fill="#286e9b"/>'],
              properties=["one editable ellipse", "rotation preserved"],
              tasks=[("edit_radius", 1, "Change the ellipse radii.")]),
        _case("03_round_rect", "Rounded rectangle", ['<rect x="40" y="62" width="176" height="132" rx="24" fill="#bd583a"/>'],
              properties=["four consistent corner radii", "one shape"],
              tasks=[("edit_radius", 1, "Change the radius of all four corners.")]),
        _case("04_sharp_corners", "Sharp concave corners", ['<path d="M128 28 L152 94 L224 96 L167 140 L188 214 L128 171 L68 214 L89 140 L32 96 L104 94 Z" fill="#c29220"/>'],
              properties=["ten sharp corners", "concave notches remain open"],
              tasks=[("recolor", 1, "Recolour the star.")], symmetry=_mirror(self_objects=[1])),
        _case("05_compound_holes", "Compound three holes", ['<path fill="#24604c" fill-rule="evenodd" d="M34 38 H222 V218 H34 Z M64 69 H110 V112 H64 Z M145 143 H192 V188 H145 Z M176 80 A7 7 0 1 0 162 80 A7 7 0 1 0 176 80 Z"/>'],
              holes=3, properties=["three holes", "one compound editable object", "small round hole must not replace exterior"],
              ambiguity="White-composited input cannot uniquely distinguish transparent holes from white paint; both visual and alpha topology are measured.",
              tasks=[("recolor", 1, "Recolour the plate; the three holes stay open.")]),
        _case("06_thin_lines", "Thin strokes", [
            '<path d="M36 64 H220" fill="none" stroke="#26394c" stroke-width="2" stroke-linecap="round"/>',
            '<path d="M36 126 H220" fill="none" stroke="#26394c" stroke-width="4" stroke-linecap="round"/>',
            '<path d="M36 188 H220" fill="none" stroke="#26394c" stroke-width="6" stroke-linecap="round"/>'],
              properties=["three independent strokes", "2 4 6 unit widths", "rounded caps"],
              tasks=[("delete", 2, "Delete the middle line.")]),
        _case("07_uniform_stroke", "Uniform curved stroke", ['<path d="M36 168 C70 32 174 36 220 150" fill="none" stroke="#286e9b" stroke-width="16" stroke-linecap="round"/>'],
              properties=["one editable centreline", "uniform width", "two endpoint anchors"],
              tasks=[("recolor", 1, "Recolour the stroke.")]),
        _case("08_variable_width", "Variable width silhouette", ['<path d="M32 171 C82 109 143 78 221 58 C171 106 110 170 32 171 Z" fill="#713f80"/>'],
              properties=["taper preserved", "filled shape remains editable"],
              ambiguity="Raster silhouette does not identify a unique original brush or centreline.",
              tasks=[("recolor", 1, "Recolour the tapered shape.")]),
        _case("09_linear_gradient", "Linear gradient", ['<rect x="36" y="56" width="184" height="144" rx="18" fill="url(#linear)"/>'],
              defs='<defs><linearGradient id="linear" x1="36" y1="0" x2="220" y2="0" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#176258"/><stop offset="1" stop-color="#e3b340"/></linearGradient></defs>',
              properties=["one native linear gradient", "two stops", "no palette-band fragments"],
              tasks=[("edit_radius", 1, "Change the card corner radius.")]),
        _case("10_radial_gradient", "Radial gradient", ['<circle cx="128" cy="128" r="86" fill="url(#radial)"/>'],
              defs='<defs><radialGradient id="radial" cx="0.42" cy="0.38" r="0.64"><stop offset="0" stop-color="#f2d27a"/><stop offset="1" stop-color="#b43f32"/></radialGradient></defs>',
              properties=["one native radial gradient", "one circle", "off-centre colour field"],
              tasks=[("edit_radius", 1, "Change the circle radius.")]),
        _case("11_touching_colours", "Touching colours", [
            '<path d="M36 52 H128 V204 H36 Z" fill="#23695a"/>',
            '<path d="M128 52 H220 V204 H128 Z" fill="#d39533"/>'],
              properties=["two independent colour objects", "shared edge has no gap", "recolour either side"],
              tasks=[("recolor", 1, "Recolour the left half only.")], objects=_level_rect_paths(1, 2)),
        _case("12_occlusion", "Occlusion", [
            '<circle cx="105" cy="126" r="75" fill="#397d9d"/>',
            '<rect x="114" y="78" width="109" height="129" rx="14" fill="#ba533b"/>'],
              properties=["two selectable objects", "correct stacking"],
              ambiguity="The hidden full circle cannot be uniquely inferred from the raster; visible geometry is the automatic target.",
              tasks=[("move", 2, "Move the rectangle; the hidden part of the circle is revealed."),
                     ("edit_radius", 1, "Change the circle radius.")]),
        _case("13_intentional_details", "Intentional tiny details", [
            '<path d="M39 85 H195 V144 C195 187 156 209 117 209 C78 209 39 187 39 144 Z" fill="#2e6850"/>',
            '<circle cx="69" cy="48" r="3" fill="#2e6850"/>',
            '<circle cx="116" cy="44" r="5" fill="#2e6850"/>',
            '<path d="M165 32 V57" stroke="#2e6850" stroke-width="4" stroke-linecap="round"/>'],
              properties=["four intentional objects", "3-unit radius dot survives", "short stroke survives"],
              ambiguity="Detail versus compression noise needs source context; the synthetic reference declares these marks intentional.",
              tasks=[("delete", 2, "Delete the 3-unit dot.")]),
        _case("14_symmetric_logo", "Symmetric logo", [
            '<path d="M128 33 C82 40 45 83 48 133 C51 181 89 214 128 223 L128 184 C103 174 85 151 86 126 C87 99 104 80 128 73 Z" fill="#285d76"/>',
            '<path d="M128 33 C174 40 211 83 208 133 C205 181 167 214 128 223 L128 184 C153 174 171 151 170 126 C169 99 152 80 128 73 Z" fill="#b7832f"/>'],
              holes=1, properties=["mirror geometry about x=128", "two independently recolourable halves", "central opening"],
              tasks=[("recolor", 2, "Recolour the right half only.")], symmetry=_mirror(pairs=[(1, 2)])),
    ]


def adversarial_cases():
    """Source-authoritative counterexamples absent from the original 28 rasters."""
    return [
        _case("15_mixed_caps", "Butt, round and square ends", [
            f'<path d="M36 {y} H220" fill="none" stroke="#26394c" stroke-width="12" stroke-linecap="{cap}"/>'
            for y, cap in ((60, "butt"), (128, "round"), (196, "square"))],
            properties=["three editable strokes or economical equivalent shapes", "flat ends remain flat", "rounded end stays rounded"],
            ambiguity="A square-capped line can equal a longer butt-capped line; compare visible ends, not the unknowable original cap label.",
            tasks=[("recolor", 2, "Recolour the round-capped line.")]),
        _case("16_narrow_channels", "Separate straight bars and narrow gaps", [
            f'<rect x="{x}" y="{y}" width="60" height="24" fill="#164d34"/>'
            for x, gap in ((22, 2), (98, 4), (174, 8)) for y in (90, 114 + gap)],
            properties=["six separate bars", "three open paper channels", "no invented gradient", "square corners"],
            tasks=[("recolor", 3, "Recolour one bar of the middle pair.")]),
        _case("17_true_micro_holes", "Intentional small holes", [
            '<path fill="#24604c" fill-rule="evenodd" d="M32 40 H224 V216 H32 Z '
            'M67 93 A2 2 0 1 0 63 93 A2 2 0 1 0 67 93 Z '
            'M132 128 A4 4 0 1 0 124 128 A4 4 0 1 0 132 128 Z '
            'M200 168 A8 8 0 1 0 184 168 A8 8 0 1 0 200 168 Z"/>'],
            holes=3, properties=["all three source-visible holes survive", "small holes cannot be discarded as noise by size alone"],
            ambiguity="The opaque raster does not distinguish white paint from transparency; preserve the visible holes either way.",
            tasks=[("recolor", 1, "Recolour the plate; the small holes stay open.")]),
        _case("18_subtle_gradient", "Real low contrast colour ramp", [
            '<rect x="40" y="56" width="176" height="144" fill="url(#subtle)"/>'],
            defs='<defs><linearGradient id="subtle" x1="40" y1="0" x2="216" y2="0" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#527a64"/><stop offset="1" stop-color="#638871"/></linearGradient></defs>',
            properties=["genuine continuous ramp is not flattened into one colour", "no palette-band fragments"]),
    ]


def _wordmark(paint):
    """Six thin letter-like glyphs: H (stems and bar) and N (stems and a diagonal), no enclosed holes."""
    strokes = []
    for index in range(6):
        x = 41.5 + 29.4 * index
        strokes += [f'<rect x="{_num(x)}" y="148.6" width="2.7" height="38" fill="{paint}"/>',
                    f'<rect x="{_num(x + 14.6)}" y="148.6" width="2.7" height="38" fill="{paint}"/>']
        if index % 2:
            strokes.append(f'<rect x="{_num(x + 0.05)}" y="148.6" width="2.6" height="40.7" fill="{paint}" '
                           f'transform="rotate(-21 {_num(x + 1.35)} 148.6)"/>')
        else:
            strokes.append(f'<rect x="{_num(x)}" y="{_num(165.2 + 0.31 * index)}" width="17.3" height="2.5" '
                           f'fill="{paint}"/>')
    return "".join(strokes)


def composite_cases():
    """Eleven multi-object designs: badges, icons, occlusion, rotation and shared paints."""
    rays = "".join(
        f'<path d="M{_num(128 + 60 * math.cos(a))} {_num(128 + 60 * math.sin(a))} '
        f'L{_num(128 + 96 * math.cos(a))} {_num(128 + 96 * math.sin(a))}" fill="none" stroke="#e9a23b" '
        f'stroke-width="10" stroke-linecap="round"/>' for a in (math.radians(45 * k) for k in range(8)))
    star = [(128 + (24 if k % 2 == 0 else 10) * math.cos(math.radians(36 * k - 90)),
             80 + (24 if k % 2 == 0 else 10) * math.sin(math.radians(36 * k - 90))) for k in range(10)]
    punch_x, punch_y = _rotate_point(84, 92, -15)
    square = '<rect x="{}" y="{}" width="80" height="80" rx="14" fill="{}"/>'
    light_marks = "Light marks are near white; white-composited topology counts them as holes, alpha topology does not."
    # The handle (c02) and string (c09) differ in paint from the shapes they overlap: an edge between two
    # same-paint objects is not in the raster, so their visible ownership could not be measured.
    return [
        _case("c01_badge", "Badge with ring and banner", [
            '<circle cx="128" cy="128" r="100" fill="#1f5f8b"/>',
            '<circle cx="128" cy="128" r="84" fill="none" stroke="#f2c14e" stroke-width="6"/>',
            '<rect x="56" y="108" width="144" height="40" rx="10" fill="#f2c14e"/>',
            '<rect x="72" y="122" width="112" height="12" rx="6" fill="#1f5f8b"/>'],
            properties=["disc, ring, banner and bar stay four objects", "ring keeps a uniform stroke width",
                        "banner keeps four equal corner radii"],
            tasks=[("recolor", 1, "Recolour the badge disc."), ("edit_radius", 3, "Change the banner corner radius."),
                   ("delete", 4, "Delete the inner bar; the banner shows through."), ("recolor", 2, "Recolour the ring.")],
            symmetry=_mirror(self_objects=[1, 2, 3, 4])),
        _case("c02_app_icon", "App icon with magnifier", [
            '<rect x="24" y="24" width="208" height="208" rx="44" fill="#3a7d5c"/>',
            '<circle cx="112" cy="112" r="52" fill="#f4ead5"/>',
            '<circle cx="112" cy="112" r="34" fill="#3a7d5c"/>',
            '<path d="M150 150 L196 196" fill="none" stroke="#d9a441" stroke-width="18" stroke-linecap="round"/>'],
            properties=["rounded-square plate", "lens ring as two concentric circles", "round-capped handle stroke",
                        "handle cap overlaps the lens ring"],
            ambiguity="The ring under the handle cap is not in the raster; the complete ring is the designer's target.",
            tasks=[("edit_radius", 1, "Change the plate corner radius."), ("edit_radius", 2, "Change the outer lens radius."),
                   ("recolor", 4, "Recolour the handle."), ("move", 4, "Move the handle; the ring under its cap is revealed.")]),
        _case("c03_map_pin", "Map pin with shadow", [
            '<ellipse cx="128" cy="232" rx="40" ry="9" fill="#8a8f99"/>',
            '<path fill="#c8443a" fill-rule="evenodd" d="M128 28 C172 28 204 60 204 104 C204 156 128 226 128 226 '
            'C128 226 52 156 52 104 C52 60 84 28 128 28 Z M158 104 A30 30 0 1 0 98 104 A30 30 0 1 0 158 104 Z"/>'],
            holes=1, properties=["pin is one compound path with one hole", "pin tip occludes the shadow", "shadow stays an ellipse"],
            ambiguity="Only the shadow top under the pin tip is hidden; the full ellipse is the designer's target.",
            tasks=[("recolor", 2, "Recolour the pin; the hole stays open."), ("edit_radius", 1, "Change the shadow radii."),
                   ("move", 2, "Move the pin; the shadow under its tip is revealed.")],
            symmetry=_mirror(self_objects=[1, 2]), objects={2: {"regular_target": None}}),
        _case("c04_pill_label", "Pill label", [
            '<rect x="20" y="84" width="216" height="88" rx="44" fill="#2b4c7e"/>',
            '<circle cx="64" cy="128" r="22" fill="#f2a541"/>',
            '<rect x="100" y="106" width="100" height="10" fill="#f7f3e9"/>',
            '<rect x="100" y="123" width="76" height="10" fill="#f7f3e9"/>',
            '<rect x="100" y="140" width="88" height="10" fill="#f7f3e9"/>'],
            holes=3, properties=["fully rounded pill", "dot stays a circle", "three separate light text bars"],
            ambiguity=light_marks,
            tasks=[("recolor", 3, "Recolour the first text bar."), ("edit_radius", 1, "Change the pill corner radius."),
                   ("delete", 4, "Delete the middle text bar.")]),
        _case("c05_sun", "Sun with eight rays", ['<circle cx="128" cy="128" r="44" fill="#e9a23b"/>', rays],
              properties=["core stays a circle", "eight equal round-capped rays", "rays recolour together as one group"],
              tasks=[("edit_radius", 1, "Change the core radius."), ("recolor", 2, "Recolour all eight rays at once.")],
              symmetry=_mirror(self_objects=[1, 2])),
        _case("c06_shield", "Shield emblem", [
            '<path d="M128 24 L208 52 L208 120 C208 172 172 208 128 232 C84 208 48 172 48 120 L48 52 Z" fill="#2e5e4e"/>',
            '<path d="M84 112 L128 152 L172 112" fill="none" stroke="#f0e6cf" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>',
            f'<polygon points="{_points_attr(star)}" fill="#f0c75e"/>'],
            properties=["symmetric shield outline", "chevron stroke with round joins", "five-point star keeps ten sharp corners"],
            tasks=[("recolor", 3, "Recolour the star."), ("recolor", 2, "Recolour the chevron.")],
            symmetry=_mirror(self_objects=[1, 2, 3])),
        _case("c07_chat_bubble", "Chat bubble", [
            '<path d="M60 40 H196 A28 28 0 0 1 224 68 V148 A28 28 0 0 1 196 176 H104 L64 216 L72 176 H60 '
            'A28 28 0 0 1 32 148 V68 A28 28 0 0 1 60 40 Z" fill="#4a6fa5"/>',
            *[f'<circle cx="{cx}" cy="108" r="12" fill="#eef2f8"/>' for cx in (88, 128, 168)]],
            holes=3, properties=["bubble and tail stay one path", "three equal dots"], ambiguity=light_marks,
            tasks=[("recolor", 1, "Recolour the bubble."), ("edit_radius", 3, "Change the middle dot radius."),
                   ("delete", 2, "Delete the left dot.")],
            objects={1: {"regular_target": None}}),
        _case("c08_overlap", "Overlapping circles", [
            '<circle cx="96" cy="112" r="64" fill="#d1495b"/>',
            '<circle cx="160" cy="112" r="64" fill="#edae49"/>',
            '<ellipse cx="128" cy="206" rx="72" ry="22" fill="#00798c"/>'],
            properties=["upper circle occludes the lower one", "lower circle stays a full circle", "base ellipse"],
            ambiguity="The hidden part of the lower circle is not in the raster; a complete circle is the designer's target.",
            tasks=[("move", 2, "Move the upper circle; the hidden part of the lower circle is revealed."),
                   ("edit_radius", 1, "Change the lower circle radius."), ("recolor", 3, "Recolour the base ellipse.")]),
        _case("c09_tag", "Rotated tag with string", [
            '<rect x="64" y="72" width="128" height="112" rx="16" transform="rotate(-15 128 128)" fill="#6a4c93"/>',
            f'<circle cx="{_num(punch_x)}" cy="{_num(punch_y)}" r="10" fill="#f7f3e9"/>',
            f'<path d="M{_num(punch_x)} {_num(punch_y)} C80 70 60 60 40 44" fill="none" stroke="#b58a4c" stroke-width="4" stroke-linecap="round"/>'],
            holes=1, properties=["rotated rounded rectangle keeps its rotation", "punch follows the rotation",
                                 "string starts at the punch centre and crosses the tag"],
            ambiguity="The tag and punch under the string are not in the raster; complete shapes are the designer's target. "
                      + light_marks,
            tasks=[("edit_radius", 1, "Change the tag corner radius."), ("recolor", 1, "Recolour the tag."),
                   ("move", 3, "Move the string; the tag and punch under it are revealed.")]),
        _case("c10_grid", "Rounded square grid", [
            square.format(40, 40, "#264653"), square.format(136, 40, "#2a9d8f"),
            square.format(40, 136, "#2a9d8f"), square.format(136, 136, "#e9c46a")],
            properties=["four equal rounded squares", "two squares share one fill colour"],
            tasks=[("recolor", 2, "Recolour the top-right square; the same-colour bottom-left square should be "
                                  "selectable together via Select Same Fill."),
                   ("edit_radius", 1, "Change the top-left square corner radius.")]),
        _case("c11_wordmark", "Gradient emblem with a thin wordmark", [
            '<circle cx="128" cy="76" r="46" fill="url(#emblem)"/>', _wordmark("#23466e"),
            '<rect x="38.4" y="198.7" width="179.2" height="2.3" fill="#23466e"/>'],
            defs='<defs><linearGradient id="emblem" x1="84" y1="30" x2="172" y2="122" gradientUnits="userSpaceOnUse">'
                 '<stop offset="0" stop-color="#d9e8f6"/><stop offset="1" stop-color="#23466e"/></linearGradient></defs>',
            properties=["every wordmark stroke keeps the one design paint", "underline is one straight bar in that paint",
                        "emblem is a linear gradient disc"],
            ambiguity="The thin strokes use the gradient's dark end, so their antialias rims fall on the emblem's tints.",
            tasks=[("recolor", 2, "Recolour the wordmark; all its strokes share one paint."),
                   ("recolor", 3, "Recolour the underline."), ("edit_radius", 1, "Change the emblem radius.")]),
    ]


def counterexample_cases():
    """Eight shapes a regulariser must keep as drawn; distinction values are computed."""
    wobble = [(128 + r * math.cos(t), 128 + r * math.sin(t)) for t, r in
              ((t, 80 * (1 + 0.05 * math.sin(3 * t + 0.4) + 0.03 * math.sin(5 * t)))
               for t in (math.radians(30 * k) for k in range(12)))]
    squircle = [(128 + r * math.cos(a), 128 + r * math.sin(a)) for a, r in
                ((a, 88 / (abs(math.cos(a)) ** 4 + abs(math.sin(a)) ** 4) ** 0.25)
                 for a in (math.radians(7.5 * k) for k in range(48)))]
    dodecagon = [(128 + 84 * math.cos(math.radians(30 * k - 90)), 128 + 84 * math.sin(math.radians(30 * k - 90)))
                 for k in range(12)]
    # Narrow end up; 0.25 (not 0.16) keeps the best-fit ellipse >= 4 units away; box centred on 128.
    egg = [(128 + 70 * math.cos(t), 128 + 92 * 0.25 + 92 * math.sin(t) * (1 + 0.25 * math.cos(t + math.pi / 2)))
           for t in (math.radians(15 * k) for k in range(24))]

    def keep(kinds, reason, index=1, **fields):
        return {index: {"counterexample": {"must_not_become": list(kinds), "reason": reason}, **fields}}
    return [
        _case("n01_handdrawn_circle", "Hand-drawn circle", [f'<path d="{_closed_catmull_rom(wobble)}" fill="#3d5a80"/>'],
              properties=["irregular hand-drawn outline is kept", "not replaced by a circle or ellipse"],
              objects=keep(["circle", "ellipse"], "Hand-drawn wobble is the design; a fitted circle or ellipse erases it.")),
        _case("n02_squircle", "Squircle", [f'<path d="{_closed_catmull_rom(squircle)}" fill="#7b2cbf"/>'],
              properties=["superellipse curvature is kept", "not replaced by a rounded rectangle or circle"],
              ambiguity="At low resolution a squircle is close to a rounded square; distinguishability is recorded per raster.",
              objects=keep(["round_rect", "circle"], "Continuous squircle curvature differs from circular corner arcs.")),
        _case("n03_tilted_rect", "Slightly tilted rectangle",
              ['<rect x="48" y="76" width="160" height="104" transform="rotate(1.5 128 128)" fill="#588157"/>'],
              properties=["1.5 degree rotation is kept", "not snapped to an axis-aligned rectangle"],
              ambiguity="At low resolution the tilt stays within 1.5 px of an axis-aligned rectangle.",
              objects=keep(["axis_aligned_rect"], "The small tilt is intentional; snapping it level changes the design.")),
        _case("n04_asymmetric_mark", "Deliberately asymmetric mark", [
            '<path d="M128 33 C82 40 45 83 48 133 C51 181 89 214 128 223 L128 184 C103 174 85 151 86 126 C87 99 104 80 128 73 Z" fill="#285d76"/>',
            '<path d="M128 33 C184 40 221 83 218 133 C215 181 177 214 128 223 L128 184 C153 174 171 151 170 126 C169 99 152 80 128 73 Z" fill="#b7832f"/>'],
            holes=1, properties=["right outer contour bulges 10 units further", "mirror symmetry must not be enforced"],
            symmetry=_mirror(pairs=[(1, 2)], intended=False),
            objects=keep(["mirror_of_pair"], "The right half is deliberately fuller; mirroring the left half erases it.", 2)),
        _case("n05_dodecagon", "Regular dodecagon", [f'<polygon points="{_points_attr(dodecagon)}" fill="#9c6644"/>'],
              properties=["twelve straight edges and sharp vertices", "not replaced by a circle"],
              ambiguity="At low resolution the dodecagon stays within 1.5 px of its best-fit circle.",
              objects=keep(["circle"], "Twelve flat edges are the design; a circle removes them.")),
        _case("n06_mixed_radii", "Mixed corner radii", [
            '<path d="M46 60 H198 A18 18 0 0 1 216 78 V164 A32 32 0 0 1 184 196 H88 A48 48 0 0 1 40 148 V66 A6 6 0 0 1 46 60 Z" fill="#bc4749"/>'],
            properties=["corner radii 6, 18, 32 and 48 stay different", "not equalised into one rounded rectangle"],
            objects=keep(["round_rect"], "Each corner has its own radius; one shared radius changes the design.")),
        _case("n07_near_colours", "Near colours", [
            '<path d="M36 52 H128 V204 H36 Z" fill="#2f6b55"/>',
            '<path d="M128 52 H220 V204 H128 Z" fill="#3a7660"/>'],
            properties=["two close but distinct paints", "not merged into one paint"],
            tasks=[("recolor", 2, "Recolour the right panel only.")],
            objects={**_level_rect_paths(1), **keep(["merged_paint"], "Two deliberately close greens; merging them "
                                                    "loses an editable colour.", 2, regular_target="rect")},
            extra={"colour_difference": _colour_difference("#2f6b55", "#3a7660", ["object-01", "object-02"])}),
        _case("n08_egg", "Egg", [f'<path d="{_closed_catmull_rom(egg)}" fill="#e07a5f"/>'],
              properties=["asymmetric egg outline is kept", "not replaced by an ellipse or circle"],
              objects=keep(["ellipse", "circle"], "The egg is fuller at one end; an ellipse makes both ends equal.")),
    ]


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def code_snapshot():
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(CODE_DIR.glob("*.py"))}
    for path in (Path(__file__), Path(__file__).with_name("test_designer_benchmark.py")):
        files["tests/" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"aggregate_sha256": digest, "files": files, "python": sys.version,
            "renderer": renderer_info(), "scope": "product_root_python_and_benchmark_source_files"}


# --- Truth geometry: transforms, path flattening, outlines (truth units) ---

_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_PATH_ARGS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
# CSS 2.1 basic colour names; other names, translucent and unknown colour syntax are rejected.
_NAMED_PAINTS = {"black": "#000000", "silver": "#c0c0c0", "gray": "#808080", "grey": "#808080", "white": "#ffffff",
                 "maroon": "#800000", "red": "#ff0000", "purple": "#800080", "fuchsia": "#ff00ff", "green": "#008000",
                 "lime": "#00ff00", "olive": "#808000", "yellow": "#ffff00", "navy": "#000080", "blue": "#0000ff",
                 "teal": "#008080", "aqua": "#00ffff", "orange": "#ffa500"}
# Absolute CSS length units in user units (px); relative units (%, em, ex) are rejected.
_LENGTH_UNITS = {"": 1.0, "px": 1.0, "pt": 4 / 3, "pc": 16.0, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96.0}
_LENGTH_RE = re.compile(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Z%]*)\s*")


def _length(value, default=0.0):
    """An SVG length attribute in user units."""
    if value is None:
        return float(default)
    match = _LENGTH_RE.fullmatch(str(value))
    if not match or match.group(2).lower() not in _LENGTH_UNITS:
        raise ValueError(f"unsupported length {value!r}")
    return float(match.group(1)) * _LENGTH_UNITS[match.group(2).lower()]


def _transform_matrix(text):
    """SVG transform list as a 3x3 affine matrix."""
    matrix = np.eye(3)
    for name, raw in re.findall(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", text or ""):
        v = [float(item) for item in _NUMBER_RE.findall(raw)]
        if name == "matrix":
            step = [[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]]
        elif name == "translate":
            step = [[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]]
        elif name == "scale":
            step = [[v[0], 0, 0], [0, v[1] if len(v) > 1 else v[0], 0], [0, 0, 1]]
        elif name == "rotate":
            c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            cx, cy = (v[1], v[2]) if len(v) == 3 else (0.0, 0.0)
            step = [[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0, 0, 1]]
        elif name == "skewX":
            step = [[1, math.tan(math.radians(v[0])), 0], [0, 1, 0], [0, 0, 1]]
        else:
            step = [[1, 0, 0], [math.tan(math.radians(v[0])), 1, 0], [0, 0, 1]]
        matrix = matrix @ np.array(step, dtype=float)
    return matrix


def _node_matrix(node, parents):
    chain = [node, *_ancestors(node, parents)]
    matrix = np.eye(3)
    for item in reversed(chain):
        matrix = matrix @ _transform_matrix(item.get("transform"))
    return matrix


def _apply(matrix, points):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _path_tokens(d):
    tokens, index, size, command, pending = [], 0, len(d), None, False
    while True:
        while index < size and d[index] in " \t\r\n,":
            index += 1
        if index >= size:
            if pending:
                raise ValueError("path command without arguments")
            return tokens
        if d[index].isalpha():
            if pending or d[index].upper() not in _PATH_ARGS:
                raise ValueError(f"bad path command near {d[index:index + 12]!r}")
            command, index = d[index], index + 1
            pending = command not in "Zz"
            if not pending:
                tokens.append((command, []))
            continue
        if command is None or command in "Zz":
            raise ValueError("path numbers without a command")
        args = []
        for position in range(_PATH_ARGS[command.upper()]):
            while index < size and d[index] in " \t\r\n,":
                index += 1
            if command in "Aa" and position in (3, 4):
                if index >= size or d[index] not in "01":
                    raise ValueError("bad arc flag")
                args.append(float(d[index]))
                index += 1
                continue
            match = _NUMBER_RE.match(d, index)
            if not match:
                raise ValueError(f"bad path number near {d[index:index + 12]!r}")
            args.append(float(match.group()))
            index = match.end()
        tokens.append((command, args))
        pending = False
        if command in "Mm":
            command = "l" if command == "m" else "L"


def _bezier(points, step):
    points = np.asarray(points, dtype=float)
    count = max(2, math.ceil(float(np.hypot(*np.diff(points, axis=0).T).sum()) / step))
    t = np.linspace(0, 1, count + 1)[1:, None]
    degree = len(points) - 1
    return sum(math.comb(degree, k) * t ** k * (1 - t) ** (degree - k) * points[k] for k in range(degree + 1))


def _arc(p0, rx, ry, rotation, large, sweep, p1, step):
    """SVG endpoint arc flattened via the centre parameterisation (SVG 1.1 F.6.5)."""
    rx, ry = abs(rx), abs(ry)
    # Only exactly identical endpoints omit the arc; nearly identical ones draw a nearly full ellipse.
    if rx == 0 or ry == 0 or (p0[0] == p1[0] and p0[1] == p1[1]):
        return np.array([p1])
    phi = math.radians(rotation)
    cp, sp = math.cos(phi), math.sin(phi)
    hx, hy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x1, y1 = cp * hx + sp * hy, -sp * hx + cp * hy
    scale = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry)
    if scale > 1:
        rx, ry = rx * math.sqrt(scale), ry * math.sqrt(scale)
    numerator = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    denominator = rx * rx * y1 * y1 + ry * ry * x1 * x1
    if denominator <= 0:  # endpoint offset underflowed
        return np.array([p1])
    factor = math.sqrt(max(0.0, numerator / denominator)) * (-1 if large == sweep else 1)
    cxp, cyp = factor * rx * y1 / ry, -factor * ry * x1 / rx
    cx = cp * cxp - sp * cyp + (p0[0] + p1[0]) / 2
    cy = sp * cxp + cp * cyp + (p0[1] + p1[1]) / 2
    start = math.atan2((y1 - cyp) / ry, (x1 - cxp) / rx)
    delta = (math.atan2((-y1 - cyp) / ry, (-x1 - cxp) / rx) - start) % (2 * math.pi)
    if not sweep and delta > 0:
        delta -= 2 * math.pi
    count = max(2, math.ceil(abs(delta) * max(rx, ry) / step))
    t = start + delta * np.linspace(0, 1, count + 1)[1:]
    points = np.stack([cx + rx * np.cos(t) * cp - ry * np.sin(t) * sp,
                       cy + rx * np.cos(t) * sp + ry * np.sin(t) * cp], axis=1)
    points[-1] = p1
    return points


def _flatten_path(d, step=0.05):
    """Path data as [(points, closed)] polylines in user units."""
    subpaths, points = [], []
    current, start = np.zeros(2), np.zeros(2)
    previous, control = None, None

    def flush(closed):
        if len(points) > 1:
            subpaths.append((np.array(points), closed))

    for command, args in _path_tokens(d):
        upper, base = command.upper(), (current if command.islower() else np.zeros(2))
        a = np.array(args, dtype=float)
        if upper == "M":
            flush(False)
            current = base + a
            start, points = current.copy(), [current.copy()]
            previous = upper
            continue
        if upper == "Z":
            if points:
                points.append(start.copy())
                flush(True)
            points, current, previous = [], start.copy(), upper
            continue
        if not points:
            points = [current.copy()]
        if upper == "L":
            segment = [base + a]
        elif upper == "H":
            segment = [np.array([a[0] + (current[0] if command.islower() else 0), current[1]])]
        elif upper == "V":
            segment = [np.array([current[0], a[0] + (current[1] if command.islower() else 0)])]
        elif upper in "CS":
            if upper == "C":
                c1, c2, end = base + a[0:2], base + a[2:4], base + a[4:6]
            else:
                c1 = 2 * current - control if previous in ("C", "S") else current.copy()
                c2, end = base + a[0:2], base + a[2:4]
            segment, control = list(_bezier([current, c1, c2, end], step)), c2
        elif upper in "QT":
            if upper == "Q":
                c1, end = base + a[0:2], base + a[2:4]
            else:
                c1, end = (2 * current - control if previous in ("Q", "T") else current.copy()), base + a[0:2]
            segment, control = list(_bezier([current, c1, end], step)), c1
        else:
            end = base + a[5:7]
            segment = list(_arc(current, a[0], a[1], a[2], bool(a[3]), bool(a[4]), end, step))
        points.extend(segment)
        current, previous = np.array(segment[-1], dtype=float), upper
    flush(False)
    return subpaths


def _rect_outline_d(x, y, width, height, rx, ry):
    if rx <= 0 or ry <= 0:
        return f"M{x} {y} H{x + width} V{y + height} H{x} Z"
    return (f"M{x + rx} {y} H{x + width - rx} A{rx} {ry} 0 0 1 {x + width} {y + ry} V{y + height - ry} "
            f"A{rx} {ry} 0 0 1 {x + width - rx} {y + height} H{x + rx} A{rx} {ry} 0 0 1 {x} {y + height - ry} "
            f"V{y + ry} A{rx} {ry} 0 0 1 {x + rx} {y} Z")


def _rect_geometry(node):
    """x, y, width, height and resolved corner radii (SVG auto and clamping rules)."""
    x, y = _length(node.get("x")), _length(node.get("y"))
    width, height = _length(node.get("width")), _length(node.get("height"))
    rx, ry = node.get("rx"), node.get("ry")
    rx = _length(rx) if rx not in (None, "auto") else None
    ry = _length(ry) if ry not in (None, "auto") else None
    rx, ry = (rx if rx is not None else ry or 0.0), (ry if ry is not None else rx or 0.0)
    rx, ry = min(max(rx, 0.0), width / 2), min(max(ry, 0.0), height / 2)
    if rx == 0 or ry == 0:
        rx = ry = 0.0
    return x, y, width, height, rx, ry


def _element_subpaths(node, step=0.05):
    """A drawable's outline polylines in its own user space."""
    tag = _local(node.tag)
    if tag == "path":
        return _flatten_path(node.get("d", ""), step)
    if tag in ("circle", "ellipse"):
        cx, cy = _length(node.get("cx")), _length(node.get("cy"))
        rx = _length(node.get("r" if tag == "circle" else "rx"))
        ry = _length(node.get("r" if tag == "circle" else "ry"))
        count = max(16, math.ceil(2 * math.pi * max(rx, ry) / step))
        t = np.linspace(0, 2 * math.pi, count + 1)
        return [(np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1), True)]
    if tag == "rect":
        return _flatten_path(_rect_outline_d(*_rect_geometry(node)), step)
    if tag in ("polygon", "polyline"):
        values = [float(v) for v in _NUMBER_RE.findall(node.get("points", ""))]
        points = np.array(values[:len(values) // 2 * 2], dtype=float).reshape(-1, 2)
        if tag == "polygon" and len(points):
            points = np.vstack([points, points[:1]])
        return [(points, tag == "polygon")] if len(points) > 1 else []
    if tag == "line":
        return [(np.array([[_length(node.get(k)) for k in pair] for pair in (("x1", "y1"), ("x2", "y2"))]), False)]
    return []


def _shoelace(points):
    x, y = points[:, 0], points[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def _resample(points, closed, spacing):
    """Uniform arc-length samples along a polyline."""
    if closed and not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[:1]])
    edges = np.diff(points, axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    if cumulative[-1] <= 0:
        return points[:1].copy()
    count = max(2, math.ceil(cumulative[-1] / spacing))
    distance = np.linspace(0, cumulative[-1], count + (0 if closed else 1), endpoint=not closed)
    index = np.clip(np.searchsorted(cumulative, distance, side="right") - 1, 0, len(lengths) - 1)
    fraction = (distance - cumulative[index]) / np.where(lengths[index] > 0, lengths[index], 1.0)
    return points[index] + edges[index] * fraction[:, None]


def _object_outline(svg, object_id, spacing):
    """Dense boundary samples of one truth object's fill outline and its largest ring.

    Fill closes every subpath, so an open subpath gains its closing edge. Stroked drawables
    are rejected: their painted outline is not the centreline this geometry describes.
    """
    root = ET.fromstring(svg)
    parents = {child: parent for parent in root.iter() for child in parent}
    group = next(node for node in root.iter() if node.get("id") == object_id)
    pieces = []
    for node in group.iter():
        if _local(node.tag) in DRAWABLE:
            fill = _inherited_value(node, parents, "fill", "#000000").strip().lower()
            stroke = _inherited_value(node, parents, "stroke", "none").strip().lower()
            if _local(node.tag) == "line" or fill == "none" or stroke != "none":
                raise ValueError(f"{object_id}: outline distinctions need filled drawables without stroke")
            matrix = _node_matrix(node, parents)
            pieces += [(_apply(matrix, points), True) for points, _ in _element_subpaths(node)]
    samples = np.vstack([_resample(points, closed, spacing) for points, closed in pieces])
    outer = max((points for points, _ in pieces), key=lambda points: abs(_shoelace(points)))
    return samples, outer


# --- Per-object metadata derived from the truth SVG ---

def _style_value(node, name):
    for item in (node.get("style") or "").split(";"):
        key, _, value = item.partition(":")
        if key.strip() == name and value.strip():
            return value.strip()
    return node.get(name)


def _inherited_value(node, parents, name, default):
    while node is not None:
        value = _style_value(node, name)
        if value is not None and value != "inherit":
            return value
        node = parents.get(node)
    return default


def _colour(value):
    """An opaque CSS colour (hex, rgb()/rgba() with alpha 1, basic name) as lower-case #rrggbb."""
    text = _NAMED_PAINTS.get(value.strip().lower(), value.strip().lower())
    if re.fullmatch(r"#[0-9a-f]{3}", text):
        return "#" + "".join(ch * 2 for ch in text[1:])
    if re.fullmatch(r"#[0-9a-f]{6}", text):
        return text
    match = re.fullmatch(r"rgba?\((.*)\)", text)
    parts = re.split(r"[\s,/]+", match.group(1).strip()) if match else []
    if len(parts) in (3, 4):
        try:
            channels = [float(p[:-1]) * 255 / 100 if p.endswith("%") else float(p) for p in parts[:3]]
            alpha = 1.0 if len(parts) == 3 else (float(parts[3][:-1]) / 100 if parts[3].endswith("%") else float(parts[3]))
        except ValueError:
            alpha = None
        if alpha == 1.0:
            return "#" + "".join(f"{min(255, max(0, math.floor(c + 0.5))):02x}" for c in channels)
    raise ValueError(f"unsupported or translucent colour {value!r}")


def _paint(value, ids, current="#000000"):
    """Solid paint as #rrggbb, or {"gradient": kind} for a gradient paint server."""
    value = value.strip()
    if value.lower().startswith("url("):
        target = ids.get(value[value.find("#") + 1:value.rfind(")")].strip().strip("'\""))
        kind = _local(target.tag) if target is not None else ""
        if kind not in ("linearGradient", "radialGradient"):
            raise ValueError(f"unsupported paint server {value}")
        return {"gradient": "linear" if kind == "linearGradient" else "radial"}
    return _colour(current if value.lower() == "currentcolor" else value)


def _similarity(matrix):
    """Uniform scale and rotation (degrees) of a similarity transform; reject skew or reflection."""
    a, b, c, d = matrix[0, 0], matrix[1, 0], matrix[0, 1], matrix[1, 1]
    if abs(a - d) > 1e-9 or abs(b + c) > 1e-9:
        raise ValueError("truth primitives must use rotate/translate/uniform scale transforms only")
    return math.hypot(a, b), math.degrees(math.atan2(b, a))


def _clean(value):
    value = round(float(value), 6)
    return 0.0 if value == 0 else value


def _half_turn(degrees):
    """Rotation in [-90, 90): ellipses and rectangles repeat every 180 degrees."""
    return _clean((round(float(degrees), 6) + 90) % 180 - 90)


def _describe_drawable(node, parents, ids):
    """(kind, params, paint, paint_role) of one truth drawable in canvas units.

    Canonical params: an ellipse has rx >= ry (rotation 0 when equal); a rect's x/y/width/height
    describe the unrotated box, rotated by ``rotation`` about its own centre; rotations lie in [-90, 90).
    """
    tag = _local(node.tag)
    fill = _inherited_value(node, parents, "fill", "#000000").strip()
    stroke = _inherited_value(node, parents, "stroke", "none").strip()
    fill, stroke = ("none" if v.lower() == "none" else v for v in (fill, stroke))
    if fill == "none" and stroke == "none":
        raise ValueError(f"unpainted truth drawable <{tag}>")
    current = _inherited_value(node, parents, "color", "#000000")
    if tag == "line":
        has_area = False
    elif tag in ("path", "polygon", "polyline"):
        has_area = sum(abs(_shoelace(points)) for points, _ in _element_subpaths(node, 1.0)) > 1e-9
    else:
        has_area = True
    matrix = _node_matrix(node, parents)
    scale, rotation = _similarity(matrix)
    if stroke != "none" and (fill == "none" or not has_area):
        width = _length(_inherited_value(node, parents, "stroke-width", "1"))
        return "stroke", {"stroke_width": _clean(width * scale),
                          "linecap": _inherited_value(node, parents, "stroke-linecap", "butt"),
                          "linejoin": _inherited_value(node, parents, "stroke-linejoin", "miter"),
                          "element": tag}, _paint(stroke, ids, current), "stroke"
    paint = _paint(fill, ids, current)
    if tag in ("circle", "ellipse"):
        cx, cy = _apply(matrix, np.array([[_length(node.get("cx")), _length(node.get("cy"))]]))[0]
        if tag == "circle":
            return "circle", {"cx": _clean(cx), "cy": _clean(cy), "r": _clean(_length(node.get("r")) * scale)}, paint, "fill"
        rx, ry = _length(node.get("rx")) * scale, _length(node.get("ry")) * scale
        if rx < ry:
            rx, ry, rotation = ry, rx, rotation + 90
        return "ellipse", {"cx": _clean(cx), "cy": _clean(cy), "rx": _clean(rx), "ry": _clean(ry),
                           "rotation": 0.0 if rx == ry else _half_turn(rotation)}, paint, "fill"
    if tag == "rect":
        x, y, width, height, rx, ry = _rect_geometry(node)
        cx, cy = _apply(matrix, np.array([[x + width / 2, y + height / 2]]))[0]
        width, height = width * scale, height * scale
        return ("round_rect" if rx > 0 else "rect"), {
            "x": _clean(cx - width / 2), "y": _clean(cy - height / 2), "width": _clean(width), "height": _clean(height),
            "rx": _clean(rx * scale), "ry": _clean(ry * scale), "rotation": _half_turn(rotation)}, paint, "fill"
    return "path", {}, paint, "fill"


def object_metadata(svg, overrides=None, symmetry=None):
    """Kind, params, paint, regular target and counterexample for each top-level object group.

    Derived from the truth SVG; ``overrides`` maps an object number or id to manual
    fields (``regular_target``, ``counterexample`` with ``must_not_become`` and ``reason``).
    """
    root = ET.fromstring(svg)
    parents = {child: parent for parent in root.iter() for child in parent}
    ids = {node.get("id"): node for node in root.iter() if node.get("id")}
    groups = [n for n in root.iter() if _local(n.tag) == "g" and n.get("id", "").startswith("object-")]
    groups = [n for n in groups if not any(a in groups for a in _ancestors(n, parents))]
    manual = {(f"object-{key:02d}" if isinstance(key, int) else key): value for key, value in (overrides or {}).items()}
    unknown = set(manual) - {group.get("id") for group in groups}
    if unknown:
        raise ValueError(f"overrides name unknown objects: {sorted(unknown)}")
    objects = []
    for group in groups:
        parts = [_describe_drawable(n, parents, ids) for n in group.iter() if _local(n.tag) in DRAWABLE]
        if not parts:
            raise ValueError(f"{group.get('id')} has no drawable")
        if len(parts) == 1:
            kind, params, paint, role = parts[0]
        else:
            kind, params = "group", {"drawable_count": len(parts), "member_kinds": [part[0] for part in parts]}
            paint = parts[0][2] if all(part[2] == parts[0][2] for part in parts) else [part[2] for part in parts]
            roles = {part[3] for part in parts}
            role = roles.pop() if len(roles) == 1 else "mixed"
        item = {"id": group.get("id"), "kind": kind, "params": params, "paint": paint,
                "regular_target": kind if kind in REGULAR_KINDS else None, "counterexample": None,
                "paint_role": role}
        if "regular_target" in manual.get(item["id"], {}):
            item["regular_target"] = manual[item["id"]]["regular_target"]
        if item["regular_target"] not in (None, *REGULAR_KINDS):
            raise ValueError(f"bad regular_target {item['regular_target']!r}")
        objects.append(item)
    for item in objects:
        spec = manual.get(item["id"], {}).get("counterexample")
        if spec:
            item["counterexample"] = _counterexample(svg, item, objects, spec, symmetry)
    return objects


# --- Counterexample distinction: truth outline vs best-fitting forbidden primitive ---

FIT_KINDS = ("circle", "ellipse", "round_rect", "axis_aligned_rect")
FORBIDDEN_KINDS = FIT_KINDS + ("mirror_of_pair", "merged_paint")


def _counterexample(svg, item, objects, spec, symmetry):
    kinds = list(spec["must_not_become"])
    if not kinds or any(kind not in FORBIDDEN_KINDS for kind in kinds):
        raise ValueError(f"{item['id']}: unknown forbidden kinds {kinds}")
    by_kind, fits = {}, {}
    result = {"must_not_become": kinds, "reason": spec["reason"]}
    for kind in kinds:
        if kind == "merged_paint":
            # Not geometric: the colour metric judges it (distinction stays 0 units).
            others = [o["paint"] for o in objects if o is not item and isinstance(o["paint"], str)]
            if not isinstance(item["paint"], str) or not others:
                raise ValueError(f"{item['id']}: merged_paint needs solid paints on two objects")
            by_kind[kind] = 0.0
            result["paint_delta_e76"] = round(min(delta_e76(item["paint"], other) for other in others), 3)
        elif kind == "mirror_of_pair":
            pairs = [pair for pair in (symmetry or {}).get("pairs", []) if item["id"] in pair]
            if not pairs:
                raise ValueError(f"{item['id']}: mirror_of_pair needs a symmetry pair")
            partner = pairs[0][1] if pairs[0][0] == item["id"] else pairs[0][0]
            by_kind[kind] = _mirror_deviation(svg, item["id"], partner, float(symmetry["x"]))
        else:
            deviation, params = _forbidden_fit(svg, item["id"], kind)
            by_kind[kind] = deviation
            fits[kind] = {name: round(value, 3) for name, value in params}
    result["distinction_units"] = round(min(by_kind.values()), 3)
    result["distinction_by_kind"] = {kind: round(value, 3) for kind, value in by_kind.items()}
    result["distinction_basis"] = "paint" if kinds == ["merged_paint"] else "outline"
    if fits:
        result["best_fits"] = fits
    return result


def _directed_hausdorff(source, target, chunk=256):
    worst = 0.0
    for start in range(0, len(source), chunk):
        block = source[start:start + chunk]
        squared = ((block[:, None, :] - target[None, :, :]) ** 2).sum(axis=2)
        worst = max(worst, float(np.sqrt(squared.min(axis=1)).max()))
    return worst


@functools.lru_cache(maxsize=None)
def _mirror_deviation(svg, object_id, partner_id, axis_x):
    """Hausdorff distance between an object outline and its partner mirrored about x=axis_x."""
    mirrored, _ = _object_outline(svg, partner_id, 0.15)
    mirrored = mirrored * [-1, 1] + [2 * axis_x, 0]
    own, _ = _object_outline(svg, object_id, 0.15)
    return max(_directed_hausdorff(own, mirrored), _directed_hausdorff(mirrored, own))


def _ellipse_distance(samples, params):
    """Point-to-ellipse distance, (K, N); within about 1e-7 units of exact.

    The closest point is found by iterating through centres of curvature (Chatfield's evolute
    method), which also converges for points deep inside an elongated ellipse, where Newton
    from the scaled angle settles on a vertex; two Newton steps on the angle then polish it.
    """
    cx, cy, a, b, theta = (params[:, k:k + 1] for k in range(5))
    a, b = np.abs(a), np.abs(b)
    valid = (a > 1e-6) & (b > 1e-6)
    a, b = np.where(valid, a, 1.0), np.where(valid, b, 1.0)
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = samples[None, :, 0] - cx, samples[None, :, 1] - cy
    u, v = np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)
    k = a * a - b * b
    tx = np.full(u.shape, math.sqrt(0.5))
    ty = tx.copy()
    for _ in range(6):
        ex, ey = k * tx ** 3 / a, -k * ty ** 3 / b
        r = np.hypot(a * tx - ex, b * ty - ey)
        qx, qy = u - ex, v - ey
        q = np.hypot(qx, qy)
        ratio = r / np.where(q > 0, q, 1.0)
        nx, ny = np.clip((qx * ratio + ex) / a, 0, 1), np.clip((qy * ratio + ey) / b, 0, 1)
        n = np.hypot(nx, ny)
        moved = (n > 0) & (q > 0)
        n = np.where(moved, n, 1.0)
        tx, ty = np.where(moved, nx / n, tx), np.where(moved, ny / n, ty)
    t = np.arctan2(ty, tx)
    for _ in range(2):
        ct, st = np.cos(t), np.sin(t)
        g = -k * st * ct + a * u * st - b * v * ct
        slope = -k * (ct * ct - st * st) + a * u * ct + b * v * st
        t = np.clip(t - g / np.where(np.abs(slope) > 1e-12, slope, 1e-12), 0, np.pi / 2)
    distance = np.hypot(a * np.cos(t) - u, b * np.sin(t) - v)
    return np.where(valid, distance, np.inf)


def _round_rect_distance(samples, params):
    """Exact distance to a rotated rectangle with equal corner radii, (K, N)."""
    cx, cy, width, height, radius, theta = (params[:, k:k + 1] for k in range(6))
    c, s = np.cos(theta), np.sin(theta)
    dx, dy = samples[None, :, 0] - cx, samples[None, :, 1] - cy
    u, v = np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)
    hx, hy = np.abs(width) / 2, np.abs(height) / 2
    radius = np.clip(radius, 0, np.minimum(hx, hy))
    qx, qy = u - (hx - radius), v - (hy - radius)
    signed = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
    return np.abs(signed)


def _axis_rect_distance(samples, params):
    zeros = np.zeros((len(params), 2))
    return _round_rect_distance(samples, np.hstack([params, zeros]))


def _circle_distance(samples, params):
    cx, cy, r = (params[:, k:k + 1] for k in range(3))
    return np.abs(np.hypot(samples[None, :, 0] - cx, samples[None, :, 1] - cy) - r)


def _pattern_search(objective, start, steps, min_steps, *, diagonal=True, limit=1500):
    """Deterministic compass search (axis and optional pairwise-diagonal moves).

    A move must gain at least 1e-7 units; smaller gains only drift along flat
    directions such as the angle of a near-circular ellipse.
    """
    size = len(start)
    eye = np.eye(size)
    moves = [sign * eye[i] for i in range(size) for sign in (1, -1)]
    if diagonal:
        moves += [si * eye[i] + sj * eye[j] for i in range(size) for j in range(i + 1, size)
                  for si in (1, -1) for sj in (1, -1)]
    moves = np.array(moves)
    x, step, min_steps = np.array(start, dtype=float), np.array(steps, dtype=float), np.array(min_steps, dtype=float)
    best = float(objective(x[None])[0])
    for _ in range(limit):
        if np.all(step <= min_steps):
            break
        candidates = x + moves * step
        values = np.nan_to_num(objective(candidates), nan=np.inf)
        index = int(np.argmin(values))
        if values[index] < best - 1e-7:
            x, best = candidates[index], float(values[index])
        else:
            step = step * 0.5
    return x, best


def _minimax(distance, samples, start, steps, min_steps):
    """Minimise the max boundary distance: p-norm continuation, then the max itself.

    Raising the power gradually keeps the search off the ridges of the plain max,
    where axis and diagonal moves stall (n06 stopped 0.03 units above its optimum).
    """
    x, steps, min_steps = np.array(start, dtype=float), np.array(steps, dtype=float), np.array(min_steps, dtype=float)
    for power, scale, floor in ((16, 1.0, 100), (64, 0.25, 10), (256, 0.1, 3), (1024, 0.05, 1), (None, 0.05, 1)):
        def objective(candidates, power=power):
            d = distance(samples, candidates)
            if power is None:
                return d.max(axis=1)
            top = np.maximum(d.max(axis=1, keepdims=True), 1e-12)
            return top[:, 0] * np.mean((d / top) ** power, axis=1) ** (1 / power)
        x, _ = _pattern_search(objective, x, steps * scale, min_steps * floor, diagonal=power is None)
    return x


# Dense samples within this margin of the dense maximum join the fine stage, at most this many.
FOCUS_MARGIN, FOCUS_LIMIT = 0.02, 256


def _refine_dense(distance, samples, dense, x, steps, min_steps, rounds=4):
    """Repeat the max stage on the coarse samples plus the dense samples near the dense maximum.

    Coarse samples can miss the worst points (rectangle corners). Minimax fits hold whole
    edges at the worst offset, so the near-maximum set is thinned to FOCUS_LIMIT samples;
    a step is kept only when the dense maximum itself drops.
    """
    best = float(distance(dense, x[None]).max())
    for _ in range(rounds):
        deviation = distance(dense, x[None])[0]
        near = np.flatnonzero(deviation >= deviation.max() - FOCUS_MARGIN)
        near = near[np.unique(np.linspace(0, len(near) - 1, min(len(near), FOCUS_LIMIT)).round().astype(int))]
        focus = np.vstack([samples, dense[near], dense[[int(np.argmax(deviation))]]])
        y, _ = _pattern_search(lambda candidates: distance(focus, candidates).max(axis=1), x,
                               np.asarray(steps, dtype=float) * 0.01, min_steps)
        value = float(distance(dense, y[None]).max())
        if value >= best - 1e-9:
            break
        x, best = y, value
    return x


def _region_moments(points):
    """Area centroid and covariance of a closed polygon."""
    x, y = points[:, 0], points[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2
    cx, cy = ((x + xn) * cross).sum() / (6 * area), ((y + yn) * cross).sum() / (6 * area)
    xx = ((x * x + x * xn + xn * xn) * cross).sum() / (12 * area) - cx * cx
    yy = ((y * y + y * yn + yn * yn) * cross).sum() / (12 * area) - cy * cy
    xy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cross).sum() / (24 * area) - cx * cy
    return cx, cy, np.array([[xx, xy], [xy, yy]])


def _centre_spread(samples, centres):
    """Distances to the best circle about each candidate centre (radius = mid-range), (K, N)."""
    d = np.hypot(samples[None, :, 0] - centres[:, 0:1], samples[None, :, 1] - centres[:, 1:2])
    return np.abs(d - (d.max(axis=1, keepdims=True) + d.min(axis=1, keepdims=True)) / 2)


def _fit_circle(samples, outer, dense):
    offsets = np.stack(np.meshgrid(np.linspace(-12, 12, 17), np.linspace(-12, 12, 17)), axis=-1).reshape(-1, 2)
    grid = samples.mean(axis=0) + offsets
    start = grid[int(np.argmin(_centre_spread(samples, grid).max(axis=1)))]
    best, _ = _pattern_search(lambda centres: _centre_spread(samples, centres).max(axis=1), start, [1.0, 1.0], [1e-5, 1e-5])
    best = _refine_dense(_centre_spread, samples, dense, best, [1.0, 1.0], [1e-5, 1e-5])
    radius = np.hypot(dense[:, 0] - best[0], dense[:, 1] - best[1])
    return np.array([best[0], best[1], (radius.max() + radius.min()) / 2]), ("cx", "cy", "r"), _circle_distance


def _ellipse_axes(params):
    """(cx, cy, p, q, s): centre + [[p, s], [s, q]] @ unit circle -> (cx, cy, rx, ry, theta).

    This search space has no singular angle when the ellipse is nearly a circle.
    """
    cx, cy, p, q, s = params.T
    mean, half = (p + q) / 2, np.hypot((p - q) / 2, s)
    return np.stack([cx, cy, mean + half, mean - half, 0.5 * np.arctan2(2 * s, p - q)], axis=1)


def _fit_ellipse(samples, outer, dense):
    cx, cy, covariance = _region_moments(outer)
    values, vectors = np.linalg.eigh(covariance)
    a, b = 2 * math.sqrt(values[1]), 2 * math.sqrt(values[0])
    c, s = vectors[0, 1], vectors[1, 1]
    start = [cx, cy, a * c * c + b * s * s, a * s * s + b * c * c, (a - b) * s * c]

    def distance(points, params):
        return _ellipse_distance(points, _ellipse_axes(params))
    best = _minimax(distance, samples, start, [1, 1, 1, 1, 1], [1e-4] * 5)
    best = _ellipse_axes(_refine_dense(distance, samples, dense, best, [1, 1, 1, 1, 1], [1e-4] * 5)[None])[0]
    best[2:4] = np.abs(best[2:4])
    return best, ("cx", "cy", "rx", "ry", "rotation_rad"), _ellipse_distance


def _box_start(samples, theta):
    c, s = math.cos(theta), math.sin(theta)
    u, v = c * samples[:, 0] + s * samples[:, 1], -s * samples[:, 0] + c * samples[:, 1]
    uc, vc = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    return c * uc - s * vc, s * uc + c * vc, u.max() - u.min(), v.max() - v.min()


def _fit_round_rect(samples, outer, dense):
    _, _, covariance = _region_moments(outer)
    values, vectors = np.linalg.eigh(covariance)
    starts = {0.0}
    if values[1] > 1.05 * values[0]:
        # Anisotropic outline: also try its principal axis (isotropic ones have none).
        starts.add(round(math.atan2(vectors[1, 1], vectors[0, 1]), 9))
    steps, min_steps = [1, 1, 1, 1, 1, 0.01], [1e-4] * 5 + [1e-6]
    candidates = []
    for theta in sorted(starts):
        cx, cy, width, height = _box_start(samples, theta)
        start = [cx, cy, width, height, 0.25 * min(width, height), theta]
        x = _minimax(_round_rect_distance, samples, start, steps, min_steps)
        candidates.append((float(_round_rect_distance(dense, x[None]).max()), tuple(x)))
    best = _refine_dense(_round_rect_distance, samples, dense, np.array(min(candidates)[1]), steps, min_steps)
    best[4] = np.clip(best[4], 0, min(abs(best[2]), abs(best[3])) / 2)
    return best, ("cx", "cy", "width", "height", "radius", "rotation_rad"), _round_rect_distance


def _fit_axis_rect(samples, outer, dense):
    best = _minimax(_axis_rect_distance, samples, _box_start(samples, 0.0), [1, 1, 1, 1], [1e-4] * 4)
    best = _refine_dense(_axis_rect_distance, samples, dense, best, [1, 1, 1, 1], [1e-4] * 4)
    return best, ("cx", "cy", "width", "height"), _axis_rect_distance


@functools.lru_cache(maxsize=None)
def _forbidden_fit(svg, object_id, kind):
    """Max boundary distance (truth units) from the truth outline to the best-fitting instance of kind.

    Coarse-to-fine: the fit runs on 0.75-unit samples, then is refined and measured on 0.05-unit samples.
    """
    coarse, outer = _object_outline(svg, object_id, 0.75)
    dense, _ = _object_outline(svg, object_id, 0.05)
    fitter = {"circle": _fit_circle, "ellipse": _fit_ellipse, "round_rect": _fit_round_rect,
              "axis_aligned_rect": _fit_axis_rect}[kind]
    params, names, distance = fitter(coarse, outer, dense)
    deviation = float(distance(dense, params[None]).max())
    readable = [(("rotation", (math.degrees(value) + 90) % 180 - 90) if name == "rotation_rad" else (name, float(value)))
                for name, value in zip(names, params)]
    return deviation, tuple(readable)


def _lab(paint):
    rgb = np.array([int(paint[i:i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                    [0.0193339, 0.1191920, 0.9503041]]) @ linear / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def delta_e76(first, second):
    """CIE76 colour difference of two #rrggbb paints (sRGB, D65)."""
    return float(np.linalg.norm(_lab(first) - _lab(second)))


def _colour_difference(first, second, objects):
    channels = [abs(int(first[i:i + 2], 16) - int(second[i:i + 2], 16)) for i in (1, 3, 5)]
    return {"objects": list(objects), "paints": [first, second], "delta_e76": round(delta_e76(first, second), 3),
            "max_channel_difference": max(channels)}


def svg_structure(svg):
    """Measure SVG representation without calling raster similarity editability."""
    root = ET.fromstring(svg)
    parents = {child: parent for parent in root.iter() for child in parent}

    def inherited(node, name, default=""):
        while node is not None:
            if name in node.attrib:
                return node.get(name)
            node = parents.get(node)
        return default

    drawables = [node for node in root.iter() if _local(node.tag) in DRAWABLE]
    counts = Counter(_local(node.tag) for node in drawables)
    path_commands = Counter()
    for node in drawables:
        if _local(node.tag) == "path":
            path_commands.update(command.upper() for command in re.findall(r"[AaCcHhLlMmQqSsTtVvZz]", node.get("d", "")))
    object_groups = [node for node in root.iter() if _local(node.tag) == "g" and node.get("id", "").startswith("object-")]
    top_objects = [node for node in object_groups if not any(ancestor in object_groups for ancestor in _ancestors(node, parents))]
    owned = set(node for group in top_objects for node in group.iter() if _local(node.tag) in DRAWABLE)
    selection_units = len(top_objects) + sum(node not in owned for node in drawables)
    gradients = [node for node in root.iter() if _local(node.tag) in {"linearGradient", "radialGradient"}]
    strokes = [node for node in drawables if inherited(node, "stroke", "none") != "none"]
    return {"drawable_count": len(drawables), "path_count": counts["path"],
            "native_primitive_count": sum(counts[k] for k in DRAWABLE - {"path"}),
            "element_counts": dict(sorted(counts.items())), "explicit_path_command_count": sum(path_commands.values()),
            "path_command_counts": dict(sorted(path_commands.items())),
            "stroke_count": len(strokes), "stroke_widths": sorted({inherited(n, "stroke-width", "1") for n in strokes}),
            "linear_gradient_count": sum(_local(g.tag) == "linearGradient" for g in gradients),
            "radial_gradient_count": sum(_local(g.tag) == "radialGradient" for g in gradients),
            "gradient_stop_count": sum(_local(n.tag) == "stop" for g in gradients for n in g),
            "object_group_count": len(top_objects), "selection_unit_count": selection_units,
            "selection_unit_scope": "outer_object_groups_plus_ungrouped_drawables_not_semantic_correspondence",
            "node_metric_scope": "explicit_svg_commands_not_control_points_or_designer_handles"}


def _ancestors(node, parents):
    node = parents.get(node)
    while node is not None:
        yield node
        node = parents.get(node)


def _selection_masks(svg_path, scratch_dir, width):
    """Render one handoff-style unit at a time; compare only visible ownership."""
    root = ET.fromstring(Path(svg_path).read_text(encoding="utf-8"))
    parents = {child: parent for parent in root.iter() for child in parent}
    resources = {"defs", "clipPath", "mask", "marker", "pattern", "symbol"}
    visible = [n for n in root.iter() if _local(n.tag) in DRAWABLE and not any(_local(a.tag) in resources for a in _ancestors(n, parents))]
    groups = [n for n in root.iter() if _local(n.tag) == "g" and n.get("id", "").startswith("object-")]
    groups = [n for n in groups if not any(a in groups for a in _ancestors(n, parents))]
    owned = set(n for g in groups for n in g.iter())
    units = set(groups + [n for n in visible if n not in owned])
    ordered = [n for n in root.iter() if n in units]
    if len(ordered) > 200:
        return None
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    original_nodes = list(root.iter())
    masks = []
    for index, unit in enumerate(ordered):
        chosen = set(unit.iter())
        clone = copy.deepcopy(root)
        for original, node in zip(original_nodes, clone.iter()):
            if original in visible and original not in chosen:
                node.set("display", "none")
        svg = scratch_dir / f"unit-{index:03d}.svg"
        png = scratch_dir / f"unit-{index:03d}.png"
        svg.write_text(ET.tostring(clone, encoding="unicode"), encoding="utf-8")
        render_svg_reference(svg, png, width=width, background=None)
        masks.append(np.asarray(Image.open(png).convert("RGBA"))[:, :, 3] >= 128)
    later = np.zeros((width, width), dtype=bool)
    for index in range(len(masks) - 1, -1, -1):
        full = masks[index]
        masks[index] = full & ~later
        later |= full
    return masks


def selection_correspondence(reference_svg, output_svg, scratch_dir, width):
    """A selection coverage proxy, deliberately separate from visual quality."""
    reference = _selection_masks(reference_svg, Path(scratch_dir) / "reference", width)
    output = _selection_masks(output_svg, Path(scratch_dir) / "output", width)
    if output is None or reference is None:
        return {"status": "not_measured_too_many_units", "maximum_units": 200}
    details = []
    for index, expected in enumerate(reference):
        area = int(expected.sum())
        ranked = []
        for output_index, actual in enumerate(output):
            intersection = int((expected & actual).sum())
            coverage = intersection / area if area else 0.0
            precision = intersection / int(actual.sum()) if actual.any() else 0.0
            ranked.append((min(coverage, precision), coverage, precision, output_index))
        _, coverage, precision, output_index = max(ranked, default=(0.0, 0.0, 0.0, -1))
        details.append({"reference_object": index + 1, "best_output_unit": output_index + 1,
                        "visible_area_px": area, "visible_coverage": round(coverage, 6),
                        "selection_precision": round(precision, 6),
                        "one_unit_matches_visible_object": area > 0 and coverage >= 0.95 and precision >= 0.95})
    return {"status": "measured", "scope": "opaque_visible_pixel_ownership_selection_proxy_not_semantic_restoration",
            "reference_units": len(reference), "output_units": len(output),
            "matched_reference_objects": sum(d["one_unit_matches_visible_object"] for d in details),
            "coverage_threshold": 0.95, "precision_threshold": 0.95,
            "alpha_threshold": 128, "objects": details}


def _grow(mask, steps):
    """4-neighbour dilation, repeated ``steps`` times."""
    for _ in range(steps):
        padded = np.pad(mask, 1)
        mask = mask | padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    return mask


def same_paint_contacts(svg, objects, *, width=CONTACT_WIDTH, gap_px=CONTACT_GAP_PX):
    """Pairs of objects with one solid paint whose visible regions touch or overlap.

    The edge between such objects is not in the raster, so which one owns the pixels along it
    (and their stacking) cannot be recovered; visible-ownership metrics are only well defined
    when this list is empty.
    """
    paints = [item["paint"] if isinstance(item["paint"], str) else None for item in objects]
    pairs = [(a, b) for a in range(len(objects)) for b in range(a + 1, len(objects))
             if paints[a] is not None and paints[a] == paints[b]]
    if not pairs:
        return []
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "truth.svg"
        source.write_text(svg, encoding="utf-8")
        masks = _selection_masks(source, Path(folder) / "masks", width)
    if masks is None or len(masks) != len(objects):
        raise ValueError("truth drawables must all sit in the listed object groups")
    return [{"objects": [objects[a]["id"], objects[b]["id"]], "paint": paints[a]}
            for a, b in pairs if (_grow(masks[a], gap_px) & masks[b]).any()]


def raster_topology(png_path, *, mode="contrast"):
    """8-connected background holes and 4-connected foreground components."""
    rgba = np.asarray(Image.open(png_path).convert("RGBA"))
    rgb = rgba[:, :, :3].astype(float) * (rgba[:, :, 3:4] / 255) + 255 * (1 - rgba[:, :, 3:4] / 255)
    if mode not in {"contrast", "alpha"}:
        raise ValueError("Unknown topology mode")
    foreground = np.max(255 - rgb, axis=2) > 32 if mode == "contrast" else rgba[:, :, 3] >= 128

    def regions(mask, diagonal):
        seen = np.zeros(mask.shape, dtype=bool)
        height, width = mask.shape
        count = interior = 0
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if diagonal:
            offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        for y, x in zip(*np.nonzero(mask)):
            if seen[y, x]:
                continue
            count += 1
            seen[y, x] = True
            queue = deque([(int(y), int(x))])
            touches_edge = False
            while queue:
                yy, xx = queue.popleft()
                touches_edge |= yy == 0 or xx == 0 or yy == height - 1 or xx == width - 1
                for dy, dx in offsets:
                    ny, nx = yy + dy, xx + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        queue.append((ny, nx))
            interior += not touches_edge
        return count, interior
    components, _ = regions(foreground, False)
    _, holes = regions(~foreground, True)
    return {"foreground_components": components, "holes": holes,
            "foreground_pixels": int(foreground.sum()), "threshold_from_white": 32,
            "alpha_threshold": 128, "mode": mode, "connectivity": "foreground_4_background_8"}


SUITES = {
    "standard": {"cases": fixture_cases, "widths": (128, 384), "variants": ()},
    "adversarial": {"cases": adversarial_cases, "widths": (128, 384), "variants": ()},
    "composite": {"cases": composite_cases, "widths": (128, 384), "variants": DEGRADED_VARIANTS},
    "counterexamples": {"cases": counterexample_cases, "widths": (128, 384), "variants": ()},
}


def render_degraded(svg_path, png_path, variant, *, width=DEGRADED_BASE_WIDTH):
    """Write one degraded copy of the white-composited raster; return its provenance."""
    if variant not in DEGRADED_VARIANTS:
        raise ValueError(f"unknown degraded variant {variant}")
    png_path = Path(png_path)
    if variant == "offwhite":
        base = render_svg_reference(svg_path, png_path, width=width, background=OFFWHITE_BACKGROUND)
    else:
        with tempfile.TemporaryDirectory() as folder:
            base_png = Path(folder) / "base.png"
            base_width = UPSCALE_SOURCE_WIDTH if variant == "upscaled" else width
            base = render_svg_reference(svg_path, base_png, width=base_width, background="#ffffff")
            with Image.open(base_png) as opened:
                image = opened.copy()
        if variant == "jpeg75":
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, "JPEG", quality=75)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                image = decoded.convert("RGB")
        elif variant == "blur":
            image = image.filter(ImageFilter.GaussianBlur(0.6))
        else:
            image = image.resize((width, round(width * image.height / image.width)), Image.Resampling.BICUBIC)
        image.save(png_path, "PNG")
    with Image.open(png_path) as written:
        size = written.size
    return {"width": size[0], "height": size[1], "variant": variant, "operation": DEGRADATION_STEPS[variant],
            "png_sha256": hashlib.sha256(png_path.read_bytes()).hexdigest(), "base_render": base,
            "image_library": image_library()}


def image_library():
    """Pillow and codec versions: degraded bytes are reproducible only when these match."""
    return {"pillow": PIL.__version__, "libjpeg": PIL.features.version("jpg"),
            "libjpeg_turbo": PIL.features.version("libjpeg_turbo"), "zlib": PIL.features.version("zlib")}


def raster_distinctions(objects, width):
    """Counterexample distinctions at one raster width (input px), per object and per forbidden kind.

    The per-object value is the smallest over forbidden kinds (the spec's single flag); judge each
    kind with its own value instead, or a kind that stays invisible masks a visible one (the
    squircle's rounded-rectangle fit is under 1.5 px at 384 px, its circle fit is 12.5 px away).
    """
    distinction, distinguishable, by_kind, by_kind_flags = {}, {}, {}, {}
    for item in objects:
        counter = item.get("counterexample")
        if not counter:
            continue
        name, scale = item["id"], width / CANVAS_UNITS
        distinction[name] = round(counter["distinction_units"] * scale, 4)
        by_kind[name] = {kind: round(units * scale, 4) for kind, units in counter["distinction_by_kind"].items()}
        # merged_paint is judged by colour difference, every other kind by outline distance.
        by_kind_flags[name] = {kind: (counter["paint_delta_e76"] >= PAINT_JND_DELTA_E76 if kind == "merged_paint"
                                      else px >= DISTINGUISHABLE_PX) for kind, px in by_kind[name].items()}
        if counter.get("distinction_basis") == "paint":
            distinguishable[name] = counter["paint_delta_e76"] >= PAINT_JND_DELTA_E76
        else:
            distinguishable[name] = distinction[name] >= DISTINGUISHABLE_PX
    return distinction, distinguishable, by_kind, by_kind_flags


def generate_case(case, destination, widths, *, variants=()):
    """Truth SVG, clean rasters (hole count asserted) and degraded rasters for one case."""
    destination = Path(destination)
    source_dir, input_dir = destination / "groundtruth", destination / "inputs"
    source_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    path = source_dir / (case["id"] + ".svg")
    path.write_text(case["svg"], encoding="utf-8")
    record = {key: value for key, value in copy.deepcopy(case).items() if key != "svg"}
    record["svg"] = path.relative_to(destination).as_posix()
    record["svg_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    record["structure"] = svg_structure(case["svg"])
    record["rasters"] = []
    for width in widths:
        png = input_dir / f'{case["id"]}_{width}px.png'
        render = render_svg_reference(path, png, width=int(width), background="#ffffff")
        topology = raster_topology(png)
        alpha_dir = destination / "groundtruth-alpha-renders"
        alpha_dir.mkdir(exist_ok=True)
        alpha_png = alpha_dir / png.name
        alpha_render = render_svg_reference(path, alpha_png, width=int(width), background=None)
        if topology["holes"] != case["expected_holes"]:
            raise AssertionError(f'{case["id"]} at {width}px has {topology["holes"]} holes, expected {case["expected_holes"]}')
        record["rasters"].append({"path": png.relative_to(destination).as_posix(),
                                  "resolution": "low" if width == min(widths) else "medium",
                                  "render": render, "topology": topology,
                                  "transparent_truth_path": alpha_png.relative_to(destination).as_posix(),
                                  "transparent_truth_render": alpha_render,
                                  "transparent_truth_topology": raster_topology(alpha_png, mode="alpha"),
                                  "variant": "clean", "width": int(width)})
    base = next((r for r in record["rasters"] if r["width"] == DEGRADED_BASE_WIDTH), None)
    for variant in (variants if base is not None else ()):
        png = input_dir / f'{case["id"]}_{DEGRADED_BASE_WIDTH}px_{variant}.png'
        render = render_degraded(path, png, variant)
        # Degraded copies record topology without asserting the clean hole count.
        record["rasters"].append({"path": png.relative_to(destination).as_posix(), "resolution": base["resolution"],
                                  "render": render, "topology": raster_topology(png),
                                  "transparent_truth_path": base["transparent_truth_path"],
                                  "transparent_truth_render": base["transparent_truth_render"],
                                  "transparent_truth_topology": base["transparent_truth_topology"],
                                  "variant": variant, "width": DEGRADED_BASE_WIDTH})
    for raster in record["rasters"]:
        distinction, distinguishable, by_kind, by_kind_flags = raster_distinctions(record.get("objects", []), raster["width"])
        if distinction:
            raster["distinction_px"], raster["distinguishable"] = distinction, distinguishable
            raster["distinction_px_by_kind"], raster["distinguishable_by_kind"] = by_kind, by_kind_flags
    if "objects" in record:
        record["same_paint_contacts"] = same_paint_contacts(case["svg"], record["objects"])
    return record


def generate(destination, widths=None, *, suite="standard"):
    """Write one suite; ``widths=None`` uses the suite default (degraded copies need 384)."""
    destination = Path(destination)
    if suite not in SUITES:
        raise ValueError("unknown benchmark suite")
    settings = SUITES[suite]
    widths = tuple(settings["widths"] if widths is None else widths)
    (destination / "groundtruth").mkdir(parents=True, exist_ok=True)
    (destination / "inputs").mkdir(parents=True, exist_ok=True)
    records = [generate_case(case, destination, widths, variants=settings["variants"]) for case in settings["cases"]()]
    manifest = {"schema": "designer-groundtruth-benchmark/v1", "renderer": renderer_info(),
                "suite": suite,
                "generation_source_snapshot": code_snapshot(),
                "case_count": len(records), "raster_count": sum(len(c["rasters"]) for c in records),
                "widths": list(widths), "degraded_variants": [v for v in settings["variants"] if DEGRADED_BASE_WIDTH in widths],
                "human_edit_time": "not_measured", "semantic_object_matching": "requires_manual_review",
                "acceptance_policy": "No overall pass from pixel similarity; inspect object ownership, holes, strokes, gradients and edit structure independently.",
                "metadata_scope": "Object kinds, params (truth units, 256-unit canvas), paints, regular targets, tasks and symmetry come from the truth SVG plus declared intent; counterexample distinction is the minimax outline distance to the best-fitting forbidden primitive.",
                "params_convention": "Rotations are degrees in [-90, 90). rect/round_rect x, y, width and height describe the unrotated box, which is rotated by 'rotation' about its own centre. Ellipses have rx >= ry (rotation 0 when equal).",
                "distinction_scope": f"Raster distinction_px/distinguishable follow the smallest forbidden kind per object; distinction_px_by_kind/distinguishable_by_kind judge each forbidden kind separately (merged_paint by CIE76 delta E >= {PAINT_JND_DELTA_E76}, other kinds by outline distance >= {DISTINGUISHABLE_PX} px).",
                "same_paint_contact_scope": f"Per case, object pairs with one solid paint whose visible regions (alpha >= 128 at {CONTACT_WIDTH} px) overlap, touch or come within {CONTACT_GAP_PX} px in 4-neighbour steps, so gaps narrower than about {CONTACT_GAP_PX * CANVAS_UNITS / CONTACT_WIDTH:g} unit count; the edge between them is not in the raster, so visible ownership along it cannot be measured.",
                "cases": records}
    (destination / "truth-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _contact_sheet(destination, records)
    return manifest


def _contact_sheet(destination, records):
    cell_w, cell_h = 232, 242
    sheet = Image.new("RGB", (cell_w * 4, cell_h * ((len(records) + 3) // 4)), "#ededed")
    draw = ImageDraw.Draw(sheet)
    for index, case in enumerate(records):
        clean = [raster for raster in case["rasters"] if raster.get("variant", "clean") == "clean"]
        image = Image.open(destination / clean[-1]["path"]).convert("RGB")
        image.thumbnail((208, 208))
        x, y = (index % 4) * cell_w + 12, (index // 4) * cell_h + 8
        sheet.paste(image, (x, y))
        draw.text((x, y + 213), case["id"], fill="#202020")
    sheet.save(destination / "groundtruth-contact-sheet.png")


def evaluate(destination, results_dir, *, scratch_root=None):
    """Summarize delivered SVGs without treating structural counts as success.

    ``scratch_root`` holds the selection-mask renders (default: work/designer-benchmark/selection-masks).
    """
    destination, results_dir = Path(destination), Path(results_dir)
    scratch_root = Path(scratch_root) if scratch_root else CODE_DIR.parents[1] / "work" / "designer-benchmark" / "selection-masks"
    manifest = json.loads((destination / "truth-manifest.json").read_text(encoding="utf-8"))
    rows = []
    for case in manifest["cases"]:
        for raster in case["rasters"]:
            name = Path(raster["path"]).stem
            result_dir = results_dir / f"result_{name}"
            report_path = result_dir / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
            svgs = sorted(result_dir.glob("*_vector.svg")) if result_dir.exists() else []
            # expected_holes counts white-composited openings (light paint included); transparent
            # openings are compared with the truth's own alpha topology.
            alpha_holes = (raster.get("transparent_truth_topology") or {}).get("holes", case["expected_holes"])
            row = {"input": name, "case": case["id"], "width": raster["render"]["width"],
                   "conversion_available": bool(svgs), "pipeline_acceptance": report.get("acceptance_status", "missing"),
                   "visual_acceptance": report.get("visual_acceptance_status", "missing"),
                   "designer_readiness": report.get("designer_readiness_status", "missing"),
                   "background_requested": (report.get("options_requested") or {}).get("background"),
                   "background_effective": (report.get("options_effective") or {}).get("background"),
                   "background_removed": report.get("background_removed"),
                   "expected_objects": case["expected_objects"], "expected_holes": case["expected_holes"],
                   "expected_transparent_holes": alpha_holes,
                   "truth_structure": case["structure"], "output_structure": None,
                   "semantic_selectability": "not_verified", "human_edit_time": "not_measured"}
            if svgs:
                row["output_structure"] = svg_structure(svgs[0].read_text(encoding="utf-8"))
                row["output_svg_sha256"] = hashlib.sha256(svgs[0].read_bytes()).hexdigest()
                row["report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest() if report_path.exists() else None
                delivered = destination / "converted" / name
                delivered.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(svgs[0], delivered / "output.svg")
                if report_path.exists():
                    shutil.copyfile(report_path, delivered / "report.json")
                row["delivered_svg"] = (delivered / "output.svg").relative_to(destination).as_posix()
                row["reported_nodes"] = report.get("nodes_total")
                row["reported_designer_anchors"] = report.get("designer_anchors_total")
                rendered = destination / "output-renders"
                rendered.mkdir(exist_ok=True)
                png = rendered / f"{name}.png"
                row["render"] = render_svg_reference(svgs[0], png, width=raster["render"]["width"])
                row["output_topology"] = raster_topology(png)
                row["hole_count_matches"] = row["output_topology"]["holes"] == case["expected_holes"]
                alpha_dir = destination / "output-alpha-renders"
                alpha_dir.mkdir(exist_ok=True)
                alpha_png = alpha_dir / f"{name}.png"
                row["alpha_render"] = render_svg_reference(svgs[0], alpha_png, width=raster["render"]["width"], background=None)
                row["output_alpha_topology"] = raster_topology(alpha_png, mode="alpha")
                row["transparent_hole_count_matches"] = row["output_alpha_topology"]["holes"] == alpha_holes
                row["inference_limit"] = case["inference_limit"]
                scratch = scratch_root / name
                row["selection_correspondence"] = selection_correspondence(destination / case["svg"], svgs[0], scratch, raster["render"]["width"])
                row["source_svg"] = str(svgs[0].resolve())
            rows.append(row)
    payload = {"schema": "designer-benchmark-observations/v1", "result_count": len(rows),
               "evaluation_source_snapshot": code_snapshot(),
               "hole_comparison_scope": "White-composited visible openings and actual transparent openings are separate observations. Opaque raster input alone cannot prove whether an enclosed white region was intended as white paint or negative space; retained white paint is not silently reported as a transparent hole.",
               "overall_quality_pass": "not_assessed", "cases": rows}
    (destination / "benchmark-observations.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["input", "width", "conversion_available", "pipeline_acceptance", "designer_readiness", "expected_objects", "expected_holes", "expected_transparent_holes", "reported_nodes", "reported_designer_anchors", "hole_count_matches", "transparent_hole_count_matches", "output_paths", "output_strokes", "output_gradients", "output_selection_units", "matched_visible_objects", "semantic_selectability"]
    with (destination / "benchmark-observations.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            structure = row["output_structure"] or {}
            writer.writerow({**row, "output_paths": structure.get("path_count"), "output_strokes": structure.get("stroke_count"),
                             "output_gradients": structure.get("linear_gradient_count", 0) + structure.get("radial_gradient_count", 0),
                             "output_selection_units": structure.get("selection_unit_count"),
                             "matched_visible_objects": (row.get("selection_correspondence") or {}).get("matched_reference_objects")})
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--evaluate", type=Path, help="Existing conversion output root; never triggers conversion.")
    parser.add_argument("--snapshot-only", action="store_true", help="Record conversion-start source hashes, without running conversion.")
    parser.add_argument("--suite", choices=tuple(SUITES), default="standard")
    args = parser.parse_args()
    if args.snapshot_only:
        args.destination.mkdir(parents=True, exist_ok=True)
        result = code_snapshot()
        (args.destination / "conversion-start-snapshot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"aggregate_sha256": result["aggregate_sha256"]}))
    else:
        result = evaluate(args.destination, args.evaluate) if args.evaluate else generate(args.destination, suite=args.suite)
        print(json.dumps({key: value for key, value in result.items() if key not in {"cases", "generation_source_snapshot", "evaluation_source_snapshot"}}, ensure_ascii=False, indent=2))
