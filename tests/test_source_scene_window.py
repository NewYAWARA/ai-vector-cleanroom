"""source_scene_window: windowed renders, the padded screen and the final check.

T0.12 the padded window screen against full-canvas decisions, T0.13
``final_scene_check`` against ``validate_source_scene_chain`` and T0.14
``window_render`` against crops of full renders.  Scenes are synthetic.
"""
import math
from pathlib import Path
import random
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

import shape_regularization_stage as stage
import source_scene_window as ssw
from source_scene_guard import validate_source_scene_arrays, validate_source_scene_chain
from svg_renderer import render_svg_reference


INK = "#1f5e7a"
PAD = stage.WINDOW_ANTIALIAS_PADDING_PX + stage.WINDOW_ROI_MARGIN_PX


def _rect_d(x0, y0, x1, y1):
    return f"M{x0:g} {y0:g} L{x1:g} {y0:g} L{x1:g} {y1:g} L{x0:g} {y1:g} Z"


def _hv_d(x0, y0, x1, y1):
    return f"M{x0:g} {y0:g} H{x1:g} V{y1:g} H{x0:g} Z"


def _svg(width, height, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
            f'<g fill-rule="evenodd">{body}</g></svg>')


def _paths(shapes):
    """``shapes`` maps an id to ``(d, fill)``."""
    return "".join(f'<path id="{name}" fill="{fill}" d="{d}"/>'
                   for name, (d, fill) in shapes.items())


def _processed_reference(rgba):
    reference = np.array(rgba, copy=True)
    light = np.max(np.abs(reference[:, :, :3].astype(int) - 255), axis=2) <= 8
    reference[:, :, 3] = np.where(light, 0, 255)
    return reference


def _element(svg_text, element_id):
    root = ET.fromstring(svg_text)
    parents = {child: parent for parent in root.iter() for child in parent}
    for node in root.iter():
        if node.get("id") == element_id:
            chain = []
            current = node
            while current in parents:
                current = parents[current]
                chain.append(current)
            return node, chain[::-1]
    raise KeyError(element_id)


def _window(mapping, before_text, after_text, element_id):
    """The engine's window: member bounds before and after, padded, clipped."""
    width, height = ssw.native_size(mapping)
    boxes = [ssw.round_out(ssw.element_native_bounds(*_element(text, element_id), mapping))
             for text in (before_text, after_text)]
    return (max(0, min(box[0] for box in boxes) - PAD),
            max(0, min(box[1] for box in boxes) - PAD),
            min(width, max(box[2] for box in boxes) + PAD),
            min(height, max(box[3] for box in boxes) + PAD))


class _SceneCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def source_from(self, truth_text):
        """Native source render of ``truth_text`` on white, and its reference."""
        truth = self.root / "truth.svg"
        truth.write_text(truth_text, encoding="utf-8")
        root = ET.fromstring(truth_text)
        size = (int(root.get("width")), int(root.get("height")))
        self.source_png = self.root / "source.png"
        render_svg_reference(truth, self.source_png, width=size[0])
        with Image.open(self.source_png) as image:
            self.source = np.asarray(image.convert("RGBA")).copy()
        self.reference = _processed_reference(self.source)
        self.reference_png = self.root / "reference.png"
        Image.fromarray(self.reference, "RGBA").save(self.reference_png)
        self.mapping = stage.native_mapping_record(truth_text.encode("utf-8"), size)
        return size


class WindowScreenEquivalenceTests(_SceneCase):
    """T0.12: the padded window screen decides as the full canvas does."""

    A = (24, 24, 72, 64)

    def scene(self, a_d, *, a_fill=INK):
        return _svg(128, 96, _paths({"A": (a_d, a_fill)})
                    + '<circle id="C" cx="104" cy="48" r="12" fill="#e67e22"/>')

    def decide_both(self, before_text, after_text):
        before = ssw.full_render(before_text, self.mapping)
        after = ssw.full_render(after_text, self.mapping)
        window = _window(self.mapping, before_text, after_text, "A")
        screen = ssw.screen_window(
            ssw.crop(before, window), ssw.window_render(after_text, self.mapping, window),
            self.source, self.reference, window, window)
        full = validate_source_scene_arrays(
            before, after, self.source, processed_reference_rgba=self.reference,
            roi_xyxy=list(window))
        return screen, full

    def test_t0_12_window_and_full_canvas_decide_alike(self):
        truth = self.scene(_rect_d(*self.A))
        self.source_from(truth)
        x0, y0, x1, y1 = self.A
        hole = _rect_d(x0, y0, x1, y1) + " " + _rect_d(40, 36, 56, 52)
        cases = {
            "identity_rewrite": (truth, self.scene(_hv_d(*self.A)), True),
            "move_0_3_px_toward_source": (
                self.scene(_rect_d(x0, y0, x1 + 0.3, y1)), truth, True),
            "move_0_3_px_away_from_source": (
                truth, self.scene(_rect_d(x0, y0, x1 + 0.3, y1)), False),
            "move_3_px": (truth, self.scene(_rect_d(x0, y0, x1 + 3, y1)), False),
            "new_hole": (truth, self.scene(hole), False),
            "colour_change": (truth, self.scene(_rect_d(*self.A), a_fill="#7a1f1f"), False),
        }
        for name, (before_text, after_text, accepted) in cases.items():
            with self.subTest(case=name):
                screen, full = self.decide_both(before_text, after_text)
                self.assertNotEqual(screen["status"], "unverified_fail_closed",
                                    screen["reasons"])
                self.assertEqual(screen["accepted"], accepted, screen["reasons"])
                self.assertEqual(full["accepted"], accepted, full["reasons"])
                self.assertEqual(sorted(set(screen["reasons"])),
                                 sorted(set(full["reasons"])))
                if name == "new_hole":
                    self.assertIn("created_hole_on_source_ink", screen["reasons"])
                self.assertEqual(screen["window"]["paper_ring_rgb"], [255, 255, 255])

    def test_t0_12_hole_beyond_the_window_may_pass_the_screen_but_fails_g3(self):
        # The source is one solid square.  Before: a U whose slot opens at the
        # top.  After: the slot's mouth is painted, enclosing the rest of the
        # slot.  Inside the small window the slot still reaches the window
        # border, so the screen sees ink restored on source ink and no hole.
        self.source_from(_svg(96, 96, _paths({"S": (_rect_d(16, 16, 80, 80), INK)})))
        before_text = _svg(96, 96, _paths({"S": (
            "M16 16 L44 16 L44 64 L52 64 L52 16 L80 16 L80 80 L16 80 Z", INK)}))
        after_text = _svg(96, 96, _paths({"S": (
            _rect_d(16, 16, 80, 80) + " " + _rect_d(44, 24, 52, 64), INK)}))
        window = (36, 8, 60, 32)
        before = ssw.full_render(before_text, self.mapping)
        after = ssw.full_render(after_text, self.mapping)
        screen = ssw.screen_window(
            ssw.crop(before, window), ssw.window_render(after_text, self.mapping, window),
            self.source, self.reference, window, window)
        self.assertTrue(screen["accepted"], screen["reasons"])
        final = ssw.final_scene_check(before, after, self.source, self.reference,
                                      [list(window)])
        self.assertFalse(final["accepted"])
        self.assertIn("created_hole_on_source_ink", final["reasons"])
        self.assertEqual(final["failing_rois"], [])


class FinalSceneCheckChainTests(_SceneCase):
    """T0.13: ``final_scene_check`` matches the chain's final checks."""

    def compare(self, texts, element_ids):
        """``texts`` is the original, then one document per transaction."""
        rois = [list(_window(self.mapping, texts[index], texts[index + 1], name))
                for index, name in enumerate(element_ids)]
        original_svg, final_svg = self.root / "original.svg", self.root / "final.svg"
        original_svg.write_text(texts[0], encoding="utf-8")
        final_svg.write_text(texts[-1], encoding="utf-8")
        transactions = [{"before_svg_text": texts[index],
                         "after_svg_text": texts[index + 1], "roi_xyxy": roi}
                        for index, roi in enumerate(rois)]
        chain = validate_source_scene_chain(
            original_svg, final_svg, self.source_png,
            processed_reference_png=self.reference_png, transactions=transactions)
        steps = chain["transaction_chain"]["steps"]
        self.assertEqual(len(steps), len(transactions))
        self.assertTrue(all(step["accepted"] for step in steps))
        final = ssw.final_scene_check(
            ssw.full_render(texts[0], self.mapping),
            ssw.full_render(texts[-1], self.mapping), self.source, self.reference,
            rois)
        self.assertEqual(final["accepted"], chain["accepted"])
        self.assertEqual(sorted(set(final["reasons"])), sorted(set(chain["reasons"])))
        return chain, final

    def grid(self, count, columns, rewritten=(), *, moved=None):
        shapes = {}
        for index in range(count):
            x, y = 6 + 18 * (index % columns), 6 + 18 * (index // columns)
            box = (x, y, x + 12, y + 12)
            if moved is not None and index == moved[0]:
                box = moved[1]
            shapes[f"e{index}"] = ((_hv_d if index in rewritten else _rect_d)(*box), INK)
        side = 12 + 18 * columns
        return _svg(side, 6 + 18 * math.ceil(count / columns) + 6, _paths(shapes))

    def test_t0_13_strict_chains_of_1_4_and_64_transactions(self):
        for count, columns in ((1, 1), (4, 2), (64, 8)):
            with self.subTest(transactions=count):
                truth = self.grid(count, columns)
                self.source_from(truth)
                if count == 4:
                    # One step also moves an edge back onto the source.
                    texts = [self.grid(count, columns, moved=(1, (24, 6, 36.5, 18)))]
                else:
                    texts = [truth]
                for index in range(count):
                    texts.append(self.grid(count, columns, range(index + 1),
                                           moved=None if count != 4 or index >= 1
                                           else (1, (24, 6, 36.5, 18))))
                chain, final = self.compare(texts, [f"e{index}" for index in range(count)])
                self.assertTrue(final["accepted"], final["reasons"])
                self.assertEqual(len(final["roi_costs"]), count)

    def test_t0_13_later_step_raising_an_earlier_roi_is_rejected_alike(self):
        def two_inks(a_d, b_d):
            return _svg(112, 96, _paths({"A": (a_d, INK), "B": (b_d, "#3f7e9a")}))

        self.source_from(two_inks(_rect_d(20, 20, 40, 70), _rect_d(40, 20, 80, 70)))
        texts = [two_inks(_rect_d(20, 20, 40, 70), _rect_d(40, 20, 79, 70)),
                 two_inks(_hv_d(20, 20, 40, 70), _rect_d(40, 20, 79, 70)),
                 two_inks(_hv_d(20, 20, 40, 70), _rect_d(39.5, 20, 80, 70))]
        chain, final = self.compare(texts, ["A", "B"])
        self.assertFalse(final["accepted"])
        self.assertEqual(final["reasons"], ["source_color_error_increased"])
        self.assertTrue(final["global"]["accepted"])
        self.assertEqual(final["failing_rois"], [final["roi_costs"][0]["roi_xyxy"]])


def _random_scene(size, seed):
    rng = random.Random(seed)
    f = "{:.2f}".format
    parts = ['<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
             '<stop offset="0" stop-color="#d03030"/><stop offset="1" stop-color="#3030d0"/>'
             '</linearGradient></defs><g fill="#1f5e7a" fill-rule="evenodd">']
    for index in range(24):
        w, h = rng.uniform(4, size / 6), rng.uniform(4, size / 6)
        x, y = rng.uniform(2, size - w - 2), rng.uniform(2, size - h - 2)
        kind = index % 5
        if kind == 0:
            parts.append(f'<path d="M{f(x)} {f(y)} L{f(x + w)} {f(y)} L{f(x + w)} '
                         f'{f(y + h)} L{f(x)} {f(y + h)} Z"/>')
        elif kind == 1:
            parts.append(f'<path d="M{f(x)} {f(y + h / 2)} C{f(x)} {f(y)} {f(x + w)} {f(y)} '
                         f'{f(x + w)} {f(y + h / 2)} C{f(x + w)} {f(y + h)} {f(x)} '
                         f'{f(y + h)} {f(x)} {f(y + h / 2)} Z"/>')
        elif kind == 2:
            radius = min(w, h) / 2
            parts.append(f'<circle cx="{f(x + radius)}" cy="{f(y + radius)}" r="{f(radius)}"/>')
        elif kind == 3:
            fill = ' fill="url(#g)"' if index % 2 else ""
            parts.append(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" '
                         f'rx="{f(min(w, h) / 5)}"{fill}/>')
        else:
            parts.append(f'<path d="M{f(x)} {f(y)} Q{f(x + w)} {f(y)} {f(x + w)} {f(y + h)} '
                         f'T{f(x)} {f(y + h)} Z" fill="none" stroke="#c02020" '
                         f'stroke-width="{f(rng.uniform(0.5, 4))}"/>')
    parts.append("</g>")
    return parts


class WindowRenderIdentityTests(unittest.TestCase):
    """T0.14: ``window_render`` equals the crop of a full render."""

    def check(self, text, mapping, windows):
        full = ssw.full_render(text, mapping)
        modes = {}
        for window in windows:
            info = {}
            rendered = ssw.window_render(text, mapping, window, info=info)
            self.assertTrue(np.array_equal(rendered, ssw.crop(full, window)),
                            (window, info.get("mode"), info.get("region")))
            modes[info["mode"]] = modes.get(info["mode"], 0) + 1
            if info["mode"] == "full_crop":
                self.assertIsNotNone(info["fallback_reason"])
        return modes

    def test_t0_14_unit_scale_windows_equal_crops(self):
        modes = {}
        for size, seed in ((128, 1), (384, 2), (384, 3)):
            text = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" '
                    f'height="{size}" viewBox="0 0 {size} {size}">'
                    + "".join(_random_scene(size, seed)) + "</svg>")
            mapping = stage.native_mapping_record(text.encode("utf-8"), (size, size))
            self.assertEqual((mapping["scale"], mapping["translate"]), (1.0, [0.0, 0.0]))
            rng = random.Random(seed + 100)
            windows = []
            for _ in range(12):
                width, height = rng.randint(4, size // 4), rng.randint(4, size // 4)
                x0, y0 = rng.randint(0, size - width), rng.randint(0, size - height)
                windows.append((x0, y0, x0 + width, y0 + height))
            windows.append((0, 0, size, size))
            for mode, count in self.check(text, mapping, windows).items():
                modes[mode] = modes.get(mode, 0) + count
        self.assertGreater(modes.get("viewport", 0), 0)
        self.assertGreater(modes.get("full_crop", 0), 0)

    def test_t0_14_scaled_header_windows_equal_crops(self):
        # A 3000x2000 source downsized to 2048x1365 working units.
        body = "".join(_random_scene(1365, 7))
        text = ('<svg xmlns="http://www.w3.org/2000/svg" width="2048" height="1365" '
                'viewBox="0 0 2048 1365">' + body + "</svg>")
        mapping = stage.native_mapping_record(text.encode("utf-8"), (3000, 2000))
        self.assertTrue(mapping["applicable"])
        self.assertAlmostEqual(mapping["scale"], 1.46484375)
        self.assertAlmostEqual(mapping["translate"][1], 0.244140625)
        windows = [(0, 0, 64, 48), (1000, 700, 1096, 790), (2900, 1950, 3000, 2000),
                   (1500, 0, 1501, 2000)]
        modes = self.check(text, mapping, windows)
        self.assertEqual(modes, {"full_crop": len(windows)})
        region, reason = ssw.viewport_render_plan(text, mapping, windows[1])
        self.assertEqual((region, reason), (None, "mapping_not_unit_scale"))

    def test_t0_14_curve_far_from_the_origin_renders_as_in_the_full_canvas(self):
        # A closed cubic blob near the bottom of the canvas.  With the pinned
        # renderer a viewport translated onto its bound differs from the crop
        # in one antialiasing sample (C0 measurement M2), so windows must be
        # rendered from the canvas origin at the identity transform.
        blob = ("M578.8631 919.4443 C585.5912 908.5705 549.3602 951.1069 547.8247 961.9105 "
                "C556.5734 952.8074 513.7643 958.1210 502.2801 957.1353 "
                "C511.3339 962.7102 478.7890 909.2321 483.8579 920.5271 "
                "C490.3256 907.6025 505.2822 876.4047 507.9919 876.1861 "
                "C518.7539 880.3913 558.7876 889.0288 555.7893 883.5505 "
                "C553.0495 883.7326 573.9545 917.4278 578.8631 919.4443 Z")
        # The partial canvas spans less than a third of this one's width.
        text = ('<svg xmlns="http://www.w3.org/2000/svg" width="2048" height="1024" '
                f'viewBox="0 0 2048 1024"><path fill="#2e8b57" d="{blob}"/></svg>')
        mapping = stage.native_mapping_record(text.encode("utf-8"), (2048, 1024))
        windows = [(441, 840, 615, 1013), (470, 860, 600, 990), (500, 900, 520, 920)]
        modes = self.check(text, mapping, windows)
        self.assertEqual(modes, {"viewport": len(windows)})
        for window in windows:
            region, reason = ssw.viewport_render_plan(text, mapping, window)
            self.assertIsNone(reason)
            self.assertEqual(region[:2], (0, 0))

    def test_t0_14_undersized_anisotropic_arc_windows_equal_crops(self):
        # Radii 1 and 0.2 cannot span the 40 px chord, so the renderer scales
        # both by 100 (SVG arc notes F.6.6): the arc becomes half of a 200 by
        # 40 ellipse and bulges 100 px beside its chord, far beyond twice the
        # larger given radius or the chord.  Windows on the bulge must render
        # from a region that holds all of it.
        cases = {
            0: [(290, 215, 330, 265), (300, 200, 345, 280), (310, 235, 338, 245),
                (285, 210, 320, 250)],
            30: [(290, 215, 330, 265), (250, 180, 330, 300)],
        }
        for rotation, windows in cases.items():
            with self.subTest(rotation=rotation):
                text = ('<svg xmlns="http://www.w3.org/2000/svg" width="480" '
                        'height="480" viewBox="0 0 480 480"><path fill="#1f5e7a" '
                        f'd="M240 220 A1 0.2 {rotation} 0 1 240 260 Z"/></svg>')
                mapping = stage.native_mapping_record(text.encode("utf-8"), (480, 480))
                self.assertEqual(self.check(text, mapping, windows),
                                 {"viewport": len(windows)})
                root = ET.fromstring(text)
                x0, y0, x1, y1 = ssw.round_out(
                    ssw.element_native_bounds(root[0], [root], mapping))
                ys, xs = np.nonzero(ssw.full_render(text, mapping)[:, :, 3])
                # Twice the half chord from the end points stops at x = 280.
                self.assertGreater(xs.max(), 300)
                self.assertTrue(x0 <= xs.min() and xs.max() < x1
                                and y0 <= ys.min() and ys.max() < y1,
                                ((x0, y0, x1, y1), (xs.min(), ys.min(), xs.max(), ys.max())))

    def test_t0_14_rotated_arc_on_a_diagonal_chord_is_bounded(self):
        # The radius scale compares the radii with the half chord rotated by
        # -phi into the ellipse's axes (SVG arc notes F.6.5).  On a vertical
        # or horizontal chord a rotation by +phi only flips the sign of one
        # component, so the test above cannot tell them apart.  On these
        # diagonal chords +phi scales the undersized radii too little: the
        # bound then stops 20 to 39 px short of the ink, and windows on the
        # far side render from a canvas that clips the arc.
        cases = {
            30: ("M380 360 A2 12 30 0 1 404 400 Z",
                 [(436, 273, 456, 303), (403, 380, 433, 402)]),
            45: ("M380 360 A2 12 45 0 1 410 400 Z",
                 [(482, 273, 502, 303), (426, 380, 456, 402)]),
        }
        for rotation, (d, windows) in cases.items():
            with self.subTest(rotation=rotation):
                text = ('<svg xmlns="http://www.w3.org/2000/svg" width="720" '
                        'height="720" viewBox="0 0 720 720"><path fill="#1f5e7a" '
                        f'd="{d}"/></svg>')
                mapping = stage.native_mapping_record(text.encode("utf-8"), (720, 720))
                root = ET.fromstring(text)
                x0, y0, x1, y1 = ssw.round_out(
                    ssw.element_native_bounds(root[0], [root], mapping))
                ys, xs = np.nonzero(ssw.full_render(text, mapping)[:, :, 3])
                self.assertTrue(x0 <= xs.min() and xs.max() < x1
                                and y0 <= ys.min() and ys.max() < y1,
                                ((x0, y0, x1, y1), (xs.min(), ys.min(), xs.max(), ys.max())))
                self.assertEqual(self.check(text, mapping, windows),
                                 {"viewport": len(windows)})

    def test_viewport_plan_falls_back_on_layers_and_paint_servers(self):
        base = ('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" '
                'viewBox="0 0 64 64">{}</svg>')
        mapping = {"scale": 1.0, "translate": [0.0, 0.0], "source_size": [64, 64]}
        cases = {
            "attribute_transform": '<g transform="translate(1 0)"><rect x="4" y="4" width="8" height="8"/></g>',
            "attribute_opacity": '<g opacity="0.5"><rect x="4" y="4" width="8" height="8"/></g>',
            "element_use": '<defs><rect id="r" width="4" height="4"/></defs><use href="#r"/>',
            "paint_server_in_region": (
                '<defs><linearGradient id="g"><stop offset="0" stop-color="#000"/>'
                '</linearGradient></defs><rect x="4" y="4" width="8" height="8" fill="url(#g)"/>'),
        }
        for reason, body in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(ssw.viewport_render_plan(base.format(body), mapping,
                                                          (0, 0, 16, 16)), (None, reason))
        region, reason = ssw.viewport_render_plan(
            base.format('<rect x="4" y="4" width="8" height="8"/>'
                        '<rect x="40" y="40" width="8" height="8"/>'), mapping, (0, 0, 10, 10))
        self.assertEqual((region, reason), ((0, 0, 13, 13), None))

    def test_viewport_plan_uses_any_region_smaller_than_the_canvas(self):
        text = ('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" '
                'viewBox="0 0 64 64"><rect x="4" y="4" width="50" height="8"/></svg>')
        mapping = {"scale": 1.0, "translate": [0.0, 0.0], "source_size": [64, 64]}
        self.assertEqual(ssw.viewport_render_plan(text, mapping, (40, 30, 63, 60)),
                         ((0, 0, 63, 60), None))
        self.assertEqual(ssw.viewport_render_plan(text, mapping, (40, 30, 64, 64)),
                         (None, "region_is_whole_canvas"))

    def test_stroked_rect_circle_and_ellipse_bounds_hold_every_painted_pixel(self):
        # Their strokes reach half the stroke width beyond the geometry box,
        # miter joins included, so the bound stays tight; a path keeps the
        # miter allowance for its joins.
        mapping = {"scale": 1.0, "translate": [0.0, 0.0], "source_size": [128, 128]}
        stroke = ' fill="none" stroke="#1f5e7a" stroke-width="7.3"'
        shapes = {
            "rect": ('<rect x="10.3" y="12.7" width="40.2" height="30.9" '
                     'stroke-linejoin="miter" stroke-miterlimit="10"' + stroke + "/>", True),
            "round_rect": ('<rect x="70.5" y="12.25" width="38" height="30" rx="9"'
                           + stroke + "/>", True),
            "circle": ('<circle cx="30.4" cy="80.6" r="17.3"' + stroke + "/>", True),
            "ellipse": ('<ellipse cx="88.2" cy="82.9" rx="21.7" ry="11.4"' + stroke + "/>",
                        True),
            "path": ('<path d="M20 120 L40 100 L60 120" stroke-linejoin="miter"'
                     + stroke + "/>", False),
            # Square caps at dash ends stick out past half the width.
            "dashed_circle": ('<circle cx="64" cy="64" r="11" stroke-dasharray="5 4" '
                              'stroke-linecap="square"' + stroke + "/>", False),
        }
        for name, (shape, tight) in shapes.items():
            with self.subTest(shape=name):
                text = ('<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" '
                        f'viewBox="0 0 128 128">{shape}</svg>')
                root = ET.fromstring(text)
                node = root[0]
                bounds = ssw.element_native_bounds(node, [root], mapping)
                points = ssw.element_user_points(node)
                reach = (min(p[0] for p in points) - bounds[0])
                if tight:
                    self.assertAlmostEqual(reach, 7.3 / 2 + ssw.BOUNDS_MARGIN_PX)
                else:
                    self.assertGreater(reach, 7.3 / 2 * 3)
                alpha = ssw.full_render(text, mapping)[:, :, 3]
                ys, xs = np.nonzero(alpha)
                x0, y0, x1, y1 = ssw.round_out(bounds)
                self.assertTrue(x0 <= xs.min() and xs.max() < x1
                                and y0 <= ys.min() and ys.max() < y1,
                                ((x0, y0, x1, y1), (xs.min(), ys.min(), xs.max(), ys.max())))

    def test_windows_beside_stroked_circles_at_the_canvas_edge_render_partially(self):
        rings = "".join(
            f'<circle cx="{cx}" cy="{cy}" r="9.6" fill="none" stroke="#e67e22" '
            f'stroke-width="7.2"/>' for cx, cy in ((15.2, 40.3), (60.7, 14.9), (40.1, 70.4)))
        text = ('<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160" '
                f'viewBox="0 0 160 160"><rect x="90" y="90" width="50" height="50" '
                f'fill="#1f5e7a"/>{rings}</svg>')
        mapping = stage.native_mapping_record(text.encode("utf-8"), (160, 160))
        windows = [(0, 25, 32, 56), (44, 0, 78, 31), (20, 50, 60, 90), (2, 2, 70, 80)]
        self.assertEqual(self.check(text, mapping, windows), {"viewport": len(windows)})


if __name__ == "__main__":
    unittest.main()
