"""Paint chosen from a traced path's own interior (colour coherence).

A thin object's traced fill is the mean of its cluster including the
antialias rim, so the RGB-nearest paint can be a lighter ramp paint the object
does not contain.  These tests pin the evidence (the path's own visible,
rim-free interior), the protections (gradient placeholders, light overlays,
opacity, background, ramp paints, dilution guards) and the end-to-end
promise: paint changes, geometry and stacking do not.
"""
from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import clean_base

CORE = (30, 42, 51)
RAMP = (46, 57, 66)
LIGHT = (200, 205, 210)


def _box(x0, y0, x1, y1):
    return f"M{x0} {y0} H{x1} V{y1} H{x0} Z"


def _hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _run(paths, den, labels, palette, opacity=None, protected=()):
    height, width = labels.shape
    return clean_base._interior_core_paints(
        [(d, fill, 0.0, 0.0) for d, fill in paths], den, labels, palette,
        opacity or [1.0] * len(palette), width, height, protected=protected)


def _bar_scene(width=40, height=40, x0=9, x1=18, y0=5, y1=35):
    """A dark bar with one-pixel blended rim columns on white."""
    den = np.full((height, width, 3), 255.0, dtype=np.float32)
    labels = np.full((height, width), -1, dtype=np.int32)
    den[y0:y1, x0 + 1:x1 - 1] = CORE
    labels[y0:y1, x0 + 1:x1 - 1] = 0
    for x in (x0, x1 - 1):
        den[y0:y1, x] = (128, 134, 140)
        labels[y0:y1, x] = 2
    return den, labels


class InteriorCorePaintTests(unittest.TestCase):
    palette = [CORE, RAMP, LIGHT]

    def test_thin_dark_bar_takes_its_core_paint_not_the_rim_blend(self):
        den, labels = _bar_scene()
        # The tracer reported the rim-inclusive mean, which snaps to RAMP.
        result, audit = _run([(_box(9, 5, 18, 35), "#353e47")], den, labels, self.palette)
        self.assertEqual(result, {0: 0})
        self.assertEqual(audit["repainted_paths"], 1)
        record = audit["records"][0]
        self.assertEqual(record["traced_paint"], _hex(RAMP))
        self.assertEqual(record["paint"], _hex(CORE))

    def test_a_correct_traced_paint_is_left_alone(self):
        den, labels = _bar_scene()
        result, audit = _run([(_box(9, 5, 18, 35), _hex(CORE))], den, labels, self.palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["repainted_paths"], 0)

    def test_a_dither_keeps_its_averaged_paint(self):
        # A checkerboard of a dark and a light paint.  Its interior mean sits on
        # MID, far from the traced MID2, but every single pixel is about as far
        # from MID as from MID2, so the pixels give no decisive evidence.
        mid, mid2 = (115, 124, 131), (100, 108, 115)
        palette = [CORE, RAMP, LIGHT, mid, mid2]
        den = np.full((40, 60, 3), 255.0, dtype=np.float32)
        labels = np.full((40, 60), -1, dtype=np.int32)
        yy, xx = np.mgrid[4:36, 4:36]
        dark = (yy + xx) % 2 == 0
        den[4:36, 4:36] = np.where(dark[..., None], CORE, LIGHT)
        labels[4:36, 4:36] = np.where(dark, 0, 2)
        # MID is a design colour here (it has a solid area of its own), so the
        # pixel evidence, not the ramp rule, is what keeps the dither.
        den[4:20, 40:56] = mid
        labels[4:20, 40:56] = 3
        result, audit = _run([(_box(4, 4, 36, 36), _hex(mid2))], den, labels, palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_indecisive"], 1)
        # Without that solid area MID only lies between CORE and LIGHT: a ramp
        # paint, which is never chosen either.
        labels[4:20, 40:56] = -1
        result, audit = _run([(_box(4, 4, 36, 36), _hex(mid2))], den, labels, palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_ramp_target"], 1)

    def test_protected_paints_are_never_left_or_chosen(self):
        den, labels = _bar_scene()
        # The traced paint is a gradient placeholder: keep it.
        result, audit = _run([(_box(9, 5, 18, 35), "#353e47")], den, labels, self.palette,
                             protected={1})
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_protected"], 1)
        # The interior's own paint is protected (a light overlay): never chosen.
        result, _ = _run([(_box(9, 5, 18, 35), "#353e47")], den, labels, self.palette,
                         protected={0})
        self.assertNotIn(0, result.values())

    def test_only_a_paint_with_the_same_opacity_can_be_chosen(self):
        den, labels = _bar_scene()
        result, _ = _run([(_box(9, 5, 18, 35), "#353e47")], den, labels, self.palette,
                         opacity=[0.5, 1.0, 1.0])
        self.assertEqual(result, {})

    def test_long_thin_paths_still_count_their_rim_free_middle(self):
        # Three pixels wide: the rim columns erode away, the middle column stays.
        den, labels = _bar_scene(x0=9, x1=12)
        result, _ = _run([(_box(9, 5, 12, 35), "#353e47")], den, labels, self.palette)
        self.assertEqual(result, {0: 0})

    def test_paths_without_enough_interior_keep_their_traced_paint(self):
        # A 3 x 3 speck has a single rim-free pixel: too little evidence.
        den, labels = _bar_scene(x0=9, x1=12, y0=5, y1=8)
        result, audit = _run([(_box(9, 5, 12, 8), "#353e47")], den, labels, self.palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_small_interior"], 1)

    def test_paths_mostly_over_removed_background_keep_their_paint(self):
        den, labels = _bar_scene()
        labels[:, :14] = -1
        result, audit = _run([(_box(9, 5, 18, 35), "#353e47")], den, labels, self.palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_small_interior"], 1)

    def test_only_the_visible_part_of_a_covered_path_is_evidence(self):
        width = height = 40
        den = np.full((height, width, 3), 255.0, dtype=np.float32)
        labels = np.full((height, width), -1, dtype=np.int32)
        den[2:38, 2:38] = CORE
        labels[2:38, 2:38] = 0
        den[10:30, 10:30] = LIGHT
        labels[10:30, 10:30] = 2
        # The lower square's traced mean mixes both colours and snaps to RAMP;
        # its visible ring is pure CORE because the upper square hides the rest.
        paths = [(_box(2, 2, 38, 38), "#5a636b"), (_box(10, 10, 30, 30), _hex(LIGHT))]
        palette = [CORE, RAMP, LIGHT, (90, 99, 107)]
        result, _ = _run(paths, den, labels, palette)
        self.assertEqual(result.get(0), 0)
        self.assertNotIn(1, result)


def _mix(a, b, t):
    return tuple(int(round(x + t * (y - x))) for x, y in zip(a, b))


class RampTargetTests(unittest.TestCase):
    """The chosen paint must be a design colour, never a blur or antialias ramp.

    On blurred or upscaled rasters the band between two flat paints is traced
    as several ramp paints.  A band path's own interior can sit nearest
    another ramp paint; repainting it there adds a paint to the object and
    splits its selection without bringing it any closer to a design colour.
    """

    PURPLE, WHITE, RED = (106, 77, 147), (231, 224, 227), (209, 74, 91)

    def _two_blocks(self, left, right, width=60, height=40):
        den = np.full((height, width, 3), 255.0, dtype=np.float32)
        labels = np.full((height, width), -1, dtype=np.int32)
        den[:, :20], labels[:, :20] = left, 0
        den[:, 40:], labels[:, 40:] = right, 1
        return den, labels

    def test_a_ramp_band_is_not_repainted_to_another_ramp_paint(self):
        light, dark = _mix(self.PURPLE, self.WHITE, 0.62), _mix(self.PURPLE, self.WHITE, 0.35)
        palette = [self.PURPLE, self.WHITE, dark, light]
        den, labels = self._two_blocks(self.PURPLE, self.WHITE)
        # Two-pixel ramp bands; the band path's interior pixels are the lighter ramp.
        for x0, index in ((20, 2), (22, 3), (24, 2), (26, 3)):
            labels[:, x0:x0 + 2] = index
        den[:, 20:28] = light
        paths = [(_box(20, 4, 28, 36), _hex(dark))]
        result, audit = _run(paths, den, labels, palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_ramp_target"], 1)
        self.assertEqual(audit["ramp_paints"], 2)
        # The same scene where the lighter paint is a design colour with a solid
        # area of its own: then the interior evidence decides as before.
        labels[:, 28:40], den[:, 28:40] = 3, light
        result, _ = _run(paths, den, labels, palette)
        self.assertEqual(result, {0: 3})

    def test_a_flat_paint_is_not_repainted_to_a_ramp_paint(self):
        pink = _mix(self.RED, self.WHITE, 0.37)
        palette = [self.RED, self.WHITE, pink]
        den, labels = self._two_blocks(self.RED, self.WHITE)
        labels[:, 20:22] = 2
        labels[:, 22:40] = 1
        den[:, 20:22] = pink
        den[:, 22:40] = self.WHITE
        # A white-traced sliver whose interior pixels sit on the red-white ramp.
        den[4:36, 24:30] = pink
        result, audit = _run([(_box(24, 4, 30, 36), _hex(self.WHITE))], den, labels, palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_ramp_target"], 1)

    def test_a_design_colour_between_two_others_is_a_target_where_it_has_solid_area(self):
        # MAGENTA is the exact midpoint of two other design colours, as in
        # palettes built by interpolation.  A thin MAGENTA bar traced as its
        # lighter rim blend takes MAGENTA when MAGENTA is also a solid fill
        # somewhere; when the bar is MAGENTA's only appearance the paint cannot
        # be told from a ramp, so the traced paint stays.
        red, violet = (247, 37, 133), (114, 9, 183)
        magenta = _mix(red, violet, 0.5)
        rim = _mix(magenta, (255, 255, 255), 0.35)
        palette = [red, violet, magenta, rim]
        den = np.full((40, 60, 3), 255.0, dtype=np.float32)
        labels = np.full((40, 60), -1, dtype=np.int32)
        den[4:36, 40:46], labels[4:36, 40:46] = red, 0
        den[4:36, 50:56], labels[4:36, 50:56] = violet, 1
        den[5:35, 10:12], labels[5:35, 10:12] = magenta, 2
        for x in (9, 12):
            den[5:35, x], labels[5:35, x] = _mix(magenta, (255, 255, 255), 0.5), 3
        paths = [(_box(9, 5, 13, 35), _hex(rim))]
        result, audit = _run(paths, den, labels, palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_ramp_target"], 1)
        den[4:36, 20:30], labels[4:36, 20:30] = magenta, 2
        result, _ = _run(paths, den, labels, palette)
        self.assertEqual(result, {0: 2})

    def test_ramp_paints_are_bands_on_a_segment_between_two_paints(self):
        light = _mix(self.PURPLE, self.WHITE, 0.5)
        off_line = (light[0] + 30, light[1] - 30, light[2])
        den, labels = self._two_blocks(self.PURPLE, self.WHITE)
        labels[:, 20:22] = 2
        labels[:, 22:24] = 3
        self.assertEqual(clean_base._ramp_paints(
            [self.PURPLE, self.WHITE, light, off_line], [1.0] * 4, labels), {2})
        # A solid area makes the same colour a design colour.
        labels[:, 24:40] = 2
        self.assertEqual(clean_base._ramp_paints(
            [self.PURPLE, self.WHITE, light, off_line], [1.0] * 4, labels), set())
        # Only paints of the same opacity span a ramp.
        labels[:, 24:40] = -1
        self.assertEqual(clean_base._ramp_paints(
            [self.PURPLE, self.WHITE, light, off_line], [0.5, 0.5, 1.0, 1.0], labels), set())


class DilutionGuardTests(unittest.TestCase):
    """A repaint must undo dilution, never add it.

    The rim of a thin object mixes its ink with what lies around it, so the
    traced paint sits between the ink and the surroundings and the right
    repaint moves away from them.  When the interior is not the object's ink
    (the counter of a glyph too thin to hold a pure pixel, a small junction in
    a halo path, noise between two near-identical paints) the move goes towards
    the surroundings or sideways, or the path's whole visible area gets worse.
    Then the traced paint stays; otherwise one glyph of a wordmark ends up in a
    lighter paint of its own and Select Same Fill misses it.
    """

    INK, PALE, HALO = (35, 70, 110), (150, 170, 195), (110, 135, 165)

    def test_a_glyph_too_thin_to_hold_its_ink_keeps_the_ink(self):
        # A "0" whose one-pixel strokes are already diluted by the page and
        # whose only rim-free pixels are its pale counter.  PALE is a design
        # colour (it has a solid area), and the interior evidence for it is
        # decisive, but moving the glyph to PALE moves it towards the page.
        palette = [self.INK, self.PALE]
        den = np.full((40, 60, 3), 255.0, dtype=np.float32)
        labels = np.full((40, 60), -1, dtype=np.int32)
        den[4:20, 40:56], labels[4:20, 40:56] = self.PALE, 1
        den[5:35, 8:13], labels[5:35, 8:13] = (90, 110, 140), 0
        den[6:34, 9:12], labels[6:34, 9:12] = (175, 190, 210), 1
        result, audit = _run([(_box(8, 5, 13, 35), _hex(self.INK))], den, labels, palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_not_away_from_surroundings"], 1)

    def test_a_halo_that_only_touches_a_stroke_keeps_its_halo_paint(self):
        # A halo path of one-pixel lines with a small solid junction of ink: the
        # junction is the only interior and it is pure ink, but the path is
        # mostly halo, so painting all of it in ink makes it worse overall.
        palette = [self.INK, self.HALO]
        den = np.full((40, 40, 3), 255.0, dtype=np.float32)
        labels = np.full((40, 40), -1, dtype=np.int32)
        for x in (10, 21):
            den[5:35, x], labels[5:35, x] = self.HALO, 1
        den[18:22, 14:18], labels[18:22, 14:18] = self.INK, 0
        d = "M10 5 H11 V35 H10 Z M21 5 H22 V35 H21 Z M14 18 H18 V22 H14 Z"
        result, audit = _run([(d, _hex(self.HALO))], den, labels, palette)
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_whole_area_prefers_traced"], 1)

    def test_noise_between_two_near_identical_paints_is_not_a_repaint(self):
        # Two near-identical dark paints, as compression noise splits one design
        # colour into.  The interior is nearer the other one, but the move is
        # sideways to the page: it undoes no dilution, so the path keeps its paint.
        first, second = (41, 70, 106), (47, 69, 95)
        den = np.full((40, 40, 3), 255.0, dtype=np.float32)
        labels = np.full((40, 40), -1, dtype=np.int32)
        den[5:35, 10:17], labels[5:35, 10:17] = second, 1
        for x in (9, 17):
            den[5:35, x], labels[5:35, x] = _mix(second, (255, 255, 255), 0.5), 1
        result, audit = _run([(_box(9, 5, 18, 35), _hex(first))], den, labels, [first, second])
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_not_away_from_surroundings"], 1)

    def test_a_path_with_nothing_around_it_keeps_its_paint(self):
        # Without surroundings there is no rim blend to undo.
        den = np.full((20, 20, 3), CORE, dtype=np.float32)
        labels = np.zeros((20, 20), dtype=np.int32)
        result, audit = _run([(_box(0, 0, 20, 20), _hex(RAMP))], den, labels, [CORE, RAMP, LIGHT])
        self.assertEqual(result, {})
        self.assertEqual(audit["kept_not_away_from_surroundings"], 1)

    def test_undoing_a_rim_blend_moves_straight_away_from_the_surroundings(self):
        den, labels = _bar_scene()
        result, audit = _run([(_box(9, 5, 18, 35), "#353e47")], den, labels,
                             [CORE, RAMP, LIGHT])
        self.assertEqual(result, {0: 0})
        move = float(np.sqrt(((np.asarray(CORE) - np.asarray(RAMP)) ** 2).sum()))
        self.assertAlmostEqual(audit["records"][0]["away_from_surroundings"], move, delta=0.5)


class RepaintedInkAccountingTests(unittest.TestCase):
    """A repainted path still covers the pixels of the paint it was traced as."""

    def test_traced_ink_of_a_repainted_path_is_not_recovered_twice(self):
        labels = np.zeros((20, 20), dtype=np.int32)
        labels[5:15, 5:15] = 1
        visible = np.ones((20, 20), dtype=bool)
        owned = np.zeros((20, 20), dtype=bool)
        owned[:, :3] = True
        regions = [{"mask": owned}]
        repainted = [{"color": 0, "raw": "M0 0Z"},
                     {"color": 0, "raw": "M5 5Z", "traced_color": 1}]
        recovered, pixels = clean_base._recover_unowned_gradient_residuals(
            repainted, labels, visible, regions, 3)
        self.assertEqual((recovered, pixels), ([], 0))
        # Without that provenance the same ink looks omitted and is re-traced.
        untagged = [{"color": 0, "raw": "M0 0Z"}, {"color": 0, "raw": "M5 5Z"}]
        recovered, _ = clean_base._recover_unowned_gradient_residuals(
            untagged, labels, visible, regions, 3)
        self.assertEqual([item["color"] for item in recovered], [1])


class InteriorCorePaintBuildTests(unittest.TestCase):
    """The whole clean base: paint changes, path geometry and count do not."""

    HUES = ["#e63946", "#f4a261", "#e9c46a", "#8ab17d", "#2a9d8f", "#4cc9f0",
            "#4361ee", "#7209b7", "#b5179e", "#f72585", "#6d597a", "#a7c957"]

    def _chart(self, folder):
        from svg_renderer import render_svg_reference

        circles, rings = [], []
        for index, colour in enumerate(self.HUES):
            row, col = divmod(index, 4)
            cx, cy = 40 + col * 58.7, 52 + row * 76.3
            circles.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="22" fill="{colour}"/>')
            rings.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="23.3" fill="none" '
                         f'stroke="#1e2a33" stroke-width="2.4"/>')
        svg = folder / "chart.svg"
        svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" '
                       'viewBox="0 0 256 256">' + "".join(circles) + "".join(rings) + "</svg>",
                       encoding="utf-8")
        png = folder / "chart.png"
        render_svg_reference(svg, png, width=256, background="#ffffff")
        return png

    @staticmethod
    def _paths(svg_text):
        found = []
        for group in re.finditer(r'<g [^>]*fill="(#[0-9a-f]{6})"[^>]*>(.*?)</g>', svg_text, re.S):
            found += [(d, group.group(1)) for d in re.findall(r'<path d="([^"]+)"', group.group(2))]
        return found

    def test_outline_rings_share_one_paint_and_geometry_is_unchanged(self):
        from vector_cleanroom import render_svg_png

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            png = self._chart(td)
            options = dict(geometry="off", strokes="off", gradients="off")
            with patch.object(clean_base, "_interior_core_paints", return_value=({}, {})):
                clean_base.build_clean_base(png, td / "traced.svg", **options)
            stats = clean_base.build_clean_base(png, td / "core.svg", **options)
            traced = self._paths((td / "traced.svg").read_text(encoding="utf-8"))
            core = self._paths((td / "core.svg").read_text(encoding="utf-8"))
            self.assertEqual(sorted(d for d, _ in traced), sorted(d for d, _ in core))
            self.assertGreater(stats.palette_audit["interior_core_paint"]["repainted_paths"], 0)

            def dark(paths):
                return [fill for _, fill in paths
                        if max(int(fill[i:i + 2], 16) for i in (1, 3, 5)) < 100]

            # The ring colour is the only dark design colour in the chart.
            before, after = dark(traced), dark(core)
            self.assertEqual(len(before), len(after))
            self.assertGreater(after.count("#1e2a33"), before.count("#1e2a33"))
            self.assertGreaterEqual(after.count("#1e2a33"), 0.75 * len(after))
            # Same coverage: the rendered alpha is identical.
            alphas = []
            for name in ("traced", "core"):
                out = td / f"{name}.png"
                self.assertTrue(render_svg_png(td / f"{name}.svg", out, size=256))
                alphas.append(np.asarray(Image.open(out).convert("RGBA"))[:, :, 3])
            np.testing.assert_array_equal(alphas[0], alphas[1])


if __name__ == "__main__":
    unittest.main()
