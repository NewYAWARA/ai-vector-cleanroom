"""Designer fidelity metrics on hand-made truth/output SVG pairs (no converter output)."""
import base64
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import benchmark_fidelity
from benchmark_fidelity import EXACT_PX, _path_economics, evaluate_raster, format_table, summarize

TRUTH_HEAD = '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'
_PNG = io.BytesIO()
Image.new("RGB", (2, 2), "#808080").save(_PNG, format="PNG")
PNG_B64 = base64.b64encode(_PNG.getvalue()).decode("ascii")
TARGETS = {"circle", "ellipse", "rect", "round_rect"}
RING = ('<path fill="#24604c" fill-rule="evenodd" d="M48 128 A80 80 0 1 0 208 128 A80 80 0 1 0 48 128 Z '
        'M88 128 A40 40 0 1 0 168 128 A40 40 0 1 0 88 128 Z"/>')


def truth_svg(*bodies, defs=""):
    groups = "".join(f'<g id="object-{index:02d}">{body}</g>' for index, body in enumerate(bodies, 1))
    return TRUTH_HEAD + defs + groups + "</svg>"


def working_svg(width, body):
    """Shaped like a handoff working.svg: hidden raster reference, helper layer, resources, metadata."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width}" height="{width}" viewBox="0 0 {width} {width}" '
            'data-handoff-status="complete-candidate-for-editing-not-final">'
            '<desc id="handoff-working-note">candidate</desc>'
            '<g id="handoff-source-reference" data-handoff-role="raster-reference" style="display:none">'
            f'<image x="0" y="0" width="{width}" height="{width}" preserveAspectRatio="none" opacity="0.35" '
            f'xlink:href="data:image/png;base64,{PNG_B64}"/></g>'
            '<defs><clipPath id="unused-clip"><rect x="0" y="0" width="5" height="5"/></clipPath></defs>'
            + body +
            f'<path id="hidden-debris" d="M0 0 H{width} V{width} Z" fill="#ff0000" display="none"/>'
            '<g data-handoff-role="guides" fill="none" stroke="#d94828"><rect x="1" y="1" width="30" height="30"/></g>'
            '<metadata id="designer-handoff-metadata">{}</metadata></svg>')


def meta(index, kind, paint, *, target="auto", counterexample=None):
    return {"id": f"object-{index:02d}", "kind": kind, "params": {}, "paint": paint,
            "regular_target": (kind if kind in TARGETS else None) if target == "auto" else target,
            "counterexample": counterexample}


def tasks(*items):
    return [{"id": f"t{index}", "kind": kind, "object": f"object-{number:02d}", "note": ""}
            for index, (kind, number) in enumerate(items, 1)]


def polygon_path(points):
    return "M" + " L".join(f"{x:.3f} {y:.3f}" for x, y in points) + " Z"


class FidelityTestCase(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.folder = Path(self._folder.name)

    def tearDown(self):
        self._folder.cleanup()

    def evaluate(self, name, truth, output, *, width=128, objects=None, task_list=(), symmetry=None, raster=None,
                 status="measured", scratch=None):
        truth_path, output_path = self.folder / f"{name}-truth.svg", self.folder / f"{name}-working.svg"
        truth_path.write_text(truth, encoding="utf-8")
        output_path.write_text(output, encoding="utf-8")
        case = {"id": name, "tasks": list(task_list), "symmetry": symmetry}
        if objects is not None:
            case["objects"] = objects
        row = evaluate_raster(truth_path, output_path, width=width, case=case,
                              raster=raster if raster is not None else {"variant": "clean", "width": width},
                              scratch=scratch)
        json.dumps(row)  # rows must be serialisable for the harness
        self.assertEqual(row["status"], status)
        return row

    @staticmethod
    def categories(row):
        return {task["object"] + ":" + task["kind"]: task["category"] for task in row["tasks"]}


class ShapeTests(FidelityTestCase):
    def test_native_circle_matches_exactly_and_helpers_are_ignored(self):
        row = self.evaluate("native", truth_svg('<circle cx="128" cy="128" r="80" fill="#14624d"/>'),
                            working_svg(128, '<circle id="disk" cx="64" cy="64" r="40" fill="#14624d"/>'),
                            objects=[meta(1, "circle", "#14624d")],
                            task_list=tasks(("edit_radius", 1), ("recolor", 1), ("delete", 1)))
        item = row["objects"][0]
        self.assertEqual(item["shape_class"], "native")
        self.assertTrue(item["native_same_kind"] and item["true_shape"])
        self.assertLessEqual(item["boundary_dev_max_px"], 0.25)
        self.assertLessEqual(item["shape_dev_max_px"], 0.25)
        self.assertAlmostEqual(item["param_error_px"], 0.0, places=4)
        self.assertEqual(item["elements"], [{"index": 0, "tag": "circle", "id": "disk"}])
        self.assertEqual((item["anchors"], item["truth_anchors"]), (4, 4))
        self.assertEqual(item["colour"]["max_delta_e"], 0.0)
        self.assertGreaterEqual(item["visible_coverage"], 0.999)
        self.assertAlmostEqual(item["truth_visible_area_px"], math.pi * 40 ** 2, delta=0.01 * math.pi * 40 ** 2)
        self.assertFalse(item["split_needed"])
        # Reference image, guide layer, clip resources and hidden debris are not artwork.
        self.assertEqual(row["case_level"]["output_drawables"], 1)
        self.assertEqual(row["extra_elements"], [])
        self.assertEqual(set(self.categories(row).values()), {"direct"})

    def test_lumpy_path_is_irregular_with_measured_deviation(self):
        points = []
        for step in range(120):
            angle = 2 * math.pi * step / 120
            radius = 40 + 1.5 * math.sin(5 * angle)
            points.append((64 + radius * math.cos(angle), 64 + radius * math.sin(angle)))
        row = self.evaluate("lumpy", truth_svg('<circle cx="128" cy="128" r="80" fill="#14624d"/>'),
                            working_svg(128, f'<path d="{polygon_path(points)}" fill="#14624d"/>'),
                            objects=[meta(1, "circle", "#14624d")], task_list=tasks(("edit_radius", 1)))
        item = row["objects"][0]
        self.assertEqual(item["shape_class"], "irregular")
        self.assertFalse(item["native_same_kind"] or item["true_shape"])
        self.assertGreater(item["boundary_dev_max_px"], EXACT_PX)
        self.assertAlmostEqual(item["boundary_dev_max_px"], 1.5, delta=0.3)
        self.assertEqual(item["anchors"], 120)
        self.assertEqual(self.categories(row)["object-01:edit_radius"], "redraw_needed")

    def test_rounded_rect_as_slanted_twelve_segment_path(self):
        # Truth corners have radius 12 px at 128 px; the top edge rises 0.4 px and the
        # right edge is a cubic whose handles lie on its chord.
        data = ("M32 31 L70 31.2 L96 31.4 C102.6 31.4 108 36.4 108 43 C108 55 108 70 108 85 "
                "C108 91.6 102.6 97 96 97 L77 97 L58 97 L32 97 C25.4 97 20 91.6 20 85 "
                "L20 64 L20 43 C20 36.4 25.4 31 32 31 Z")
        row = self.evaluate("slanted", truth_svg('<rect x="40" y="62" width="176" height="132" rx="24" fill="#bd583a"/>'),
                            working_svg(128, f'<path d="{data}" fill="#bd583a"/>'),
                            objects=[meta(1, "round_rect", "#bd583a")], task_list=tasks(("edit_radius", 1)))
        item = row["objects"][0]
        self.assertEqual(item["near_axis_misaligned"], 2)
        self.assertEqual(item["straight_coded_as_curve"], 1)
        self.assertEqual((item["truth_near_axis_misaligned"], item["truth_straight_coded_as_curve"]), (0, 0))
        self.assertEqual((item["anchors"], item["truth_anchors"]), (12, 8))
        self.assertFalse(item["native_same_kind"])
        self.assertIn(item["shape_class"], ("true_path", "irregular"))
        self.assertEqual(self.categories(row)["object-01:edit_radius"], "redraw_needed")

    def test_truth_path_features_are_a_baseline_not_a_defect(self):
        # The truth itself codes a straight run as a cubic and has a 0.33 degree bottom edge (like n02's squircle).
        data = "M40 60 C80 60 120 60 160 60 C200 60 216 76 216 116 L216 200 L40 201 Z"
        row = self.evaluate("truth-economics", truth_svg(f'<path d="{data}" fill="#6a4c93"/>'),
                            working_svg(128, f'<path transform="scale(0.5)" d="{data}" fill="#6a4c93"/>'),
                            objects=[meta(1, "path", "#6a4c93")])
        item = row["objects"][0]
        self.assertEqual((item["straight_coded_as_curve"], item["truth_straight_coded_as_curve"]), (1, 1))
        self.assertEqual((item["near_axis_misaligned"], item["truth_near_axis_misaligned"]), (1, 1))
        self.assertEqual(item["shape_class"], "true_path")
        total = summarize([{**row, "suite": "counterexamples"}])["all"]
        self.assertEqual((total["straight_coded_as_curve"], total["straight_coded_as_curve_excess"],
                          total["near_axis_misaligned"], total["near_axis_misaligned_excess"]), (1, 0, 1, 0))
        rows = {line.split("|")[1].strip(): line.split("|")[2].strip() for line in format_table(
            summarize([{**row, "suite": "counterexamples"}])).splitlines()[2:]}
        self.assertEqual((rows["straight-coded curves over truth"], rows["near-axis misaligned over truth"]), ("0", "0"))

    def test_rotated_truth_primitives_compare_after_transforms(self):
        truth_rect = truth_svg('<rect x="64" y="72" width="128" height="112" rx="16" '
                               'transform="rotate(-15 128 128)" fill="#6a4c93"/>')
        objects = [meta(1, "round_rect", "#6a4c93")]
        same = self.evaluate("rotated-rect", truth_rect,
                             working_svg(128, '<g transform="translate(64 64) rotate(-15)">'
                                              '<rect x="-32" y="-28" width="64" height="56" rx="8" fill="#6a4c93"/></g>'),
                             objects=objects)["objects"][0]
        self.assertEqual(same["shape_class"], "native")
        self.assertLess(same["param_error_px"], 0.01)
        unrotated = self.evaluate("unrotated-rect", truth_rect,
                                  working_svg(128, '<rect x="32" y="36" width="64" height="56" rx="8" fill="#6a4c93"/>'),
                                  objects=objects)["objects"][0]
        self.assertTrue(unrotated["native_same_kind"])
        self.assertEqual(unrotated["shape_class"], "irregular")
        self.assertGreater(unrotated["param_error_px"], 5.0)
        # The same ellipse written with swapped radii and a rotation 90 degrees later.
        ellipse = self.evaluate("rotated-ellipse",
                                truth_svg('<ellipse cx="128" cy="128" rx="88" ry="48" transform="rotate(-25 128 128)" fill="#286e9b"/>'),
                                working_svg(128, '<ellipse cx="64" cy="64" rx="24" ry="44" transform="rotate(65 64 64)" fill="#286e9b"/>'),
                                objects=[meta(1, "ellipse", "#286e9b")])["objects"][0]
        self.assertEqual(ellipse["shape_class"], "native")
        self.assertLess(ellipse["param_error_px"], 0.01)
        self.assertLessEqual(ellipse["boundary_dev_max_px"], 0.25)
        # A nested <svg> viewport maps its user units like a transform does.
        nested = self.evaluate("nested-svg", truth_svg('<circle cx="128" cy="128" r="80" fill="#14624d"/>'),
                               working_svg(128, '<svg x="0" y="0" width="128" height="128" viewBox="0 0 256 256">'
                                                '<circle cx="128" cy="128" r="80" fill="#14624d"/></svg>'),
                               objects=[meta(1, "circle", "#14624d")])["objects"][0]
        self.assertEqual(nested["shape_class"], "native")
        self.assertAlmostEqual(nested["param_error_px"], 0.0, places=4)

    def test_lower_circle_traced_only_where_it_shows_is_not_its_true_shape(self):
        # The right half of the circle hides under a rect: a half disk matches every visible pixel
        # but is not a circle whose radius can be edited.
        truth = truth_svg('<circle cx="128" cy="128" r="80" fill="#397d9d"/>',
                          '<rect x="128" y="0" width="128" height="256" fill="#ba533b"/>')
        objects = [meta(1, "circle", "#397d9d"), meta(2, "rect", "#ba533b")]
        upper = '<rect id="upper" x="64" y="0" width="64" height="128" fill="#ba533b"/>'
        work = tasks(("edit_radius", 1), ("move", 2))
        half = self.evaluate("half-disk", truth, working_svg(128, '<path id="half" d="M64 24 A40 40 0 0 0 64 104 Z" '
                                                                  'fill="#397d9d"/>' + upper),
                             objects=objects, task_list=work)
        item = half["objects"][0]
        self.assertLessEqual(item["boundary_dev_max_px"], 0.25)  # visibly identical
        self.assertAlmostEqual(item["shape_dev_max_px"], 40.0, delta=1.0)
        self.assertEqual((item["shape_class"], item["true_shape"]), ("irregular", False))
        self.assertEqual(self.categories(half), {"object-01:edit_radius": "redraw_needed", "object-02:move": "redraw_needed"})
        whole = self.evaluate("whole-disk", truth, working_svg(128, '<circle id="full" cx="64" cy="64" r="40" '
                                                                    'fill="#397d9d"/>' + upper),
                              objects=objects, task_list=work)
        self.assertEqual(whole["objects"][0]["shape_class"], "native")
        self.assertEqual(set(self.categories(whole).values()), {"direct"})

    def test_native_plate_seen_through_a_ring_hole_stays_native(self):
        # Like c02: the inner disk has the plate's paint and is drawn as the ring's hole, so the
        # plate shows there. The plate is still a perfect rounded rect; the inner disk is missing
        # and recolouring the plate would recolour it too.
        truth = truth_svg('<rect x="24" y="24" width="208" height="208" rx="44" fill="#3a7d5c"/>',
                          '<circle cx="112" cy="112" r="52" fill="#f4ead5"/>',
                          '<circle cx="112" cy="112" r="34" fill="#3a7d5c"/>',
                          '<path d="M150 150 L196 196" fill="none" stroke="#f4ead5" stroke-width="18" stroke-linecap="round"/>')
        objects = [meta(1, "round_rect", "#3a7d5c"), meta(2, "circle", "#f4ead5"), meta(3, "circle", "#3a7d5c"),
                   meta(4, "stroke", "#f4ead5")]
        plate = '<rect id="plate" x="12" y="12" width="104" height="104" rx="22" fill="#3a7d5c"/>'
        handle = '<path id="handle" d="M75 75 L98 98" fill="none" stroke="#f4ead5" stroke-width="9" stroke-linecap="round"/>'
        ring = ('<path id="ring" fill="#f4ead5" fill-rule="evenodd" d="M30 56 A26 26 0 1 0 82 56 A26 26 0 1 0 30 56 Z '
                'M39 56 A17 17 0 1 0 73 56 A17 17 0 1 0 39 56 Z"/>')
        work = tasks(("edit_radius", 1), ("edit_radius", 2), ("recolor", 1), ("recolor", 4))
        row = self.evaluate("plate-ring", truth, working_svg(128, plate + ring + handle), objects=objects, task_list=work)
        plate_item, ring_item, inner, _ = row["objects"]
        self.assertEqual((plate_item["shape_class"], plate_item["param_error_px"]), ("native", 0.0))
        self.assertGreater(plate_item["boundary_dev_max_px"], 5.0)  # visible ownership still differs
        self.assertEqual(ring_item["shape_class"], "irregular")  # a ring is not the full disk
        self.assertEqual(inner["shape_class"], "missing")
        self.assertEqual([item["object"] for item in plate_item["paints_other_objects"]], ["object-03"])
        self.assertEqual([item["object"] for item in inner["painted_by_others"]], ["object-01"])
        self.assertEqual(self.categories(row), {"object-01:edit_radius": "direct", "object-02:edit_radius": "redraw_needed",
                                                "object-01:recolor": "redraw_needed", "object-04:recolor": "direct"})
        disks = '<circle cx="56" cy="56" r="26" fill="#f4ead5"/><circle cx="56" cy="56" r="17" fill="#3a7d5c"/>'
        ideal = self.evaluate("plate-disks", truth, working_svg(128, plate + disks + handle), objects=objects, task_list=work)
        self.assertEqual([item["shape_class"] for item in ideal["objects"]], ["native", "native", "native", "true_path"])
        self.assertEqual(set(self.categories(ideal).values()), {"direct"})


class StructureTests(FidelityTestCase):
    def test_fragments_need_two_clicks(self):
        row = self.evaluate("fragments", truth_svg('<rect x="48" y="64" width="160" height="128" fill="#286e9b"/>'),
                            working_svg(128, '<path id="left" d="M24 32 H64 V96 H24 Z" fill="#286e9b"/>'
                                             '<path id="right" d="M64 32 H104 V96 H64 Z" fill="#286e9b"/>'),
                            objects=[meta(1, "rect", "#286e9b")], task_list=tasks(("recolor", 1), ("edit_radius", 1)))
        item = row["objects"][0]
        self.assertEqual(item["shape_class"], "fragmented")
        self.assertEqual([element["id"] for element in item["elements"]], ["left", "right"])
        self.assertEqual((item["select_clicks"], item["isolation_needed"]), (2, False))
        self.assertGreaterEqual(item["visible_coverage"], 0.99)
        self.assertEqual(self.categories(row), {"object-01:recolor": "extra_selection",
                                                "object-01:edit_radius": "redraw_needed"})

    def test_group_mixing_two_objects_needs_isolation(self):
        truth = truth_svg('<rect x="24" y="40" width="88" height="176" fill="#23695a"/>',
                          '<rect x="144" y="40" width="88" height="176" fill="#d39533"/>')
        objects = [meta(1, "rect", "#23695a"), meta(2, "rect", "#d39533")]
        a = '<rect id="a" x="12" y="20" width="44" height="88" fill="#23695a"/>'
        b = '<rect id="b" x="72" y="20" width="44" height="88" fill="#d39533"/>'
        mixed = self.evaluate("mixed", truth, working_svg(128, f'<g id="layer">{a}{b}</g>'),
                              objects=objects, task_list=tasks(("recolor", 1)))
        nested = self.evaluate("nested", truth, working_svg(128, f'<g id="outer"><g id="ga">{a}</g><g id="gb">{b}</g></g>'),
                               objects=objects, task_list=tasks(("recolor", 1)))
        separate = self.evaluate("separate", truth, working_svg(128, f'<g id="ga">{a}</g>{b}'),
                                 objects=objects, task_list=tasks(("recolor", 1)))
        for row in (mixed, nested):
            item = row["objects"][0]
            self.assertEqual(item["shape_class"], "native")
            self.assertTrue(item["isolation_needed"])
            self.assertEqual(item["select_clicks"], 2)
            self.assertEqual(row["tasks"][0]["category"], "extra_selection")
        item = separate["objects"][0]
        self.assertEqual((item["select_clicks"], item["isolation_needed"]), (1, False))
        self.assertEqual(separate["tasks"][0]["category"], "direct")

    def test_debris_in_the_same_group_does_not_need_isolation(self):
        row = self.evaluate("speck", truth_svg('<circle cx="128" cy="128" r="80" fill="#14624d"/>'),
                            working_svg(128, '<g id="layer"><circle cx="64" cy="64" r="40" fill="#14624d"/>'
                                             '<rect id="speck" x="120" y="120" width="0.5" height="0.5" fill="#14624d"/></g>'),
                            objects=[meta(1, "circle", "#14624d")], task_list=tasks(("recolor", 1), ("move", 1)))
        item = row["objects"][0]
        self.assertEqual((item["select_clicks"], item["isolation_needed"]), (1, False))
        self.assertEqual(set(self.categories(row).values()), {"direct"})
        self.assertEqual([(extra["id"], extra["debris"]) for extra in row["extra_elements"]], [("speck", True)])
        self.assertEqual((row["case_level"]["extra_elements"], row["case_level"]["debris_elements"]), (1, 1))

    def test_white_cover_over_hole_is_extra_element(self):
        row = self.evaluate("hole", truth_svg(RING),
                            working_svg(128, '<circle id="disk" cx="64" cy="64" r="40" fill="#24604c"/>'
                                             '<circle id="cover" cx="64" cy="64" r="20" fill="#ffffff"/>'),
                            objects=[meta(1, "path", "#24604c")])
        item = row["objects"][0]
        self.assertEqual([element["id"] for element in item["elements"]], ["disk"])
        self.assertEqual(item["truth_anchors"], 8)  # two half-circle arcs per contour
        self.assertGreaterEqual(item["visible_coverage"], 0.99)
        self.assertGreaterEqual(item["visible_precision"], 0.99)
        self.assertLessEqual(item["boundary_dev_max_px"], 0.5)
        self.assertEqual(item["shape_class"], "irregular")  # a disk plus a cover is not the ring itself
        self.assertEqual(item["colour"]["output_paints"], ["#24604c"])
        self.assertEqual([(extra["id"], extra["inside_object"], extra["debris"]) for extra in row["extra_elements"]],
                         [("cover", "object-01", False)])
        self.assertEqual(row["case_level"]["extra_elements"], 1)
        self.assertAlmostEqual(row["case_level"]["extra_visible_area_px"], math.pi * 20 ** 2, delta=0.03 * math.pi * 400)

    def test_cover_faking_a_hole_must_move_with_its_object(self):
        disk = '<circle id="disk" cx="64" cy="64" r="40" fill="#24604c"/>'
        cover = '<circle id="cover" cx="64" cy="64" r="20" fill="#ffffff"/>'
        work = tasks(("move", 1), ("delete", 1), ("recolor", 1))
        loose = self.evaluate("cover-loose", truth_svg(RING), working_svg(128, disk + cover),
                              objects=[meta(1, "path", "#24604c")], task_list=work)
        self.assertEqual(self.categories(loose), {"object-01:move": "extra_selection", "object-01:delete": "extra_selection",
                                                  "object-01:recolor": "direct"})
        move = loose["tasks"][0]
        self.assertEqual((move["select_clicks"], [item["id"] for item in move["moves_with"]]), (2, ["cover"]))
        grouped = self.evaluate("cover-grouped", truth_svg(RING), working_svg(128, f'<g id="ring">{disk}{cover}</g>'),
                                objects=[meta(1, "path", "#24604c")], task_list=work)
        # One click takes the disk and its cover; recolouring needs the disk alone.
        self.assertEqual(self.categories(grouped), {"object-01:move": "direct", "object-01:delete": "direct",
                                                    "object-01:recolor": "extra_selection"})

    def test_occlusion_move_needs_redraw_only_when_lower_output_stops(self):
        truth = truth_svg('<rect x="40" y="40" width="120" height="120" fill="#397d9d"/>',
                          '<rect x="100" y="100" width="120" height="120" fill="#ba533b"/>')
        objects = [meta(1, "rect", "#397d9d"), meta(2, "rect", "#ba533b")]
        upper = '<rect id="upper" x="50" y="50" width="60" height="60" fill="#ba533b"/>'
        work = tasks(("move", 2), ("delete", 2), ("recolor", 2))
        stopped = self.evaluate("stopped", truth, working_svg(128, '<path id="lower" d="M20 20 H80 V50 H50 V80 H20 Z" '
                                                                   'fill="#397d9d"/>' + upper),
                                objects=objects, task_list=work)
        complete = self.evaluate("complete", truth, working_svg(128, '<rect id="lower" x="20" y="20" width="60" '
                                                                     'height="60" fill="#397d9d"/>' + upper),
                                 objects=objects, task_list=work)
        lower = stopped["objects"][0]
        self.assertLessEqual(lower["boundary_dev_max_px"], 0.25)  # every visible pixel matches
        self.assertEqual(lower["shape_class"], "irregular")  # but the L shape is not the rect
        self.assertEqual(self.categories(stopped), {"object-02:move": "redraw_needed", "object-02:delete": "redraw_needed",
                                                    "object-02:recolor": "direct"})
        self.assertLess(stopped["tasks"][0]["revealed"][0]["output_coverage"], 0.1)
        self.assertEqual(complete["objects"][0]["shape_class"], "native")
        self.assertEqual(set(self.categories(complete).values()), {"direct"})
        self.assertGreaterEqual(complete["tasks"][0]["revealed"][0]["output_coverage"], 0.99)

    def test_thin_occluder_over_a_slot_needs_redraw_at_every_width(self):
        # A 4-unit stroke (2 px at 128) over a rect whose output has a slot exactly under the stroke.
        truth = truth_svg('<rect x="40" y="40" width="176" height="176" fill="#397d9d"/>',
                          '<path d="M128 20 V236" fill="none" stroke="#ba533b" stroke-width="4"/>')
        objects = [meta(1, "rect", "#397d9d"), meta(2, "stroke", "#ba533b")]
        for width in (128, 384):  # the old 1 px erosion skipped this at 128 px but caught it at 384 px
            s = width / 256
            line = (f'<path id="line" d="M{128 * s} {20 * s} V{236 * s}" fill="none" stroke="#ba533b" '
                    f'stroke-width="{4 * s}"/>')
            low, high, near, far = 126 * s, 130 * s, 40 * s, 216 * s
            slot = (f'<path id="lower" d="M{near} {near} H{low} V{far} H{near} Z M{high} {near} H{far} V{far} H{high} Z" '
                    'fill="#397d9d"/>')
            whole = f'<rect id="lower" x="{near}" y="{near}" width="{far - near}" height="{far - near}" fill="#397d9d"/>'
            work = tasks(("move", 2), ("delete", 2))
            slotted = self.evaluate(f"slot-{width}", truth, working_svg(width, slot + line), width=width,
                                    objects=objects, task_list=work)
            self.assertEqual(set(self.categories(slotted).values()), {"redraw_needed"}, width)
            hidden = slotted["tasks"][0]["revealed"][0]
            # The band under the stroke, less 1 px where it meets the rect's own outline at each end.
            self.assertAlmostEqual(hidden["checked_area_px"], 4 * s * (176 * s - 2), delta=4 * s)
            self.assertEqual(hidden["output_coverage"], 0.0)
            complete = self.evaluate(f"whole-{width}", truth, working_svg(width, whole + line), width=width,
                                     objects=objects, task_list=work)
            self.assertEqual(set(self.categories(complete).values()), {"direct"}, width)

    def test_element_painting_two_objects_must_be_split(self):
        truth = truth_svg('<rect x="40" y="40" width="80" height="80" fill="#2a9d8f"/>',
                          '<rect x="136" y="40" width="80" height="80" fill="#2a9d8f"/>')
        objects = [meta(1, "rect", "#2a9d8f"), meta(2, "rect", "#2a9d8f")]
        work = tasks(("recolor", 1), ("move", 1), ("delete", 1), ("recolor", 2))
        merged = self.evaluate("merged-squares", truth,
                               working_svg(128, '<path id="both" d="M20 20 H60 V60 H20 Z M68 20 H108 V60 H68 Z" fill="#2a9d8f"/>'),
                               objects=objects, task_list=work)
        first, second = merged["objects"]
        self.assertEqual((first["shape_class"], second["shape_class"]), ("irregular", "missing"))
        self.assertEqual(first["paints_other_objects"], [{"object": "object-02", "share_of_object": 1.0, "area_px": 1600.0}])
        self.assertTrue(first["split_needed"] and second["split_needed"])
        self.assertEqual(set(self.categories(merged).values()), {"redraw_needed"})
        self.assertIn("also paint object-02", merged["tasks"][0]["reason"])
        apart = self.evaluate("separate-squares", truth,
                              working_svg(128, '<path d="M20 20 H60 V60 H20 Z" fill="#2a9d8f"/>'
                                               '<path d="M68 20 H108 V60 H68 Z" fill="#2a9d8f"/>'),
                              objects=objects, task_list=work)
        self.assertEqual(set(self.categories(apart).values()), {"direct"})
        # A stroke drawn 0.75 px off lets the lower rect show in a sliver of its area: a registration
        # error within the outline tolerance, not an element that must be split.
        truth = truth_svg('<rect x="40" y="40" width="176" height="176" fill="#397d9d"/>',
                          '<path d="M128 60 V196" fill="none" stroke="#ba533b" stroke-width="8"/>')
        shifted = self.evaluate("shifted-stroke", truth,
                                working_svg(128, '<rect x="20" y="20" width="88" height="88" fill="#397d9d"/>'
                                                 '<path d="M64.75 30 V98" fill="none" stroke="#ba533b" stroke-width="4"/>'),
                                objects=[meta(1, "rect", "#397d9d"), meta(2, "stroke", "#ba533b")],
                                task_list=tasks(("recolor", 1), ("recolor", 2)))
        self.assertEqual([item["split_needed"] for item in shifted["objects"]], [False, False])
        self.assertEqual(set(self.categories(shifted).values()), {"direct"})

    def test_hairline_misregistered_by_a_fraction_of_a_pixel_keeps_its_element(self):
        truth = truth_svg('<path d="M36 64 H220" fill="none" stroke="#26394c" stroke-width="2"/>')
        row = self.evaluate("hairline", truth,
                            working_svg(128, '<path id="line" d="M18 32.75 H110" fill="none" stroke="#26394c" stroke-width="1"/>'),
                            objects=[meta(1, "stroke", "#26394c")], task_list=tasks(("recolor", 1)))
        item = row["objects"][0]
        self.assertEqual(item["elements"], [{"index": 0, "tag": "path", "id": "line", "assignment": "within_tolerance"}])
        self.assertEqual(item["shape_class"], "true_path")
        self.assertLessEqual(item["shape_dev_max_px"], EXACT_PX)
        self.assertEqual((row["extra_elements"], self.categories(row)), ([], {"object-01:recolor": "direct"}))


class PaintAndSymmetryTests(FidelityTestCase):
    def test_colour_delta_and_palette_coherence(self):
        truth = truth_svg('<rect x="40" y="40" width="80" height="80" rx="14" fill="#2a9d8f"/>',
                          '<rect x="136" y="40" width="80" height="80" rx="14" fill="#2a9d8f"/>',
                          '<rect x="40" y="136" width="80" height="80" rx="14" fill="#e9c46a"/>')
        objects = [meta(1, "round_rect", "#2a9d8f"), meta(2, "round_rect", "#2a9d8f"), meta(3, "round_rect", "#e9c46a")]
        first = '<g fill="#2A9D8F"><rect x="20" y="20" width="40" height="40" rx="7"/></g>'
        drifted = self.evaluate("drift", truth, working_svg(128, first +
                                '<rect x="68" y="20" width="40" height="40" rx="7" fill="#2b9d8f"/>'
                                '<rect x="20" y="68" width="40" height="40" rx="7" fill="#ff0000" '
                                'style="fill:#e9c46a;stroke:#000000"/>'), objects=objects)
        one, two, three = drifted["objects"]
        self.assertEqual((one["colour"]["output_paints"], one["colour"]["max_delta_e"]), (["#2a9d8f"], 0.0))
        self.assertGreater(two["colour"]["max_delta_e"], 0.0)
        self.assertLess(two["colour"]["max_delta_e"], 1.5)
        self.assertEqual(three["colour"]["output_paints"], ["#000000", "#e9c46a"])
        self.assertEqual(three["colour"]["n_paints"], 2)
        self.assertGreater(three["colour"]["max_delta_e"], 50)
        groups = drifted["case_level"]["palette_groups"]
        self.assertEqual([(group["objects"], group["coherent"]) for group in groups],
                         [(["object-01", "object-02"], False)])
        coherent = self.evaluate("coherent", truth, working_svg(128, first +
                                 '<rect x="68" y="20" width="40" height="40" rx="7" fill="rgb(42, 157, 143)"/>'
                                 '<rect x="20" y="68" width="40" height="40" rx="7" fill="currentColor" color="#e9c46a"/>'),
                                 objects=objects)
        self.assertEqual(coherent["case_level"]["palette_coherent_groups"], 1)
        self.assertEqual(coherent["objects"][2]["colour"]["output_paints"], ["#e9c46a"])

    def test_gradient_flattened_to_a_solid_is_counted(self):
        ramp = ('<defs><linearGradient id="g" x1="40" y1="0" x2="216" y2="0" gradientUnits="userSpaceOnUse">'
                '<stop offset="0" stop-color="#527a64"/><stop offset="1" stop-color="#638871"/></linearGradient></defs>')
        truth = truth_svg('<rect x="40" y="56" width="176" height="144" fill="url(#g)"/>', defs=ramp)
        objects = [{**meta(1, "rect", None), "paint": {"gradient": "linear"}}]
        kept = self.evaluate("gradient-kept", truth, working_svg(128, ramp.replace('x1="40"', 'x1="20"').replace('x2="216"', 'x2="108"')
                                                                   + '<rect x="20" y="28" width="88" height="72" fill="url(#g)"/>'),
                             objects=objects)
        flat = self.evaluate("gradient-flat", truth, working_svg(128, '<rect x="20" y="28" width="88" height="72" fill="#5a8169"/>'),
                             objects=objects)
        self.assertEqual([row["objects"][0]["colour"]["gradient_flattened"] for row in (kept, flat)], [False, True])
        totals = [summarize([{**row, "suite": "adversarial"}])["all"] for row in (kept, flat)]
        self.assertEqual([(item["gradient_objects"], item["gradient_objects_flattened"]) for item in totals], [(1, 0), (1, 1)])

    def test_symmetry_pair_and_self_mirror_deviation(self):
        truth = truth_svg('<path d="M40 60 L120 60 L120 200 Z" fill="#285d76"/>',
                          '<path d="M216 60 L136 60 L136 200 Z" fill="#b7832f"/>',
                          '<rect x="96" y="210" width="64" height="30" fill="#285d76"/>')
        symmetry = {"axis": "vertical", "x": 128.0, "pairs": [["object-01", "object-02"]],
                    "self": ["object-03"], "intended": True}
        objects = [meta(1, "path", "#285d76"), meta(2, "path", "#b7832f"), meta(3, "rect", "#285d76")]
        row = self.evaluate("mirror", truth, working_svg(128, '<path d="M20 30 L60 30 L60 100 Z" fill="#285d76"/>'
                                                              '<path d="M110 30 L70 30 L70 100 Z" fill="#b7832f"/>'
                                                              '<rect x="49" y="105" width="32" height="15" fill="#285d76"/>'),
                            objects=objects, symmetry=symmetry)
        pair, alone = row["symmetry"]["pairs"][0], row["symmetry"]["self"][0]
        self.assertEqual(row["symmetry"]["axis_px"], 64.0)
        self.assertAlmostEqual(pair["mirror_dev_max_px"], 2.0, delta=0.3)
        self.assertLessEqual(pair["truth_mirror_dev_max_px"], 0.3)
        self.assertAlmostEqual(alone["mirror_dev_max_px"], 2.0, delta=0.3)
        self.assertLessEqual(alone["truth_mirror_dev_max_px"], 0.3)
        self.assertEqual(row["symmetry"]["max_mirror_dev_px"], max(pair["mirror_dev_max_px"], alone["mirror_dev_max_px"]))
        self.assertEqual(row["symmetry"]["missing_outputs"], 0)
        # Dropping one member of an intended pair is a symmetry failure, not a silently skipped pair.
        dropped = self.evaluate("mirror-dropped", truth, working_svg(128, '<path d="M20 30 L60 30 L60 100 Z" fill="#285d76"/>'
                                                                          '<rect x="49" y="105" width="32" height="15" fill="#285d76"/>'),
                                objects=objects, symmetry=symmetry)
        self.assertEqual((dropped["symmetry"]["pairs"][0]["missing_output"], dropped["symmetry"]["missing_outputs"]), (True, 1))
        self.assertEqual(summarize([{**dropped, "suite": "standard"}])["all"]["symmetry_missing_intended"], 1)


class CounterexampleTests(FidelityTestCase):
    def test_forbidden_native_kind_and_resolution_ambiguity(self):
        points = [(128 + 84 * math.sin(math.radians(30 * k)), 128 - 84 * math.cos(math.radians(30 * k))) for k in range(12)]
        polygon = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        truth = truth_svg(f'<polygon points="{polygon}" fill="#9c6644"/>')
        distinction = 84 * (1 - math.cos(math.radians(15)))
        objects = [meta(1, "path", "#9c6644", target=None,
                        counterexample={"must_not_become": ["circle"], "reason": "regular 12-gon",
                                        "distinction_units": distinction})]

        def raster(width, flag):
            return {"variant": "clean", "width": width, "distinction_px": {"object-01": distinction * width / 256},
                    "distinguishable": {"object-01": flag}}
        circle256 = working_svg(256, '<circle cx="128" cy="128" r="82" fill="#9c6644"/>')
        judged = self.evaluate("dodecagon-256", truth, circle256, width=256, objects=objects, raster=raster(256, True))
        verdict = judged["objects"][0]["counterexample"]
        self.assertTrue(verdict["judged"])
        self.assertIs(verdict["forbidden_kind_used"], True)
        self.assertEqual(verdict["matched"], ["circle"])
        ambiguous = self.evaluate("dodecagon-128", truth, working_svg(128, '<circle cx="64" cy="64" r="41" fill="#9c6644"/>'),
                                  objects=objects, raster=raster(128, False))
        self.assertEqual(ambiguous["objects"][0]["counterexample"]["forbidden_kind_used"], "ambiguous_at_this_resolution")
        kept = self.evaluate("dodecagon-kept", truth, working_svg(256, f'<polygon points="{polygon}" fill="#9c6644"/>'),
                             width=256, objects=objects, raster=raster(256, True))
        self.assertIs(kept["objects"][0]["counterexample"]["forbidden_kind_used"], False)
        # Truth polygons count their straight edges too, so a kept polygon has no excess.
        self.assertEqual(kept["objects"][0]["anchors"], kept["objects"][0]["truth_anchors"])
        # Without raster flags the distinction comes from the case record: 2.86 px at 256 px.
        fallback = self.evaluate("dodecagon-fallback", truth, circle256, width=256, objects=objects, raster={})
        self.assertAlmostEqual(fallback["objects"][0]["counterexample"]["distinction_px"], distinction, places=3)
        self.assertIs(fallback["objects"][0]["counterexample"]["forbidden_kind_used"], True)
        missing = self.evaluate("dodecagon-missing", truth, working_svg(256, ""), width=256, objects=objects,
                                raster=raster(256, True))
        self.assertEqual((missing["objects"][0]["counterexample"]["forbidden_kind_used"],
                          missing["objects"][0]["counterexample"]["judged"]), ("object_missing", False))

    def test_each_forbidden_kind_is_judged_by_its_own_raster_flag(self):
        # A squircle is within a pixel of a round rect but far from a circle.  The object-level flag
        # follows the nearest kind (not distinguishable), which must not hide the visible circle kind.
        points = []
        for k in range(64):
            t = 2 * math.pi * k / 64
            c, s = math.cos(t), math.sin(t)
            points.append((128 + 88 * math.copysign(abs(c) ** 0.5, c), 128 + 88 * math.copysign(abs(s) ** 0.5, s)))
        polygon = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        truth = truth_svg(f'<polygon points="{polygon}" fill="#7b2cbf"/>')
        objects = [meta(1, "path", "#7b2cbf", target=None,
                        counterexample={"must_not_become": ["round_rect", "circle"], "reason": "superellipse",
                                        "distinction_units": 0.677})]
        raster = {"variant": "clean", "width": 256, "distinction_px": {"object-01": 0.677},
                  "distinguishable": {"object-01": False},
                  "distinction_px_by_kind": {"object-01": {"round_rect": 0.677, "circle": 8.325}},
                  "distinguishable_by_kind": {"object-01": {"round_rect": False, "circle": True}}}
        circle = self.evaluate("squircle-circle", truth, working_svg(256, '<circle cx="128" cy="128" r="80" fill="#7b2cbf"/>'),
                               width=256, objects=objects, raster=raster)
        verdict = circle["objects"][0]["counterexample"]
        self.assertTrue(verdict["judged"])
        self.assertIs(verdict["forbidden_kind_used"], True)
        self.assertEqual(verdict["matched"], ["circle"])
        self.assertEqual(verdict["distinguishable_by_kind"], {"round_rect": False, "circle": True})
        rounded = self.evaluate("squircle-roundrect", truth,
                                working_svg(256, '<rect x="40" y="40" width="176" height="176" rx="40" fill="#7b2cbf"/>'),
                                width=256, objects=objects, raster=raster)
        verdict = rounded["objects"][0]["counterexample"]
        # The round rect cannot be told apart at this resolution, so it is no violation; the circle kind is judged.
        self.assertTrue(verdict["judged"])
        self.assertEqual(verdict["matched"], ["round_rect"])
        self.assertIs(verdict["forbidden_kind_used"], False)
        # A record without per-kind flags keeps the single object-level flag.
        legacy = {key: value for key, value in raster.items() if not key.endswith("_by_kind")}
        old = self.evaluate("squircle-legacy", truth, working_svg(256, '<circle cx="128" cy="128" r="80" fill="#7b2cbf"/>'),
                            width=256, objects=objects, raster=legacy)
        self.assertEqual(old["objects"][0]["counterexample"]["forbidden_kind_used"], "ambiguous_at_this_resolution")

    def test_merged_paint_and_mirror_of_pair(self):
        truth = truth_svg('<path d="M36 52 H128 V204 H36 Z" fill="#2f6b55"/>',
                          '<path d="M128 52 H220 V204 H128 Z" fill="#3a7660"/>')
        objects = [meta(1, "path", "#2f6b55"),
                   meta(2, "path", "#3a7660", counterexample={"must_not_become": ["merged_paint"],
                                                              "reason": "near colours", "paint_delta_e76": 4.376,
                                                              "distinction_units": 0.0, "distinction_basis": "paint"})]
        # Component A's record: the paint flag (delta E76 4.4 >= 2.3), not the zero outline distinction.
        raster = {"variant": "clean", "distinction_px": {"object-02": 0.0}, "distinguishable": {"object-02": True}}
        apart = ('<path d="M18 26 H64 V102 H18 Z" fill="#346f5a"/>'
                 '<path d="M64 26 H110 V102 H64 Z" fill="#346f5a"/>')
        merged = self.evaluate("merged", truth, working_svg(128, apart), objects=objects, raster=raster)
        verdict = merged["objects"][1]["counterexample"]
        self.assertTrue(verdict["judged"] and verdict["distinguishable"])
        self.assertEqual(verdict["distinction_basis"], "paint")
        self.assertIs(verdict["forbidden_kind_used"], True)
        self.assertEqual(verdict["merged_with"], ["object-01"])
        kept = self.evaluate("kept", truth, working_svg(128, '<path d="M18 26 H64 V102 H18 Z" fill="#2f6b55"/>'
                                                             '<path d="M64 26 H110 V102 H64 Z" fill="#3a7660"/>'),
                             objects=objects, raster=raster)
        self.assertIs(kept["objects"][1]["counterexample"]["forbidden_kind_used"], False)
        unflagged = self.evaluate("unflagged", truth, working_svg(128, apart), objects=objects,
                                  raster={**raster, "distinguishable": {"object-02": False}})
        self.assertEqual(unflagged["objects"][1]["counterexample"]["forbidden_kind_used"], "ambiguous_at_this_resolution")
        no_record = self.evaluate("no-record", truth, working_svg(128, apart), objects=objects, raster={})
        self.assertIs(no_record["objects"][1]["counterexample"]["forbidden_kind_used"], True)  # JND fallback
        # One rect over both halves: the tie gives it to object-01 and object-02 has no element, but its
        # area carries object-01's paint, so the forbidden merge happened (not a missing output).
        one = self.evaluate("one-rect", truth, working_svg(128, '<path d="M18 26 H110 V102 H18 Z" fill="#346f5a"/>'),
                            objects=objects, raster=raster)
        verdict = one["objects"][1]["counterexample"]
        self.assertEqual(one["objects"][1]["shape_class"], "missing")
        self.assertEqual((verdict["forbidden_kind_used"], verdict["judged"], verdict.get("absorbed")), (True, True, True))
        self.assertEqual(verdict["merged_with"], ["object-01"])
        total = summarize([{**one, "suite": "counterexamples"}])["all"]
        self.assertEqual((total["counterexample_violations"], total["counterexample_missing_output"]), (1, 0))
        unflagged_one = self.evaluate("one-rect-unflagged", truth,
                                      working_svg(128, '<path d="M18 26 H110 V102 H18 Z" fill="#346f5a"/>'),
                                      objects=objects, raster={**raster, "distinguishable": {"object-02": False}})
        self.assertEqual(unflagged_one["objects"][1]["counterexample"]["forbidden_kind_used"], "object_missing")

        # Deliberately asymmetric pair: the right half reaches 10 units further out.
        truth = truth_svg('<path d="M40 60 L120 60 L120 200 Z" fill="#285d76"/>',
                          '<path d="M226 60 L136 60 L136 200 Z" fill="#b7832f"/>')
        symmetry = {"axis": "vertical", "x": 128.0, "pairs": [["object-01", "object-02"]], "self": [], "intended": False}
        objects = [meta(1, "path", "#285d76"),
                   meta(2, "path", "#b7832f", counterexample={"must_not_become": ["mirror_of_pair"],
                                                              "reason": "asymmetric", "distinction_units": 10.0})]
        left = '<path d="M20 30 L60 30 L60 100 Z" fill="#285d76"/>'
        mirrored = self.evaluate("mirrored", truth, working_svg(128, left + '<path d="M108 30 L68 30 L68 100 Z" fill="#b7832f"/>'),
                                 objects=objects, symmetry=symmetry)
        faithful = self.evaluate("faithful", truth, working_svg(128, left + '<path d="M113 30 L68 30 L68 100 Z" fill="#b7832f"/>'),
                                 objects=objects, symmetry=symmetry)
        alone = self.evaluate("partner-missing", truth, working_svg(128, '<path d="M113 30 L68 30 L68 100 Z" fill="#b7832f"/>'),
                              objects=objects, symmetry=symmetry)
        self.assertIs(mirrored["objects"][1]["counterexample"]["forbidden_kind_used"], True)
        self.assertIs(faithful["objects"][1]["counterexample"]["forbidden_kind_used"], False)
        self.assertGreater(faithful["symmetry"]["pairs"][0]["truth_mirror_dev_max_px"], 3.5)
        self.assertEqual(alone["objects"][1]["counterexample"]["forbidden_kind_used"], "pair_member_missing")
        total = summarize([{**row, "suite": "counterexamples"} for row in (mirrored, faithful, alone)])["all"]
        self.assertEqual((total["counterexample_judged"], total["counterexample_violations"],
                          total["counterexample_missing_output"], total["counterexample_ambiguous"]), (2, 1, 1, 0))


class RecordTests(FidelityTestCase):
    def test_metadata_fallback_zero_area_fill_and_gradient_paint(self):
        gradient = ('<defs><linearGradient id="ramp" x1="0" y1="0" x2="1" y2="0">'
                    '<stop offset="0" stop-color="#176258"/><stop offset="1" stop-color="#e3b340"/></linearGradient></defs>')
        bodies = ['<circle cx="64" cy="64" r="40" fill="#14624d"/>',
                  '<path d="M165 32 V57" stroke="#2e6850" stroke-width="4" stroke-linecap="round"/>',
                  '<path d="M150 150 L180 180" fill="none" stroke="#e9a23b" stroke-width="10"/>'
                  '<path d="M200 150 L230 180" fill="none" stroke="#e9a23b" stroke-width="10"/>',
                  '<rect x="40" y="170" width="80" height="60" fill="url(#ramp)"/>']
        truth = self.folder / "fallback-truth.svg"
        truth.write_text(truth_svg(*bodies, defs=gradient), encoding="utf-8")
        output = self.folder / "fallback-working.svg"
        output.write_text(working_svg(128, gradient + "".join(f'<g transform="scale(0.5)">{body}</g>' for body in bodies)),
                          encoding="utf-8")
        row = evaluate_raster(truth, output, width=np.int64(128), case={"id": "fallback"}, raster={})
        json.dumps(row)
        circle, line, rays, ramp = row["objects"]
        self.assertEqual([item["kind"] for item in row["objects"]], ["circle", "stroke", "group", "rect"])
        self.assertEqual([item["regular_target"] for item in row["objects"]], ["circle", None, None, "rect"])
        self.assertEqual((circle["shape_class"], circle["param_error_px"]), ("native", 0.0))
        self.assertEqual(line["colour"]["truth_paint"], "#2e6850")
        self.assertEqual(line["colour"]["output_paints"], ["#2e6850"])  # no phantom black fill on a line
        # Two truth rays drawn as two elements in one group: the true shape, one click.
        self.assertEqual((rays["truth_anchors"], rays["select_clicks"], rays["shape_class"]), (4, 1, "true_path"))
        self.assertEqual(ramp["colour"]["truth_paint"], {"gradient": "linear"})
        self.assertEqual((ramp["colour"]["output_gradient_refs"], ramp["colour"]["max_delta_e"]), (1, None))
        level = row["case_level"]
        self.assertEqual(level["truth_solid_paints"], ["#14624d", "#2e6850", "#e9a23b"])
        self.assertEqual((level["truth_gradients"], level["output_gradients"]), (1, 1))
        self.assertEqual(row["variant"], "clean")

    def test_real_handoff_working_svg(self):
        from designer_handoff import build_handoff_manifest, export_handoff
        from svg_renderer import render_svg_reference
        truth = self.folder / "overlap-truth.svg"
        truth.write_text(truth_svg('<circle cx="96" cy="112" r="64" fill="#d1495b"/>',
                                   '<circle cx="160" cy="112" r="64" fill="#edae49"/>'), encoding="utf-8")
        source = self.folder / "overlap_64px.png"
        render_svg_reference(truth, source, width=64, background="#ffffff")
        vector = self.folder / "overlap_vector.svg"
        vector.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
                          '<g id="object-001"><circle cx="24" cy="28" r="16" fill="#d1495b"/></g>'
                          '<g id="object-002"><circle cx="40" cy="28" r="16" fill="#edae49"/></g></svg>', encoding="utf-8")
        report = {"_handoff_reference_kind": "processed_reference"}
        manifest = build_handoff_manifest(vector, report)
        export_handoff(vector, source, {item["id"]: "review" for item in manifest["objects"]}, self.folder / "handoff",
                       expected_sha256=manifest["svg_sha256"], report=report)
        row = evaluate_raster(truth, self.folder / "handoff" / "working.svg", width=64,
                              case={"id": "overlap", "objects": [meta(1, "circle", "#d1495b"), meta(2, "circle", "#edae49")],
                                    "tasks": tasks(("move", 2), ("edit_radius", 1))},
                              raster={"variant": "clean", "width": 64})
        self.assertEqual(row["case_level"]["output_drawables"], 2)  # the embedded raster reference is not artwork
        self.assertEqual([item["shape_class"] for item in row["objects"]], ["native", "native"])
        self.assertEqual([task["category"] for task in row["tasks"]], ["direct", "direct"])

    def test_unmeasured_outputs_count_as_failures_not_as_absences(self):
        truth = truth_svg('<circle cx="128" cy="128" r="80" fill="#14624d"/>', '<rect x="150" y="150" width="80" height="80" fill="#ba533b"/>')
        objects = [meta(1, "circle", "#14624d"), meta(2, "rect", "#ba533b")]
        work = tasks(("recolor", 1), ("move", 2))
        unreadable = self.evaluate("unreadable", truth, '<svg xmlns="http://www.w3.org/2000/svg" width="128"><circle',
                                   objects=objects, task_list=work, status="output_unreadable")
        text = self.evaluate("text", truth, working_svg(128, '<circle cx="64" cy="64" r="40" fill="#14624d"/>'
                                                              '<text x="2" y="12">label</text>'),
                             objects=objects, task_list=work, status="render_failed")
        overlapping = working_svg(128, "".join(f'<circle cx="{40 + 8 * i}" cy="64" r="30" fill="#14624d"/>' for i in range(4)))
        with mock.patch.object(benchmark_fidelity, "MAX_RENDERS", 3):
            crowded = self.evaluate("crowded", truth, overlapping, objects=objects, task_list=work,
                                    status="not_measured_too_many_drawables")
        self.assertEqual((crowded["output_drawables"], crowded["renders_needed"]), (4, 4))
        with mock.patch.object(benchmark_fidelity, "MAX_OUTPUT_DRAWABLES", 3):
            capped = self.evaluate("capped", truth, overlapping, objects=objects, task_list=work,
                                   status="not_measured_too_many_drawables")
        self.assertEqual((capped["output_drawables"], capped["renders_needed"], capped["case_level"]["extra_elements"]),
                         (4, None, 4))
        for row in (unreadable, text, crowded, capped):
            self.assertEqual([item["shape_class"] for item in row["objects"]], ["not_measured", "not_measured"])
            self.assertEqual(set(self.categories(row).values()), {"redraw_needed"})
        self.assertEqual((text["case_level"]["extra_elements"], crowded["case_level"]["extra_elements"]), (1, 4))
        summary = summarize([{**row, "suite": "standard"} for row in (unreadable, text, crowded)]
                            + [{"suite": "standard", "case": "x", "width": 128, "variant": "clean", "status": "not_in_cache"}])
        total = summary["all"]
        self.assertEqual((total["rasters"], total["not_measured"]), (4, 4))
        self.assertEqual(total["not_measured_by_status"], {"not_in_cache": 1, "not_measured_too_many_drawables": 1,
                                                           "output_unreadable": 1, "render_failed": 1})
        self.assertEqual((total["objects"], total["object_shape_class"]["not_measured"],
                          total["objects_dev_over_1_5px_or_missing"]), (6, 6, 6))
        self.assertEqual((total["tasks"]["redraw_needed"], total["extra_elements"]), (6, 5))
        table = format_table(summary)
        for label in ("rasters not measured", "  output unreadable", "  render failed", "  too many drawables",
                      "  not in cache", "  not measured"):
            self.assertIn(f"| {label} ", table)

    def test_tracer_debris_counts_against_the_output_instead_of_hiding_it(self):
        # The review's flood: an exact circle plus 401 specks of 0.2 px used to fall out of every aggregate.
        specks = "".join(f'<rect x="{(i % 20) * 0.5}" y="{(i // 20) * 0.5}" width="0.2" height="0.2" fill="#000"/>'
                         for i in range(401))
        truth = truth_svg('<circle cx="128" cy="128" r="80" fill="#14624d"/>')
        objects, work = [meta(1, "circle", "#14624d")], tasks(("recolor", 1))
        flood = self.evaluate("flood", truth, working_svg(128, '<circle cx="64" cy="64" r="40" fill="#14624d"/>' + specks),
                              objects=objects, task_list=work)
        clean = self.evaluate("clean", truth, working_svg(128, '<circle cx="64" cy="64" r="40" fill="#14624d"/>'),
                              objects=objects, task_list=work)
        self.assertEqual((flood["case_level"]["output_drawables"], flood["case_level"]["extra_elements"],
                          flood["case_level"]["debris_elements"]), (402, 401, 401))
        self.assertLessEqual(flood["output_renders"], benchmark_fidelity.MAX_RENDERS)
        self.assertEqual((flood["objects"][0]["shape_class"], flood["tasks"][0]["category"]), ("native", "direct"))
        totals = [summarize([{**row, "suite": "standard"}])["all"] for row in (clean, flood)]
        self.assertEqual([(item["extra_elements"], item["debris_elements"]) for item in totals], [(0, 0), (401, 401)])

    def test_batched_renders_match_single_renders_and_scratch_is_used(self):
        truth = truth_svg('<rect x="24" y="24" width="96" height="96" rx="12" fill="#2a9d8f"/>',
                          '<path d="M150 40 L230 40 L190 110 Z" fill="none" stroke="#e9c46a" stroke-width="8" '
                          'stroke-linejoin="miter" stroke-miterlimit="10"/>',
                          '<path d="M40 200 A40 30 20 1 1 120 200 Z" fill="#264653"/>')
        objects = [meta(1, "round_rect", "#2a9d8f"), meta(2, "stroke", "#e9c46a"), meta(3, "path", "#264653")]
        specks = "".join(f'<rect x="{70 + 4 * (i % 12)}" y="{80 + 4 * (i // 12)}" width="1" height="1" fill="#000"/>'
                         for i in range(36))
        output = working_svg(128, '<g transform="scale(0.5)">' + "".join(
            f'<g id="part-{i}">{body}</g>' for i, body in enumerate(
                ['<rect x="24" y="24" width="96" height="96" rx="12" fill="#2a9d8f"/>',
                 '<path d="M150 40 L230 40 L190 110 Z" fill="none" stroke="#e9c46a" stroke-width="8" '
                 'stroke-linejoin="miter" stroke-miterlimit="10"/>',
                 '<path d="M40 200 A40 30 20 1 1 120 200 Z" fill="#264653"/>'])) + "</g>" + specks)
        work = tasks(("recolor", 1), ("move", 2), ("edit_radius", 1))
        scratch = self.folder / "scratch dir"
        batched = self.evaluate("batched", truth, output, objects=objects, task_list=work, scratch=scratch)
        self.assertTrue(any((scratch / "output").glob("batch-*.png")) and any((scratch / "truth").glob("object-*.png")))
        with mock.patch.object(benchmark_fidelity, "BATCH_RENDERS", False):
            single = self.evaluate("single", truth, output, objects=objects, task_list=work)
        self.assertLess(batched["output_renders"], 10)
        self.assertEqual(single["output_renders"], 39)
        for row in (batched, single):
            row.pop("output_renders")
            row.pop("case")
        self.assertEqual(json.dumps(batched, sort_keys=True), json.dumps(single, sort_keys=True))
        self.assertEqual([item["shape_class"] for item in batched["objects"]], ["native", "true_path", "true_path"])


class PathAndSummaryTests(unittest.TestCase):
    def test_path_parser_anchor_rules_and_segment_flags(self):
        def check(data, anchors, straight=0, near=0, error=False):
            result = _path_economics(data)
            self.assertEqual((result["anchors"], result["straight_coded_as_curve"], result["near_axis_misaligned"],
                              result["parse_error"]), (anchors, straight, near, error), data)
        check("M10 10 h20 v20 h-20 z", 4)
        check("M0 0 L10 0 L10 10 L0 10 L0 0 Z", 4)
        check("M158 104 A30 30 0 1 0 98 104 A30 30 0 1 0 158 104 Z", 4)
        check("M60 40 H196 A28 28 0 0 1 224 68 V148", 4)
        check("M10 10a5 5 0 1010 0", 3)                      # compact arc flags, half circle
        check("m10 10 20 0 0 20", 3)                         # implicit relative lineto
        check("M0 0 C0 10 10 10 10 0 S20 -10 20 0", 3)
        check("M0 0 C10 0 20 0 30 0", 2, straight=1)
        check("M0 0 Q10 0 20 0 T40 0", 3, straight=2)        # reflected quadratic control stays on the chord
        check("M0 0 C10 0.04 20 -0.04 30 0", 2, straight=1)
        check("M0 0 C-5 0 20 0 30 0", 2)                     # control outside the ends is not straight
        check("M0 0 L100 1", 2, near=1)
        check("M0 0 L100 0 L100 5", 3)
        check("M0 0 L2 0.01", 2)                             # shorter than 3 px
        check("M0 0 L100 5", 2)                              # 2.9 degrees is a deliberate slant
        check("M0 0 A0 5 0 0 1 100 1", 2, near=1)            # zero radius arc is a straight line
        check("M0 0 L10 0 X 5", 2, error=True)
        check("M0 0 L50 0 L50 50 Z M60 60 L70 60 Z", 3 + 2)
        quarter = (0.25, 0, 0, 0.25, 0, 0)  # lengths are judged in input px after the transform
        self.assertEqual(_path_economics("M0 0 L11.6 0.05", quarter)["near_axis_misaligned"], 0)
        self.assertEqual(_path_economics("M0 0 L13 0.05", quarter)["near_axis_misaligned"], 1)

    def test_summary_and_table_with_baseline(self):
        def obj(shape, dev, *, target="circle", paints=1, delta=0.0, anchors=4, truth=4, counter=None, straight=(0, 0),
                near=(0, 0), split=False, paint="#123456"):
            return {"regular_target": target, "shape_class": shape, "boundary_dev_max_px": dev,
                    "straight_coded_as_curve": straight[0], "truth_straight_coded_as_curve": straight[1],
                    "near_axis_misaligned": near[0], "truth_near_axis_misaligned": near[1], "anchors": anchors,
                    "truth_anchors": truth, "elements": [] if shape == "missing" else [{"index": 0}],
                    "colour": {"truth_paint": paint, "n_paints": paints, "max_delta_e": delta,
                               **({"output_gradient_refs": 0, "gradient_flattened": True} if isinstance(paint, dict) else {})},
                    "counterexample": counter, "split_needed": split}
        rows = [
            {"suite": "standard", "case": "01", "width": 128, "variant": "clean", "status": "measured",
             "objects": [obj("native", 0.0), obj("missing", None, anchors=0, target=None)],
             "case_level": {"palette_group_count": 1, "palette_coherent_groups": 1, "extra_elements": 1,
                            "debris_elements": 1, "extra_visible_area_px": 12.5},
             "tasks": [{"category": "direct", "select_clicks": 1}], "symmetry": None},
            {"suite": "composite", "case": "c01", "width": 384, "variant": "jpeg75", "status": "measured",
             "objects": [obj("irregular", 2.5, paints=2, delta=4.0, anchors=12, truth=8, straight=(3, 1), near=(2, 2), split=True),
                         obj("true_path", 0.75, target=None,
                             counter={"judged": True, "forbidden_kind_used": True}),
                         obj("fragmented", 1.0, counter={"judged": False,
                                                         "forbidden_kind_used": "ambiguous_at_this_resolution"}),
                         obj("native", 0.0, target="rect", paint={"gradient": "linear"})],
             "case_level": {"palette_group_count": 1, "palette_coherent_groups": 0, "extra_elements": 2,
                            "extra_visible_area_px": 3.25},
             "tasks": [{"category": "redraw_needed", "select_clicks": 3}, {"category": "extra_selection", "select_clicks": 2}],
             "symmetry": {"intended": True, "pairs": [{"mirror_dev_max_px": 1.25, "missing_output": False},
                                                      {"mirror_dev_max_px": None, "missing_output": True}],
                          "self": [{"mirror_dev_max_px": 0.5, "missing_output": False}]}},
            {"suite": "composite", "case": "c01", "width": 384, "variant": "clean", "status": "measured",
             "objects": [obj("native", 0.25)], "case_level": {}, "tasks": [], "symmetry": None},
            {"suite": "composite", "case": "c02", "width": 384, "variant": "clean", "status": "output_unreadable"},
        ]
        summary = summarize(rows)
        total = summary["all"]
        self.assertEqual(list(summary["suites"]), ["standard", "composite"])
        self.assertEqual(list(summary["variants"]), ["clean", "jpeg75"])
        self.assertEqual((total["rasters"], total["not_measured"], total["objects"], total["regular_objects"]), (4, 1, 7, 5))
        self.assertEqual(total["not_measured_by_status"], {"output_unreadable": 1})
        self.assertEqual(total["object_shape_class"], {"native": 3, "true_path": 1, "irregular": 1, "fragmented": 1,
                                                       "missing": 1, "not_measured": 0})
        self.assertEqual(total["shape_class"], {"native": 3, "true_path": 0, "irregular": 1, "fragmented": 1,
                                                "missing": 0, "not_measured": 0})
        self.assertEqual((total["straight_coded_as_curve"], total["straight_coded_as_curve_excess"]), (3, 2))
        self.assertEqual((total["near_axis_misaligned"], total["near_axis_misaligned_excess"]), (2, 0))
        self.assertEqual((total["anchors"], total["truth_anchors"]), (4 + 12 + 4 + 4 + 4 + 4, 4 + 8 + 4 + 4 + 4 + 4))
        self.assertEqual(total["objects_dev_over_1_5px_or_missing"], 2)  # the 2.5 px object and the missing one
        self.assertEqual(total["median_boundary_dev_max_px"], 0.5)  # of 0, 0, 0.25, 0.75, 1.0, 2.5; missing is excluded
        self.assertEqual(total["objects_split_needed"], 1)
        self.assertEqual((total["counterexample_judged"], total["counterexample_violations"],
                          total["counterexample_ambiguous"]), (1, 1, 1))
        self.assertEqual((total["multi_paint_objects"], total["max_delta_e"]), (1, 4.0))
        self.assertEqual((total["gradient_objects"], total["gradient_objects_flattened"]), (1, 1))
        self.assertEqual((total["palette_groups"], total["palette_coherent_groups"]), (2, 1))
        self.assertEqual((total["extra_elements"], total["debris_elements"], total["extra_area_px"]), (3, 1, 15.75))
        self.assertEqual(total["tasks"], {"direct": 1, "extra_selection": 1, "redraw_needed": 1})
        self.assertEqual((total["task_count"], total["select_clicks"]), (3, 6))
        self.assertEqual((total["max_mirror_dev_px_intended"], total["symmetry_missing_intended"]), (1.25, 1))
        self.assertEqual(summary["variants"]["jpeg75"]["shape_class"]["irregular"], 1)
        # Degraded variants are compared with the clean raster of the same case and width only.
        degradation = summary["degradation"]
        self.assertEqual(degradation["variants"]["jpeg75"]["matched_rasters"], 1)
        self.assertEqual((degradation["clean_matched"]["rasters"], degradation["clean_matched"]["objects"]), (1, 1))
        self.assertEqual(degradation["variants"]["jpeg75"]["clean"]["objects"], 1)
        table = format_table(summary)
        main, _, second = table.partition("\n\n")
        lines = main.splitlines()
        self.assertTrue(lines[0].startswith("| metric") and "standard" in lines[0] and "composite" in lines[0])
        self.assertEqual(len({len(line) for line in lines}), 1)  # aligned for terminals
        self.assertNotIn("delta", lines[0])
        self.assertIn("|   output unreadable ", main)
        self.assertNotIn("not measured   ", main.split("|   output unreadable")[1])  # no empty optional rows
        self.assertTrue(second.startswith("Degraded variants vs the clean rasters"))
        self.assertIn("| metric", second.splitlines()[1])
        self.assertIn("clean (matched)", second.splitlines()[1])
        baseline = json.loads(json.dumps(summary))
        baseline["all"]["object_shape_class"]["native"] = 1
        baseline["all"]["median_boundary_dev_max_px"] = 0.75
        compared = format_table(summary, baseline).splitlines()
        self.assertIn("delta all", compared[0])
        native_row = next(line for line in compared if line.startswith("|   native"))
        self.assertTrue(native_row.rstrip(" |").endswith("+2"))
        median_row = next(line for line in compared if line.startswith("| median dev max px"))
        self.assertTrue(median_row.rstrip(" |").endswith("-0.25"))
        # Dropping an object must not improve the table: the missing row and the deviation row both rise.
        dropped = summarize([{**rows[2], "objects": [obj("missing", None, anchors=0)]}])
        kept = summarize([{**rows[2], "objects": [obj("irregular", 3.0, anchors=10, truth=10)]}])
        self.assertEqual(dropped["all"]["objects_dev_over_1_5px_or_missing"], kept["all"]["objects_dev_over_1_5px_or_missing"])
        delta = format_table(dropped, kept).splitlines()
        self.assertTrue(next(line for line in delta if line.startswith("|   missing")).rstrip(" |").endswith("+1"))


if __name__ == "__main__":
    unittest.main()
