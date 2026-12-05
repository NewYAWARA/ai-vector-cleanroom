"""Reference correctness and evidence scope, independent of tracing choices."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np
import PIL
import PIL.features
from PIL import Image

import generate_designer_benchmark as benchmark
from generate_designer_benchmark import (DEGRADED_VARIANTS, SUITES, TASK_KINDS, adversarial_cases, composite_cases,
                                         counterexample_cases, delta_e76, fixture_cases, generate, generate_case,
                                         object_metadata, raster_topology, selection_correspondence, svg_structure)

# sha256 prefixes of the standard/adversarial truth SVG strings before the phase 2 corpus work.
ORIGINAL_TRUTH_SVG_SHA256 = {
    "01_circle": "e1eeac34f04721ca", "02_ellipse": "cf39fb2548556e82", "03_round_rect": "008049de3fe8b82b",
    "04_sharp_corners": "576cf635e24cdc47", "05_compound_holes": "9fbe891ef9bdfc6f", "06_thin_lines": "eec8e884d2ca8571",
    "07_uniform_stroke": "bbb83bed9ebc506f", "08_variable_width": "f41c4b99fc8d997b",
    "09_linear_gradient": "1c48d28b662ad280", "10_radial_gradient": "c4b839fed6aff225",
    "11_touching_colours": "692f5f7300f98c52", "12_occlusion": "271b077fa9c2d1a4",
    "13_intentional_details": "8a6c034c2b0a4fa1", "14_symmetric_logo": "21acef96bca52ffd",
    "15_mixed_caps": "4f4acda626646fba", "16_narrow_channels": "1ca7795981e87ea5",
    "17_true_micro_holes": "9efb8531f4b2206c", "18_subtle_gradient": "572305f3f2d1c576"}
KINDS = {"circle", "ellipse", "rect", "round_rect", "stroke", "path", "group"}


def all_cases():
    return {"standard": fixture_cases(), "adversarial": adversarial_cases(),
            "composite": composite_cases(), "counterexamples": counterexample_cases()}


def truth(*bodies):
    """A 256-unit truth SVG with one object group per body."""
    groups = "".join(f'<g id="object-{number:02d}">{body}</g>' for number, body in enumerate(bodies, 1))
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">{groups}</svg>'


class DesignerBenchmarkTests(unittest.TestCase):
    def test_cases_have_independent_truth_and_unique_object_units(self):
        cases = fixture_cases()
        self.assertGreaterEqual(len(cases), 12)
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        for case in cases:
            with self.subTest(case=case["id"]):
                root = ET.fromstring(case["svg"])
                ids = [node.get("id") for node in root.iter() if node.get("id")]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertEqual(svg_structure(case["svg"])["selection_unit_count"], case["expected_objects"])
                self.assertTrue(case["required_properties"])

    def test_structure_distinguishes_stroke_geometry_and_paint_resources(self):
        structures = {c["id"]: svg_structure(c["svg"]) for c in fixture_cases()}
        self.assertEqual(structures["06_thin_lines"]["stroke_count"], 3)
        self.assertEqual(structures["06_thin_lines"]["stroke_widths"], ["2", "4", "6"])
        self.assertEqual(structures["09_linear_gradient"]["linear_gradient_count"], 1)
        self.assertEqual(structures["10_radial_gradient"]["radial_gradient_count"], 1)
        self.assertEqual(structures["05_compound_holes"]["path_command_counts"]["M"], 4)
        self.assertEqual(structures["05_compound_holes"]["path_count"], 1)

    def test_native_renderer_fixtures_preserve_holes_details_and_true_gradients(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = generate(Path(folder), widths=(128,))
            self.assertEqual(manifest["raster_count"], 14)
            cases = {case["id"]: case for case in manifest["cases"]}
            self.assertEqual(cases["05_compound_holes"]["rasters"][0]["topology"]["holes"], 3)
            self.assertEqual(cases["13_intentional_details"]["rasters"][0]["topology"]["foreground_components"], 4)
            image = np.asarray(Image.open(Path(folder) / cases["09_linear_gradient"]["rasters"][0]["path"]).convert("RGB"))
            self.assertGreater(np.linalg.norm(image[64, 30].astype(float) - image[64, 96]), 50)
            self.assertEqual(manifest["human_edit_time"], "not_measured")
            disk = json.loads((Path(folder) / "truth-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(disk["cases"], manifest["cases"])

    def test_identical_pixels_do_not_hide_fused_selection_units(self):
        case = next(c for c in fixture_cases() if c["id"] == "11_touching_colours")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            reference = folder / "reference.svg"
            fused = folder / "fused.svg"
            reference.write_text(case["svg"], encoding="utf-8")
            fused.write_text(case["svg"].replace('</g><g id="object-02">', ""), encoding="utf-8")
            same = selection_correspondence(reference, reference, folder / "same", 128)
            merged = selection_correspondence(reference, fused, folder / "merged", 128)
            self.assertEqual(same["matched_reference_objects"], 2)
            self.assertEqual(merged["matched_reference_objects"], 0)
            self.assertEqual(merged["output_units"], 1)

    def test_white_paint_and_transparent_hole_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as folder:
            image = np.zeros((20, 20, 4), dtype=np.uint8)
            image[3:17, 3:17] = (0, 80, 40, 255)
            image[8:12, 8:12] = (255, 255, 255, 255)
            path = Path(folder) / "white-fill.png"
            Image.fromarray(image).save(path)
            self.assertEqual(raster_topology(path)["holes"], 1)
            self.assertEqual(raster_topology(path, mode="alpha")["holes"], 0)


class DesignerCorpusTests(unittest.TestCase):
    def test_standard_and_adversarial_truth_svgs_are_unchanged(self):
        cases = fixture_cases() + adversarial_cases()
        self.assertEqual([case["id"] for case in cases], list(ORIGINAL_TRUTH_SVG_SHA256))
        for case in cases:
            with self.subTest(case=case["id"]):
                digest = hashlib.sha256(case["svg"].encode("utf-8")).hexdigest()
                self.assertEqual(digest[:16], ORIGINAL_TRUTH_SVG_SHA256[case["id"]])
        with tempfile.TemporaryDirectory() as folder:
            manifest = generate(Path(folder), widths=(128,), suite="adversarial")
            for record in manifest["cases"]:
                svg = (Path(folder) / record["svg"]).read_bytes()
                self.assertEqual(hashlib.sha256(svg).hexdigest()[:16], ORIGINAL_TRUTH_SVG_SHA256[record["id"]])
                self.assertEqual(record["svg_sha256"], hashlib.sha256(svg).hexdigest())
                self.assertEqual([r["variant"] for r in record["rasters"]], ["clean"])

    def test_new_suites_have_unique_ids_and_declared_object_groups(self):
        suites = all_cases()
        self.assertEqual(len(suites["composite"]), 11)
        self.assertEqual(len(suites["counterexamples"]), 8)
        ids = [case["id"] for cases in suites.values() for case in cases]
        self.assertEqual(len(ids), len(set(ids)))
        for suite, prefix in (("composite", "c"), ("counterexamples", "n")):
            for case in suites[suite]:
                with self.subTest(case=case["id"]):
                    self.assertRegex(case["id"], rf"^{prefix}\d\d_[a-z_]+$")
                    root = ET.fromstring(case["svg"])
                    groups = [node.get("id") for node in root if node.get("id", "").startswith("object-")]
                    self.assertEqual(len(groups), case["expected_objects"])
                    self.assertEqual([item["id"] for item in case["objects"]], groups)
                    element_ids = [node.get("id") for node in root.iter() if node.get("id")]
                    self.assertEqual(len(element_ids), len(set(element_ids)))
                    self.assertEqual(svg_structure(case["svg"])["selection_unit_count"], case["expected_objects"])
                    self.assertTrue(case["required_properties"])

    def test_every_case_has_object_metadata_with_spec_fields(self):
        for suite, cases in all_cases().items():
            for case in cases:
                self.assertEqual(len(case["objects"]), case["expected_objects"])
                for item in case["objects"]:
                    with self.subTest(case=case["id"], object=item["id"]):
                        self.assertLessEqual({"id", "kind", "params", "paint", "regular_target", "counterexample"}, set(item))
                        self.assertIn(item["kind"], KINDS)
                        self.assertIn(item["regular_target"], (None, "circle", "ellipse", "rect", "round_rect"))
                        paint = item["paint"]
                        if isinstance(paint, str):
                            self.assertRegex(paint, r"^#[0-9a-f]{6}$")
                        else:
                            self.assertIn(paint, ({"gradient": "linear"}, {"gradient": "radial"}))

    def test_metadata_spot_checks(self):
        cases = {case["id"]: case for cases in all_cases().values() for case in cases}

        def item(case_id, number):
            return cases[case_id]["objects"][number - 1]
        self.assertEqual(item("01_circle", 1)["params"], {"cx": 128.0, "cy": 128.0, "r": 78.0})
        self.assertEqual(item("02_ellipse", 1)["params"], {"cx": 128.0, "cy": 128.0, "rx": 88.0, "ry": 48.0, "rotation": -25.0})
        self.assertEqual((item("03_round_rect", 1)["kind"], item("03_round_rect", 1)["params"]["ry"]), ("round_rect", 24.0))
        self.assertEqual(item("16_narrow_channels", 1)["kind"], "rect")
        self.assertEqual([item("06_thin_lines", n)["params"]["stroke_width"] for n in (1, 2, 3)], [2.0, 4.0, 6.0])
        self.assertEqual(item("06_thin_lines", 1)["params"]["linecap"], "round")
        self.assertEqual(item("13_intentional_details", 4)["kind"], "stroke")  # no fill attribute, zero area
        self.assertEqual(item("13_intentional_details", 2)["regular_target"], "circle")
        self.assertEqual(item("09_linear_gradient", 1)["paint"], {"gradient": "linear"})
        self.assertEqual(item("10_radial_gradient", 1)["paint"], {"gradient": "radial"})
        self.assertEqual(item("05_compound_holes", 1)["regular_target"], None)
        ring = item("c01_badge", 2)
        self.assertEqual((ring["kind"], ring["paint"], ring["params"]["element"], ring["regular_target"]),
                         ("stroke", "#f2c14e", "circle", None))
        rays = item("c05_sun", 2)
        self.assertEqual((rays["kind"], rays["paint"], rays["params"]["drawable_count"]), ("group", "#e9a23b", 8))
        tag = item("c09_tag", 1)
        self.assertEqual((tag["kind"], tag["params"]["rotation"], tag["params"]["x"], tag["params"]["rx"]),
                         ("round_rect", -15.0, 64.0, 16.0))
        punch = item("c09_tag", 2)["params"]
        expected = (128 - 44 * math.cos(math.radians(15)) - 36 * math.sin(math.radians(15)),
                    128 + 44 * math.sin(math.radians(15)) - 36 * math.cos(math.radians(15)))
        self.assertAlmostEqual(punch["cx"], expected[0], delta=0.001)
        self.assertAlmostEqual(punch["cy"], expected[1], delta=0.001)
        self.assertTrue(cases["c09_tag"]["svg"].count(f'{punch["cx"]:g} {punch["cy"]:g}') == 1)  # string starts at the punch
        self.assertEqual((item("c03_map_pin", 2)["kind"], item("c03_map_pin", 2)["regular_target"]), ("path", None))
        self.assertEqual(item("c03_map_pin", 1)["kind"], "ellipse")
        self.assertEqual(item("c07_chat_bubble", 1)["regular_target"], None)
        self.assertEqual((item("c06_shield", 3)["kind"], item("c06_shield", 2)["params"]["linejoin"]), ("path", "round"))
        self.assertEqual(item("c04_pill_label", 1)["params"]["rx"], 44.0)
        tilted = item("n03_tilted_rect", 1)
        self.assertEqual((tilted["kind"], tilted["params"]["rotation"], tilted["regular_target"]), ("rect", 1.5, "rect"))
        self.assertEqual(tilted["counterexample"]["must_not_become"], ["axis_aligned_rect"])
        self.assertEqual(item("n05_dodecagon", 1)["kind"], "path")
        for case_id, number in (("c08_overlap", 1), ("c10_grid", 4), ("c02_app_icon", 3)):
            self.assertIsNone(item(case_id, number)["counterexample"])
        # Exact level rectangles written as paths should come back as native rects.
        for case_id in ("11_touching_colours", "n07_near_colours"):
            self.assertEqual([(o["kind"], o["regular_target"]) for o in cases[case_id]["objects"]], [("path", "rect")] * 2)
        self.assertEqual(item("n07_near_colours", 2)["counterexample"]["must_not_become"], ["merged_paint"])
        # The handle and string overlap shapes of another paint, so every visible boundary is a colour edge.
        self.assertEqual((item("c02_app_icon", 4)["paint"], item("c02_app_icon", 2)["paint"]), ("#d9a441", "#f4ead5"))
        self.assertEqual((item("c09_tag", 3)["paint"], item("c09_tag", 1)["paint"]), ("#b58a4c", "#6a4c93"))

    def test_tasks_and_symmetry_reference_real_objects(self):
        cases = {case["id"]: case for cases in all_cases().values() for case in cases}
        for case in cases.values():
            names = {item["id"] for item in case["objects"]}
            with self.subTest(case=case["id"]):
                self.assertEqual([task["id"] for task in case["tasks"]], [f"t{n}" for n in range(1, len(case["tasks"]) + 1)])
                for task in case["tasks"]:
                    self.assertIn(task["kind"], TASK_KINDS)
                    self.assertIn(task["object"], names)
                    self.assertTrue(task["note"])
                symmetry = case["symmetry"]
                if symmetry is not None:
                    self.assertEqual((symmetry["axis"], symmetry["x"]), ("vertical", 128.0))
                    self.assertLessEqual({name for pair in symmetry["pairs"] for name in pair} | set(symmetry["self"]), names)
                    self.assertIsInstance(symmetry["intended"], bool)

        def tasks(case_id):
            return [(task["kind"], int(task["object"][-2:])) for task in cases[case_id]["tasks"]]
        for case_id, expected in (("01_circle", ("edit_radius", 1)), ("02_ellipse", ("edit_radius", 1)),
                                  ("03_round_rect", ("edit_radius", 1)), ("11_touching_colours", ("recolor", 1)),
                                  ("13_intentional_details", ("delete", 2)), ("14_symmetric_logo", ("recolor", 2)),
                                  ("16_narrow_channels", ("recolor", 3))):
            self.assertIn(expected, tasks(case_id))
        self.assertEqual(tasks("12_occlusion"), [("move", 2), ("edit_radius", 1)])
        self.assertEqual(tasks("c01_badge"), [("recolor", 1), ("edit_radius", 3), ("delete", 4), ("recolor", 2)])
        self.assertEqual(tasks("c02_app_icon"), [("edit_radius", 1), ("edit_radius", 2), ("recolor", 4), ("move", 4)])
        self.assertEqual(tasks("c08_overlap"), [("move", 2), ("edit_radius", 1), ("recolor", 3)])
        self.assertIn("Select Same Fill", cases["c10_grid"]["tasks"][0]["note"])
        self.assertEqual(cases["c01_badge"]["symmetry"]["self"], ["object-01", "object-02", "object-03", "object-04"])
        self.assertEqual(cases["14_symmetric_logo"]["symmetry"]["pairs"], [["object-01", "object-02"]])
        asymmetric = cases["n04_asymmetric_mark"]["symmetry"]
        self.assertEqual((asymmetric["pairs"], asymmetric["intended"]), ([["object-01", "object-02"]], False))
        for case_id in ("c02_app_icon", "c08_overlap", "c09_tag", "01_circle"):
            self.assertIsNone(cases[case_id]["symmetry"])

    def test_counterexample_distinctions_are_plausible(self):
        cases = {case["id"]: case for case in counterexample_cases()}

        def counter(case_id, number=1):
            return cases[case_id]["objects"][number - 1]["counterexample"]
        for case in cases.values():
            flagged = [item["counterexample"] for item in case["objects"] if item["counterexample"]]
            self.assertEqual(len(flagged), 1, case["id"])
            self.assertEqual(flagged[0]["distinction_units"], min(flagged[0]["distinction_by_kind"].values()))
            self.assertEqual(set(flagged[0]["distinction_by_kind"]), set(flagged[0]["must_not_become"]))
        # Minimax circle sits halfway between vertices (r) and edge midpoints (r cos 15 deg), so the
        # best fit is half of the circumscribed circle's r (1 - cos 15 deg).
        self.assertAlmostEqual(counter("n05_dodecagon")["distinction_units"], 84 * (1 - math.cos(math.radians(15))) / 2, delta=0.002)
        # Squircle radius spans 88 .. 88 * 2**0.25; a circle splits that range, a rounded square hugs it.
        squircle = counter("n02_squircle")["distinction_by_kind"]
        self.assertAlmostEqual(squircle["circle"], 88 * (2 ** 0.25 - 1) / 2, delta=0.002)
        self.assertTrue(0.3 < squircle["round_rect"] < 1.0)
        # Level rectangle vs 1.5 degree tilt: below half the long edge's rise, 80 sin 1.5 deg.
        tilt = counter("n03_tilted_rect")["distinction_units"]
        self.assertTrue(1.8 < tilt < 80 * math.sin(math.radians(1.5)), tilt)
        self.assertAlmostEqual(counter("n04_asymmetric_mark", 2)["distinction_units"], 10.0, delta=0.1)
        # One shared radius against 6/18/32/48: no worse than snapping to radius 27 in the same box.
        self.assertTrue(4.0 < counter("n06_mixed_radii")["distinction_units"] < (math.sqrt(2) - 1) * 21)
        near = counter("n07_near_colours", 2)
        self.assertEqual((near["distinction_units"], near["distinction_basis"]), (0.0, "paint"))
        self.assertAlmostEqual(near["paint_delta_e76"], delta_e76("#2f6b55", "#3a7660"), places=3)
        self.assertGreater(near["paint_delta_e76"], 2.3)
        self.assertEqual(cases["n07_near_colours"]["colour_difference"]["max_channel_difference"], 11)
        egg = counter("n08_egg")["distinction_by_kind"]
        self.assertGreaterEqual(egg["ellipse"], 4.0)
        self.assertGreater(egg["circle"], egg["ellipse"])
        wobble = counter("n01_handdrawn_circle")["distinction_by_kind"]
        self.assertTrue(3.0 < wobble["ellipse"] <= wobble["circle"] < 6.0)

    def test_forbidden_fits_recover_exact_primitives(self):
        # An outline that is itself the forbidden primitive lies at distance ~0, with its own parameters.
        def fit(body, kind):
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><g id="object-01">{body}</g></svg>'
            deviation, params = benchmark._forbidden_fit(svg, "object-01", kind)
            self.assertLess(deviation, 0.01, kind)
            return dict(params)
        circle = fit('<circle cx="131" cy="122" r="66"/>', "circle")
        self.assertTrue(np.allclose([circle[k] for k in ("cx", "cy", "r")], [131, 122, 66], atol=0.01), circle)
        ellipse = fit('<ellipse cx="120" cy="134" rx="82" ry="46" transform="rotate(28 120 134)"/>', "ellipse")
        self.assertTrue(np.allclose([ellipse[k] for k in ("cx", "cy", "rx", "ry", "rotation")], [120, 134, 82, 46, 28],
                                    atol=0.02), ellipse)
        box = fit('<rect x="52" y="70" width="150" height="104" rx="20" transform="rotate(-12 127 122)"/>', "round_rect")
        sizes, rotation = (box["width"], box["height"]), box["rotation"]
        if sizes[0] < sizes[1]:  # the same box described from its other side
            sizes, rotation = sizes[::-1], (rotation + 180) % 180 - 90
        self.assertTrue(np.allclose([box["cx"], box["cy"], *sizes, box["radius"], rotation], [127, 122, 150, 104, 20, -12],
                                    atol=0.02), box)
        level = fit('<rect x="40" y="58" width="170" height="126"/>', "axis_aligned_rect")
        self.assertTrue(np.allclose([level[k] for k in ("cx", "cy", "width", "height")], [125, 121, 170, 126], atol=0.01), level)

    def test_reported_fits_are_locally_optimal_on_dense_samples(self):
        # No small move of a reported best fit lowers the dense maximum, so the search did not stall on a
        # ridge of the max (n06 once stopped 0.005 above a nearby fit) or fit only the coarse samples (n03 corners).
        distance = {"circle": benchmark._circle_distance, "ellipse": benchmark._ellipse_distance,
                    "round_rect": benchmark._round_rect_distance, "axis_aligned_rect": benchmark._axis_rect_distance}
        rng = np.random.default_rng(2026)
        checked = 0
        for case in counterexample_cases():
            for item in case["objects"]:
                for kind in (item["counterexample"] or {}).get("must_not_become", []):
                    if kind not in distance:
                        continue
                    deviation, readable = benchmark._forbidden_fit(case["svg"], item["id"], kind)
                    params = np.array([math.radians(value) if name == "rotation" else value for name, value in readable])
                    unit = np.array([0.01 if name == "rotation" else 1.0 for name, _ in readable])
                    dense, _ = benchmark._object_outline(case["svg"], item["id"], 0.05)
                    random = rng.normal(size=(32, len(params)))
                    directions = np.vstack([np.eye(len(params)), random / np.linalg.norm(random, axis=1, keepdims=True)])
                    moves = np.vstack([directions, -directions]) * unit
                    candidates = np.vstack([params + moves * scale for scale in (0.002, 0.01, 0.05)])
                    nearby = min(float(distance[kind](dense, candidates[i:i + 32]).max(axis=1).min())
                                 for i in range(0, len(candidates), 32))
                    with self.subTest(case=case["id"], kind=kind):
                        self.assertAlmostEqual(float(distance[kind](dense, params[None]).max()), deviation, places=9)
                        self.assertAlmostEqual(item["counterexample"]["distinction_by_kind"][kind], deviation, delta=0.0005)
                        self.assertGreater(nearby, deviation - 0.002)
                    checked += 1
        self.assertEqual(checked, 9)

    def test_new_suites_render_declared_holes_and_distinctions_at_clean_widths(self):
        with tempfile.TemporaryDirectory() as folder:
            for suite in ("composite", "counterexamples"):
                for case in all_cases()[suite]:
                    with self.subTest(case=case["id"]):
                        record = generate_case(case, Path(folder) / suite, (128, 384))
                        self.assertEqual([(r["variant"], r["width"]) for r in record["rasters"]], [("clean", 128), ("clean", 384)])
                        for raster in record["rasters"]:
                            self.assertEqual(raster["topology"]["holes"], case["expected_holes"])
                            with Image.open(Path(folder) / suite / raster["path"]) as image:
                                self.assertEqual(image.size, (raster["width"],) * 2)
                            flagged = {item["id"]: item["counterexample"] for item in record["objects"] if item["counterexample"]}
                            if not flagged:
                                self.assertNotIn("distinction_px", raster)
                                continue
                            for name, counter in flagged.items():
                                px = raster["distinction_px"][name]
                                self.assertAlmostEqual(px, counter["distinction_units"] * raster["width"] / 256, places=3)
                                if counter["distinction_basis"] == "outline":
                                    self.assertEqual(raster["distinguishable"][name], px >= 1.5)
                                by_kind = raster["distinction_px_by_kind"][name]
                                self.assertEqual(list(by_kind), counter["must_not_become"])
                                for kind, value in by_kind.items():
                                    self.assertAlmostEqual(value, counter["distinction_by_kind"][kind] * raster["width"] / 256, places=3)
                                    visible = counter["paint_delta_e76"] >= 2.3 if kind == "merged_paint" else value >= 1.5
                                    self.assertEqual(raster["distinguishable_by_kind"][name][kind], visible, kind)
                        self.assertEqual(record["same_paint_contacts"], [])
                        flags = {item: [r["distinguishable"][item] for r in record["rasters"]]
                                 for item in record["rasters"][0].get("distinguishable", {})}
                        kind_flags = {item: [r["distinguishable_by_kind"][item] for r in record["rasters"]] for item in flags}
                        if case["id"] == "n05_dodecagon":
                            self.assertEqual(flags["object-01"], [False, True])
                        if case["id"] == "n07_near_colours":
                            self.assertEqual(flags["object-02"], [True, True])
                        if case["id"] == "n02_squircle":
                            # The rounded-square fit stays under 1.5 px even at 384 px, so the object-level flag
                            # is False; a circle (8.3 units away) is visible at both widths and must be judged.
                            self.assertEqual(flags["object-01"], [False, False])
                            self.assertEqual(kind_flags["object-01"], [{"round_rect": False, "circle": True}] * 2)
                        if case["id"] == "n08_egg":
                            self.assertEqual(kind_flags["object-01"], [{"ellipse": True, "circle": True}] * 2)

    def test_composite_degraded_variants_are_written_without_hole_assertion(self):
        case = next(case for case in composite_cases() if case["id"] == "c02_app_icon")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            record = generate_case(case, folder, (128, 384), variants=DEGRADED_VARIANTS)
            rasters = {raster["variant"]: raster for raster in record["rasters"] if raster["width"] == 384}
            self.assertEqual(list(rasters), ["clean", *DEGRADED_VARIANTS])
            self.assertEqual(rasters["jpeg75"]["path"], "inputs/c02_app_icon_384px_jpeg75.png")
            images = {}
            for name, raster in rasters.items():
                with Image.open(folder / raster["path"]) as image:
                    images[name] = image.copy()
            pixels = {name: np.asarray(image.convert("RGB")).astype(int) for name, image in images.items()}
            for name in DEGRADED_VARIANTS:
                self.assertEqual(images[name].size, (384, 384))
                self.assertEqual(rasters[name]["width"], 384)
                self.assertGreater(np.abs(pixels[name] - pixels["clean"]).max(), 8, name)
                self.assertEqual(rasters[name]["render"]["png_sha256"],
                                 hashlib.sha256((folder / rasters[name]["path"]).read_bytes()).hexdigest())
                self.assertIn("holes", rasters[name]["topology"])
                # Degraded bytes depend on Pillow and its codecs, so their versions are recorded.
                self.assertEqual(rasters[name]["render"]["image_library"]["pillow"], PIL.__version__)
                self.assertEqual(rasters[name]["render"]["image_library"]["libjpeg"], PIL.features.version("jpg"))
            self.assertEqual(images["jpeg75"].mode, "RGB")
            self.assertEqual(tuple(pixels["offwhite"][2, 2]), (0xf6, 0xf3, 0xec))
            with Image.open(folder / "inputs/c02_app_icon_128px.png") as low:
                low = low.resize((384, 384), Image.Resampling.BICUBIC)
            self.assertTrue(np.array_equal(np.asarray(low), np.asarray(images["upscaled"])))
            self.assertLess(np.abs(pixels["blur"] - pixels["clean"]).mean(), 3)
            again = folder / "again.png"
            benchmark.render_degraded(folder / record["svg"], again, "jpeg75")
            self.assertEqual(again.read_bytes(), (folder / rasters["jpeg75"]["path"]).read_bytes())

    def test_hole_count_is_asserted_on_clean_rasters_only(self):
        # A wrong contrast hole count on a degraded copy is recorded; on a clean raster it stops generation.
        case = next(case for case in composite_cases() if case["id"] == "c02_app_icon")
        real = benchmark.raster_topology

        def wrong_holes_when(selected):
            def topology(path, *, mode="contrast"):
                result = real(path, mode=mode)
                return {**result, "holes": 99} if mode == "contrast" and selected(Path(path).stem) else result
            return topology
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(benchmark, "raster_topology", wrong_holes_when(lambda stem: not stem.endswith("px"))):
                record = generate_case(case, Path(folder) / "degraded", (384,), variants=DEGRADED_VARIANTS)
            self.assertEqual([(r["variant"], r["topology"]["holes"]) for r in record["rasters"]],
                             [("clean", 0)] + [(variant, 99) for variant in DEGRADED_VARIANTS])
            with mock.patch.object(benchmark, "raster_topology", wrong_holes_when(lambda stem: stem.endswith("px"))):
                with self.assertRaisesRegex(AssertionError, "99 holes, expected 0"):
                    generate_case(case, Path(folder) / "clean", (384,), variants=DEGRADED_VARIANTS)

    def test_generate_accepts_new_suites_with_per_suite_defaults(self):
        self.assertEqual({name: settings["widths"] for name, settings in SUITES.items()},
                         {name: (128, 384) for name in ("standard", "adversarial", "composite", "counterexamples")})
        self.assertEqual(SUITES["composite"]["variants"], DEGRADED_VARIANTS)
        with tempfile.TemporaryDirectory() as folder:
            for suite, count in (("composite", 11), ("counterexamples", 8)):
                manifest = generate(Path(folder) / suite, widths=(128,), suite=suite)
                self.assertEqual((manifest["suite"], manifest["case_count"], manifest["raster_count"]), (suite, count, count))
                self.assertEqual(manifest["degraded_variants"], [])  # degraded copies derive from the 384 px raster
                disk = json.loads((Path(folder) / suite / "truth-manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(disk["cases"], manifest["cases"])
                self.assertTrue((Path(folder) / suite / "groundtruth-contact-sheet.png").exists())
                self.assertIn("rotated by 'rotation' about its own centre", manifest["params_convention"])
                self.assertIn("distinguishable_by_kind", manifest["distinction_scope"])
                self.assertIn("narrower than about 1 unit", manifest["same_paint_contact_scope"])
                self.assertEqual([case["same_paint_contacts"] for case in manifest["cases"]], [[]] * count)
            with self.assertRaises(ValueError):
                generate(Path(folder) / "unknown", widths=(128,), suite="unknown")

    def test_metadata_reads_inherited_style_paints_and_canonical_transforms(self):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'
               '<defs><radialGradient id="Glow"><stop offset="0" stop-color="#fff"/></radialGradient></defs>'
               '<g id="object-01" fill="#ABC"><circle cx="10" cy="20" r="5" transform="translate(5 6)"/></g>'
               '<g id="object-02"><rect width="40" height="20" ry="4" style="fill:url(#Glow)" '
               'transform="translate(100 100) rotate(90 20 10)"/></g>'
               '<g id="object-03"><path d="m10 10 h20 v20 h-20 z" stroke="black" style="stroke-width:3"/></g>'
               '<g id="object-04"><polyline points="0,0 10,10" fill="none" stroke="#123456" stroke-width="2" '
               'stroke-linecap="square"/></g>'
               '<g id="object-05"><line x1="0" y1="0" x2="5" y2="5" stroke="#00ff00"/><circle cx="1" cy="1" r="1" fill="#00ff00"/></g>'
               '</svg>')
        objects = object_metadata(svg, {3: {"regular_target": "rect"}})
        self.assertEqual([item["kind"] for item in objects], ["circle", "round_rect", "path", "stroke", "group"])
        self.assertEqual((objects[0]["params"], objects[0]["paint"]), ({"cx": 15.0, "cy": 26.0, "r": 5.0}, "#aabbcc"))
        # A rect repeats every 180 degrees, so rotate(90) is reported as -90 (rotations lie in [-90, 90)).
        self.assertEqual(objects[1]["params"], {"x": 100.0, "y": 100.0, "width": 40.0, "height": 20.0,
                                                "rx": 4.0, "ry": 4.0, "rotation": -90.0})
        self.assertEqual(objects[1]["paint"], {"gradient": "radial"})
        self.assertEqual((objects[2]["paint"], objects[2]["regular_target"]), ("#000000", "rect"))
        self.assertEqual(objects[3]["params"]["linecap"], "square")
        self.assertEqual((objects[3]["paint"], objects[3]["paint_role"]), ("#123456", "stroke"))
        self.assertEqual((objects[4]["paint"], objects[4]["paint_role"]), ("#00ff00", "mixed"))
        with self.assertRaises(ValueError):
            object_metadata(svg, {"object-09": {"regular_target": None}})
        with self.assertRaises(ValueError):
            object_metadata(svg.replace("rotate(90 20 10)", "skewX(10)"))

    def test_ellipse_and_rect_params_have_one_canonical_form(self):
        # The same ellipse written three ways reports the same params: rx >= ry, rotation in [-90, 90).
        same = ['<ellipse cx="128" cy="128" rx="88" ry="48" transform="rotate(-25 128 128)" fill="#286e9b"/>',
                '<ellipse cx="128" cy="128" rx="88" ry="48" transform="rotate(155 128 128)" fill="#286e9b"/>',
                '<ellipse cx="128" cy="128" rx="48" ry="88" transform="rotate(65 128 128)" fill="#286e9b"/>']
        params = [item["params"] for item in object_metadata(truth(*same))]
        self.assertEqual(params, [{"cx": 128.0, "cy": 128.0, "rx": 88.0, "ry": 48.0, "rotation": -25.0}] * 3)
        round_ellipse = object_metadata(truth('<ellipse cx="9" cy="9" rx="5" ry="5" transform="rotate(40 9 9)"/>'))[0]
        self.assertEqual(round_ellipse["params"]["rotation"], 0.0)
        # A rect rotated about another point: x/y/width/height are the unrotated box around the rotated centre.
        rect = object_metadata(truth('<rect x="100" y="60" width="80" height="40" rx="6" transform="rotate(20)"/>'))[0]
        angle = math.radians(20)
        centre = (140 * math.cos(angle) - 80 * math.sin(angle), 140 * math.sin(angle) + 80 * math.cos(angle))
        self.assertAlmostEqual(rect["params"]["x"], centre[0] - 40, places=5)
        self.assertAlmostEqual(rect["params"]["y"], centre[1] - 20, places=5)
        self.assertEqual([rect["params"][k] for k in ("width", "height", "rx", "rotation")], [80.0, 40.0, 6.0, 20.0])

    def test_paints_normalise_to_hex_and_lengths_accept_absolute_units(self):
        def first(body):
            return object_metadata(truth(body))[0]
        for fill, expected in (("red", "#ff0000"), ("rgb(255,0,0)", "#ff0000"), ("rgb(100%, 0%, 50%)", "#ff0080"),
                               ("RGBA(0, 128, 255, 1)", "#0080ff"), ("#ABC", "#aabbcc"), (" Navy ", "#000080")):
            self.assertEqual(first(f'<circle cx="9" cy="9" r="5" fill="{fill}"/>')["paint"], expected, fill)
        self.assertEqual(first('<circle cx="9" cy="9" r="5" fill="currentColor" color="#123456"/>')["paint"], "#123456")
        self.assertEqual(first('<g color="#654321"><path d="M1 1 H9" stroke="currentColor"/></g>')["paint"], "#654321")
        for fill in ("#FF000080", "rgba(255,0,0,0.5)", "rgb(255 0 0 / 50%)", "tomato", "hsl(0, 100%, 50%)", "transparent"):
            with self.subTest(fill=fill), self.assertRaises(ValueError):
                first(f'<circle cx="9" cy="9" r="5" fill="{fill}"/>')
        with self.assertRaises(ValueError):
            first('<circle cx="9" cy="9" r="5" fill="none"/>')  # paints nothing
        widths = [first(f'<path d="M10 10 H100" fill="none" stroke="#000000" stroke-width="{w}"/>')["params"]["stroke_width"]
                  for w in ("4px", "3pt", "0.5in", " 2 ")]
        self.assertEqual(widths, [4.0, 4.0, 48.0, 2.0])
        self.assertEqual(first('<circle cx="10px" cy="10" r="2mm" fill="#000"/>')["params"], {"cx": 10.0, "cy": 10.0, "r": 7.559055})
        for width in ("1em", "10%", "4 px x"):
            with self.subTest(width=width), self.assertRaises(ValueError):
                first(f'<path d="M10 10 H100" fill="none" stroke="#000000" stroke-width="{width}"/>')

    def test_path_flattening_follows_svg_command_rules(self):
        ring = benchmark._flatten_path("M98 104 a30 30 0 1 0 60 0 a30 30 0 1 0 -60 0 Z")
        self.assertEqual(len(ring), 1)
        self.assertAlmostEqual(abs(benchmark._shoelace(ring[0][0])), math.pi * 900, delta=1.0)
        box = benchmark._flatten_path("m10 10 h50 v40 h-50 z m100 0 H120 V20 Z")
        self.assertEqual([abs(benchmark._shoelace(points)) for points, _ in box], [2000.0, 50.0])
        smooth = benchmark._flatten_path("M0 0 C0 10 10 10 10 0 S20 -10 20 0", step=0.01)[0][0]
        self.assertAlmostEqual(smooth[np.argmin(np.abs(smooth[:, 0] - 15))][1], -7.5, delta=0.05)
        quad = benchmark._flatten_path("M0 0 Q10 10 20 0 T40 0", step=0.01)[0][0]
        self.assertTrue(np.allclose(quad[-1], [40, 0]))
        self.assertAlmostEqual(quad[np.argmin(np.abs(quad[:, 0] - 30))][1], -5.0, delta=0.05)
        with self.assertRaises(ValueError):
            benchmark._flatten_path("M0 0 L")
        # Only identical endpoints omit an arc; endpoints 0.001 apart draw a nearly full circle.
        near = benchmark._flatten_path("M100 100 A50 50 0 1 1 100.001 100 Z")
        self.assertAlmostEqual(abs(benchmark._shoelace(near[0][0])), math.pi * 2500, delta=1.0)
        self.assertEqual(abs(benchmark._shoelace(benchmark._flatten_path("M100 100 A50 50 0 1 1 100 100 Z")[0][0])), 0.0)
        disc = object_metadata(truth('<path d="M100 100 A50 50 0 1 1 100.001 100 Z" fill="#000000" stroke="#ff0000" '
                                     'stroke-width="2"/>'))[0]
        self.assertEqual((disc["kind"], disc["paint"], disc["paint_role"]), ("path", "#000000", "fill"))

    def test_outline_distinctions_close_open_fills_and_reject_strokes(self):
        def counter(body, kinds, number=1, *others):
            overrides = {number: {"counterexample": {"must_not_become": kinds, "reason": "probe"}}}
            return object_metadata(truth(body, *others), overrides)[number - 1]["counterexample"]
        # Fill closes an open subpath: without Z, as a polyline or with Z, the outline is the same triangle.
        closed = counter('<path d="M48 60 L208 60 L128 208 Z" fill="#445566"/>', ["circle"])
        self.assertGreater(closed["distinction_units"], 25.0)
        for body in ('<path d="M48 60 L208 60 L128 208" fill="#445566"/>',
                     '<polyline points="48,60 208,60 128,208" fill="#445566"/>'):
            self.assertEqual(counter(body, ["circle"])["distinction_by_kind"], closed["distinction_by_kind"], body)
        # A stroke's painted outline is not its centreline, so outline distinctions reject stroked objects.
        for body in ('<circle cx="128" cy="128" r="60" fill="none" stroke="#000000" stroke-width="30"/>',
                     '<circle cx="128" cy="128" r="60" fill="#000000" stroke="#ff0000" stroke-width="8"/>'):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "without stroke"):
                counter(body, ["circle"])
        # Paint distinctions need no outline.
        lines = counter('<path d="M20 40 H200" stroke="#2f6b55" stroke-width="6"/>', ["merged_paint"], 2,
                        '<path d="M20 80 H200" stroke="#3a7660" stroke-width="6"/>')
        self.assertEqual((lines["distinction_units"], lines["distinction_basis"]), (0.0, "paint"))

    def test_ellipse_distance_is_exact_inside_elongated_ellipses(self):
        # Deep inside a thin ellipse the nearest boundary point lies on a long side, not at a vertex.
        params = np.array([[128.0, 120.0, 90.0, 40.0, 0.4], [128.0, 128.0, 100.0, 5.0, -1.2], [128.0, 128.0, 30.0, 70.0, 0.3]])
        points = np.random.default_rng(3).uniform(20, 236, size=(150, 2))
        points = np.vstack([points, [[128.0, 128.0], [150.0, 128.0], [128.0, 120.0]]])
        found = benchmark._ellipse_distance(points, params)
        t = np.linspace(0, 2 * math.pi, 60000, endpoint=False)
        for row, (cx, cy, a, b, theta) in enumerate(params):
            c, s = math.cos(theta), math.sin(theta)
            boundary = np.stack([cx + c * a * np.cos(t) - s * b * np.sin(t), cy + s * a * np.cos(t) + c * b * np.sin(t)], 1)
            brute = np.array([np.hypot(*(boundary - point).T).min() for point in points])
            # Sampled boundaries are only exact to ~1e-4 units for points at least 0.5 units away.
            away = brute >= 0.5
            with self.subTest(ellipse=row):
                self.assertGreater(brute[away].max(), 20.0)
                self.assertLess(np.abs(found[row][away] - brute[away]).max(), 1e-3)
                self.assertLess(found[row][~away].max(initial=0.0), 0.51)
        self.assertTrue(np.isinf(benchmark._ellipse_distance(points[:2], np.array([[128.0, 128.0, 0.0, 5.0, 0.0]]))).all())

    def test_same_paint_objects_never_share_an_invisible_edge(self):
        for cases in all_cases().values():
            for case in cases:
                with self.subTest(case=case["id"]):
                    self.assertEqual(benchmark.same_paint_contacts(case["svg"], case["objects"]), [])
        # As first specified, the c02 handle had the lens ring's paint and the c09 string the tag's: the edge
        # between them was not in the raster, so their visible ownership depended on unseen stacking.
        composite = {case["id"]: case for case in composite_cases()}
        for case_id, (now, then), pair in (("c02_app_icon", ("#d9a441", "#f4ead5"), ["object-02", "object-04"]),
                                           ("c09_tag", ("#b58a4c", "#6a4c93"), ["object-01", "object-03"])):
            svg = composite[case_id]["svg"].replace(now, then)
            self.assertEqual(benchmark.same_paint_contacts(svg, object_metadata(svg)), [{"objects": pair, "paint": then}])
        # Abutting same-paint rects share an invisible edge; a 2-unit gap is a visible channel.
        for gap, expected in ((0, 1), (2, 0)):
            svg = truth('<rect x="40" y="60" width="80" height="80" fill="#164d34"/>',
                        f'<rect x="{120 + gap}" y="60" width="80" height="80" fill="#164d34"/>')
            self.assertEqual(len(benchmark.same_paint_contacts(svg, object_metadata(svg))), expected, gap)

    def test_legacy_evaluate_compares_transparent_holes_with_alpha_truth(self):
        # A perfect conversion (the truth itself) keeps light marks as paint: white-composited topology
        # counts them as holes, alpha topology does not, and a real hole (c03) counts in both.
        wanted = ("c03_map_pin", "c04_pill_label", "c07_chat_bubble", "c09_tag")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            bench, results = folder / "bench", folder / "results"
            records = [generate_case(case, bench, (128,)) for case in composite_cases() if case["id"] in wanted]
            (bench / "truth-manifest.json").write_text(json.dumps({"cases": records}), encoding="utf-8")
            for record in records:
                name = Path(record["rasters"][0]["path"]).stem
                (results / f"result_{name}").mkdir(parents=True)
                shutil.copyfile(bench / record["svg"], results / f"result_{name}" / f"{name}_vector.svg")
            payload = benchmark.evaluate(bench, results, scratch_root=folder / "masks")
            self.assertTrue((folder / "masks").is_dir())
        rows = {row["case"]: row for row in payload["cases"]}
        self.assertEqual({case_id: (row["expected_holes"], row["expected_transparent_holes"]) for case_id, row in rows.items()},
                         {"c03_map_pin": (1, 1), "c04_pill_label": (3, 0), "c07_chat_bubble": (3, 0), "c09_tag": (1, 0)})
        for case_id, row in rows.items():
            with self.subTest(case=case_id):
                self.assertEqual((row["hole_count_matches"], row["transparent_hole_count_matches"]), (True, True))
                self.assertEqual(row["output_alpha_topology"]["holes"], row["expected_transparent_holes"])


if __name__ == "__main__":
    unittest.main()
