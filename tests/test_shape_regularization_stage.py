"""shape_regularization_stage: applicability, report, rollback and guards."""
import hashlib
import itertools
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from PIL import Image, ImageDraw

import shape_regularization_stage as stage
import source_scene_window
from source_edge_reconstruction import _native_mapping
from svg_renderer import render_svg_reference
import vector_cleanroom
from vector_cleanroom import validate_svg_stage_renders


def _svg(width, height, viewbox, body='<g fill="#1f5e7a" fill-rule="evenodd">'
         '<path d="M40 30 L120 30 L120 100 L40 100 Z"/></g>'):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="{viewbox}">{body}</svg>').encode("utf-8")


def _page(size, *, background=(255, 255, 255, 255), ink=(31, 94, 122, 255)):
    image = Image.new("RGBA", size, background)
    width, height = size
    ImageDraw.Draw(image).rectangle(
        (width // 5, height // 5, width // 2, height // 2), fill=ink)
    return image


def _processed_reference(image):
    rgba = np.asarray(image.convert("RGBA")).copy()
    light = np.max(np.abs(rgba[:, :, :3].astype(int) - 255), axis=2) <= 8
    rgba[:, :, 3] = np.where(light, 0, 255)
    return Image.fromarray(rgba, "RGBA")


def _header_only_png(path, width, height):
    """A PNG signature, IHDR and IEND: the size is readable, no pixel is."""
    def chunk(kind, data):
        body = kind + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IEND", b""))


class ShapeRegularizationShellTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _case(self, svg_bytes, source, reference=None):
        svg = self.root / "doc.svg"
        svg.write_bytes(svg_bytes)
        source_png = self.root / "source.png"
        if isinstance(source, Image.Image):
            source.save(source_png)
            reference = reference or _processed_reference(source)
        else:
            source(source_png)
        reference_png = self.root / "reference.png"
        if reference is not None:
            reference.save(reference_png)
        return svg, source_png, reference_png

    def _run(self, svg, source_png, reference_png, **kwargs):
        with Image.open(source_png) as image:
            size = image.size
        kwargs.setdefault("native_mapping", stage.native_mapping_record(
            svg.read_bytes(), size))
        kwargs.setdefault("guards", {})
        original = svg.read_bytes()
        report = stage.attempt_shape_regularization(
            svg, source_png, reference_png, **kwargs)
        self.assertEqual(svg.read_bytes(), original)
        self.assertEqual(report["before_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(report["after_sha256"], report["before_sha256"])
        return report

    def test_t0_8_rgba_source_with_transparency_is_not_applicable(self):
        source = _page((300, 200), background=(255, 255, 255, 0))
        report = self._run(*self._case(_svg(300, 200, "0 0 300 200"), source))
        self.assertEqual((report["status"], report["reason"]),
                         ("not_applicable", "source_not_opaque"))
        self.assertEqual(report["applicability"]["source_minimum_alpha"], 0)

    def test_t0_8_viewbox_that_is_not_a_rounded_downsize_is_not_applicable(self):
        report = self._run(*self._case(_svg(300, 200, "0 0 205 140"),
                                       _page((300, 200))))
        self.assertEqual((report["status"], report["reason"]),
                         ("not_applicable", "alignment"))
        self.assertFalse(report["units"]["native_canvas_aspect_compatible"])
        for viewbox in ("10 0 300 200", "0 0 0 200", "bogus"):
            with self.subTest(viewbox=viewbox):
                report = self._run(*self._case(_svg(300, 200, viewbox),
                                               _page((300, 200))))
                self.assertEqual((report["status"], report["reason"]),
                                 ("not_applicable", "alignment"))

    def test_t0_8_source_above_8m_px_is_refused_from_the_header(self):
        svg, source_png, reference_png = self._case(
            _svg(3000, 3000, "0 0 2048 2048"),
            lambda path: _header_only_png(path, 3000, 3000))
        refuse = AssertionError("the budget check must not render or decode")
        with mock.patch("svg_renderer.render_svg_reference", side_effect=refuse), \
                mock.patch("source_edge_reconstruction._native_rgba",
                           side_effect=refuse):
            report = self._run(svg, source_png, reference_png)
        self.assertEqual((report["status"], report["reason"]),
                         ("not_applicable", "source_pixel_budget_exceeded"))
        budget = report["applicability"]["source_pixel_budget"]
        self.assertEqual(budget["pixels"], 9_000_000)
        self.assertEqual(budget["checked_from"], "png_header")
        self.assertFalse(budget["within_budget"])

    def test_t0_8_non_confident_paper_is_not_applicable(self):
        source = _page((300, 200), background=(200, 200, 200, 255))
        reference = _processed_reference(_page((300, 200)))
        report = self._run(*self._case(_svg(300, 200, "0 0 300 200"), source,
                                       reference))
        self.assertEqual((report["status"], report["reason"]),
                         ("not_applicable", "paper_not_confident"))
        self.assertFalse(report["applicability"]["paper"]["confident"])

    def test_t0_8_rounded_downsize_is_applicable_and_uses_the_renderer_mapping(self):
        report = self._run(*self._case(_svg(300, 200, "0 0 205 137"),
                                       _page((300, 200))))
        self.assertEqual((report["status"], report["reason"]),
                         ("no_candidates", "no_generators"))
        scale, translate = _native_mapping((205, 137), (300, 200))
        units = report["units"]
        self.assertEqual(units["scale"], float(scale))
        self.assertEqual(units["translate"], [float(v) for v in translate])
        self.assertTrue(units["native_canvas_aspect_compatible"])
        self.assertEqual(units["source_size"], [300, 200])
        self.assertEqual(units["viewbox"], [0.0, 0.0, 205.0, 137.0])
        self.assertTrue(report["applicability"]["paper"]["confident"])
        mapping = stage.native_mapping_record(_svg(300, 200, "0 0 205 137"),
                                              (300, 200))
        x, y = stage.user_to_native(mapping, 102.5, 68.5)
        self.assertAlmostEqual(x, 150.0)
        self.assertAlmostEqual(y, 100.0)
        back_x, back_y = stage.native_to_user(mapping, x, y)
        self.assertAlmostEqual(back_x, 102.5, places=9)
        self.assertAlmostEqual(back_y, 68.5, places=9)
        self.assertAlmostEqual(stage.native_length_to_user(mapping, scale), 1.0)

    def test_no_candidates_report_has_every_section(self):
        report = self._run(*self._case(_svg(300, 200, "0 0 300 200"),
                                       _page((300, 200))))
        self.assertEqual(report["status"], "no_candidates")
        self.assertEqual(report["schema"], stage.SCHEMA)
        self.assertEqual(report["level"], "regular")
        for key in ("units", "tolerance_policy", "caps", "work_counters",
                    "eligible", "candidates", "transactions", "committed",
                    "kept_drawn", "undecidable", "rejected_by_guard",
                    "not_attempted", "hints", "guards", "subset_search",
                    "before_sha256", "after_sha256", "elapsed_seconds"):
            self.assertIn(key, report)
        policy = report["tolerance_policy"]
        self.assertIs(policy["PROTECT_SUBTAU_SYSTEMATIC"], True)
        self.assertEqual(policy["INK_INK_BINS"], "undecidable")
        self.assertEqual((policy["tau_minimum_px"], policy["tau_maximum_px"]),
                         (0.5, 1.0))
        self.assertEqual(report["caps"], dict(stage.DEFAULT_CAPS))
        self.assertEqual(stage.DEFAULT_GENERATORS, ())
        self.assertEqual(report["generators"], [])

    def test_any_exception_becomes_error_with_original_bytes(self):
        svg, source_png, reference_png = self._case(
            _svg(300, 200, "0 0 300 200"), _page((300, 200)))

        def corrupt_then_fail(svg_bytes, *args):
            svg.write_bytes(b"<svg/>")
            raise RuntimeError("evidence failed")

        with mock.patch.object(stage, "_document_applicability",
                               side_effect=corrupt_then_fail):
            report = self._run(svg, source_png, reference_png)
        self.assertEqual(report["status"], "error")
        self.assertIn("evidence failed", report["reason"])

    def test_generators_need_every_bound_guard(self):
        report = self._run(*self._case(_svg(300, 200, "0 0 300 200"),
                                       _page((300, 200))),
                           generators=(object(),), guards={})
        self.assertEqual(report["status"], "error")
        self.assertIn("guards missing", report["reason"])

    def test_mapping_of_another_document_is_an_error(self):
        svg, source_png, reference_png = self._case(
            _svg(300, 200, "0 0 300 200"), _page((300, 200)))
        other = stage.native_mapping_record(_svg(300, 200, "0 0 150 100"),
                                            (300, 200))
        report = self._run(svg, source_png, reference_png, native_mapping=other)
        self.assertEqual(report["status"], "error")
        self.assertIn("native_mapping_mismatch", report["reason"])

    def test_invalid_caps_or_safety_stop_are_errors(self):
        case = self._case(_svg(300, 200, "0 0 300 200"), _page((300, 200)))
        for kwargs in ({"caps": {"maximum_widgets": 3}},
                       {"caps": {"maximum_transactions": -1}},
                       {"maximum_seconds": float("nan")}):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self._run(*case, **kwargs)["status"], "error")
        report = self._run(*case, caps={"maximum_transactions": 2},
                           maximum_seconds=float("inf"))
        self.assertEqual(report["status"], "no_candidates")
        self.assertEqual(report["caps"]["maximum_transactions"], 2)
        self.assertIsNone(report["safety_stop_seconds"])


DOCUMENT = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
    '<defs><linearGradient id="g1"><stop offset="0" stop-color="#000"/></linearGradient></defs>'
    '<g id="layer-1" fill="#1f5e7a" fill-rule="evenodd">'
    '<path id="a" d="M8 8 L40 8 L40 40 L8 40 Z" data-avc-curve-refit="retained"/>'
    '<path d="M44 8 L56 8 L56 20 L44 20 Z M48 12 L52 12 L52 16 L48 16 Z"/>'
    '</g></svg>')
RECT = ('<rect id="a" x="8" y="8" width="32" height="32" '
        'data-avc-regular-shape="rect" data-avc-regular-schema="shape-regularization/v1"/>')


class DomInvariantGuardTests(unittest.TestCase):
    def check(self, after):
        return stage.check_dom_invariants(DOCUMENT.encode(), after.encode())

    def test_identity_and_allowed_geometry_changes_pass(self):
        self.assertTrue(self.check(DOCUMENT)["accepted"])
        result = self.check(DOCUMENT.replace(
            '<path id="a" d="M8 8 L40 8 L40 40 L8 40 Z" data-avc-curve-refit="retained"/>',
            RECT))
        self.assertTrue(result["accepted"], result)
        self.assertEqual(result["changed_drawables"], 1)
        self.assertEqual((result["drawables_before"], result["drawables_after"]), (2, 2))
        result = self.check(DOCUMENT.replace(
            '<path d="M44', '<path id="avc-regular-lines-2-0123456789ab" d="M44'))
        self.assertTrue(result["accepted"], result)
        self.assertEqual(result["new_ids"], ["avc-regular-lines-2-0123456789ab"])

    def test_forbidden_changes_fail(self):
        cases = {
            "id_changed": DOCUMENT.replace('id="a"', 'id="b"'),
            "non_geometry_attribute_changed": DOCUMENT.replace(
                'id="a" d=', 'id="a" fill="#000000" d='),
            "refit_claim_added_or_changed": DOCUMENT.replace(
                'data-avc-curve-refit="retained"',
                'data-avc-curve-refit="retained" data-avc-designer-anchors="4"'),
            "protected_container_changed": DOCUMENT.replace(
                'stop-color="#000"', 'stop-color="#111"'),
            "non_drawable_attributes_changed": DOCUMENT.replace(
                'fill="#1f5e7a"', 'fill="#1f5e7b"'),
            "subpath_count_changed": DOCUMENT.replace(
                ' M48 12 L52 12 L52 16 L48 16 Z', ''),
            "child_count_changed": DOCUMENT.replace(
                '<path d="M44 8 L56 8 L56 20 L44 20 Z M48 12 L52 12 L52 16 L48 16 Z"/>', ''),
            "drawable_tag_changed": DOCUMENT.replace(
                '<path d="M44 8 L56 8 L56 20 L44 20 Z M48 12 L52 12 L52 16 L48 16 Z"/>',
                '<text>8</text>'),
            "duplicate_ids": DOCUMENT.replace('<path d="M44', '<path id="a" d="M44'),
        }
        for reason, after in cases.items():
            with self.subTest(reason=reason):
                result = self.check(after)
                self.assertFalse(result["accepted"])
                self.assertTrue(any(item.startswith(reason)
                                    for item in result["reasons"]), result)
        dropped = self.check(DOCUMENT.replace(' data-avc-curve-refit="retained"', ''))
        self.assertTrue(dropped["accepted"], dropped)
        rect_back_to_path = stage.check_dom_invariants(
            DOCUMENT.replace('<path id="a" d="M8 8 L40 8 L40 40 L8 40 Z" '
                             'data-avc-curve-refit="retained"/>', RECT).encode(),
            DOCUMENT.encode())
        self.assertFalse(rect_back_to_path["accepted"])


class ComposedAlphaStageRoutingTests(unittest.TestCase):
    """T0.10: composed alpha reaches shape_regularization; old names unchanged."""

    EXISTING_STAGES = (
        "annulus_approximate", "compound_exact", "scene_graph_exact",
        "paint_roles_exact", "exact_linear_nativeization_exact",
        "local_refine", "local_refine_target", "curve_refit",
        "curve_refit_subset", "curve_refit_identity_normalization",
        "curve_refit_source_ownership",
    )
    NEW_STAGES = ("shape_regularization", "shape_regularization_subset",
                  "shape_regularization_exact")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.before, self.after = root / "before.svg", root / "after.svg"
        self.before.write_bytes(_svg(32, 32, "0 0 32 32",
                                     '<rect x="4" y="4" width="20" height="20" fill="#1f5e7a"/>'))
        self.after.write_bytes(self.before.read_bytes())

    def _metrics(self, stage_name, composed):
        with mock.patch("alpha_topology.compare_composed_alpha", composed):
            return validate_svg_stage_renders(self.before, self.after,
                                              stage_name, render_size=64)

    def test_t0_10_composed_alpha_routing_by_stage_name(self):
        for name in self.EXISTING_STAGES + self.NEW_STAGES:
            with self.subTest(stage=name):
                composed = mock.Mock(return_value={
                    "external_render_check": "completed", "accepted": True})
                metrics = self._metrics(name, composed)
                expected = (name.startswith(("curve_refit", "shape_regularization"))
                            and not name.endswith("_exact"))
                self.assertEqual(composed.called, expected)
                self.assertEqual("composed_alpha" in metrics, expected)
                if expected:
                    self.assertEqual(composed.call_args.kwargs,
                                     {"check_coverage": False})
                self.assertTrue(metrics["accepted"])
        exact = self._metrics("shape_regularization_exact", mock.Mock())
        self.assertTrue(exact["exact_pixel_array_equal"])
        self.assertEqual(exact["tolerance_px"], 0)

    def test_t0_10_composed_alpha_failure_rejects_only_prefixed_stages(self):
        failing = mock.Mock(side_effect=ValueError("composed alpha components changed"))
        for name in ("shape_regularization", "curve_refit"):
            with self.subTest(stage=name):
                metrics = self._metrics(name, failing)
                self.assertFalse(metrics["accepted"])
                self.assertFalse(metrics["composed_alpha"]["accepted"])
        for name in ("annulus_approximate", "local_refine"):
            with self.subTest(stage=name):
                self.assertTrue(self._metrics(name, failing)["accepted"])


# ---------------------------------------------------------------------------
# Transaction engine (T0.6, T0.7, T0.9, T0.9b, T0.9c).
# ---------------------------------------------------------------------------

def _evidence(max_dev=0.2, **overrides):
    """Profile statistics that ACCEPT (tau = 0.5) unless overridden."""
    return dict({"f_valid": 1.0, "sigma": 0.0, "w": 0.29, "max_dev": max_dev,
                 "A3": 0.0}, **overrides)


def _rect_d(x0, y0, x1, y1):
    return f"M{x0:g} {y0:g} L{x1:g} {y0:g} L{x1:g} {y1:g} L{x0:g} {y1:g} Z"


def _hv_d(x0, y0, x1, y1):
    """The same rectangle with H/V commands: identical geometry and pixels."""
    return f"M{x0:g} {y0:g} H{x1:g} V{y1:g} H{x0:g} Z"


def _page_svg(width, height, rects, *, fill="#1f5e7a"):
    """``rects`` maps an element id to ``(x0, y0, x1, y1)``."""
    body = "".join(f'<path id="{name}" d="{_rect_d(*box)}"/>'
                   for name, box in rects.items())
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
            f'<g fill="{fill}" fill-rule="evenodd">{body}</g></svg>')


class _Generator:
    """An injected generator; ``build(document)`` returns its proposal."""

    def __init__(self, build, name="injected"):
        self.name = name
        self._build = build

    def propose(self, document):
        return self._build(document)


def _keys(document):
    return {node.get("id"): key for key, node, _ancestors in document.shapes()}


def _rewrites(changes):
    """A generator of ``{id: (d, evidence)}`` sub-changes, one per element."""
    def build(document):
        keys = _keys(document)
        return [stage.SubChange(kind="lines", evidence=evidence, edits={
            keys[name]: stage.ElementEdit(attributes={"d": d})})
            for name, (d, evidence) in changes.items()]
    return _Generator(build)


def _dom_guard(before, after):
    return stage.check_dom_invariants(Path(before).read_bytes(),
                                      Path(after).read_bytes())


def _accepting_guards(**overrides):
    guards = {key: (lambda before, after: {"accepted": True})
              for key in stage.GUARD_KEYS.values()}
    guards["dom_invariants"] = _dom_guard
    guards.update(overrides)
    return guards


def _regularized(svg_bytes, element_id):
    """True when the element carries the stage's schema claim."""
    for node in ET.fromstring(svg_bytes).iter():
        if node.get("id") == element_id:
            return node.get(stage.SCHEMA_CLAIM_ATTRIBUTE) == stage.CLAIM_SCHEMA
    raise KeyError(element_id)


def _failing_while_kept(element_id):
    """A bound-guard stub that rejects every candidate holding the element."""
    def guard(before, after):
        return {"accepted": not _regularized(Path(after).read_bytes(), element_id),
                "reasons": ["stub"]}
    return guard


def _g3_failing_at(column):
    """Patch G3: the real check, plus a failure for each ROI over ``column``."""
    real = source_scene_window.final_scene_check

    def check(original, final, source, reference, rois):
        result = dict(real(original, final, source, reference, rois))
        failing = [roi for roi in rois if roi[0] <= column < roi[2]]
        if failing:
            result.update(accepted=False, failing_rois=failing,
                          status="rejected_source_contradiction",
                          reasons=["source_color_error_increased"])
        return result
    return mock.patch.object(source_scene_window, "final_scene_check", check)


def _jumping_clock():
    """T0.9b's clock: every reading is 100 s after the one before."""
    clock = itertools.count(0.0, 100.0)
    return mock.patch("time.monotonic", side_effect=lambda: next(clock))


class _EngineCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def page(self, svg_text, *, truth=None):
        """Write the document, its native source render and the reference."""
        self.svg = self.root / "doc.svg"
        self.svg.write_text(svg_text, encoding="utf-8")
        self.original = self.svg.read_bytes()
        truth_svg = self.root / "truth.svg"
        truth_svg.write_text(truth or svg_text, encoding="utf-8")
        self.source = self.root / "source.png"
        root = ET.fromstring(svg_text)
        self.size = (int(root.get("width")), int(root.get("height")))
        render_svg_reference(truth_svg, self.source, width=self.size[0])
        with Image.open(self.source) as image:
            self.reference = self.root / "reference.png"
            _processed_reference(image).save(self.reference)

    def run_stage(self, generators, *, guards=None, restore=True, **kwargs):
        if restore:
            self.svg.write_bytes(self.original)
        mapping = stage.native_mapping_record(self.original, self.size)
        report = stage.attempt_shape_regularization(
            self.svg, self.source, self.reference, native_mapping=mapping,
            guards=guards or _accepting_guards(), generators=generators,
            **kwargs)
        json.dumps(report)
        current = self.svg.read_bytes()
        self.assertEqual(report["before_sha256"], hashlib.sha256(self.original).hexdigest())
        self.assertEqual(report["after_sha256"], hashlib.sha256(current).hexdigest())
        if report["status"] not in stage.COMMITTED_STATUSES:
            self.assertEqual(current, self.original)
        return report


class DecisionRuleTests(unittest.TestCase):
    def test_tolerance_and_verdicts_follow_plan_2_4_and_2_5(self):
        self.assertEqual(stage.tolerance(0.29, 0.0), 0.5)
        self.assertEqual(stage.tolerance(0.0, 0.0), 0.5)
        self.assertAlmostEqual(stage.tolerance(0.29, 0.1), 0.8)
        self.assertEqual(stage.tolerance(0.29, 1.0), 1.0)
        self.assertAlmostEqual(stage.tolerance(0.58, 0.0), 1.0)
        cases = {
            "accept": (_evidence(0.5), stage.VERDICT_ACCEPT, None),
            "keep": (_evidence(0.8, A3=0.6), stage.VERDICT_KEEP_DRAWN,
                     stage.REASON_SYSTEMATIC_DEVIATION),
            "spikes": (_evidence(0.8, A3=0.4), stage.VERDICT_UNDECIDABLE,
                       stage.REASON_DEVIATION_NOT_SYSTEMATIC),
            "few_bins": (_evidence(0.1, f_valid=0.79), stage.VERDICT_UNDECIDABLE,
                         stage.REASON_INSUFFICIENT_EDGE_EVIDENCE),
            "tau_claim": (_evidence(0.1, tau=0.6), stage.VERDICT_UNDECIDABLE,
                          stage.REASON_TAU_MISMATCH),
            "missing": ({"f_valid": 1.0}, stage.VERDICT_UNDECIDABLE,
                        stage.REASON_EVIDENCE_INVALID),
            "boolean": (_evidence(True), stage.VERDICT_UNDECIDABLE,
                        stage.REASON_EVIDENCE_INVALID),
            "none": (None, stage.VERDICT_UNDECIDABLE,
                     stage.REASON_EVIDENCE_INVALID),
        }
        for name, (evidence, verdict, reason) in cases.items():
            with self.subTest(case=name):
                decision = stage.decide(evidence)
                self.assertEqual((decision["verdict"], decision["reason"]),
                                 (verdict, reason))
        self.assertEqual(stage.decide(_evidence(0.25, tau=0.5))["ratio"], 0.5)
        with mock.patch.object(stage, "PROTECT_SUBTAU_SYSTEMATIC", True):
            self.assertEqual(stage.decide(_evidence(0.3, A3=0.2))["verdict"],
                             stage.VERDICT_KEEP_DRAWN)
            self.assertEqual(stage.decide(_evidence(0.3, A3=0.1))["verdict"],
                             stage.VERDICT_ACCEPT)
        with mock.patch.object(stage, "PROTECT_SUBTAU_SYSTEMATIC", False):
            self.assertEqual(stage.decide(_evidence(0.3, A3=0.2))["verdict"],
                             stage.VERDICT_ACCEPT)


class ScreenTests(_EngineCase):
    """T0.6 plus G1 retries and the G7e hole invariant."""

    BOX = (20, 20, 60, 70)

    def test_t0_6_three_pixel_edge_move_is_rejected_by_g2(self):
        self.page(_page_svg(96, 96, {"box": self.BOX}))
        moved = _rect_d(20, 20, 63, 70)
        report = self.run_stage((_rewrites({"box": (moved, _evidence())}),))
        self.assertEqual((report["status"], report["reason"]),
                         ("no_change", "no_transaction_passed_screening"))
        attempt = report["transactions"][0]["attempts"][0]
        self.assertEqual(attempt["gate"], "G2")
        self.assertIn("new_paint_on_source_empty", attempt["reasons"])
        self.assertIn("new_paint_on_source_empty", attempt["screen"]["reasons"])
        self.assertFalse(attempt["screen"]["accepted"])
        rejected = report["rejected_by_guard"]
        self.assertEqual([(row["id"], row["guard"]) for row in rejected],
                         [("box", ["G2"])])
        self.assertIn("new_paint_on_source_empty", rejected[0]["reasons"])
        self.assertEqual(report["guards"]["G2"]["rejected_attempts"], 1)
        self.assertIsNone(report["guards"]["G3"])
        self.assertEqual(report["work_counters"]["transactions_screened"], 1)
        self.assertEqual(report["work_counters"]["transactions_accepted"], 0)

    def test_t0_6_render_identical_rewrite_commits_through_the_bound_guards(self):
        self.page(_page_svg(64, 48, {"box": (8, 8, 40, 40)}))
        stats = mock.Mock(viewbox=(64, 48), gradient_info=[])

        def build(document):
            key = _keys(document)["box"]
            return stage.Proposal(sub_changes=[stage.SubChange(
                kind="rect", evidence=_evidence(), edits={key: stage.ElementEdit(
                    tag="rect", remove=("d",), attributes={
                        "x": "8", "y": "8", "width": "32", "height": "32",
                        "data-avc-regular-shape": "rect"})})],
                candidates=[{"id": "box", "kind": "rect", "verdict": "accept"}],
                eligible={"eligible": 1})

        original = stage.attempt_shape_regularization

        def inject(*args, **kwargs):
            # The binding passes the level's generators (C1's rect family);
            # the injected generator takes their place.
            kwargs["generators"] = (_Generator(build),)
            return original(*args, **kwargs)

        with mock.patch.object(stage, "attempt_shape_regularization", inject):
            report = vector_cleanroom._attempt_shape_regularization_transaction(
                self.svg, self.source, self.reference, self.source, self.source,
                stats)
        current = self.svg.read_bytes()
        self.assertEqual(report["status"], "committed", report.get("reason"))
        self.assertEqual(report["before_sha256"], hashlib.sha256(self.original).hexdigest())
        self.assertEqual(report["after_sha256"], hashlib.sha256(current).hexdigest())
        self.assertNotEqual(report["after_sha256"], report["before_sha256"])
        self.assertEqual(report["guards"]["G2"]["pasted_map_matches_final_render"], True)
        for name in ("G3", "G4", "G5", "G6", "G7"):
            self.assertTrue(report["guards"][name]["accepted"], name)
        self.assertEqual(report["guards"]["G4"]["stage"], "shape_regularization")
        node = next(node for node in ET.fromstring(current).iter()
                    if node.get("id") == "box")
        self.assertEqual(node.tag.rsplit("}", 1)[-1], "rect")
        self.assertIsNone(node.get("d"))
        self.assertEqual(node.get(stage.SCHEMA_CLAIM_ATTRIBUTE), stage.CLAIM_SCHEMA)
        committed = report["committed"]
        self.assertEqual([(row["id"], row["tag_before"], row["tag_after"])
                          for row in committed], [("box", "path", "rect")])
        self.assertEqual(report["candidates"][0]["kind"], "rect")
        self.assertEqual(report["eligible"], {"eligible": 1})
        mapping = stage.native_mapping_record(self.original, self.size)
        self.assertTrue(np.array_equal(
            source_scene_window.full_render(self.original.decode(), mapping),
            source_scene_window.full_render(current.decode(), mapping)))

    def test_g1_retries_without_the_worst_sub_change_at_most_twice(self):
        self.page(_page_svg(96, 96, {"box": self.BOX}))
        good = _hv_d(*self.BOX)
        undecidable = _evidence(0.1, f_valid=0.5)

        def build(bad):
            def proposal(document):
                key = _keys(document)["box"]
                return [stage.SubChange(kind="lines", evidence=evidence, edits={
                    key: stage.ElementEdit(attributes={"d": good})})
                    for evidence in [_evidence(), *bad]]
            return _Generator(proposal)

        report = self.run_stage((build([undecidable]),))
        self.assertEqual(report["status"], "committed")
        attempts = report["transactions"][0]["attempts"]
        self.assertEqual([row["gate"] for row in attempts], ["G1", None])
        self.assertEqual(attempts[0]["retry_without_sub_change"], 1)
        self.assertEqual(attempts[1]["sub_changes"], [0])
        report = self.run_stage((build([undecidable, _evidence(0.8, A3=0.7),
                                        undecidable]),))
        self.assertEqual(report["status"], "no_change")
        attempts = report["transactions"][0]["attempts"]
        self.assertEqual(len(attempts), 1 + stage.MAXIMUM_RETRIES_PER_TRANSACTION)
        self.assertEqual([row["sub_changes"] for row in attempts],
                         [[0, 1, 2, 3], [0, 1, 2], [0, 1]])
        self.assertTrue(all(row["gate"] == "G1" and row["reasons"]
                            for row in attempts))

    def test_g7e_rejects_forbidden_edits_and_a_lost_hole(self):
        outer, inner = "M16 16 L80 16 L80 80 L16 80 Z", "M40 40 L56 40 L56 56 L40 56 Z"
        self.page('<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" '
                  'viewBox="0 0 96 96"><g fill="#1f5e7a" fill-rule="evenodd">'
                  f'<path id="ring" d="{outer} {inner}"/></g></svg>')
        cases = {
            "hole_correspondence_changed": {"d": f"{outer} M84 84 L88 84 L88 88 L84 88 Z"},
            "non_geometry_attribute_changed": {"fill": "#000000"},
            "id_changed": {"id": "other"},
            "subpath_count_changed": {"d": outer},
        }
        for reason, attributes in cases.items():
            with self.subTest(reason=reason):
                def build(document, attributes=attributes):
                    key = _keys(document)["ring"]
                    return [stage.SubChange(kind="lines", evidence=_evidence(), edits={
                        key: stage.ElementEdit(attributes=attributes)})]
                report = self.run_stage((_Generator(build),))
                attempt = report["transactions"][0]["attempts"][0]
                self.assertEqual(attempt["gate"], "G7e")
                self.assertTrue(any(item.startswith(reason)
                                    for item in attempt["reasons"]), attempt)
                self.assertEqual(report["status"], "no_change")

    @staticmethod
    def neighbours(a_right):
        """A and B in one ink; A's right edge is the only difference."""
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="112" height="96" '
                'viewBox="0 0 112 96"><g fill="#1f5e7a" fill-rule="evenodd">'
                f'<path id="A" d="{_rect_d(20, 20, a_right, 70)}"/>'
                f'<path id="B" d="{_rect_d(50, 20, 62, 70)}"/></g></svg>')

    def test_g2_screens_each_transaction_against_the_accumulated_document(self):
        # A moves its traced right edge from 44.5 onto the source edge at 44.
        # B's window overlaps A's, so it would hold A's half-covered column
        # had A's accepted pixels not been pasted in; with them it starts
        # exact, and the sub-pixel notch B cuts is the only new error.
        self.page(self.neighbours(44.5), truth=self.neighbours(44))
        notch = ("M50 20 L62 20 L62 70 L56.25 70 L56.25 69.75 L56 69.75 "
                 "L56 70 L50 70 Z")
        report = self.run_stage((_rewrites({
            "A": (_hv_d(20, 20, 44, 70), _evidence(0.2)),
            "B": (notch, _evidence(0.1)),
        }),))
        self.assertEqual(report["status"], "committed")
        first, second = report["transactions"]
        self.assertEqual((first["outcome"], second["outcome"]),
                         ("committed", "rejected_by_screen"))
        attempt = second["attempts"][0]
        self.assertLess(attempt["window"][0], first["window"][2])
        self.assertEqual((attempt["gate"], attempt["reasons"]),
                         ("G2", ["source_color_error_increased"]))
        metrics = attempt["screen"]["metrics"]
        self.assertEqual(metrics["roi_rgb_mae_before"], 0.0)
        self.assertGreater(metrics["roi_rgb_mae_after"], 0.0)
        self.assertEqual([(row["id"], row["guard"]) for row in report["rejected_by_guard"]],
                         [("B", ["G2"])])
        self.assertEqual([row["id"] for row in report["committed"]], ["A"])
        self.assertIs(report["guards"]["G2"]["pasted_map_matches_final_render"], True)
        current = self.svg.read_bytes()
        self.assertTrue(_regularized(current, "A"))
        self.assertFalse(_regularized(current, "B"))


class SubsetSearchTests(_EngineCase):
    """T0.7: stubbed G3-G7 failures, rollback, fail-closed and the ledger."""

    RECTS = {"a": (8, 16, 24, 48), "b": (40, 16, 56, 48),
             "c": (72, 16, 88, 48), "d": (104, 16, 120, 48)}
    RATIOS = {"a": 0.1, "b": 0.2, "c": 0.45, "d": 0.3}

    def setUp(self):
        super().setUp()
        self.page(_page_svg(128, 64, self.RECTS))
        self.generator = _rewrites({name: (_hv_d(*box), _evidence(self.RATIOS[name]))
                                    for name, box in self.RECTS.items()})

    def holding_c(self, after):
        return _regularized(Path(after).read_bytes(), "c")

    def test_t0_7_failure_whenever_x_is_kept_drops_only_x(self):
        # X = c has the highest max_dev/tau, so it is the first restored
        # whichever guard fails.
        real = source_scene_window.final_scene_check

        def g3_without_c(original, final, source, reference, rois):
            result = dict(real(original, final, source, reference, rois))
            failing = [roi for roi in rois if roi[0] <= 80 < roi[2]]
            if failing:
                result.update(accepted=False, failing_rois=failing,
                              status="rejected_source_contradiction",
                              reasons=["source_color_error_increased"])
            return result

        def fail_with_c(before, after):
            return {"accepted": not self.holding_c(after), "reasons": ["stub"]}

        for guard in ("G3", "G4", "G5", "G6", "G7"):
            with self.subTest(guard=guard):
                guards = _accepting_guards()
                patcher = mock.patch.object(source_scene_window, "final_scene_check",
                                            g3_without_c if guard == "G3" else real)
                if guard != "G3":
                    guards[stage.GUARD_KEYS[guard]] = fail_with_c
                with patcher:
                    report = self.run_stage((self.generator,), guards=guards)
                self.assertEqual(report["status"], "partially_committed")
                current = self.svg.read_bytes()
                self.assertEqual({name: _regularized(current, name) for name in self.RECTS},
                                 {"a": True, "b": True, "c": False, "d": True})
                dropped = [row for row in report["rejected_by_guard"]
                           if row["dropped_by_subset_search"]]
                self.assertEqual([(row["id"], row["guard"]) for row in dropped],
                                 [("c", [guard])])
                self.assertEqual(dropped[0]["probe_index"], 0)
                search = report["subset_search"]
                self.assertEqual(search["status"], "partial_subset_selected")
                self.assertEqual(search["selected_restored_transactions"],
                                 [dropped[0]["transaction"]])
                self.assertTrue(search["tested_monotonicity"]["accepted"])
                self.assertTrue(search["final_revalidation"]["exact_candidate_bytes_stable"])
                self.assertEqual(search["selected_candidate_svg_sha256"],
                                 report["after_sha256"])
                self.assertEqual(report["work_counters"]["subset_probes"],
                                 len(search["probes"]))
                self.assertLessEqual(len(search["probes"]), 12)
                outcomes = [row["outcome"] for row in report["transactions"]]
                self.assertEqual(outcomes.count("committed"), 3)
                self.assertEqual(outcomes.count("dropped_by_subset_search"), 1)
                self.assertEqual(report["guards"][guard]["accepted"], True)

    def low_ratio_g3_run(self, **kwargs):
        """T0.7 with X = a, the lowest max_dev/tau, failing G3 while kept."""
        with _g3_failing_at(16):
            return self.run_stage((self.generator,), **kwargs)

    def test_t0_7_failing_g3_roi_restores_the_lowest_ratio_x_first(self):
        report = self.low_ratio_g3_run()
        self.assertEqual((report["status"], report["reason"]),
                         ("partially_committed", "subset_search_dropped_transactions"))
        current = self.svg.read_bytes()
        self.assertEqual({name: _regularized(current, name) for name in self.RECTS},
                         {"a": False, "b": True, "c": True, "d": True})
        search = report["subset_search"]
        self.assertEqual(search["restoration_order"], [0, 2, 3, 1])
        self.assertEqual([row["meets_failing_region"]
                          for row in search["restoration_keys"]],
                         [True, False, False, False])
        self.assertEqual(search["selected_restored_transactions"], [0])
        dropped = [row for row in report["rejected_by_guard"]
                   if row["dropped_by_subset_search"]]
        self.assertEqual([(row["id"], row["guard"]) for row in dropped], [("a", ["G3"])])
        self.assertEqual([row["outcome"] for row in report["transactions"]],
                         ["dropped_by_subset_search"] + ["committed"] * 3)

    def test_t0_7_other_guards_failing_for_a_low_ratio_x_roll_back(self):
        # Without a failing G3 region the restoration order is descending
        # max_dev/tau, so every partial subset of it still holds a, the last:
        # the search finds no passing subset and nothing is committed.  T0.7
        # drops X alone for G4-G7 only when X ranks first by max_dev/tau.
        for guard in ("G4", "G5", "G6", "G7"):
            with self.subTest(guard=guard):
                report = self.run_stage((self.generator,), guards=_accepting_guards(
                    **{stage.GUARD_KEYS[guard]: _failing_while_kept("a")}))
                self.assertEqual((report["status"], report["reason"]),
                                 ("rolled_back", "no_guard_passing_partial_subset"))
                self.assertEqual(self.svg.read_bytes(), self.original)
                search = report["subset_search"]
                self.assertEqual(search["restoration_order"], [2, 3, 1, 0])
                self.assertEqual([probe["restored_count"] for probe in search["probes"]],
                                 [1, 2, 3])
                self.assertEqual(report["committed"], [])

    def test_t0_7_selected_subset_failing_final_revalidation_rolls_back(self):
        # G6 accepts a candidate without c only the first time it sees its
        # bytes: the probe that selects the subset passes, and the rebuilt,
        # byte-identical candidate is rejected.
        seen = set()

        def first_time_without_c(before, after):
            data = Path(after).read_bytes()
            first = data not in seen
            seen.add(data)
            return {"accepted": first and not _regularized(data, "c"),
                    "reasons": ["stub"]}

        report = self.run_stage((self.generator,), guards=_accepting_guards(
            self_check=first_time_without_c))
        self.assertEqual((report["status"], report["reason"]),
                         ("rolled_back", "selected_subset_final_revalidation_failed"))
        self.assertEqual(self.svg.read_bytes(), self.original)
        search = report["subset_search"]
        self.assertEqual(search["status"], "all_transactions_rolled_back")
        self.assertTrue(search["tested_monotonicity"]["accepted"])
        final = search["final_revalidation"]
        self.assertFalse(final["accepted"])
        self.assertEqual(final["failing_guards"], ["G6"])
        self.assertTrue(final["exact_candidate_bytes_stable"])
        self.assertEqual(final["candidate_svg_sha256"],
                         search["probes"][0]["candidate_svg_sha256"])
        self.assertIsNone(search["selected_restored_count"])
        self.assertEqual(report["committed"], [])
        self.assertEqual([row["outcome"] for row in report["transactions"]],
                         ["rolled_back"] * 4)

    def test_t0_9b_subset_search_does_not_depend_on_the_clock(self):
        reference = self.low_ratio_g3_run()
        self.assertEqual(reference["status"], "partially_committed")
        expected = self.svg.read_bytes()
        with _jumping_clock():
            report = self.low_ratio_g3_run(maximum_seconds=float("inf"))
        self.assertEqual(self.svg.read_bytes(), expected)
        self.assertGreaterEqual(report["elapsed_seconds"], 100.0)
        for key in ("status", "reason", "transactions", "committed",
                    "rejected_by_guard", "subset_search", "work_counters"):
            self.assertEqual(report[key], reference[key], key)

    def test_t0_7_guard_that_always_fails_rolls_back_everything(self):
        guards = _accepting_guards(self_check=lambda before, after: {
            "accepted": False, "triggered_by": ["foreground_drop_gt_0.25"]})
        report = self.run_stage((self.generator,), guards=guards)
        self.assertEqual((report["status"], report["reason"]),
                         ("rolled_back", "no_guard_passing_partial_subset"))
        self.assertEqual(self.svg.read_bytes(), self.original)
        self.assertEqual([row["outcome"] for row in report["transactions"]],
                         ["rolled_back"] * 4)
        rows = report["rejected_by_guard"]
        self.assertEqual(sorted(row["id"] for row in rows), sorted(self.RECTS))
        for row in rows:
            self.assertEqual(row["guard"], ["G6"])
            self.assertIn("G6:foreground_drop_gt_0.25", row["reasons"])
            self.assertFalse(row["dropped_by_subset_search"])
            self.assertEqual(row["search_record"]["outcome"], "rolled_back")
        self.assertEqual(report["committed"], [])
        self.assertFalse(report["guards"]["G6"]["accepted"])

    def test_t0_7_non_monotonic_probe_sequence_fails_closed(self):
        def three_kept(before, after):
            data = Path(after).read_bytes()
            kept = sum(_regularized(data, name) for name in self.RECTS)
            return {"accepted": kept == 3, "reasons": [f"kept_{kept}"]}

        report = self.run_stage((self.generator,),
                                guards=_accepting_guards(dom_invariants=three_kept))
        self.assertEqual((report["status"], report["reason"]),
                         ("rolled_back", "non_monotonic_subset_guard_results"))
        self.assertEqual(self.svg.read_bytes(), self.original)
        monotonicity = report["subset_search"]["tested_monotonicity"]
        self.assertFalse(monotonicity["accepted"])
        self.assertEqual(monotonicity["accepted_restored_counts"], [1])
        self.assertIn(3, monotonicity["evaluated_restored_counts"])
        self.assertIsNone(report["subset_search"]["final_revalidation"])

    @staticmethod
    def two_inks(b_right):
        """A and B in two inks; B's right edge is the only difference."""
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="112" height="96" '
                'viewBox="0 0 112 96"><g fill-rule="evenodd">'
                f'<path id="A" fill="#1f5e7a" d="{_rect_d(20, 20, 40, 70)}"/>'
                f'<path id="B" fill="#3f7e9a" d="{_rect_d(40, 20, b_right, 70)}"/>'
                '</g></svg>')

    def test_t0_7_raised_earlier_roi_is_caught_by_ledger_or_named_by_g3(self):
        # B, a later neighbour, fixes its own right edge and slides its left
        # edge half a pixel over A's last column: an opaque blend of the two
        # inks (error 16, no alpha threshold crossed), so B's own screen
        # passes while A's ROI, exact before, gets worse.
        self.page(self.two_inks(79), truth=self.two_inks(80))
        generator = _rewrites({
            "A": (_hv_d(20, 20, 40, 70), _evidence(0.2)),
            "B": (_rect_d(39.5, 20, 80, 70), _evidence(0.4)),
        })
        report = self.run_stage((generator,))
        self.assertEqual(report["status"], "committed")
        roi_a = report["transactions"][0]["roi"]
        attempt = report["transactions"][1]["attempts"][0]
        self.assertEqual(attempt["gate"], "G2")
        self.assertTrue(attempt["screen"]["accepted"], attempt["screen"])
        self.assertEqual(attempt["reasons"], [f"roi_ledger_cost_increased:{roi_a}"])
        ledger = {tuple(row["roi_xyxy"]): row for row in attempt["ledger"]}
        self.assertEqual(ledger[tuple(roi_a)]["original"], 0.0)
        self.assertGreater(ledger[tuple(roi_a)]["now"], 1e-6)
        self.assertEqual([(row["id"], row["guard"]) for row in report["rejected_by_guard"]],
                         [("B", ["G2"])])
        self.assertEqual(report["guards"]["G2"]["ledger_rejections"], 1)

        with mock.patch.object(stage, "_roi_ledger", return_value=[]):
            report = self.run_stage((generator,))
        self.assertEqual(report["status"], "partially_committed")
        search = report["subset_search"]
        self.assertEqual(search["full_candidate"]["failing_guards"], ["G3"])
        self.assertEqual(search["full_candidate"]["failing_rois"], [roi_a])
        self.assertEqual(search["restoration_order"], [1, 0])
        dropped = [row for row in report["rejected_by_guard"]
                   if row["dropped_by_subset_search"]]
        self.assertEqual([(row["id"], row["guard"]) for row in dropped], [("B", ["G3"])])
        self.assertEqual(dropped[0]["search_record"]["failing_rois"], [roi_a])
        self.assertIn("G3:source_color_error_increased", dropped[0]["reasons"])
        current = self.svg.read_bytes()
        self.assertTrue(_regularized(current, "A"))
        self.assertFalse(_regularized(current, "B"))


class BudgetAndCapTests(_EngineCase):
    """T0.9, T0.9b and T0.9c."""

    RECTS = {f"r{index}": (8 + 24 * index, 16, 24 + 24 * index, 48)
             for index in range(1, 6)}

    def setUp(self):
        super().setUp()
        self.page(_page_svg(160, 64, self.RECTS))
        changes = {name: (_hv_d(*box), _evidence())
                   for name, box in reversed(list(self.RECTS.items()))}
        self.generator = _rewrites(changes)

    def test_t0_9_safety_stop_restores_bytes_as_budget_exhausted(self):
        report = self.run_stage((self.generator,), maximum_seconds=0)
        self.assertEqual((report["status"], report["reason"]),
                         ("budget_exhausted", "maximum_seconds_safety_stop"))
        self.assertEqual(self.svg.read_bytes(), self.original)
        report, warning = vector_cleanroom._shape_regularization_outcome(
            "regular", lambda: report)
        self.assertIn("safety time limit", warning)

    def test_t0_9b_no_decision_depends_on_the_clock(self):
        reference = self.run_stage((self.generator,))
        self.assertEqual(reference["status"], "committed")
        expected = self.svg.read_bytes()
        clock = itertools.count(0.0, 100.0)
        with mock.patch("time.monotonic", side_effect=lambda: next(clock)):
            report = self.run_stage((self.generator,), maximum_seconds=float("inf"))
        self.assertEqual(report["status"], "committed")
        self.assertEqual(self.svg.read_bytes(), expected)
        self.assertGreaterEqual(report["elapsed_seconds"], 100.0)
        self.assertEqual(report["transactions"], reference["transactions"])
        self.assertEqual(report["committed"], reference["committed"])

    def test_t0_9b_retried_transaction_does_not_depend_on_the_clock(self):
        # Two sub-changes of one element: the second moves an edge 3 px, so
        # the first attempt fails G2 and the retry without it commits.
        box = (20, 20, 60, 70)
        self.page(_page_svg(96, 96, {"box": box}))

        def build(document):
            key = _keys(document)["box"]
            return [stage.SubChange(kind="lines", evidence=evidence, edits={
                key: stage.ElementEdit(attributes={"d": d})})
                for d, evidence in ((_hv_d(*box), _evidence(0.1)),
                                    (_rect_d(20, 20, 63, 70), _evidence(0.45)))]

        reference = self.run_stage((_Generator(build),))
        self.assertEqual(reference["status"], "committed")
        attempts = reference["transactions"][0]["attempts"]
        self.assertEqual([row["gate"] for row in attempts], ["G2", None])
        self.assertEqual(attempts[0]["retry_without_sub_change"], 1)
        expected = self.svg.read_bytes()
        with _jumping_clock():
            report = self.run_stage((_Generator(build),), maximum_seconds=float("inf"))
        self.assertEqual(self.svg.read_bytes(), expected)
        self.assertGreaterEqual(report["elapsed_seconds"], 100.0)
        for key in ("status", "transactions", "committed", "subset_search",
                    "work_counters"):
            self.assertEqual(report[key], reference[key], key)

    def _capped(self, caps, cap_name):
        runs = []
        for _ in range(2):
            report = self.run_stage((self.generator,), caps=caps)
            runs.append((self.svg.read_bytes(), report["committed"],
                         report["not_attempted"], report["work_counters"]))
            self.assertEqual(report["status"], "committed")
            self.assertEqual([row["id"] for row in report["committed"]], ["r1", "r2"])
            # Element keys: svg 0, g 1, r1 2, ...; transactions: r1 0, ...
            self.assertEqual(report["not_attempted"], [
                {"id": name, "element_index": index + 2, "transaction": index,
                 "cap": cap_name} for index, name in enumerate(("r3", "r4", "r5"), 2)])
            self.assertEqual([row["outcome"] for row in report["transactions"]],
                             ["committed"] * 2 + ["not_attempted"] * 3)
        self.assertEqual(runs[0], runs[1])
        return runs[0]

    def test_t0_9c_caps_keep_the_first_transactions_in_document_order(self):
        uncapped = self.run_stage((self.generator,))
        self.assertEqual(uncapped["status"], "committed")
        self.assertEqual([row["id"] for row in uncapped["committed"]],
                         list(self.RECTS))
        windows = [row["window"] for row in uncapped["transactions"]]
        areas = [(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in windows]

        def area(box):
            x0, y0, x1, y1 = box
            return (x1 - x0) * (y1 - y0)

        # Each attempt is charged the region its window render draws, not
        # its window, plus every ROI its ledger re-costs.
        attempts = [row["attempts"][0] for row in uncapped["transactions"]]
        charges = [area(row["window_render"]["region"])
                   + sum(area(item["roi_xyxy"]) for item in row["ledger"])
                   for row in attempts]
        self.assertEqual([row["render_pixels"] for row in attempts], charges)
        self.assertEqual({row["window_render"]["mode"] for row in attempts}, {"viewport"})
        self.assertGreater(area(attempts[1]["window_render"]["region"]), areas[1])
        self._capped({"maximum_transactions": 2}, "maximum_transactions")
        self._capped({"maximum_candidates": 2}, "maximum_candidates")
        _bytes, _committed, _rows, counters = self._capped(
            {"maximum_screen_pixels": areas[0] + areas[1]}, "maximum_screen_pixels")
        self.assertEqual(counters["window_pixels_screened"], areas[0] + areas[1])
        self.assertEqual(counters["transactions_screened"], 2)
        _bytes, _committed, _rows, counters = self._capped(
            {"maximum_render_pixels": charges[0] + charges[1]}, "maximum_render_pixels")
        self.assertEqual(counters["render_pixels"], charges[0] + charges[1])
        self.assertEqual(counters["transactions_screened"], 2)

    def test_t0_9c_render_charge_holds_g7e_renders_and_precedes_them(self):
        ring = "M16 16 L80 16 L80 80 L16 80 Z M40 40 L56 40 L56 56 L40 56 Z"
        self.page('<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" '
                  'viewBox="0 0 96 96"><g fill="#1f5e7a" fill-rule="evenodd">'
                  f'<path id="ring" d="{ring}"/></g></svg>')
        generator = _rewrites({"ring": (
            "M16 16 H80 V80 H16 Z M40 40 H56 V56 H40 Z", _evidence())})
        report = self.run_stage((generator,))
        self.assertEqual(report["status"], "committed")
        attempt = report["transactions"][0]["attempts"][0]
        x0, y0, x1, y1 = attempt["window_render"]["region"]
        wx0, wy0, wx1, wy1 = attempt["window"]
        # G2's render and G7e's isolated renders of the ring before and after
        # draw the same region here; the ledger re-costs the window.
        self.assertEqual(attempt["render_pixels"],
                         3 * (x1 - x0) * (y1 - y0) + (wx1 - wx0) * (wy1 - wy0))
        refuse = AssertionError("an attempt over the cap must not render")
        with mock.patch.object(source_scene_window, "window_render", side_effect=refuse):
            report = self.run_stage((generator,), caps={
                "maximum_render_pixels": attempt["render_pixels"] - 1})
        self.assertEqual((report["status"], report["reason"]),
                         ("no_change", "no_transaction_passed_screening"))
        self.assertEqual([row["cap"] for row in report["not_attempted"]],
                         ["maximum_render_pixels"])
        self.assertEqual(report["work_counters"]["render_pixels"], 0)

    def scaled_page(self, svg_text, native_size):
        """Write the document and its source, rendered at ``native_size``."""
        self.svg = self.root / "doc.svg"
        self.svg.write_text(svg_text, encoding="utf-8")
        self.original = self.svg.read_bytes()
        self.size = native_size
        rgba = source_scene_window.full_render(
            svg_text, stage.native_mapping_record(self.original, native_size))
        alpha = rgba[:, :, 3:4].astype(float) / 255.0
        flat = np.rint(rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        image = Image.fromarray(
            np.dstack([flat, np.full(flat.shape[:2], 255, np.uint8)]), "RGBA")
        self.source = self.root / "source.png"
        image.save(self.source)
        self.reference = self.root / "reference.png"
        _processed_reference(image).save(self.reference)

    def test_t0_9c_full_crop_renders_are_charged_the_whole_native_canvas(self):
        # A 205x137 viewBox over a 300x200 source: at this scale no window
        # renders as a viewport, so every render crops a full render and is
        # charged the whole native canvas, not its window.  G7e renders the
        # ring alone before and after, so the ring pays three renders and the
        # box one; each also pays the ROIs its ledger re-costs.
        self.scaled_page(
            '<svg xmlns="http://www.w3.org/2000/svg" width="205" height="137" '
            'viewBox="0 0 205 137"><g fill="#1f5e7a" fill-rule="evenodd">'
            '<path id="ring" d="M20 20 L80 20 L80 80 L20 80 Z '
            'M40 40 L60 40 L60 60 L40 60 Z"/>'
            '<path id="box" d="M110 30 L160 30 L160 90 L110 90 Z"/></g></svg>',
            (300, 200))
        generator = _rewrites({
            "ring": ("M20 20 H80 V80 H20 Z M40 40 H60 V60 H40 Z", _evidence()),
            "box": ("M110 30 H160 V90 H110 Z", _evidence())})
        report = self.run_stage((generator,))
        self.assertEqual(report["status"], "committed")
        self.assertNotEqual(report["units"]["scale"], 1.0)
        self.assertEqual([row["members"][0]["id"] for row in report["transactions"]],
                         ["ring", "box"])
        canvas = 300 * 200
        charges = []
        for row, renders in zip(report["transactions"], (3, 1)):
            attempt = row["attempts"][0]
            self.assertEqual(attempt["window_render"]["mode"], "full_crop")
            self.assertLess(attempt["window_pixels"], canvas)
            rois = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in
                       (item["roi_xyxy"] for item in attempt["ledger"]))
            self.assertEqual(attempt["render_pixels"], renders * canvas + rois)
            charges.append(attempt["render_pixels"])
        self.assertEqual(report["work_counters"]["render_pixels"], sum(charges))
        refuse = AssertionError("an attempt over the cap must not render")
        with mock.patch.object(source_scene_window, "window_render", side_effect=refuse):
            report = self.run_stage((generator,), caps={
                "maximum_render_pixels": charges[0] - 1})
        self.assertEqual((report["status"], report["reason"]),
                         ("no_change", "no_transaction_passed_screening"))
        self.assertEqual([row["cap"] for row in report["not_attempted"]],
                         ["maximum_render_pixels"] * 2)
        self.assertEqual(report["work_counters"]["render_pixels"], 0)


class ExactSubTransactionTests(_EngineCase):
    """The exact sub-transaction: native render equality, G4_exact, G5, G7."""

    RECTS = {"a": (8, 16, 24, 48), "b": (40, 16, 56, 48)}

    def setUp(self):
        super().setUp()
        self.page(_page_svg(64, 64, self.RECTS))

    @staticmethod
    def generator(exact_d, tolerant_d=None):
        """An exact rewrite of a and, optionally, a tolerant one of b."""
        def build(document):
            keys = _keys(document)
            changes = [stage.SubChange(kind="lines", exact=True, edits={
                keys["a"]: stage.ElementEdit(attributes={"d": exact_d})})]
            if tolerant_d is not None:
                changes.append(stage.SubChange(
                    kind="lines", evidence=_evidence(), edits={
                        keys["b"]: stage.ElementEdit(attributes={"d": tolerant_d})}))
            return changes
        return _Generator(build)

    def test_render_identical_exact_change_commits_as_its_own_stage(self):
        report = self.run_stage((self.generator(_hv_d(*self.RECTS["a"])),))
        self.assertEqual((report["status"], report["reason"]), ("committed", None))
        (unit,) = report["transactions"]
        self.assertEqual((unit["exact"], unit["stage_name"], unit["outcome"]),
                         (True, stage.EXACT_STAGE_NAME, "committed"))
        attempt = unit["attempts"][0]
        self.assertTrue(attempt["accepted"])
        self.assertTrue(attempt["native_render_equal"])
        self.assertEqual(set(attempt["guards"]), set(stage.EXACT_GUARDS))
        self.assertTrue(all(row["accepted"] for row in attempt["guards"].values()))
        self.assertEqual([(row["id"], row["exact"]) for row in report["committed"]],
                         [("a", True)])
        current = self.svg.read_bytes()
        self.assertTrue(_regularized(current, "a"))
        self.assertFalse(_regularized(current, "b"))

    def test_exact_change_that_moves_pixels_is_rejected(self):
        report = self.run_stage((self.generator(_rect_d(8, 16, 27, 48)),))
        self.assertEqual((report["status"], report["reason"]),
                         ("no_change", "no_transaction_passed_screening"))
        (unit,) = report["transactions"]
        self.assertEqual(unit["outcome"], "rejected_exact")
        attempt = unit["attempts"][0]
        self.assertFalse(attempt["native_render_equal"])
        self.assertEqual((attempt["gate"], attempt["reasons"]),
                         ("exact", ["native_render_sha_mismatch"]))
        self.assertEqual([(row["id"], row["guard"]) for row in report["rejected_by_guard"]],
                         [("a", ["exact"])])

    def test_exact_change_needs_g4_exact_g5_and_g7(self):
        def rejecting(before, after):
            return {"accepted": False, "reasons": ["stub"]}

        for name in stage.EXACT_GUARDS:
            with self.subTest(guard=name):
                report = self.run_stage(
                    (self.generator(_hv_d(*self.RECTS["a"])),),
                    guards=_accepting_guards(**{stage.GUARD_KEYS[name]: rejecting}))
                self.assertEqual((report["status"], report["reason"]),
                                 ("no_change", "no_transaction_passed_screening"))
                (unit,) = report["transactions"]
                self.assertEqual(unit["outcome"], "rejected_exact")
                attempt = unit["attempts"][0]
                self.assertTrue(attempt["native_render_equal"])
                self.assertEqual((attempt["gate"], attempt["reasons"]), ("exact", [name]))
                self.assertFalse(attempt["guards"][name]["accepted"])
                self.assertEqual(report["committed"], [])

    def test_t0_7_exact_change_survives_a_failing_tolerant_transaction(self):
        # X = b, the only tolerant transaction, fails G6 while kept.  Restoring
        # it leaves the accepted exact sub-transaction, a non-empty subset of
        # its own, so the search probes that document and commits it.
        report = self.run_stage(
            (self.generator(_hv_d(*self.RECTS["a"]), _hv_d(*self.RECTS["b"])),),
            guards=_accepting_guards(self_check=_failing_while_kept("b")))
        self.assertEqual((report["status"], report["reason"]),
                         ("partially_committed", "subset_search_dropped_transactions"))
        current = self.svg.read_bytes()
        self.assertEqual((_regularized(current, "a"), _regularized(current, "b")),
                         (True, False))
        self.assertEqual([(row["id"], row["exact"]) for row in report["committed"]],
                         [("a", True)])
        self.assertEqual([row["outcome"] for row in report["transactions"]],
                         ["committed", "dropped_by_subset_search"])
        dropped = [row for row in report["rejected_by_guard"]
                   if row["dropped_by_subset_search"]]
        self.assertEqual([(row["id"], row["guard"]) for row in dropped], [("b", ["G6"])])
        search = report["subset_search"]
        self.assertEqual([(probe["restored_count"], probe["kept_transactions"],
                           probe["exact_included"]) for probe in search["probes"]],
                         [(1, [], True)])
        self.assertEqual(search["selected_restored_transactions"], [1])
        self.assertTrue(search["final_revalidation"]["exact_included"])
        self.assertEqual(search["selected_candidate_svg_sha256"], report["after_sha256"])


class CommitCleanupTests(_EngineCase):
    """A commit outlives a failed cleanup; an error after it leaves nothing."""

    BOX = (20, 20, 60, 70)

    def setUp(self):
        super().setUp()
        self.page(_page_svg(96, 96, {"box": self.BOX}))
        self.generator = _rewrites({"box": (_hv_d(*self.BOX), _evidence())})

    def test_temporary_file_held_open_does_not_undo_the_commit(self):
        # A guard that keeps its candidate open makes the removal of the
        # stage's temporary folder fail on Windows after the commit.
        handles = []

        def holding(before, after):
            handles.append(open(after, "rb"))
            return _dom_guard(before, after)

        def close():
            for handle in handles:
                handle.close()

        scratch = self.root / "scratch"
        scratch.mkdir()
        self.addCleanup(close)
        with mock.patch.object(tempfile, "tempdir", str(scratch)):
            report = self.run_stage((self.generator,),
                                    guards=_accepting_guards(dom_invariants=holding))
        self.assertTrue(handles)
        self.assertEqual((report["status"], report["reason"]), ("committed", None))
        self.assertTrue(_regularized(self.svg.read_bytes(), "box"))
        self.assertEqual([row["id"] for row in report["committed"]], ["box"])
        self.assertNotIn("attempted_commits", report)

    def test_error_after_the_commit_restores_bytes_and_moves_the_rows(self):
        commit = stage._Engine.commit

        def commit_then_fail(engine, *args, **kwargs):
            commit(engine, *args, **kwargs)
            raise RuntimeError("after commit")

        with mock.patch.object(stage._Engine, "commit", commit_then_fail):
            report = self.run_stage((self.generator,))
        self.assertEqual(report["status"], "error")
        self.assertIn("after commit", report["reason"])
        self.assertEqual(self.svg.read_bytes(), self.original)
        self.assertEqual(report["committed"], [])
        self.assertEqual([row["id"] for row in report["attempted_commits"]], ["box"])
        self.assertEqual([row["outcome"] for row in report["transactions"]],
                         ["restored_after_error"])


if __name__ == "__main__":
    unittest.main()
