"""The ``--geometry regular`` level, the default: wiring, identity and workbench.

A conversion that asks for no level runs at ``regular``.  The conservative,
normal and off levels never reach the shape_regularization stage and keep
their SVG bytes; ``regular`` traces, builds candidates and selects exactly as
``conservative``.  Fixtures are synthetic and generated here.
"""
import contextlib
import hashlib
import http.client
import importlib.metadata
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.parse

from PIL import Image, ImageDraw

import compute_backend
import vector_cleanroom
import workbench


FIXTURE_SUPERSAMPLE = 4
METADATA_ELEMENT = re.compile(
    rb'<metadata\b[^>]*\bid="ai-vector-cleanroom-metadata"[^>]*>.*?</metadata>',
    re.DOTALL)
GEOMETRY_400_MESSAGE = "此結果記錄的幾何等級不是本版提供的等級，請改選其他等級重跑。"
# The workbench rerun dropdown, in display order: the default level first.
WORKBENCH_GEOMETRY_LEVELS = ("regular", "conservative", "normal", "off")

# T0.11: delivered SVG sha256 of ``rounded_rect_96`` measured with the parent
# commit d700d73 (work tree wtc), recorded with the environment below.
# The SVG metadata names the tool version, so the comparison puts the version
# that was current at recording time back in place before hashing.
RECORDED_PARENT_TOOL_VERSION = "v0.6.0-alpha"
RECORDED_PARENT_SVG_SHA256 = {
    "off": "081fc3f7b327370c35600e3daf8b8487bf11b7b7bfa98e588ebb7887eb3e267e",
    "conservative": "529eca5b1640d4718c2e30ae4649cd403832b7ee836694038e95a30ac84d8128",
    "normal": "18a809b60893c3b3ffe4d6d187b49b736c6b5c98b5683d0ae4c747a1466a1d41",
}
RECORDED_ENVIRONMENT = {
    "python": "3.12",
    "distributions": {
        "cffi": "2.1.1", "charset-normalizer": "3.5.1", "cssselect2": "0.10.1",
        "freetype-py": "2.5.1", "lxml": "6.1.1", "numpy": "2.3.5",
        "pillow": "12.3.0", "pycairo": "1.29.0", "pycparser": "3.0",
        "rendercanvas": "2.7.2", "reportlab": "4.4.9", "resvg-py": "0.5.0",
        "rlPyCairo": "0.4.0", "svglib": "2.0.2", "tinycss2": "1.5.1",
        "vtracer": "0.6.15", "webencodings": "0.6.1", "wgpu": "0.31.1",
    },
    "numpy_simd": ["AVX", "AVX2", "F16C", "FMA3", "POPCNT", "SSE41", "SSE42",
                   "SSSE3"],
}


def _supersampled(size, draw_shapes):
    scale = FIXTURE_SUPERSAMPLE
    image = Image.new("RGB", (size * scale, size * scale), (255, 255, 255))
    draw_shapes(ImageDraw.Draw(image), scale)
    return image.resize((size, size), Image.Resampling.BOX)


def rounded_rect_touching_rect_png(path):
    """96x96 white page: a flat rounded rect touching a flat rect."""
    def shapes(draw, s):
        draw.rounded_rectangle((12 * s, 22 * s, 52 * s - 1, 74 * s - 1),
                               radius=10 * s, fill=(31, 94, 122))
        draw.rectangle((52 * s, 34 * s, 84 * s - 1, 62 * s - 1),
                       fill=(230, 126, 34))
    _supersampled(96, shapes).save(path)
    return Path(path)


def two_colour_badge_with_hole_png(path):
    """128x128 white page: a two-colour badge whose disc has a round hole."""
    def shapes(draw, s):
        def disc(cx, cy, radius, fill):
            draw.ellipse((s * (cx - radius), s * (cy - radius),
                          s * (cx + radius) - 1, s * (cy + radius) - 1),
                         fill=fill)
        disc(64, 64, 52, (31, 60, 110))
        draw.rectangle((28 * s, 58 * s, 100 * s - 1, 74 * s - 1),
                       fill=(242, 169, 0))
        disc(64, 36, 10, (255, 255, 255))
    _supersampled(128, shapes).save(path)
    return Path(path)


def numpy_simd_targets():
    """Return numpy's runtime SIMD dispatch targets, or None if unknown."""
    try:
        from numpy._core import _multiarray_umath as umath
    except ImportError:
        return None
    features = getattr(umath, "__cpu_features__", None)
    dispatch = getattr(umath, "__cpu_dispatch__", None)
    if not isinstance(features, dict) or dispatch is None:
        return None
    return sorted(name for name in dispatch if features.get(name))


def current_environment():
    distributions = {}
    for name in RECORDED_ENVIRONMENT["distributions"]:
        try:
            distributions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            distributions[name] = None
    return {
        "python": f"{sys.version_info[0]}.{sys.version_info[1]}",
        "distributions": distributions,
        "numpy_simd": numpy_simd_targets(),
    }


def convert(source, output, level, *, progress=None):
    """Convert one fixture in-process with the CLI defaults and ``level``.

    ``level=None`` passes no ``--geometry`` argument, like a conversion that
    does not ask for a level; any other value is passed explicitly.  The
    compute backend keeps process-wide call counters that the report copies,
    so each conversion starts from a fresh state, as a CLI run does.
    """
    parser = vector_cleanroom.build_arg_parser()
    args = parser.parse_args([] if level is None else ["--geometry", level])
    vector_cleanroom.validate_args(parser, args)
    output.mkdir(parents=True, exist_ok=True)
    compute_backend._reset_for_tests()
    with contextlib.redirect_stdout(io.StringIO()):
        archive = vector_cleanroom.process_one(
            source, source.stem, args, output, progress=progress)
    return archive, output / f"result_{source.stem}"


def strip_metadata(svg_bytes):
    stripped, count = METADATA_ELEMENT.subn(b"", svg_bytes)
    if count != 1:
        raise AssertionError(f"expected one metadata element, found {count}")
    return stripped


def normalise_report(value, parent_key=""):
    """Drop the volatile report fields of PLAN 2.9 (``*_seconds`` leaves and
    ``key_sha256``/``keys_sha256`` under any ``*cache*`` key)."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key.endswith("_seconds"):
                continue
            if "cache" in parent_key and key in ("key_sha256", "keys_sha256"):
                continue
            inner = key if "cache" in key else parent_key
            result[key] = normalise_report(item, inner)
        return result
    if isinstance(value, list):
        return [normalise_report(item, parent_key) for item in value]
    return value


def leaf_differences(left, right, path="$"):
    """List the JSON paths where two decoded reports differ."""
    if isinstance(left, dict) and isinstance(right, dict):
        differences = []
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                differences.append(f"{path}.{key}")
            else:
                differences.extend(
                    leaf_differences(left[key], right[key], f"{path}.{key}"))
        return differences
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        differences = []
        for index, (a, b) in enumerate(zip(left, right)):
            differences.extend(leaf_differences(a, b, f"{path}[{index}]"))
        return differences
    return [] if left == right else [path]


class GeometryLevelOptionTests(unittest.TestCase):
    def test_t0_1_parser_default_is_regular_and_every_level_parses(self):
        parser = vector_cleanroom.build_arg_parser()
        self.assertEqual(parser.parse_args([]).geometry, "regular")
        for level in vector_cleanroom.GEOMETRY_LEVELS:
            with self.subTest(level=level):
                self.assertEqual(
                    parser.parse_args(["--geometry", level]).geometry, level)
        action = next(item for item in parser._actions
                      if item.dest == "geometry")
        self.assertEqual(list(action.choices), list(vector_cleanroom.GEOMETRY_LEVELS))
        self.assertEqual(action.default, "regular")
        # The help states the default and what every level does.
        self.assertIn("default: regular", action.help)
        for level in vector_cleanroom.GEOMETRY_LEVELS:
            self.assertIn(f"{level}:", action.help)
        self.assertIn("--geometry", parser.format_help())
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--geometry", "experimental"])

    def test_cli_runs_regular_by_default_and_no_geometry_still_gives_off(self):
        """``main`` hands the batch the level the command line resolves to."""
        levels = []

        def run_batch(args):
            levels.append(args.geometry)
            return 0

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "input").mkdir()
            paths = ["--input", str(root / "input"),
                     "--output", str(root / "output")]
            with mock.patch.object(vector_cleanroom, "_run_batch", run_batch):
                for argv in ([], ["--no-geometry"],
                             ["--geometry", "conservative"],
                             ["--geometry", "regular", "--no-geometry"]):
                    with self.subTest(argv=argv):
                        self.assertEqual(vector_cleanroom.main(argv + paths), 0)
        self.assertEqual(levels, ["regular", "off", "conservative", "off"])

    def test_t0_2_validate_args_rejects_unknown_level_from_job_override(self):
        parser = vector_cleanroom.build_arg_parser()
        for level in vector_cleanroom.GEOMETRY_LEVELS:
            args = parser.parse_args([])
            setattr(args, "geometry", level)
            vector_cleanroom.validate_args(parser, args)
        for level in ("experimental", "Regular", "", "regular "):
            with self.subTest(level=level):
                args = parser.parse_args([])
                setattr(args, "geometry", level)
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit):
                        vector_cleanroom.validate_args(parser, args)
                self.assertIn("--geometry", stderr.getvalue())

    def test_t0_3_trace_geometry_maps_only_regular(self):
        self.assertEqual(vector_cleanroom._trace_geometry("regular"),
                         "conservative")
        for level in ("conservative", "normal", "off"):
            self.assertEqual(vector_cleanroom._trace_geometry(level), level)
        self.assertEqual(vector_cleanroom._TRACE_GEOMETRY,
                         {"regular": "conservative"})

    def test_stage_schema_constant_matches_module(self):
        import shape_regularization_stage
        self.assertEqual(vector_cleanroom.SHAPE_REGULARIZATION_SCHEMA,
                         shape_regularization_stage.SCHEMA)


class ShapeRegularizationOutcomeTests(unittest.TestCase):
    def test_geometry_off_winner_skips_without_attempting(self):
        attempt = mock.Mock(side_effect=AssertionError("must not run"))
        report, warning = vector_cleanroom._shape_regularization_outcome(
            "off", attempt)
        attempt.assert_not_called()
        self.assertEqual(report["status"], "skipped")
        self.assertEqual(report["reason"], "geometry_off_candidate_selected")
        self.assertIsNone(warning)

    def test_warning_only_for_error_and_budget_exhausted(self):
        for status in ("not_applicable", "no_candidates", "no_change",
                       "committed", "partially_committed", "rolled_back",
                       "error", "budget_exhausted"):
            with self.subTest(status=status):
                report, warning = vector_cleanroom._shape_regularization_outcome(
                    "regular", lambda: {"status": status})
                self.assertEqual(report["status"], status)
                if status in ("error", "budget_exhausted"):
                    self.assertTrue(warning)
                else:
                    self.assertIsNone(warning)


class ShapeRegularizationBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.svg = self.root / "doc.svg"
        self.svg.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="48" '
            'viewBox="0 0 64 48"><g fill="#1f5e7a" fill-rule="evenodd">'
            '<path d="M8 8 L40 8 L40 40 L8 40 Z"/></g></svg>', encoding="utf-8")
        from svg_renderer import render_svg_reference
        self.source = self.root / "source.png"
        render_svg_reference(self.svg, self.source, width=64)
        self.stats = mock.Mock(viewbox=(64, 48), gradient_info=[])

    def _bind(self, attempt):
        import shape_regularization_stage
        with mock.patch.object(shape_regularization_stage,
                               "attempt_shape_regularization", attempt):
            return vector_cleanroom._attempt_shape_regularization_transaction(
                self.svg, self.source, self.source, self.source, self.source,
                self.stats)

    def test_binding_failure_never_fails_the_conversion(self):
        original = self.svg.read_bytes()

        def broken(svg_path, *args, **kwargs):
            Path(svg_path).write_bytes(b"<svg/>")
            raise RuntimeError("stage exploded")

        report = self._bind(broken)
        self.assertEqual(report["status"], "error")
        self.assertIn("stage exploded", report["reason"])
        self.assertEqual(self.svg.read_bytes(), original)
        self.assertEqual(report["after_sha256"], report["before_sha256"])

    def test_binding_passes_native_mapping_and_every_document_guard(self):
        import shape_regularization_stage as stage
        captured = {}

        def capture(svg_path, source_png, reference_png, **kwargs):
            captured.update(kwargs)
            return {"schema": stage.SCHEMA, "status": "no_candidates"}

        self.assertEqual(self._bind(capture)["status"], "no_candidates")
        self.assertEqual(captured["native_mapping"], stage.native_mapping_record(
            self.svg.read_bytes(), (64, 48)))
        guards = captured["guards"]
        self.assertEqual(set(guards), set(stage.GUARD_KEYS.values()))
        same = self.root / "same.svg"
        same.write_bytes(self.svg.read_bytes())
        recoloured = self.root / "recoloured.svg"
        recoloured.write_text(self.svg.read_text(encoding="utf-8").replace(
            "#1f5e7a", "#7a1f1f"), encoding="utf-8")
        renderer = guards["renderer"](self.svg, same)
        self.assertTrue(renderer["accepted"])
        self.assertEqual(renderer["stage"], "shape_regularization")
        self.assertEqual(renderer["validation_render_width_px"], 1200)
        self.assertEqual(renderer["tolerance_px"], 29)  # ceil(1.5 * 1200 / 64)
        self.assertIn("composed_alpha", renderer["render_guard"])
        exact = guards["renderer_exact"](self.svg, same)
        self.assertTrue(exact["accepted"])
        self.assertTrue(exact["render_guard"]["exact_pixel_array_equal"])
        self.assertFalse(guards["renderer_exact"](self.svg, recoloured)["accepted"])
        self.assertTrue(guards["gradient_geometry"](self.svg, same)["accepted"])
        self.assertTrue(guards["dom_invariants"](self.svg, same)["accepted"])
        self.assertFalse(guards["dom_invariants"](self.svg, recoloured)["accepted"])
        check = guards["self_check"](self.svg, same)
        self.assertTrue(check["accepted"], check)
        self.assertEqual(check["maximum_allowed_foreground_drop"], 0.25)
        self.assertEqual(check["maximum_allowed_detail_p10_drop"], 1.0)
        self.assertFalse(check["before_scores_reused"])

    def test_binding_passes_the_rect_family_generator(self):
        import shape_regularization_stage as stage
        captured = {}

        def capture(svg_path, source_png, reference_png, **kwargs):
            captured.update(kwargs)
            return {"schema": stage.SCHEMA, "status": "no_candidates"}

        self._bind(capture)
        generators = captured["generators"]
        self.assertEqual(len(generators), 1)
        self.assertIsInstance(generators[0], stage.RectFamilyGenerator)
        self.assertEqual(generators[0].partial_paint, frozenset())
        # Paths a partial-paint gradient owns are excluded by id.
        self.stats.gradient_info = [{"id": "gradient-1", "validation": {"geometry": {
            "source_paint_only": {"partial_selection": True,
                                  "drawable_records": [{"id": "path-7"}]}}}}]
        self._bind(capture)
        self.assertEqual(captured["generators"][0].partial_paint,
                         frozenset({"gradient-1", "path-7"}))

    def test_binding_reuses_the_callers_score_of_the_same_bytes_only(self):
        import shape_regularization_stage as stage
        captured = {}

        def capture(svg_path, source_png, reference_png, **kwargs):
            captured.update(kwargs)
            return {"schema": stage.SCHEMA, "status": "no_candidates"}

        held = {"foreground": 97.5, "detail_grid": {"p10_score_percent": 88.0}}
        digest = hashlib.sha256(self.svg.read_bytes()).hexdigest()
        with mock.patch.object(stage, "attempt_shape_regularization", capture):
            vector_cleanroom._attempt_shape_regularization_transaction(
                self.svg, self.source, self.source, self.source, self.source,
                self.stats, scored_svg=(digest, held))
        same = self.root / "same.svg"
        same.write_bytes(self.svg.read_bytes())
        recoloured = self.root / "recoloured.svg"
        recoloured.write_text(self.svg.read_text(encoding="utf-8").replace(
            "#1f5e7a", "#7a1f1f"), encoding="utf-8")
        scored = []
        real_self_check = vector_cleanroom.self_check

        def counting_self_check(path, *args, **kwargs):
            scored.append(Path(path).read_bytes())
            return real_self_check(path, *args, **kwargs)

        with mock.patch.object(vector_cleanroom, "self_check", counting_self_check):
            check = captured["guards"]["self_check"](same, recoloured)
        self.assertEqual(scored, [recoloured.read_bytes()])
        self.assertTrue(check["before_scores_reused"])
        self.assertEqual(check["foreground_before"], 97.5)
        self.assertEqual(check["detail_p10_before"], 88.0)


class RegularConversionScoreReuseTests(unittest.TestCase):
    """G6 reuses the final source guard's score of the unchanged stage input."""

    def test_stage_receives_the_self_check_of_its_input_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "input").mkdir()
            source = rounded_rect_touching_rect_png(root / "input" / "rounded_rect_96.png")
            real_binding = vector_cleanroom._attempt_shape_regularization_transaction
            calls = []

            def spy(svg_path, source_png, reference_png, flat_png, metric_ref,
                    stats, **kwargs):
                # A fresh score of the same bytes, elsewhere on disk.
                entry = Path(svg_path).read_bytes()
                copy_dir = root / "fresh"
                copy_dir.mkdir()
                (copy_dir / "input.svg").write_bytes(entry)
                fresh = vector_cleanroom.self_check(
                    copy_dir / "input.svg", flat_png, metric_ref,
                    gradient_info=stats.gradient_info, viewbox=stats.viewbox)
                calls.append((entry, kwargs.get("scored_svg"), fresh))
                return real_binding(svg_path, source_png, reference_png, flat_png,
                                    metric_ref, stats, **kwargs)

            with mock.patch.object(vector_cleanroom,
                                   "_attempt_shape_regularization_transaction", spy):
                convert(source, root / "regular", "regular")
        self.assertEqual(len(calls), 1)
        entry, scored_svg, fresh = calls[0]
        self.assertIsNotNone(scored_svg)
        self.assertEqual(scored_svg[0], hashlib.sha256(entry).hexdigest())
        self.assertEqual(json.dumps(scored_svg[1], sort_keys=True, default=str),
                         json.dumps(fresh, sort_keys=True, default=str))


class ExistingLevelsAndRegularIdentityTests(unittest.TestCase):
    """T0.4, T0.5 and T0.11 on one synthetic 96x96 fixture.

    Every level here is passed explicitly (``--geometry LEVEL``), so T0.4 also
    shows that asking for conservative, the previous default, never enters
    the stage now that a conversion without a level runs at regular.
    """

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        source_dir = root / "input"
        source_dir.mkdir()
        cls.source = rounded_rect_touching_rect_png(source_dir / "rounded_rect_96.png")
        cls.results = {}
        cls.progress = {}
        import shape_regularization_stage
        never = AssertionError("existing geometry levels must not enter the stage")
        with mock.patch.object(shape_regularization_stage,
                               "attempt_shape_regularization",
                               side_effect=never), \
                mock.patch.object(vector_cleanroom,
                                  "_attempt_shape_regularization_transaction",
                                  side_effect=never):
            for level in ("off", "conservative", "normal"):
                events = []
                cls.results[level] = convert(
                    cls.source, root / level, level, progress=events.append)
                cls.progress[level] = events
        events = []
        # T0.5 compares the stage shell without generators with the
        # conservative level; C1's generator is covered by its own tests.
        with mock.patch.object(vector_cleanroom,
                               "_shape_regularization_generators",
                               return_value=()):
            cls.results["regular"] = convert(
                cls.source, root / "regular", "regular", progress=events.append)
        cls.progress["regular"] = events

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def _svg(self, level):
        return next(self.results[level][1].glob("*_vector.svg")).read_bytes()

    def _report(self, level):
        return json.loads((self.results[level][1] / "report.json").read_text(
            encoding="utf-8"))

    def test_t0_4_existing_levels_never_enter_the_stage(self):
        for level in ("off", "conservative", "normal"):
            with self.subTest(level=level):
                archive, folder = self.results[level]
                self.assertTrue(archive.is_file())
                report_text = (folder / "report.json").read_text(encoding="utf-8")
                report = json.loads(report_text)
                self.assertEqual(report["options_requested"]["geometry"], level)
                self.assertNotIn("shape_regularization",
                                 report["editability_enhancements"]["stages"])
                self.assertNotIn("shape_regularization", report_text)
                metadata = METADATA_ELEMENT.search(self._svg(level)).group(0)
                self.assertNotIn(b"shape_regularization", metadata)
                self.assertNotIn(b"shape_regularization", self._svg(level))
                self.assertNotIn("Shape regularization", (
                    folder / "OUTPUT_README.txt").read_text(encoding="utf-8"))
                self.assertNotIn("shape_regularization", [
                    event.get("stage") for event in self.progress[level]])

    def test_explicit_conservative_records_conservative_without_the_stage(self):
        """``--geometry conservative`` still gives the previous default."""
        report = self._report("conservative")
        self.assertEqual(report["options_requested"]["geometry"], "conservative")
        self.assertEqual(report["options_effective"]["geometry"], "conservative")
        self.assertEqual(report["geometry_level"], "conservative")
        self.assertNotIn("shape_regularization",
                         report["editability_enhancements"]["stages"])

    def test_t0_5_regular_equals_conservative_apart_from_metadata(self):
        self.assertEqual(strip_metadata(self._svg("regular")),
                         strip_metadata(self._svg("conservative")))
        regular, conservative = self._report("regular"), self._report("conservative")
        stage = regular["editability_enhancements"]["stages"].pop(
            "shape_regularization")
        self.assertEqual(stage["status"], "no_candidates")
        self.assertEqual(stage["before_sha256"], stage["after_sha256"])
        self.assertIn("shape_regularization", [
            event.get("stage") for event in self.progress["regular"]])
        self.assertEqual(regular["options_requested"]["geometry"], "regular")
        self.assertEqual(regular["geometry_level"], "regular")

        def delivered_sizes(value, size):
            if isinstance(value, dict):
                if (value.get("sha256") == "<delivered-svg>"
                        and str(value.get("bytes")) == str(size)):
                    value["bytes"] = "<delivered-svg-bytes>"
                for item in value.values():
                    delivered_sizes(item, size)
            elif isinstance(value, list):
                for item in value:
                    delivered_sizes(item, size)

        def comparable(report, level):
            # The delivered file's own digest and size necessarily differ,
            # because its metadata names the requested level and the stage.
            svg = self._svg(level)
            digest = hashlib.sha256(svg).hexdigest()
            text = json.dumps(normalise_report(report), ensure_ascii=False,
                              sort_keys=True).replace(digest, "<delivered-svg>")
            report = json.loads(text)
            delivered_sizes(report, len(svg))
            report.pop("geometry_level")
            for key in ("options", "options_requested", "options_effective"):
                report[key].pop("geometry")
            for candidate in report["candidates"]:
                if candidate["options"]["geometry"] == level:
                    candidate["options"]["geometry"] = "<requested>"
            return report

        left = comparable(regular, "regular")
        right = comparable(conservative, "conservative")
        self.assertEqual(leaf_differences(left, right), [])
        self.assertEqual(left, right)

    def test_t0_11_existing_level_svg_bytes_match_parent_recording(self):
        environment = current_environment()
        if environment != RECORDED_ENVIRONMENT:
            self.skipTest(
                "environment differs from the T0.11 recording "
                f"(recorded {RECORDED_ENVIRONMENT}, current {environment}); "
                "parent SVG digests are only comparable in the same runtime")
        current = f'"{vector_cleanroom.TOOL_VERSION}"'.encode("utf-8")
        recorded = f'"{RECORDED_PARENT_TOOL_VERSION}"'.encode("utf-8")
        for level, expected in RECORDED_PARENT_SVG_SHA256.items():
            with self.subTest(level=level):
                svg = self._svg(level)
                # Exactly the two version fields of the metadata payload.
                self.assertEqual(svg.count(current), 2)
                svg = svg.replace(current, recorded)
                self.assertEqual(hashlib.sha256(svg).hexdigest(), expected)


class DefaultLevelConversionTests(unittest.TestCase):
    """A conversion that asks for no level is exactly a regular conversion."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        (root / "input").mkdir()
        source = rounded_rect_touching_rect_png(root / "input" / "rounded_rect_96.png")
        cls.events = []
        cls.default = convert(source, root / "default", None,
                              progress=cls.events.append)[1]
        cls.regular = convert(source, root / "regular", "regular")[1]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @staticmethod
    def _report(folder):
        return json.loads((folder / "report.json").read_text(encoding="utf-8"))

    def test_default_conversion_runs_the_regular_level_and_its_stage(self):
        report = self._report(self.default)
        self.assertEqual(report["options_requested"]["geometry"], "regular")
        self.assertEqual(report["geometry_level"], "regular")
        stage = report["editability_enhancements"]["stages"]["shape_regularization"]
        self.assertEqual(stage["level"], "regular")
        self.assertIn("shape_regularization",
                      [event.get("stage") for event in self.events])
        readme = (self.default / "OUTPUT_README.txt").read_text(encoding="utf-8")
        self.assertIn("Shape regularization (--geometry regular, the default level)",
                      readme)
        self.assertNotIn("opt-in", readme)

    def test_default_output_is_byte_identical_to_explicit_regular(self):
        svg = sorted(self.default.glob("*_vector.svg"))
        self.assertEqual(len(svg), 1)
        self.assertEqual(svg[0].read_bytes(),
                         (self.regular / svg[0].name).read_bytes())
        self.assertEqual(normalise_report(self._report(self.default)),
                         normalise_report(self._report(self.regular)))
        self.assertEqual((self.default / "OUTPUT_README.txt").read_bytes(),
                         (self.regular / "OUTPUT_README.txt").read_bytes())


class WorkbenchGeometryLevelTests(unittest.TestCase):
    """T0.15 after the default switch.

    The rerun dropdown offers every level, regular first; a result without a
    recorded level shows conservative, the level it was made with; an unknown
    level is shown honestly and never silently rerun.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _records(self, geometry):
        """List one result; ``geometry=None`` records no level, as older
        reports do."""
        output = self.root / f"output_{geometry or 'unrecorded'}"
        folder = output / "result_icon"
        folder.mkdir(parents=True)
        options = {"background": "auto", "strokes": "on", "gradients": "on",
                   "colors": 0, "curve_error_percent": 0.25}
        report = {"input": "icon.png", "acceptance_status": "accepted"}
        if geometry is None:
            report["options"] = options
        else:
            options["geometry"] = geometry
            report.update(options_requested=options, options_effective=options,
                          geometry_level=geometry)
        (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        (folder / "icon_vector.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"/>',
            encoding="utf-8")
        with mock.patch.multiple(workbench, OUTPUT_DIR=output,
                                 HISTORY_DIR=output / "_history"):
            return workbench._list_results()

    def _render_rows(self, records):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node is required to execute the actual workbench row renderer")
        script = workbench.APP_HTML.split("function esc(s)", 1)[1].split(
            "let polling=null;", 1)[0]
        program = ("const records=" + json.dumps(records) + ";\n"
                   "const rows=[]; const table={innerHTML:'',appendChild:row=>rows.push(row.innerHTML)};\n"
                   "const document={getElementById:()=>table,createElement:()=>({innerHTML:''}),querySelectorAll:()=>[]};\n"
                   "const api=async()=>records; const tell=message=>{throw new Error(message)};\n"
                   "function esc(s)" + script
                   + "\nrefresh().then(()=>process.stdout.write(JSON.stringify(rows)));\n")
        result = subprocess.run([node, "-"], input=program, text=True,
                                encoding="utf-8", capture_output=True,
                                timeout=15, check=True)
        return json.loads(result.stdout)

    def _geometry_select(self, geometry):
        row = self._render_rows(self._records(geometry))[0]
        match = re.search(r'<select class="o" data-k="geometry">(.*?)</select>', row)
        self.assertIsNotNone(match)
        return match.group(1)

    @staticmethod
    def _listed_options(selected):
        return "".join(
            f'<option value="{value}"'
            + (" selected" if value == selected else "")
            + f">{value}</option>"
            for value in WORKBENCH_GEOMETRY_LEVELS)

    def test_t0_15_regular_result_marks_regular_selected_and_lists_it_first(self):
        options = self._geometry_select("regular")
        self.assertEqual(
            options,
            '<option value="regular" selected>regular</option>'
            '<option value="conservative">conservative</option>'
            '<option value="normal">normal</option>'
            '<option value="off">off</option>')
        self.assertNotIn("disabled", options)

    def test_t0_15_every_level_is_offered_and_none_is_disabled(self):
        self.assertEqual(set(WORKBENCH_GEOMETRY_LEVELS),
                         set(vector_cleanroom.GEOMETRY_LEVELS))
        for geometry in WORKBENCH_GEOMETRY_LEVELS:
            with self.subTest(geometry=geometry):
                options = self._geometry_select(geometry)
                self.assertEqual(options, self._listed_options(geometry))
                self.assertNotIn("disabled", options)

    def test_t0_15_result_without_a_level_keeps_showing_conservative(self):
        # Made before regular became the default, so made at conservative.
        report = {"input": "icon.png", "options": {"background": "auto"}}
        requested, effective, _fallback = workbench._report_options(report)
        self.assertEqual((requested["geometry"], effective["geometry"]),
                         ("conservative", "conservative"))
        options = self._geometry_select(None)
        self.assertEqual(options, self._listed_options("conservative"))
        self.assertNotIn("disabled", options)

    def test_t0_15_unknown_level_renders_selected_disabled_option(self):
        options = self._geometry_select("experimental")
        self.assertEqual(
            options,
            self._listed_options(None)
            + '<option value="experimental" selected disabled>experimental</option>')

    def _server(self, output, inputs):
        patcher = mock.patch.multiple(workbench, OUTPUT_DIR=output,
                                      INPUT_DIR=inputs, WB_TOKEN="test-token")
        patcher.start()
        self.addCleanup(patcher.stop)
        server = workbench.ThreadingHTTPServer(("127.0.0.1", 0), workbench.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def _rerun(self, port, **options):
        query = urllib.parse.urlencode({"name": "icon.png", "base": "icon",
                                        "branch": "1", **options})
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(connection.close)
        connection.request("POST", "/api/rerun?" + query, None,
                           {"X-WB-Token": "test-token"})
        response = connection.getresponse()
        return response.status, json.loads(response.read().decode("utf-8"))

    def test_t0_15_rerun_accepts_every_level_and_refuses_unknown_ones(self):
        output, inputs = self.root / "output", self.root / "input"
        (output / "result_icon").mkdir(parents=True)
        inputs.mkdir()
        (inputs / "icon.png").write_bytes(b"png")
        (output / "result_icon" / "report.json").write_text(
            json.dumps({"input": "icon.png"}), encoding="utf-8")
        port = self._server(output, inputs)
        with mock.patch.object(workbench, "_enqueue_job", return_value=7) as enqueue:
            for geometry in ("experimental", "Regular", "regular "):
                with self.subTest(geometry=geometry):
                    status, body = self._rerun(port, geometry=geometry,
                                               background="auto")
                    self.assertEqual(status, 400)
                    self.assertEqual(body, {"error": GEOMETRY_400_MESSAGE})
            status, body = self._rerun(port, geometry="regular",
                                       background="sideways")
            self.assertEqual((status, body),
                             (400, {"error": "invalid background option"}))
            enqueue.assert_not_called()
            for geometry in WORKBENCH_GEOMETRY_LEVELS:
                with self.subTest(geometry=geometry):
                    enqueue.reset_mock()
                    status, body = self._rerun(port, geometry=geometry,
                                               background="auto")
                    self.assertEqual((status, body),
                                     (200, {"queued": "icon.png", "job_id": 7}))
                    overrides = enqueue.call_args.args[1]
                    self.assertEqual(overrides, {"background": "auto",
                                                 "geometry": geometry})


if __name__ == "__main__":
    unittest.main()
