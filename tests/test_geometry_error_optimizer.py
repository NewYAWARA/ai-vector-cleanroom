# -*- coding: utf-8 -*-
"""Regressions for geometry-budgeted, economy-first anchor minimisation."""

import copy
import json
import math
import unittest
from unittest import mock

import numpy as np

from geometry_error_optimizer import (
    _identity_path,
    _is_strictly_more_conservative_loop_option,
    _measure_refinement_candidate,
    _nearest_distances,
    _primitive_complexity,
    _selection_key,
    _salient_corner_indices,
    fit_compound_contours,
    measure_fit_error,
    optimize_compound_contours,
    optimize_curve,
)


def _reference_nearest_distances(points, polyline, *, point_chunk=256,
                                 segment_chunk=256):
    """Frozen pre-BVH all-segment implementation."""
    points = np.asarray(points, dtype=np.float64)
    polyline = np.asarray(polyline, dtype=np.float64)
    starts, ends = polyline[:-1], polyline[1:]
    if not len(starts):
        raise ValueError("distance polyline must contain a segment")
    output = np.empty(len(points), dtype=np.float64)
    for point_start in range(0, len(points), point_chunk):
        point_block = points[point_start:point_start + point_chunk]
        best = np.full(len(point_block), np.inf, dtype=np.float64)
        for segment_start in range(0, len(starts), segment_chunk):
            a = starts[segment_start:segment_start + segment_chunk]
            b = ends[segment_start:segment_start + segment_chunk]
            delta = b - a
            denominator = np.sum(delta * delta, axis=1)
            offset = point_block[:, None, :] - a[None, :, :]
            numerator = np.sum(offset * delta[None, :, :], axis=2)
            parameter = np.divide(
                numerator, denominator[None, :],
                out=np.zeros_like(numerator),
                where=denominator[None, :] > 1.0e-12)
            parameter = np.clip(parameter, 0.0, 1.0)
            projected = (
                a[None, :, :]
                + parameter[:, :, None] * delta[None, :, :])
            distances2 = np.sum(
                (point_block[:, None, :] - projected) ** 2, axis=2)
            best = np.minimum(best, distances2.min(axis=1))
        output[point_start:point_start + len(point_block)] = np.sqrt(best)
    return output


def _frozen_original_prepare(polyline, *, leaf_size):
    """Frozen start/end box construction from before the projection boxes."""
    from geometry_error_optimizer import _build_segment_bvh

    polyline = np.asarray(polyline, dtype=np.float64)
    starts = polyline[:-1]
    ends = polyline[1:]
    if not len(starts):
        raise ValueError("distance polyline must contain a segment")
    delta = ends - starts
    denominator = np.sum(delta * delta, axis=1)
    segment_low = np.nextafter(np.minimum(starts, ends), -np.inf)
    segment_high = np.nextafter(np.maximum(starts, ends), np.inf)
    centres = starts + 0.5 * delta
    indices = np.arange(len(starts), dtype=np.intp)
    tree = _build_segment_bvh(
        segment_low, segment_high, centres, indices, int(leaf_size))
    return starts, delta, denominator, tree


def _frozen_original_build(segment_low, segment_high, centres, indices,
                           leaf_size):
    """Frozen recursive tree build, as it was before any memory changes."""
    from geometry_error_optimizer import _SegmentBVHNode

    bounds = np.asarray((
        float(segment_low[indices, 0].min()),
        float(segment_low[indices, 1].min()),
        float(segment_high[indices, 0].max()),
        float(segment_high[indices, 1].max()),
    ), dtype=np.float64)
    if len(indices) <= leaf_size:
        return _SegmentBVHNode(
            bounds, indices=np.sort(indices, kind="stable"))
    local_centres = centres[indices]
    spread = np.ptp(local_centres, axis=0)
    axis = int(np.argmax(spread))
    order = np.argsort(local_centres[:, axis], kind="stable")
    ordered = indices[order]
    middle = len(ordered) // 2
    left = _frozen_original_build(
        segment_low, segment_high, centres, ordered[:middle], leaf_size)
    right = _frozen_original_build(
        segment_low, segment_high, centres, ordered[middle:], leaf_size)
    return _SegmentBVHNode(bounds, left=left, right=right)


def _frozen_projection_boxes(polyline):
    """Frozen projection boxes: start, end and fl(start + delta), each
    widened outwards by one value; plus the segment centres."""
    polyline = np.asarray(polyline, dtype=np.float64)
    starts, ends = polyline[:-1], polyline[1:]
    delta = ends - starts
    reached = starts + delta
    low = np.minimum(np.nextafter(np.minimum(starts, ends), -np.inf),
                     np.nextafter(reached, -np.inf))
    high = np.maximum(np.nextafter(np.maximum(starts, ends), np.inf),
                      np.nextafter(reached, np.inf))
    return low, high, starts + 0.5 * delta


def _tree_rows(tree):
    """Every node of a tree in visit order: bounds and leaf indices."""
    rows = []
    stack = [tree]
    while stack:
        node = stack.pop()
        leaf = None
        if node.indices is not None:
            leaf = (node.indices.dtype.str, node.indices.tobytes())
        rows.append((node.bounds.dtype.str, node.bounds.shape,
                     node.bounds.tobytes(), leaf))
        if node.indices is None:
            stack.extend((node.right, node.left))
    return rows


def _direct_registration(starts, ends, cell, origin, margin, stride, *,
                         max_cells_per_segment, max_long_segments,
                         pair_budget, long_index=None):
    """Grid registration listed segment by segment, then sorted stably.

    Each segment's box spans start, end and fl(start + delta), padded by
    ``margin``; a segment over ``max_cells_per_segment`` cells is long
    (unless ``long_index`` fixes the long set), and long segments are kept
    apart with their cell boxes.
    """
    reached = starts + (ends - starts)
    low = np.minimum(np.minimum(starts, ends), reached)
    high = np.maximum(np.maximum(starts, ends), reached)
    first = np.floor((low - margin - origin) / cell)
    last = np.floor((high + margin - origin) / cell)
    spans = last - first + 1.0
    cells = spans[:, 0] * spans[:, 1]
    if long_index is None:
        long_index = np.flatnonzero(cells > max_cells_per_segment)
        if len(long_index) > max_long_segments:
            return None
    short = np.ones(len(starts), dtype=bool)
    short[long_index] = False
    if cells[short].sum() > pair_budget:
        return None
    keys, owners = [], []
    for index in np.flatnonzero(short):
        x0, y0 = int(first[index, 0]), int(first[index, 1])
        for dx in range(int(spans[index, 0])):
            for dy in range(int(spans[index, 1])):
                keys.append((x0 + dx) * stride + y0 + dy)
                owners.append(index)
    keys = np.asarray(keys, dtype=np.int64)
    owners = np.asarray(owners, dtype=np.int64)
    order = np.argsort(keys, kind="stable")
    return (keys[order], owners[order], long_index,
            first[long_index].astype(np.int64),
            last[long_index].astype(np.int64))


FAST = {
    "sampling_step_percent": 0.10,
    "max_samples_per_segment": 1024,
}
GRID = (0.01, 0.03, 0.06, 0.10, 0.16, 0.25, 0.40, 0.63, 1.0, 1.6, 2.5)


class ArtificialSeamCandidateTests(unittest.TestCase):
    def test_rejected_hole_primitive_does_not_discard_safe_outer_frontier(self):
        from geometry_error_optimizer import _error_contract_evidence

        vertices = np.asarray([[0., 0.], [100., 0.], [100., 100.]])
        outer = np.concatenate([
            a + (b-a)*np.arange(100)[:, None]/100
            for a, b in zip(vertices, np.roll(vertices, -1, axis=0))])
        # Its diamond is fully inside the triangle; its attempted circle
        # crosses the diagonal. The outer triangle itself is exact at 3 nodes.
        hole = np.asarray([[50.5,49.4], [50.,49.9], [49.5,49.4], [50.,48.9]])
        safe_default = optimize_compound_contours([outer, hole], error_budget_percent=.25)
        self.assertTrue(safe_default['identity_rollback_selected'])
        self.assertEqual(safe_default['fit']['anchor_count'], 304)
        result = optimize_compound_contours(
            [outer, hole], error_budget_percent=.25,
            include_independently_valid_loop_candidates=True)
        self.assertFalse(result['identity_rollback_selected'])
        self.assertEqual(result['fit']['contours'][0]['anchor_count'], 3)
        self.assertEqual(result['fit']['contours'][1]['anchor_count'], 4)
        self.assertEqual(result['fit']['anchor_count'], 7)
        measured = measure_fit_error([outer, hole], result['fit'], error_budget_percent=.25)
        self.assertTrue(_error_contract_evidence(measured, .25)['within_budget'])
        self.assertTrue(measured['compound_relationships']['preserved'])
        self.assertTrue(any('topology_not_preserved' in row.get('rejection_reasons', [])
                            for row in result['candidates']))

    def test_tiny_hole_error_is_not_diluted_by_large_parent_bbox(self):
        from geometry_error_optimizer import _error_contract_evidence

        outer = np.asarray([[0., 0.], [10000., 0.], [10000., 10000.], [0., 10000.]])
        hole = np.asarray([[5000., 5000.], [5010., 5000.], [5010., 5010.], [5000., 5010.]])
        fitted = fit_compound_contours([outer, hole + [.6, 0]], tolerance=.01,
                                       allow_primitives=False)
        measured = measure_fit_error([outer, hole], fitted, error_budget_percent=.25)
        self.assertLess(measured["max_percent"], .25)
        self.assertGreater(measured["loops"][1]["local_max_percent"], .75)
        contract = _error_contract_evidence(measured, .25)
        self.assertFalse(contract["each_loop_local_scale_within_budget"])
        self.assertFalse(contract["within_budget"])

    def test_hole_crossing_parent_fails_even_inside_local_distance_budget(self):
        from geometry_error_optimizer import _error_contract_evidence

        outer = np.asarray([[0., 0.], [10000., 0.], [10000., 10000.], [0., 10000.]])
        hole = np.asarray([[.01, 5000.], [100.01, 5000.], [100.01, 5100.], [.01, 5100.]])
        fitted = fit_compound_contours([outer, hole - [.05, 0]], tolerance=.001,
                                       allow_primitives=False)
        measured = measure_fit_error([outer, hole], fitted, error_budget_percent=.25)
        self.assertLess(measured["loops"][1]["local_max_percent"], .25)
        self.assertFalse(measured["compound_relationships"]["preserved"])
        self.assertEqual(measured["compound_relationships"]["source"]["pair_relations"],
                         [[0, 1, "second_inside_first"]])
        self.assertEqual(measured["compound_relationships"]["candidate"]["pair_relations"],
                         [[0, 1, "crossing"]])
        self.assertFalse(_error_contract_evidence(measured, .25)["within_budget"])

    @staticmethod
    def smooth_outline():
        theta = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        radius = 50 + 2 * np.cos(4 * theta + .3)
        return np.column_stack((70 + radius * np.cos(theta),
                                70 + .8 * radius * np.sin(theta)))

    def test_artificial_seam_removal_reduces_anchors_without_replacing_old_frontier(self):
        points = self.smooth_outline()
        baseline = optimize_curve(points, closed=True, merge_artificial_seams=False)
        improved = optimize_curve(points, closed=True)
        self.assertEqual(baseline["anchors_after"], 8)
        self.assertEqual(improved["anchors_after"], 6)
        self.assertTrue(improved["selected_candidate_id"].endswith("_seam"))
        self.assertLess(improved["actual_p95_error_percent"], .25)
        self.assertLess(improved["actual_max_error_percent"], .75)
        old_rows = {row["candidate_id"]: row for row in baseline["candidates"]}
        new_rows = {row["candidate_id"]: row for row in improved["candidates"]}
        for identifier, row in old_rows.items():
            self.assertEqual(row, new_rows[identifier])

    def test_failed_seam_geometry_cannot_displace_safe_baseline(self):
        points = self.smooth_outline()
        baseline = optimize_curve(points, closed=True, merge_artificial_seams=False)
        original_measure = measure_fit_error

        def measured(source, fitted, **kwargs):
            result = original_measure(source, fitted, **kwargs)
            if fitted.get("parameters", {}).get("merge_artificial_seams"):
                result.update(p95_percent=20., max_percent=20., over_budget_share=1.,
                              salient_corner_max_percent=20.)
            return result

        with mock.patch("geometry_error_optimizer.measure_fit_error", side_effect=measured):
            result = optimize_curve(points, closed=True)
        self.assertEqual(result["path"], baseline["path"])
        self.assertEqual(result["selected_candidate_id"], baseline["selected_candidate_id"])
        self.assertTrue(any(row.get("artificial_seam_merge_candidate")
                            and not row["eligible"] for row in result["candidates"]))

    def test_real_corners_are_never_offered_as_removable_seams(self):
        vertices = np.asarray([[0., 0.], [100., 0.], [100., 80.], [0., 80.]])
        points = np.vstack([np.linspace(a, b, 40, endpoint=False)
                            for a, b in zip(vertices, np.roll(vertices, -1, axis=0))])
        result = optimize_curve(points, closed=True)
        self.assertEqual(result["anchors_after"], 4)
        self.assertFalse(any(row.get("artificial_seam_merge_candidate")
                             for row in result["candidates"]))


def _circle(radius=50.0, count=96, centre=(0.0, 0.0)):
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    return np.column_stack((
        centre[0] + radius * np.cos(theta),
        centre[1] + radius * np.sin(theta),
    ))


def _s_curve(scale=1.0):
    x = np.linspace(0.0, 100.0, 121)
    y = 8.0 * np.sin(x / 13.0) + 2.0 * np.sin(x / 4.5)
    return scale * np.column_stack((x, y))


def _mixed_scale_compound(count=96, noise=0.05):
    """Large almost-ellipse plus a tiny square hole on one global scale."""
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    radius = 80.0 + noise * np.sin(17.0 * theta)
    outer = np.column_stack((
        100.0 + radius * np.cos(theta),
        100.0 + 0.7 * radius * np.sin(theta),
    ))
    hole = np.array([
        [96.0, 96.0], [104.0, 96.0],
        [104.0, 104.0], [96.0, 104.0],
    ])
    return outer, hole


def _zero_compound_error(loop_count):
    loop = {
        "max_percent": 0.0,
        "p95_percent": 0.0,
        "over_budget_share": 0.0,
        "salient_corner_max_percent": 0.0,
    }
    return {
        "method": "test_zero_error",
        "approximate": False,
        "normalization_basis": "source_bbox_diagonal",
        "normalization_scale": 1.0,
        "source_bbox": [0.0, 0.0, 1.0, 1.0],
        "max_absolute": 0.0,
        "p95_absolute": 0.0,
        "max_percent": 0.0,
        "p95_percent": 0.0,
        "over_budget_share": 0.0,
        "over_budget_sample_count": 0,
        "salient_corner_count": 0,
        "salient_corner_max_absolute": 0.0,
        "salient_corner_max_percent": 0.0,
        "source_to_fit": {
            "max_absolute": 0.0, "p95_absolute": 0.0, "sample_count": 1,
        },
        "fit_to_source": {
            "max_absolute": 0.0, "p95_absolute": 0.0, "sample_count": 1,
        },
        "sampling": None,
        "loops": [dict(loop) for _ in range(loop_count)],
    }


FIVE_LOOP_SOURCE_ANCHORS = (46, 18, 127, 70, 58)
FIVE_LOOP_BASE_ANCHORS = (14, 7, 32, 21, 18)
FIVE_LOOP_REFINED_ANCHORS = (15, 8, 33, 22, 19)


def _five_loop_contours():
    return [
        _circle(
            radius=10.0 + index,
            count=count,
            centre=(40.0 * index, 20.0 * index))
        for index, count in enumerate(FIVE_LOOP_SOURCE_ANCHORS)
    ]


def _mock_compound_fit(anchor_counts, generation):
    contours = []
    for index, (source_count, anchor_count) in enumerate(zip(
            FIVE_LOOP_SOURCE_ANCHORS, anchor_counts)):
        x = 1000 * generation + 10 * index
        path = (
            f"M{x} 0 C{x + 1} 0 {x + 1} 1 {x} 1 "
            f"C{x - 1} 1 {x - 1} 0 {x} 0 Z")
        contours.append({
            "path": path,
            "closed": True,
            "segments": [
                {"type": "cubic"} for _ in range(anchor_count)
            ],
            "segment_count": anchor_count,
            "anchor_count": anchor_count,
            "input_point_count": source_count,
        })
    return {
        "path": " ".join(item["path"] for item in contours),
        "fill_rule": "evenodd",
        "loop_count": len(contours),
        "contours": contours,
        "segment_count": sum(anchor_counts),
        "anchor_count": sum(anchor_counts),
        "input_point_count": sum(FIVE_LOOP_SOURCE_ANCHORS),
    }


def _five_loop_fitter():
    fits = (
        _mock_compound_fit(FIVE_LOOP_REFINED_ANCHORS, 0),
        _mock_compound_fit(FIVE_LOOP_BASE_ANCHORS, 1),
    )
    calls = {"count": 0}

    def fit(*_args, **_kwargs):
        result = fits[calls["count"] % len(fits)]
        calls["count"] += 1
        return copy.deepcopy(result)

    return fit


def _loop_options_from_fit(compound_fit, tolerance_percent=0.20):
    options = []
    for loop_index, fit in enumerate(compound_fit["contours"]):
        primitive = _primitive_complexity(fit)
        options.append({
            "candidate_id": f"loop_{loop_index:02d}_fixture",
            "source": "curve_refit_per_loop_tolerance",
            "loop_index": loop_index,
            "tolerance_percent_of_bbox_diagonal": tolerance_percent,
            "tolerance_absolute": tolerance_percent,
            "fit": fit,
            "eligible": True,
            "within_error_budget": True,
            "anchors_after": fit["anchor_count"],
            "segment_count": fit["segment_count"],
            "fragment_count": 1,
            "primitive_complexity": primitive,
            "designer_anchor_count": primitive["designer_anchor_count"],
            "actual_max_error_percent": 0.0,
            "actual_p95_error_percent": 0.0,
            "over_budget_share": 0.0,
            "salient_corner_max_percent": 0.0,
            "error_contract": {
                "p95_within_budget": True,
                "max_within_three_times_budget": True,
                "over_budget_share_at_most_5_percent": True,
                "salient_corner_max_within_two_times_budget": True,
            },
            "rejection_reasons": [],
        })
    return options


def _same_bits(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return (actual.shape == expected.shape
            and np.array_equal(actual.view(np.uint64), expected.view(np.uint64)))


class GridNearestDistanceTests(unittest.TestCase):
    """The grid prefilter must reproduce the frozen full scan bit for bit."""

    @staticmethod
    def _pixel_contour(radius=110.0, centre=(300.0, 260.0)):
        # A source-like contour: the staircase boundary of a rasterised disc.
        theta = np.linspace(0.0, 2.0 * np.pi, 2400, endpoint=False)
        ring = np.column_stack((centre[0] + radius * np.cos(theta),
                                centre[1] + radius * np.sin(theta)))
        rounded = np.round(ring)
        keep = np.r_[True, np.any(np.diff(rounded, axis=0) != 0.0, axis=1)]
        contour = rounded[keep]
        return np.vstack((contour, contour[:1]))

    @staticmethod
    def _dense_fit(radius=110.4, centre=(300.0, 260.0), count=24000):
        # A fitted-curve-like sampling: smooth and far denser than pixels.
        theta = np.linspace(0.0, 2.0 * np.pi, count + 1)
        return np.column_stack((centre[0] + radius * np.cos(theta),
                                centre[1] + radius * np.sin(theta)))

    def _assert_matches_full_scan(self, points, polyline, **kwargs):
        expected = _reference_nearest_distances(points, polyline)
        actual = _nearest_distances(points, polyline, **kwargs)
        self.assertTrue(_same_bits(actual, expected))

    def test_dense_fit_and_pixel_contour_match_in_both_directions(self):
        contour = self._pixel_contour()
        fit = self._dense_fit()
        self._assert_matches_full_scan(fit, contour)
        self._assert_matches_full_scan(contour[:-1], fit)

    def test_grid_resolves_typical_fit_measurements_without_traversal(self):
        import geometry_error_optimizer as module

        contour = self._pixel_contour()
        fit = self._dense_fit()
        with mock.patch.object(module, "_bvh_nearest_squared",
                               wraps=module._bvh_nearest_squared) as traversal:
            forward = _nearest_distances(fit, contour)
            backward = _nearest_distances(contour[:-1], fit)
        traversed = sum(len(call.args[0]) for call in traversal.call_args_list)
        self.assertLess(traversed, 0.02 * (len(fit) + len(contour)))
        self.assertTrue(np.all(np.isfinite(forward)))
        self.assertTrue(np.all(np.isfinite(backward)))

    def test_points_and_segments_on_cell_boundaries_match(self):
        # Unit segments on integer grid lines and integer query points put
        # many coordinates exactly on cell edges of the 2-unit grid.
        side = np.arange(0.0, 200.0, 1.0)
        square = np.vstack((
            np.column_stack((side, np.zeros_like(side))),
            np.column_stack((np.full_like(side, 200.0), side)),
            np.column_stack((200.0 - side, np.full_like(side, 200.0))),
            np.column_stack((np.zeros_like(side), 200.0 - side)),
            [[0.0, 0.0]]))
        lattice = np.stack(np.meshgrid(np.arange(-6.0, 207.0, 3.0),
                                       np.arange(-6.0, 207.0, 3.0)),
                           axis=-1).reshape(-1, 2)
        self._assert_matches_full_scan(lattice, square)

    def test_far_points_long_segments_and_repeated_vertices_match(self):
        rng = np.random.default_rng(20261205)
        wiggle = np.column_stack((np.linspace(0.0, 400.0, 3000),
                                  50.0 + 3.0 * np.sin(np.linspace(0.0, 60.0, 3000))))
        mixed = np.vstack(([[-500.0, -500.0], [900.0, -500.0]], wiggle,
                           [[900.0, 700.0], [-500.0, 700.0], [-500.0, -500.0]]))
        repeated = np.repeat(mixed, 2, axis=0)
        far = rng.uniform(-2000.0, 2000.0, size=(400, 2))
        near = wiggle[::7] + rng.normal(scale=0.4, size=(len(wiggle[::7]), 2))
        for polyline in (mixed, repeated):
            for points in (far, near, np.vstack((near, far))):
                with self.subTest(segments=len(polyline) - 1, points=len(points)):
                    self._assert_matches_full_scan(points, polyline)

    def test_offset_and_tiny_coordinates_match(self):
        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        for scale, offset in ((1.0, 1.0e6), (1.0e-6, 0.0), (1.0e3, -4.0e7)):
            with self.subTest(scale=scale, offset=offset):
                self._assert_matches_full_scan(fit * scale + offset,
                                               contour * scale + offset)
                self._assert_matches_full_scan(contour[:-1] * scale + offset,
                                               fit * scale + offset)

    def test_budget_and_long_segment_limits_fall_back_exactly(self):
        from geometry_error_optimizer import (
            _bvh_nearest_squared, _grid_nearest_squared,
            _prepare_polyline_segments)

        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        prepared = _prepare_polyline_segments(contour, leaf_size=64)
        expected = _bvh_nearest_squared(fit, prepared)
        self.assertTrue(_same_bits(
            np.sqrt(expected), _reference_nearest_distances(fit, contour)))
        traversed = []

        def traverse(indices):
            traversed.append(len(indices))
            return _bvh_nearest_squared(fit[indices], prepared)

        for options in ({"pair_budget": 500}, {"pair_budget": 20000},
                        {"max_long_segments": 0, "max_cells_per_segment": 1},
                        {"point_chunk": 7}, {"passes": 0}):
            with self.subTest(**options):
                traversed.clear()
                actual = _grid_nearest_squared(fit, contour, traverse, **options)
                self.assertTrue(_same_bits(actual, expected))
        # Without passes every point is traversed, 4096 indices at a time.
        self.assertEqual(traversed, [4096, len(fit) - 4096])

    def test_non_finite_inputs_keep_the_traversal_results(self):
        # The traversal (not the frozen scan) defines non-finite behaviour:
        # a NaN query point is pruned everywhere and reports inf.
        from geometry_error_optimizer import (
            _bvh_nearest_squared, _prepare_polyline_segments)

        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        points = fit.copy()
        points[17] = (np.nan, 4.0)
        points[18] = (np.inf, 4.0)
        polyline = contour.copy()
        polyline[5] = (np.inf, 2.0)
        for query, line in ((points, contour), (fit, polyline)):
            # The NaN arithmetic is the point of this test; keep its output quiet.
            with self.subTest(non_finite_points=query is points), \
                    np.errstate(invalid="ignore", over="ignore"):
                prepared = _prepare_polyline_segments(line, leaf_size=64)
                expected = np.concatenate([
                    np.sqrt(_bvh_nearest_squared(query[start:start + 512], prepared))
                    for start in range(0, len(query), 512)])
                self.assertTrue(_same_bits(_nearest_distances(query, line), expected))

    # The leaf projects p = (1.1, 0) onto s* = (-1000, 0) -> (0.1, 0) at
    # fl(-1000 + fl(0.1 + 1000)), about 2.3e-14 beyond 0.1, so its value d*
    # lies below the start/end box bound (1.1 - 0.1)**2 = 1.  The decoy
    # (1.6, h) -> (0.6, h) has value h*h between the two.  With leaf_size=64
    # the BVH puts s* and the decoy in different leaves and, for a block of
    # p alone, visits the decoy's leaf first, so the original boxes prune s*.
    _OVERSHOOT_POINT = np.array([[1.1, 0.0]])
    _DECOY_HEIGHT = 1.0 - 1.5e-14

    @staticmethod
    def _overshoot_polyline(*, tiny):
        step, rise = (0.01, 0.005) if tiny else (0.15, 1.0)
        height = GridNearestDistanceTests._DECOY_HEIGHT
        far_left = [(-1000.0 + step * k, 15.0 + rise * (k % 2))
                    for k in range(62)]
        far_right = [(100.0 + step * (k + 1), 15.0 + rise * (k % 2))
                     for k in range(58)]
        return np.asarray(
            far_left
            + [(-1000.0, 0.0), (0.1, 0.0), (0.1, -5.0), (50.0, -5.0),
               (50.0, 3.0), (1.6, height), (0.6, height), (0.6, 3.0),
               (100.0, 10.0)]
            + far_right, dtype=np.float64)

    def test_overshooting_projection_is_not_pruned_on_either_path(self):
        import geometry_error_optimizer as module

        point = self._OVERSHOOT_POINT
        for tiny in (False, True):
            polyline = self._overshoot_polyline(tiny=tiny)
            decoy_point = polyline[10:11]   # a vertex of the far-left zigzag
            expected = _reference_nearest_distances(point, polyline)
            with self.subTest(tiny_zigzag=tiny):
                # The original boxes prune the minimiser for this block ...
                original = _frozen_original_prepare(polyline, leaf_size=64)
                self.assertFalse(_same_bits(
                    np.sqrt(module._bvh_nearest_squared(point, original)),
                    expected))
                # ... the projection boxes keep it, whatever the block.
                prepared = module._prepare_polyline_segments(
                    polyline, leaf_size=64)
                for block in (point, np.vstack((decoy_point, point)),
                              np.vstack((point, decoy_point, point))):
                    self.assertTrue(_same_bits(
                        np.sqrt(module._bvh_nearest_squared(block, prepared)),
                        _reference_nearest_distances(block, polyline)))
                # Direct scan (one point) and traversal-only path (20
                # copies: 2560 pairs is below the grid's size).
                copies = np.repeat(point, 20, axis=0)
                for point_chunk in (1, 512):
                    self.assertTrue(_same_bits(_nearest_distances(
                        point, polyline, point_chunk=point_chunk), expected))
                    with mock.patch.object(
                            module, "_bvh_nearest_squared",
                            wraps=module._bvh_nearest_squared) as traversal:
                        self.assertTrue(_same_bits(
                            _nearest_distances(copies, polyline,
                                               point_chunk=point_chunk),
                            np.repeat(expected, 20)))
                    self.assertTrue(traversal.called)
                # Grid path: the wide zigzag lets the grid certify p through
                # the long segment s*; the tiny one leaves p to the traversal.
                points = np.vstack((np.repeat(decoy_point, 150, axis=0),
                                    np.repeat(point, 150, axis=0)))
                with mock.patch.object(
                        module, "_bvh_nearest_squared",
                        wraps=module._bvh_nearest_squared) as traversal:
                    actual = _nearest_distances(points, polyline)
                self.assertTrue(_same_bits(
                    actual, _reference_nearest_distances(points, polyline)))
                traversed_p = sum(
                    int(np.count_nonzero(np.all(call.args[0] == point, axis=1)))
                    for call in traversal.call_args_list)
                self.assertEqual(traversed_p, 150 if tiny else 0)

    def test_non_finite_and_overflow_range_inputs_keep_the_original_boxes(self):
        import geometry_error_optimizer as module

        point = self._OVERSHOOT_POINT
        polyline = self._overshoot_polyline(tiny=False)
        cases = {
            "nan_point": (np.vstack((point, [[np.nan, 0.0]])), polyline),
            "inf_point": (np.vstack((point, [[0.0, -np.inf]])), polyline),
            "huge_point": (np.vstack((point, [[0.0, 1.0e200]])), polyline),
            "inf_vertex": (point, np.vstack((polyline, [[np.inf, 15.0]]))),
            "nan_vertex": (point, np.vstack((polyline, [[np.nan, 15.0]]))),
        }
        for name, (points, line) in cases.items():
            for point_chunk in (1, 512):
                # The NaN and overflow arithmetic is expected; keep it quiet.
                with self.subTest(name, point_chunk=point_chunk), \
                        np.errstate(invalid="ignore", over="ignore"):
                    original = _frozen_original_prepare(line, leaf_size=64)
                    expected = np.concatenate([
                        np.sqrt(module._bvh_nearest_squared(
                            points[start:start + point_chunk], original))
                        for start in range(0, len(points), point_chunk)])
                    actual = _nearest_distances(
                        points, line, point_chunk=point_chunk)
                    self.assertTrue(_same_bits(actual, expected))
                    if name != "nan_vertex":
                        # The original boxes still prune s* here, so the
                        # projection boxes cannot have been used.
                        self.assertFalse(_same_bits(
                            actual[:1], _reference_nearest_distances(
                                point, polyline)))

    def test_long_segment_minima_are_evaluated_once_across_passes(self):
        import geometry_error_optimizer as module

        # A square-wave staircase of 0.5-long segments (cell 1.0), then two
        # long segments: (100, 0) -> (0, 30) and (0, 30) -> (100, 40).
        wave = []
        for x in np.arange(0.0, 100.0):
            wave += [(x, 0.0), (x + 0.5, 0.0), (x + 0.5, 0.5), (x + 1.0, 0.5)]
        polyline = np.asarray(wave + [(100.0, 0.0), (0.0, 30.0), (100.0, 40.0)])
        long_ids = (len(polyline) - 3, len(polyline) - 2)
        # 197 points on the staircase certify in pass 0; 30 points 2.5 below
        # the first long segment need the 4.0 cells of pass 1.  Every point's
        # block touches the long segments' cell boxes in both passes, and no
        # cell holds more than three points (none is dense).
        along = np.linspace(1.0, 99.0, 197)
        stairs = np.column_stack((along, 0.25 + 0.15 * np.sin(along)))
        t = np.linspace(0.2, 0.8, 30)
        normal = np.array([-30.0, -100.0]) / math.hypot(30.0, 100.0)
        below = np.column_stack((100.0 - 100.0 * t, 30.0 * t)) + 2.5 * normal
        points = np.vstack((stairs, below))
        starts = polyline[:-1]
        delta = polyline[1:] - starts
        original_pairs = module._pair_squared_distances
        original_query = module._grid_query
        long_pairs = []
        query_cells = []

        def counting_pairs(pair_points, pair_starts, pair_delta, denominator):
            shape = np.broadcast_shapes(np.shape(pair_points)[:-1],
                                        np.shape(pair_starts)[:-1])
            flat_starts = np.broadcast_to(pair_starts, shape + (2,)).reshape(-1, 2)
            flat_delta = np.broadcast_to(pair_delta, shape + (2,)).reshape(-1, 2)
            for index in long_ids:
                long_pairs.append(int(np.count_nonzero(
                    np.all(flat_starts == starts[index], axis=1)
                    & np.all(flat_delta == delta[index], axis=1))))
            return original_pairs(pair_points, pair_starts, pair_delta,
                                  denominator)

        def recording_query(block, *args, **kwargs):
            query_cells.append(float(args[2]))
            return original_query(block, *args, **kwargs)

        with mock.patch.object(module, "_pair_squared_distances",
                               counting_pairs), \
                mock.patch.object(module, "_grid_query", recording_query):
            actual = _nearest_distances(points, polyline)
        self.assertTrue(_same_bits(
            actual, _reference_nearest_distances(points, polyline)))
        self.assertGreaterEqual(len(set(query_cells)), 2)
        # One evaluation per point and long segment, not one per pass.
        self.assertEqual(sum(long_pairs), len(long_ids) * len(points))

    @staticmethod
    def _crowded_strip(segment_count):
        # segment_count tiny segments along 200 unit cells, all in one cell
        # row, registered on a unit grid.
        from geometry_error_optimizer import _grid_registration

        x = np.linspace(0.0, 200.0, segment_count + 1)
        polyline = np.column_stack((x, 0.5 + 0.3 * np.sin(37.0 * x)))
        starts = polyline[:-1]
        delta = polyline[1:] - starts
        denominator = np.sum(delta * delta, axis=1)
        cell, stride = 1.0, 300
        origin = np.array([-2.0, -2.0])
        registration = _grid_registration(
            starts, polyline[1:], cell, origin, 1.0e-10, stride,
            max_cells_per_segment=64, max_long_segments=64,
            pair_budget=10 ** 7)
        return (polyline, (starts, delta, denominator),
                (registration, cell, origin, stride))

    @staticmethod
    def _own_cell_registrations(points, grid):
        # Registrations in the points' own cells alone: a lower bound on the
        # candidates their blocks hold.
        registration, cell, origin, stride = grid
        cells = np.floor((points - origin) / cell).astype(np.int64)
        point_keys = np.unique(cells[:, 0] * stride + cells[:, 1])
        return int(np.count_nonzero(np.isin(registration[0], point_keys)))

    @staticmethod
    def _traced_peak(function, *args, **kwargs):
        import tracemalloc

        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            result = function(*args, **kwargs)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return result, peak

    def test_grid_query_rejects_an_over_budget_block_before_allocating(self):
        from geometry_error_optimizer import _grid_query

        # 120000 tiny segments over 200 unit cells, about 600 per cell.  One
        # point per cell: no cell is dense, and each block lists about 1800
        # candidates (under the 4096 cap), while the pair budget is 1000.
        polyline, segments, grid = self._crowded_strip(120000)
        points = np.column_stack((np.arange(0.5, 200.0), np.full(200, 0.5)))
        own_cell_candidates = self._own_cell_registrations(points, grid)
        self.assertGreater(own_cell_candidates, 100 * len(points))
        result, peak = self._traced_peak(
            _grid_query, points, segments, *grid, 1000)
        self.assertIsNone(result)
        # Even a boolean array of the candidate total would need more.
        self.assertLess(peak, own_cell_candidates)
        # Within the default budget such blocks are evaluated, exactly.
        self._assert_matches_full_scan(points[::4], polyline)

    def test_dense_cells_beyond_the_dedupe_range_are_decided_by_counts(self):
        from geometry_error_optimizer import _grid_query

        # 300000 tiny segments over 200 unit cells: about 4500 entries per
        # block.  Five points per cell make every cell dense.  A segment
        # fills at most the 9 cells of a block, so a block of more than
        # 9 * 32 entries holds more than 32 distinct candidates for certain:
        # it is left to the traversal without any candidate list or
        # deduplication, whatever the budget.
        polyline, segments, grid = self._crowded_strip(300000)
        points = np.column_stack((np.linspace(0.1, 199.9, 1000),
                                  np.full(1000, 0.5)))
        own_cell_candidates = self._own_cell_registrations(points, grid)
        self.assertGreater(own_cell_candidates, 100 * len(points))
        (values, certified, dense), peak = self._traced_peak(
            _grid_query, points, segments, *grid, 10 ** 7)
        self.assertTrue(dense.all())
        self.assertFalse(certified.any())
        self.assertTrue(np.all(np.isinf(values)))
        self.assertLess(peak, own_cell_candidates)
        # End to end on part of the strip (the crowded-boxes test below
        # meets such cells on the default path as well).
        self._assert_matches_full_scan(points[:40], polyline)

    @staticmethod
    def _crowded_boxes(n_medium=1250, span=7.0, region=22.0):
        # Just over half of the segments are 0.5 long (a far comb, so the
        # first cells are 1.0 wide); the others are diagonals whose boxes
        # span about 8 x 8 cells and overlap about 100-fold.
        comb_x = 0.123 + 0.5 * np.arange(n_medium + 3)
        comb = np.column_stack((comb_x, np.full(len(comb_x), 4000.377)))
        count = n_medium // 2 + 2
        side = int(np.ceil(np.sqrt(count)))
        pitch = region / side
        reach = min(span, 6.95 - pitch)
        tiles = []
        for row in range(side):
            cols = range(side) if row % 2 == 0 else range(side - 1, -1, -1)
            for col in cols:
                ax, ay = 0.13 + col * pitch, 0.29 + row * pitch
                tiles += [(ax, ay), (ax + reach, ay + reach)]
        return np.vstack((comb, np.asarray(tiles[:n_medium + 1])))

    def test_dense_points_in_crowded_boxes_stay_within_the_traversal_memory(self):
        from geometry_error_optimizer import _bvh_nearest_squared

        # A dense raster (about five points per unit cell) inside the
        # crowded boxes: every block holds hundreds of candidates, so the
        # grid can certify nothing and everything is traversed.  The grid's
        # own arrays are bounded by its entry allowance and released before
        # the traversal, so the peak stays close to that of the original
        # loop (start/end boxes, 512-point blocks).
        polyline = self._crowded_boxes()
        steps = np.arange(4.2, 24.8, 0.45)
        points = np.vstack([
            np.column_stack((steps if row % 2 == 0 else steps[::-1],
                             np.full(len(steps), y)))
            for row, y in enumerate(steps)])

        def original_loop():
            prepared = _frozen_original_prepare(polyline, leaf_size=64)
            return np.concatenate([
                _bvh_nearest_squared(points[start:start + 512], prepared)
                for start in range(0, len(points), 512)])

        expected = _reference_nearest_distances(points, polyline)
        original_loop()                                  # warm up
        _nearest_distances(points, polyline)
        _, original_peak = self._traced_peak(original_loop)
        actual, peak = self._traced_peak(_nearest_distances, points, polyline)
        self.assertTrue(_same_bits(actual, expected))
        self.assertLess(peak, 2.0 * original_peak)

    def test_up_to_sixteen_points_are_scanned_without_tree_or_grid(self):
        import geometry_error_optimizer as module

        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        rng = np.random.default_rng(20261206)
        scattered = rng.uniform(-3000.0, 3000.0, size=(16, 2))
        for points in (fit[:1], fit[::400], scattered,
                       np.vstack((fit[:8], scattered[:8]))):
            for polyline in (contour, fit):
                with self.subTest(points=len(points),
                                  segments=len(polyline) - 1), \
                        mock.patch.object(
                            module, "_prepare_polyline_segments",
                            wraps=module._prepare_polyline_segments) as prepare, \
                        mock.patch.object(
                            module, "_grid_nearest_squared",
                            wraps=module._grid_nearest_squared) as grid:
                    actual = _nearest_distances(points, polyline)
                    self.assertTrue(_same_bits(
                        actual, _reference_nearest_distances(points, polyline)))
                    prepare.assert_not_called()
                    grid.assert_not_called()

    def test_points_beyond_every_certificate_radius_skip_the_grid(self):
        import geometry_error_optimizer as module

        fit = self._dense_fit(count=6000)
        # Points 0.3 apart, thousands of cells away from the polyline's box:
        # no pass can certify them, so no registration is built.  Seventeen
        # of them alone, and 300 of them beside 20 points the grid could
        # certify, whose registration would not pay: the traversal's tree
        # is needed anyway.
        far = np.column_stack((3000.0 + 0.3 * np.arange(300),
                               np.full(300, 3000.0)))
        near = fit[::300][:20] + 0.01
        for points in (far[:17], np.vstack((near, far))):
            with self.subTest(points=len(points)), \
                    mock.patch.object(
                        module, "_prepare_polyline_segments",
                        wraps=module._prepare_polyline_segments) as prepare, \
                    mock.patch.object(
                        module, "_grid_registration",
                        wraps=module._grid_registration) as registration:
                actual = _nearest_distances(points, fit)
                self.assertTrue(_same_bits(
                    actual, _reference_nearest_distances(points, fit)))
                registration.assert_not_called()
                self.assertEqual(prepare.call_count, 1)

    def test_polyline_beyond_the_pair_budget_skips_the_grid_before_cell_arrays(self):
        import geometry_error_optimizer as module

        theta = np.linspace(0.0, 2.0 * np.pi, 20001)
        polyline = np.column_stack((300.0 + 1000.0 * np.cos(theta),
                                    260.0 + 1000.0 * np.sin(theta)))
        points = polyline[:-1:50] + 0.05
        prepared = module._prepare_polyline_segments(polyline, leaf_size=64)
        exact = module._bvh_nearest_squared(points, prepared)
        self.assertTrue(_same_bits(
            np.sqrt(exact), _reference_nearest_distances(points, polyline)))
        traversed = []

        def traverse(indices):
            traversed.append(len(indices))
            return exact[indices]

        # 20000 short segments cannot fit a budget of 10000 entries: the
        # grid gives up before computing anything per segment.
        with mock.patch.object(module, "_grid_registration",
                               wraps=module._grid_registration) as registration:
            actual, peak = self._traced_peak(
                module._grid_nearest_squared, points, polyline, traverse,
                pair_budget=10000)
        registration.assert_not_called()
        self.assertEqual(traversed, [len(points)])
        self.assertTrue(_same_bits(actual, exact))
        # Not even one float per segment was allocated.
        self.assertLess(peak, 8 * (len(polyline) - 1))

    def test_registrations_share_one_allowance_across_passes(self):
        import geometry_error_optimizer as module

        # 200 points 0.2 above the comb of _crowded_boxes (a smaller one).
        # The first pass would register every diagonal in about 64 cells,
        # far beyond 8 entries per point plus 4 per segment, so it is
        # refused before any entry exists; the second pass's 4-unit cells
        # fit and certify every point.
        polyline = self._crowded_boxes(n_medium=600, span=7.0, region=14.0)
        points = np.column_stack((0.123 + 0.5 * np.arange(200) + 0.25,
                                  np.full(200, 4000.577)))
        segment_count = len(polyline) - 1
        allowance = 8 * len(points) + 4 * segment_count
        budgets, sizes = [], []
        original = module._grid_registration

        def recording(*args, **kwargs):
            budgets.append(kwargs["pair_budget"])
            result = original(*args, **kwargs)
            sizes.append(None if result is None else len(result[0]))
            return result

        with mock.patch.object(module, "_grid_registration", recording), \
                mock.patch.object(
                    module, "_prepare_polyline_segments",
                    wraps=module._prepare_polyline_segments) as prepare:
            actual = _nearest_distances(points, polyline)
        self.assertTrue(_same_bits(
            actual, _reference_nearest_distances(points, polyline)))
        self.assertIsNone(sizes[0])
        self.assertGreaterEqual(len(sizes), 2)
        self.assertLessEqual(max(budgets), allowance)
        self.assertLessEqual(sum(size or 0 for size in sizes), allowance)
        prepare.assert_not_called()

    def test_a_few_points_left_open_are_scanned_directly(self):
        import geometry_error_optimizer as module

        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        # Five points about ten units inside the disc: beyond the first
        # pass's certificates, within reach of later ones.  Every other
        # point certifies in the first pass; five open points cost less as
        # a direct scan than another registration or the tree.
        angles = 1.1 * np.arange(5)
        inside = np.column_stack((300.0 + 100.0 * np.cos(angles),
                                  260.0 + 100.0 * np.sin(angles)))
        points = np.vstack((fit, inside))
        with mock.patch.object(
                module, "_grid_registration",
                wraps=module._grid_registration) as registration, \
                mock.patch.object(
                    module, "_direct_nearest_squared",
                    wraps=module._direct_nearest_squared) as direct, \
                mock.patch.object(
                    module, "_prepare_polyline_segments",
                    wraps=module._prepare_polyline_segments) as prepare:
            actual = _nearest_distances(points, contour)
        self.assertTrue(_same_bits(
            actual, _reference_nearest_distances(points, contour)))
        self.assertEqual(registration.call_count, 1)
        self.assertEqual([len(call.args[0]) for call in direct.call_args_list],
                         [len(inside)])
        prepare.assert_not_called()

    def test_uncertified_points_reach_the_traversal_in_full_pieces(self):
        import geometry_error_optimizer as module

        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        # Every third point is moved beyond every certificate radius, so the
        # uncertified indices are scattered over the whole range.
        points = fit.copy()
        points[::3] *= 3.0
        expected = _reference_nearest_distances(points, contour)
        prepared = module._prepare_polyline_segments(contour, leaf_size=64)
        pieces = []

        def traverse(indices):
            pieces.append(np.array(indices))
            return module._bvh_nearest_squared(points[indices], prepared)

        best = module._grid_nearest_squared(points, contour, traverse,
                                            traverse_chunk=512)
        self.assertTrue(_same_bits(np.sqrt(best), expected))
        # Full pieces but the last, in index order, every far point once.
        self.assertTrue(all(len(piece) == 512 for piece in pieces[:-1]))
        self.assertLessEqual(len(pieces[-1]), 512)
        handed = np.concatenate(pieces)
        self.assertTrue(np.all(np.diff(handed) > 0))
        self.assertTrue(np.all(np.isin(np.arange(0, len(points), 3), handed)))
        # Through _nearest_distances the pieces are whole point_chunk
        # blocks, so every traversal block but the last is full.
        with mock.patch.object(module, "_bvh_nearest_squared",
                               wraps=module._bvh_nearest_squared) as traversal:
            actual = _nearest_distances(points, contour, point_chunk=300)
        self.assertTrue(_same_bits(actual, expected))
        blocks = [len(call.args[0]) for call in traversal.call_args_list]
        self.assertEqual(sum(blocks), len(handed))
        self.assertTrue(all(size == 300 for size in blocks[:-1]))

    def test_numpy_integer_point_chunk_keeps_the_original_loop(self):
        import geometry_error_optimizer as module

        theta = np.linspace(0.0, 2.0 * np.pi, 2001)
        polyline = np.column_stack((300.0 + 100.0 * np.cos(theta),
                                    260.0 + 100.0 * np.sin(theta)))
        points = polyline[:-1].copy()
        expected = _reference_nearest_distances(points, polyline)
        for point_chunk in (np.int64(512), np.int32(7), np.uint16(300)):
            with self.subTest(point_chunk=repr(point_chunk)), \
                    mock.patch.object(module, "_grid_nearest_squared") as grid:
                actual = _nearest_distances(points, polyline,
                                            point_chunk=point_chunk)
                grid.assert_not_called()
                self.assertTrue(_same_bits(actual, expected))
        # The loop's slicing arithmetic is the original's: np.uint8 wraps at
        # 256 and then cannot hold the next start, as before, even though
        # the grid could certify every point.
        with np.errstate(over="ignore"), self.assertRaises(OverflowError):
            _nearest_distances(points, polyline, point_chunk=np.uint8(3))

    def test_float_point_chunk_fails_even_when_the_grid_certifies_everything(self):
        from geometry_error_optimizer import _grid_nearest_squared

        theta = np.linspace(0.0, 2.0 * np.pi, 2001)
        polyline = np.column_stack((300.0 + 100.0 * np.cos(theta),
                                    260.0 + 100.0 * np.sin(theta)))
        points = polyline[:-1].copy()
        traversed = []

        def traverse(indices):
            traversed.append(len(indices))
            return np.full(len(indices), np.nan)

        certified = _grid_nearest_squared(points, polyline, traverse)
        self.assertEqual(traversed, [])
        self.assertTrue(_same_bits(
            np.sqrt(certified), _reference_nearest_distances(points, polyline)))
        for point_chunk in (512.0, np.float64(512.0)):
            with self.subTest(point_chunk=point_chunk):
                with self.assertRaises(TypeError):
                    _nearest_distances(points, polyline, point_chunk=point_chunk)

    def test_segment_chunk_is_converted_twice_on_every_path(self):
        # The original converts segment_chunk twice, to validate it and for
        # its tree, before any distance work, so a value that warns on
        # conversion (a one-element array, say) warned twice.  The direct
        # scan and the grid build no tree; both conversions still happen.
        class Chunk:
            conversions = 0

            def __int__(self):
                self.conversions += 1
                return 64

        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        cases = {
            "direct scan": (fit[:5], contour),
            "original loop": (contour[:40], contour[:30]),
            "grid": (fit, contour),
            "grid and traversal": (np.vstack((fit, 3.0 * fit[:300])), contour),
        }
        for name, (points, polyline) in cases.items():
            with self.subTest(path=name):
                chunk = Chunk()
                actual = _nearest_distances(points, polyline,
                                            segment_chunk=chunk)
                self.assertEqual(chunk.conversions, 2)
                self.assertTrue(_same_bits(
                    actual, _reference_nearest_distances(points, polyline)))

    def test_median_helper_matches_numpy_median(self):
        # The cell size, and with it every gate decided from cell counts,
        # depends on these medians.
        from geometry_error_optimizer import _median

        rng = np.random.default_rng(7)
        for size in (1, 2, 3, 10, 11, 1000, 1001):
            values = rng.random(size) * 10.0
            with self.subTest(size=size):
                self.assertEqual(_median(values), float(np.median(values)))

    @staticmethod
    def _tree_polylines():
        rng = np.random.default_rng(20261206)
        theta = np.linspace(0.0, 2.0 * np.pi, 40001)
        yield "walk", np.cumsum(rng.normal(size=(3001, 2)), axis=0)
        yield "repeated vertices", np.repeat(
            np.cumsum(rng.normal(size=(801, 2)), axis=0), 3, axis=0)
        yield "integer grid", np.round(rng.uniform(0.0, 30.0, size=(2001, 2)))
        yield "subnormal", rng.integers(-50, 50, size=(1001, 2)) * 5.0e-324
        yield "large", rng.uniform(-1.0e150, 1.0e150, size=(1001, 2))
        yield "signed zeros", np.where(rng.random((801, 2)) < 0.5, -0.0, 0.0)
        # Over 32768 segments: the top nodes take centres one axis at a time.
        yield "ring", 500.0 * np.column_stack((np.cos(theta), np.sin(theta)))

    @staticmethod
    def _traced_sizes(function, *args, **kwargs):
        import tracemalloc

        tracemalloc.start()
        try:
            result = function(*args, **kwargs)
            kept, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return result, kept, peak

    def test_in_place_tree_matches_the_recursive_build(self):
        import geometry_error_optimizer as module

        # Ties, repeats, zero-length segments, subnormal and huge values:
        # the in-place build (the fast path's) and the recursive one give
        # the frozen original's tree over projection boxes, node for node.
        for name, polyline in self._tree_polylines():
            low, high, centres = _frozen_projection_boxes(polyline)
            indices = np.arange(len(polyline) - 1, dtype=np.intp)
            for leaf_size in (1, 3, 64):
                if leaf_size < 64 and len(polyline) > 5000:
                    continue
                with self.subTest(polyline=name, leaf_size=leaf_size):
                    frozen = _tree_rows(_frozen_original_build(
                        low, high, centres, indices, leaf_size))
                    recursive = module._prepare_polyline_segments(
                        polyline, leaf_size=leaf_size)
                    lean = module._prepare_polyline_segments(
                        polyline, leaf_size=leaf_size, lean=True)
                    self.assertEqual(_tree_rows(recursive[3]), frozen)
                    self.assertEqual(_tree_rows(lean[3]), frozen)
                    for one, other in zip(recursive[:3], lean[:3]):
                        self.assertEqual((one.dtype, one.shape, one.tobytes()),
                                         (other.dtype, other.shape,
                                          other.tobytes()))

    def test_tree_builds_release_their_temporaries(self):
        import tracemalloc

        import geometry_error_optimizer as module

        theta = np.linspace(0.0, 2.0 * np.pi, 100001)
        polyline = 5000.0 * np.column_stack((np.cos(theta), np.sin(theta)))
        segment_count = len(polyline) - 1
        # In place, the build needs little more than the finished tree
        # (the recursive build needs over twice as much).
        lean, kept, peak = self._traced_sizes(
            module._prepare_polyline_segments, polyline, leaf_size=64,
            lean=True)
        self.assertLess(peak, 1.25 * kept)
        # The recursive build starts once the projection boxes are widened
        # in place: delta, denominator, both boxes, the centres and the
        # indices (80 bytes per segment), not the reached ends as well.
        entry = []
        original = module._build_segment_bvh

        def recording(*args):
            if not entry:
                entry.append(tracemalloc.get_traced_memory()[0])
            return original(*args)

        with mock.patch.object(module, "_build_segment_bvh", recording):
            recursive, _, _ = self._traced_sizes(
                module._prepare_polyline_segments, polyline, leaf_size=64)
        self.assertLess(entry[0], 84 * segment_count)
        self.assertEqual(_tree_rows(recursive[3]), _tree_rows(lean[3]))

    @staticmethod
    def _registration_polyline():
        # Short wiggles (cell 0.5) and three long segments (the last wiggle
        # vertex to (60, 0), on to (0, 0), and on to (30, 60)).
        x = np.linspace(0.0, 60.0, 1500)
        wiggle = np.column_stack((x, 30.0 + 2.0 * np.sin(0.7 * x)))
        return np.vstack((wiggle, [[60.0, 0.0], [0.0, 0.0], [30.0, 60.0]]))

    def _assert_same_registration(self, actual, expected):
        self.assertEqual(actual is None, expected is None)
        if expected is None:
            return
        key, segment, long_index, long_low, long_high = actual
        self.assertEqual(key.dtype, np.int64)
        self.assertEqual(segment.dtype, np.int32)
        self.assertTrue(np.array_equal(key, expected[0]))
        self.assertTrue(np.array_equal(segment, expected[1]))
        self.assertTrue(np.array_equal(long_index, expected[2]))
        self.assertTrue(np.array_equal(long_low, expected[3]))
        self.assertTrue(np.array_equal(long_high, expected[4]))
        self.assertEqual((long_low.dtype, long_high.dtype),
                         (np.dtype(np.int64), np.dtype(np.int64)))

    def test_registration_matches_a_direct_listing(self):
        from geometry_error_optimizer import _grid_registration

        polyline = self._registration_polyline()
        starts, ends = polyline[:-1], polyline[1:]
        cell, margin = 0.5, 1.0e-9
        options = {"max_cells_per_segment": 64, "max_long_segments": 64,
                   "pair_budget": 10 ** 6}
        origin = polyline.min(axis=0) - 2.0 * cell
        stride = int(math.floor((polyline.max(axis=0)[1] - origin[1]) / cell)) + 8
        expected = _direct_registration(starts, ends, cell, origin, margin,
                                        stride, **options)
        self.assertEqual(len(expected[2]), 3)
        # Packed keys, slices down to a few segments and entries, and keys
        # below zero (the unpacked path) list the same registration.
        for name, (base, slices) in {
                "packed": (origin, {}),
                "small slices": (origin, {"segment_slice": 7,
                                          "entry_slice": 5}),
                "negative keys": (origin + 40.0, {}),
        }.items():
            with self.subTest(case=name):
                self._assert_same_registration(
                    _grid_registration(starts, ends, cell, base, margin,
                                       stride, **options, **slices),
                    _direct_registration(starts, ends, cell, base, margin,
                                         stride, **options))
        # A later pass keeps the first pass's long set with 4x larger cells.
        with self.subTest(case="later pass"):
            self._assert_same_registration(
                _grid_registration(starts, ends, 4.0 * cell, origin, margin,
                                   stride, long_index=expected[2],
                                   **options),
                _direct_registration(starts, ends, 4.0 * cell, origin, margin,
                                     stride, long_index=expected[2],
                                     **options))
        # One entry over the budget, one long segment over the limit.
        for name, change in (("budget", {"pair_budget": len(expected[0]) - 1}),
                             ("long limit", {"max_long_segments": 2})):
            with self.subTest(case=name):
                limited = dict(options, **change)
                self.assertIsNone(_grid_registration(
                    starts, ends, cell, origin, margin, stride, **limited))
                self.assertIsNone(_direct_registration(
                    starts, ends, cell, origin, margin, stride, **limited))
        with self.subTest(case="exact budget"):
            limited = dict(options, pair_budget=len(expected[0]))
            self._assert_same_registration(
                _grid_registration(starts, ends, cell, origin, margin,
                                   stride, **limited, entry_slice=64),
                expected)

    def test_certified_points_keep_no_array_beside_the_output(self):
        import geometry_error_optimizer as module

        # 1.5 million points 0.3 outside a ring of 2000 segments: the first
        # pass certifies all of them, and the call holds its output plus
        # one chunk's query arrays, no array per point beside the output.
        theta = np.linspace(0.0, 2.0 * np.pi, 2001)
        polyline = np.column_stack((300.0 + 1000.0 * np.cos(theta),
                                    260.0 + 1000.0 * np.sin(theta)))
        t = np.linspace(0.0, 2.0 * np.pi, 1500000, endpoint=False)
        points = np.column_stack((300.0 + 1000.3 * np.cos(t),
                                  260.0 + 1000.3 * np.sin(t)))
        _nearest_distances(points[:5000], polyline)      # first-call costs
        with mock.patch.object(module, "_prepare_polyline_segments") as prepare:
            actual, peak = self._traced_peak(_nearest_distances, points,
                                             polyline)
        prepare.assert_not_called()
        self.assertLess(peak, 8 * len(points) + 2.5 * 2 ** 20)
        sample = slice(None, None, 997)
        self.assertTrue(_same_bits(actual[sample], _reference_nearest_distances(
            points[sample], polyline)))

    def test_traversal_after_certificates_stays_within_the_original_memory(self):
        import geometry_error_optimizer as module

        # 400000 points certified next to a ring of 100000 segments, and 17
        # far points that need the traversal's tree while the certified
        # values are held.  The original loop holds its tree, its output and
        # one block's temporaries (about 2 MiB); here the certified values
        # take the output's place and the tree is built in place.
        theta = np.linspace(0.0, 2.0 * np.pi, 100001)
        polyline = np.column_stack((300.0 + 1000.0 * np.cos(theta),
                                    260.0 + 1000.0 * np.sin(theta)))
        t = np.linspace(0.0, 2.0 * np.pi, 400000, endpoint=False)
        near = np.column_stack((300.0 + 1000.02 * np.cos(t),
                                260.0 + 1000.02 * np.sin(t)))
        far = np.column_stack((np.full(17, 9000.0), np.arange(17.0)))
        points = np.vstack((near, far))
        _, tree_size, _ = self._traced_sizes(
            module._prepare_polyline_segments, polyline, leaf_size=64,
            lean=True)
        _nearest_distances(points[:5000], polyline)      # first-call costs
        traversed = []
        original = module._bvh_nearest_squared

        def counting(block, prepared):
            traversed.append(len(block))
            return original(block, prepared)

        with mock.patch.object(module, "_bvh_nearest_squared", counting):
            actual, peak = self._traced_peak(_nearest_distances, points,
                                             polyline)
        self.assertGreaterEqual(sum(traversed), len(far))
        self.assertLess(sum(traversed), 0.01 * len(points))
        self.assertLess(peak, 8 * len(points) + tree_size + 3 * 2 ** 20)
        sample = np.r_[0:len(near):1999, len(near):len(points)]
        self.assertTrue(_same_bits(actual[sample], _reference_nearest_distances(
            points[sample], polyline)))

    def test_points_no_pass_certifies_are_traversed_without_their_grid_values(self):
        import geometry_error_optimizer as module

        # Reachable points that no pass certifies: the grid's values are
        # dropped and the traversal runs as the original loop does (tree
        # first, then the output).  A dense cluster six first-pass cells
        # outside a ring is decided in the first pass; a spread lattice
        # beside a straight line (16 interleaved unit lattices, one point per
        # cell in any chunk, 2.5 to 15 cells away) is left uncertified by
        # the first pass and dropped by the second.
        theta = np.linspace(0.0, 2.0 * np.pi, 2001)
        ring = 1000.0 * np.column_stack((np.cos(theta), np.sin(theta)))
        cell = 2.0 * float(np.median(np.hypot(*np.diff(ring, axis=0).T)))
        cluster = np.column_stack((np.full(300000, 1000.0 + 6.0 * cell),
                                   np.linspace(0.0, 0.25 * cell, 300000)))
        x = 0.5 * np.arange(4001)
        line = np.column_stack((x, np.zeros_like(x)))
        unit = np.stack(np.meshgrid(np.arange(0.0, 2000.0), np.arange(2.5, 14.5),
                                    indexing="ij"), axis=-1).reshape(-1, 2)
        lattice = np.vstack([unit + (0.25 * i, 0.25 * j)
                             for i in range(4) for j in range(4)])
        for name, points, polyline in (("dense cluster", cluster, ring),
                                       ("spread lattice", lattice, line)):
            with self.subTest(case=name):
                _, tree_size, _ = self._traced_sizes(
                    module._prepare_polyline_segments, polyline, leaf_size=64,
                    lean=True)
                _nearest_distances(points[:5000], polyline)  # first-call costs
                traversed = []
                original = module._bvh_nearest_squared

                def counting(block, prepared):
                    traversed.append(len(block))
                    return original(block, prepared)

                with mock.patch.object(module, "_bvh_nearest_squared",
                                       counting), \
                        mock.patch.object(
                            module, "_grid_registration",
                            wraps=module._grid_registration) as registration:
                    actual, peak = self._traced_peak(_nearest_distances,
                                                     points, polyline)
                self.assertGreaterEqual(registration.call_count, 1)
                self.assertEqual(sum(traversed), len(points))
                self.assertLess(peak, 8 * len(points) + tree_size + 3 * 2 ** 20)
                sample = slice(None, None, 4999)
                self.assertTrue(_same_bits(
                    actual[sample],
                    _reference_nearest_distances(points[sample], polyline)))

    def test_distance_calls_leave_no_reference_cycles(self):
        import gc

        # Garbage in reference cycles (a traversal block's arrays, say)
        # would stay allocated until the collector runs.
        contour = self._pixel_contour()
        fit = self._dense_fit(count=6000)
        cases = {
            "direct scan": (fit[:5], contour, {}),
            "original loop": (contour[:40], contour[:30], {}),
            "numpy integer chunk": (fit, contour, {"point_chunk": np.int64(512)}),
            "grid": (fit, contour, {}),
            "grid and traversal": (np.vstack((fit, 3.0 * fit[:300])), contour, {}),
        }
        for name, (points, polyline, options) in cases.items():
            with self.subTest(path=name):
                gc.collect()
                enabled = gc.isenabled()
                gc.disable()
                try:
                    actual = _nearest_distances(points, polyline, **options)
                    found = gc.collect()
                finally:
                    if enabled:
                        gc.enable()
                self.assertEqual(found, 0)
                self.assertTrue(_same_bits(
                    actual, _reference_nearest_distances(points, polyline)))


class GeometryErrorOptimizerTests(unittest.TestCase):
    def test_bvh_nearest_distances_match_frozen_full_scan_exactly(self):
        rng = np.random.default_rng(20260719)
        random_walk = np.cumsum(
            rng.normal(size=(513, 2)), axis=0).astype(np.float64)
        repeated = np.vstack((
            random_walk[:170], random_walk[169], random_walk[170:]))
        crossing = np.asarray([
            [-1000.0, 0.0], [1000.0, 0.0],
            [0.0, -1000.0], [0.0, 1000.0],
            [-1000.0, -1000.0], [1000.0, 1000.0],
        ])
        point_sets = [
            rng.normal(size=(377, 2)),
            np.vstack((random_walk[::7], [[0.0, 0.0], [1.0e-12, 0.0]])),
        ]
        for polyline in (random_walk, repeated, crossing):
            for points in point_sets:
                for point_chunk, segment_chunk in ((17, 13), (64, 32),
                                                    (256, 256)):
                    with self.subTest(
                            segments=len(polyline) - 1,
                            points=len(points), point_chunk=point_chunk,
                            segment_chunk=segment_chunk):
                        expected = _reference_nearest_distances(
                            points, polyline, point_chunk=point_chunk,
                            segment_chunk=segment_chunk)
                        actual = _nearest_distances(
                            points, polyline, point_chunk=point_chunk,
                            segment_chunk=segment_chunk)
                        np.testing.assert_array_equal(actual, expected)

    def test_refinement_option_is_strictly_conservative_and_never_replaces_identity(self):
        base = _loop_options_from_fit(
            _mock_compound_fit(FIVE_LOOP_BASE_ANCHORS, 1),
            tolerance_percent=0.20)[0]
        refined = _loop_options_from_fit(
            _mock_compound_fit(FIVE_LOOP_REFINED_ANCHORS, 0),
            tolerance_percent=0.10)[0]
        self.assertTrue(
            _is_strictly_more_conservative_loop_option(refined, base))

        worse_error = copy.deepcopy(refined)
        worse_error["actual_p95_error_percent"] = 0.01
        self.assertFalse(
            _is_strictly_more_conservative_loop_option(worse_error, base))

        identity_base = copy.deepcopy(base)
        identity_base["source"] = "source_identity_per_loop_rollback"
        identity_base["fit"]["source_identity"] = True
        self.assertFalse(
            _is_strictly_more_conservative_loop_option(refined, identity_base))

    def test_optimise_fit_context_is_call_scoped_and_exact_true_gated(self):
        contours = _five_loop_contours()
        fit_fixture = _mock_compound_fit(FIVE_LOOP_BASE_ANCHORS, 1)
        absent = object()

        def capture(capability, *, optimise_calls=1, tolerances=(0.10,)):
            calls = []

            def fitter(*_args, **kwargs):
                calls.append(kwargs)
                return copy.deepcopy(fit_fixture)

            if capability is not absent:
                fitter._supports_exact_fit_context = capability
            with mock.patch(
                    "geometry_error_optimizer.fit_compound_contours",
                    new=fitter), mock.patch(
                        "geometry_error_optimizer.measure_fit_error",
                        return_value=_zero_compound_error(5)):
                for _ in range(optimise_calls):
                    optimize_compound_contours(
                        contours, error_budget_percent=0.25,
                        tolerance_percents=tolerances, **FAST)
            return calls

        bundled_capability = getattr(
            fit_compound_contours,
            "_supports_exact_fit_context", False)
        self.assertIs(bundled_capability, True)

        capable_calls = capture(
            bundled_capability, optimise_calls=2,
            tolerances=(0.10, 0.20))
        self.assertEqual(len(capable_calls), 4)
        contexts = [call["_fit_context"] for call in capable_calls]
        self.assertTrue(all(isinstance(item, dict) for item in contexts))
        self.assertIs(contexts[0], contexts[1])
        self.assertIs(contexts[2], contexts[3])
        self.assertIsNot(contexts[0], contexts[2])

        for label, capability in (
                ("false", False),
                ("truthy_non_bool", 1),
                ("absent", absent)):
            with self.subTest(capability=label):
                calls = capture(capability)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("_fit_context", calls[0])

    def test_refinement_frontier_flag_off_is_byte_for_byte_result_compatible(self):
        contours = _five_loop_contours()
        fitter = _five_loop_fitter()
        with mock.patch(
                "geometry_error_optimizer.fit_compound_contours",
                side_effect=fitter), mock.patch(
                    "geometry_error_optimizer.measure_fit_error",
                    return_value=_zero_compound_error(5)), mock.patch(
                        "geometry_error_optimizer."
                        "_build_compound_refinement_frontier",
                        side_effect=AssertionError(
                            "flag-off must not build a frontier")):
            omitted = optimize_compound_contours(
                contours, error_budget_percent=0.25,
                tolerance_percents=(0.10, 0.20), **FAST)
            explicit_false = optimize_compound_contours(
                contours, error_budget_percent=0.25,
                tolerance_percents=(0.10, 0.20),
                include_refinement_frontier=False, **FAST)

        self.assertEqual(omitted, explicit_false)
        self.assertNotIn("refinement_frontier", omitted)
        self.assertEqual(
            json.dumps(omitted, ensure_ascii=False, sort_keys=True),
            json.dumps(explicit_false, ensure_ascii=False, sort_keys=True))

    def test_five_loop_frontier_changes_exactly_one_loop_deterministically(self):
        contours = _five_loop_contours()
        fitter = _five_loop_fitter()
        with mock.patch(
                "geometry_error_optimizer.fit_compound_contours",
                side_effect=fitter), mock.patch(
                    "geometry_error_optimizer.measure_fit_error",
                    return_value=_zero_compound_error(5)):
            first = optimize_compound_contours(
                contours, error_budget_percent=0.25,
                tolerance_percents=(0.10, 0.20),
                include_refinement_frontier=True, **FAST)
            second = optimize_compound_contours(
                contours, error_budget_percent=0.25,
                tolerance_percents=(0.10, 0.20),
                include_refinement_frontier=True, **FAST)

        frontier = first["refinement_frontier"]
        self.assertEqual(frontier, second["refinement_frontier"])
        self.assertFalse(frontier["uses_colour_or_pixel_similarity"])
        self.assertEqual(frontier["base_path"], first["path"])
        self.assertEqual(frontier["candidate_count"], 7)
        self.assertEqual(
            [row["candidate_id"] for row in frontier["candidates"]],
            [
                "compound_refinement_base",
                "compound_refinement_loop_00_next",
                "compound_refinement_loop_01_next",
                "compound_refinement_loop_02_next",
                "compound_refinement_loop_03_next",
                "compound_refinement_loop_04_next",
                "compound_refinement_source_identity",
            ])
        base = next(
            row for row in frontier["candidates"]
            if row["candidate_kind"] == "base_mixed")
        self.assertEqual(base["anchors_after"], 92)
        base_ids = [
            row["selected_candidate_id"]
            for row in base["per_loop_selection"]
        ]
        refinements = [
            row for row in frontier["candidates"]
            if row["candidate_kind"] == "single_loop_refinement"
        ]
        self.assertEqual(len(refinements), 5)
        for expected_loop, row in enumerate(refinements):
            self.assertEqual(row["changed_loop_index"], expected_loop)
            self.assertEqual(row["anchors_after"], 93)
            self.assertEqual(row["designer_anchor_count"], 93)
            self.assertEqual(row["anchor_cost"], {
                "anchors_added_from_base": 1,
                "designer_anchors_added_from_base": 1,
            })
            self.assertTrue(row["eligible"])
            self.assertTrue(row["topology"]["preserved"])
            self.assertTrue(all(row["error_contract"].values()))
            self.assertLess(
                row["replacement_tolerance_percent"], 0.20)
            candidate_ids = [
                item["selected_candidate_id"]
                for item in row["per_loop_selection"]
            ]
            changed = [
                index for index, (before, after) in enumerate(zip(
                    base_ids, candidate_ids)) if before != after
            ]
            self.assertEqual(changed, [expected_loop])
        identity = next(
            row for row in frontier["candidates"]
            if row["candidate_kind"] == "source_identity_control")
        self.assertTrue(identity["eligible"])
        self.assertTrue(identity["exact_source_identity"])
        self.assertEqual(identity["anchors_after"], 319)
        self.assertEqual(
            identity["path"], _identity_path(contours, [True] * 5))
        self.assertTrue(all(
            item["source_identity"]
            for item in identity["per_loop_selection"]))

    def test_refinement_candidate_failures_keep_evidence_and_fail_closed(self):
        contours = _five_loop_contours()
        options = _loop_options_from_fit(
            _mock_compound_fit(FIVE_LOOP_BASE_ANCHORS, 1))
        common = {
            "candidate_id": "fixture_refinement",
            "candidate_kind": "single_loop_refinement",
            "selected_options": options,
            "changed_loop_index": 2,
            "replacement_option": options[2],
            "contours": contours,
            "closed_flags": [True] * 5,
            "budget": 0.25,
            "scale": 100.0,
            "sampling_step_percent": FAST["sampling_step_percent"],
            "max_samples_per_segment": FAST["max_samples_per_segment"],
            "base_anchor_count": 91,
            "base_designer_anchor_count": 91,
        }

        with mock.patch(
                "geometry_error_optimizer._combine_compound_loop_fits",
                side_effect=ValueError("fixture combine failure")):
            combined = _measure_refinement_candidate(
                metric_cache={}, **common)
        self.assertFalse(combined["eligible"])
        self.assertFalse(combined["fit_succeeded"])
        self.assertEqual(combined["failure_stage"], "combine")
        self.assertEqual(
            combined["rejection_reasons"],
            ["compound_loop_combine_failed"])

        failed_topology = {
            "preserved": False,
            "loop_count_preserved": True,
            "closure_preserved": False,
            "evenodd_preserved": True,
            "nonempty_geometry": True,
        }
        with mock.patch(
                "geometry_error_optimizer._topology_evidence",
                return_value=failed_topology), mock.patch(
                    "geometry_error_optimizer.measure_fit_error",
                    return_value=_zero_compound_error(5)):
            topology = _measure_refinement_candidate(
                metric_cache={}, **common)
        self.assertFalse(topology["eligible"])
        self.assertTrue(topology["global_remeasurement_succeeded"])
        self.assertEqual(
            topology["rejection_reasons"], ["topology_not_preserved"])

        over_budget = _zero_compound_error(5)
        over_budget.update({
            "max_percent": 1.0,
            "p95_percent": 0.30,
            "over_budget_share": 0.06,
            "salient_corner_max_percent": 0.60,
        })
        with mock.patch(
                "geometry_error_optimizer.measure_fit_error",
                return_value=over_budget):
            contract = _measure_refinement_candidate(
                metric_cache={}, **common)
        self.assertFalse(contract["eligible"])
        self.assertFalse(contract["within_error_budget"])
        self.assertEqual(
            contract["rejection_reasons"],
            ["geometric_error_budget_exceeded"])
        self.assertFalse(all(contract["error_contract"].values()))

    def test_budget_relaxation_never_increases_anchor_count(self):
        points = _s_curve()
        tight = optimize_curve(
            points, error_budget_percent=0.08,
            tolerance_percents=GRID, **FAST)
        loose = optimize_curve(
            points, error_budget_percent=0.65,
            tolerance_percents=GRID, **FAST)
        self.assertLessEqual(loose["anchors_after"], tight["anchors_after"])
        self.assertLessEqual(tight["anchors_after"], len(points))
        self.assertLessEqual(loose["anchors_after"], len(points))
        self.assertLessEqual(
            tight["actual_p95_error_percent"], tight["error_budget_percent"])
        self.assertLessEqual(
            loose["actual_p95_error_percent"], loose["error_budget_percent"])

    def test_selected_candidate_is_lexicographic_minimum_of_eligible_set(self):
        result = optimize_curve(
            _s_curve(), error_budget_percent=0.35,
            tolerance_percents=GRID, **FAST)
        eligible = [row for row in result["candidates"] if row["eligible"]]

        def key(row):
            return (
                row["designer_anchor_count"],
                row["anchors_after"],
                row["fragment_count"],
                row["segment_count"],
                row["primitive_complexity"]["rank"],
                row["actual_max_error_percent"],
                row["actual_p95_error_percent"],
                row["candidate_id"],
            )

        expected = min(eligible, key=key)
        self.assertEqual(result["selected_candidate_id"],
                         expected["candidate_id"])
        self.assertEqual(result["anchors_after"], expected["anchors_after"])
        self.assertFalse(result["uses_colour_or_pixel_similarity"])
        objective = result["lexicographic_objective"]
        self.assertLess(objective.index("minimize_designer_anchor_count"),
                        objective.index(
                            "prefer_simpler_primitive_category_when_economy_equal"))
        self.assertLess(objective.index("minimize_segment_count"),
                        objective.index(
                            "prefer_simpler_primitive_category_when_economy_equal"))

    def test_dense_compound_outer_uses_economy_before_primitive_tiebreak(self):
        outer = _circle(radius=80.0, count=64, centre=(100.0, 100.0))
        hole = np.array([
            [96.0, 96.0], [104.0, 96.0],
            [104.0, 104.0], [96.0, 104.0],
        ])
        outer_fit = {
            "path": "M20 100 C20 20 180 20 180 100 C180 180 20 180 20 100 Z",
            "closed": True,
            "segments": [{"type": "cubic"} for _ in range(4)],
            "segment_count": 4,
            "anchor_count": 6,
            "input_point_count": len(outer),
        }
        # Deliberately uneconomic fit for the tiny hole: per-loop selection
        # should retain its four-point source identity while simplifying the
        # dense outer loop.
        hole_fit = {
            "path": "M96 96 C98 95 100 95 104 96 C105 98 105 100 104 104 "
                    "C102 105 100 105 96 104 C95 102 95 100 96 96 Z",
            "closed": True,
            "segments": [{"type": "cubic"} for _ in range(8)],
            "segment_count": 8,
            "anchor_count": 8,
            "input_point_count": len(hole),
        }
        compound_fit = {
            "path": f"{outer_fit['path']} {hole_fit['path']}",
            "fill_rule": "evenodd",
            "loop_count": 2,
            "contours": [outer_fit, hole_fit],
            "segment_count": 12,
            "anchor_count": 14,
            "input_point_count": len(outer) + len(hole),
        }

        with mock.patch(
                "geometry_error_optimizer.fit_compound_contours",
                return_value=compound_fit), mock.patch(
                    "geometry_error_optimizer.measure_fit_error",
                    return_value=_zero_compound_error(2)):
            result = optimize_compound_contours(
                [outer, hole], error_budget_percent=0.25,
                tolerance_percents=(0.10,), **FAST)

        self.assertEqual(result["selected_candidate_id"],
                         "curve_refit_mixed_loops")
        selected = next(
            row for row in result["candidates"]
            if row["candidate_id"] == result["selected_candidate_id"])
        choices = selected["per_loop_selection"]
        self.assertFalse(choices[0]["identity_rollback"])
        self.assertEqual(choices[0]["source_point_count"], len(outer))
        self.assertEqual(choices[0]["designer_anchor_count"], 6)
        self.assertEqual(choices[0]["primitive_rank"], 3)
        self.assertEqual(choices[0]["primitive_category"], "bezier_geometry")
        self.assertTrue(choices[1]["identity_rollback"])
        self.assertEqual(choices[1]["primitive_category"],
                         "source_polyline_rollback")

        frontier = result["largest_loop_frontier"]
        self.assertEqual(len(frontier), 2)
        self.assertTrue(all(
            row["source_point_count"] == len(outer) for row in frontier))
        identity = next(
            row for row in frontier if row["identity_rollback"])
        self.assertEqual(identity["primitive_rank"], 3)
        self.assertEqual(identity["primitive_category"],
                         "source_polyline_rollback")
        self.assertEqual(identity["primitive"], {
            "rank": 3, "category": "source_polyline_rollback",
        })
        self.assertEqual(identity["tolerance_percent"], 0.0)
        self.assertEqual(identity["segment_type_counts"],
                         {"line": len(outer)})

        summary = result["selected_mixed_identity_summary"]
        self.assertTrue(summary["is_mixed_loop_candidate"])
        self.assertEqual(summary["identity_loop_count"], 1)
        self.assertEqual(summary["identity_anchor_count"], len(hole))
        self.assertEqual(summary["largest_identity_loop"]["loop_index"], 1)
        self.assertEqual(
            summary["largest_identity_loop"]["source_point_count"],
            len(hole))

        def economy_key(row):
            return (
                row["designer_anchor_count"], row["anchors_after"],
                row["fragment_count"], row["segment_count"],
                row["primitive_complexity"]["rank"],
                row["actual_max_error_percent"],
                row["actual_p95_error_percent"], row["candidate_id"],
            )

        eligible = [row for row in result["candidates"] if row["eligible"]]
        self.assertEqual(selected["candidate_id"],
                         min(eligible, key=economy_key)["candidate_id"])
        self.assertTrue(selected["topology"]["preserved"])
        self.assertTrue(all(selected["error_contract"].values()))
        self.assertLessEqual(result["actual_p95_error_percent"],
                             result["error_budget_percent"])
        self.assertLessEqual(result["actual_max_error_percent"],
                             3.0 * result["error_budget_percent"])

    def test_dense_lines_are_not_analytic_but_native_ovals_remain_native(self):
        dense_polyline = {
            "segments": [{"type": "line"} for _ in range(12)],
            "segment_count": 12,
            "anchor_count": 12,
        }
        complexity = _primitive_complexity(dense_polyline)
        self.assertEqual(complexity["rank"], 3)
        self.assertEqual(complexity["category"],
                         "general_polyline_geometry")

        for primitive in ("circle", "ellipse"):
            with self.subTest(primitive=primitive):
                native = _primitive_complexity({
                    "primitive": primitive,
                    "segments": [{"type": "arc"} for _ in range(4)],
                    "segment_count": 4,
                    "anchor_count": 4,
                })
                self.assertEqual(native["rank"], 0)
                self.assertEqual(native["category"], "native_primitive")

    def test_primitive_rank_only_breaks_an_exact_economy_tie(self):
        def row(candidate_id, *, designer, anchors, segments, rank):
            return {
                "candidate_id": candidate_id,
                "designer_anchor_count": designer,
                "anchors_after": anchors,
                "fragment_count": 1,
                "segment_count": segments,
                "primitive_complexity": {"rank": rank},
                "actual_max_error_percent": 0.1,
                "actual_p95_error_percent": 0.05,
            }

        smaller_bezier = row(
            "smaller_bezier", designer=5, anchors=5, segments=4, rank=3)
        larger_native = row(
            "larger_native", designer=6, anchors=6, segments=4, rank=0)
        self.assertEqual(
            min([larger_native, smaller_bezier],
                key=_selection_key)["candidate_id"],
            "smaller_bezier")

        tied_bezier = row(
            "tied_bezier", designer=5, anchors=5, segments=4, rank=3)
        tied_native = row(
            "tied_native", designer=5, anchors=5, segments=4, rank=0)
        self.assertEqual(
            min([tied_bezier, tied_native],
                key=_selection_key)["candidate_id"],
            "tied_native")

    def test_gross_over_simplification_is_rejected_by_external_error_gate(self):
        zigzag = np.array([
            [0.0, 0.0], [10.0, 35.0], [20.0, -30.0], [30.0, 38.0],
            [40.0, -32.0], [50.0, 34.0], [60.0, 0.0],
        ])
        result = optimize_curve(
            zigzag, error_budget_percent=0.10,
            tolerance_percents=(100.0,), corner_angle=179.0, **FAST)
        attempted = result["candidates"][0]
        self.assertFalse(attempted["eligible"])
        self.assertIn("geometric_error_budget_exceeded",
                      attempted["rejection_reasons"])
        self.assertEqual(result["selected_candidate_id"], "source_identity")
        self.assertEqual(result["status"],
                         "identity_rollback_no_safe_reduction")
        self.assertTrue(result["identity_rollback_selected"])
        self.assertFalse(result["safe_refit_selected"])
        self.assertEqual(result["selection_outcome"],
                         "source_identity_rollback")
        self.assertEqual(result["anchors_after"], len(zigzag))
        identity_error = measure_fit_error(
            zigzag, result["fit"], closed=False,
            error_budget_percent=0.10, **FAST)
        self.assertEqual(identity_error["max_percent"], 0.0)

    def test_mixed_scale_loops_are_selected_then_globally_remeasured(self):
        outer, hole = _mixed_scale_compound()
        result = optimize_compound_contours(
            [outer, hole], error_budget_percent=0.25,
            tolerance_percents=(0.01, 0.10, 0.40), **FAST)
        self.assertEqual(result["selected_candidate_id"],
                         "curve_refit_mixed_loops")
        self.assertEqual(result["status"],
                         "selected_within_geometry_budget")
        self.assertFalse(result["identity_rollback_selected"])
        self.assertTrue(result["safe_refit_selected"])
        self.assertFalse(result["uses_colour_or_pixel_similarity"])
        self.assertLess(result["designer_anchor_count"],
                        result["anchors_before"])

        selected = next(
            row for row in result["candidates"]
            if row["candidate_id"] == result["selected_candidate_id"])
        self.assertTrue(selected["global_remeasurement_after_loop_merge"])
        self.assertTrue(selected["topology"]["preserved"])
        self.assertTrue(selected["designer_anchor_reduction_achieved"])
        self.assertEqual(result["fit"]["loop_count"], 2)
        self.assertEqual(result["fit"]["fill_rule"], "evenodd")
        self.assertTrue(all(item["closed"]
                            for item in result["fit"]["contours"]))

        choices = selected["per_loop_selection"]
        self.assertEqual(len(choices), 2)
        self.assertFalse(choices[0]["identity_rollback"])
        self.assertTrue(choices[1]["identity_rollback"])
        self.assertGreater(
            choices[0]["selected_tolerance_percent_of_bbox_diagonal"],
            choices[1]["selected_tolerance_percent_of_bbox_diagonal"])

        budget = result["error_budget_percent"]
        self.assertLessEqual(result["actual_p95_error_percent"], budget)
        self.assertLessEqual(result["actual_max_error_percent"], 3.0 * budget)
        self.assertLessEqual(result["over_budget_share"], 0.05)
        self.assertLessEqual(result["salient_corner_max_percent"],
                             2.0 * budget)
        self.assertTrue(all(selected["error_contract"].values()))

    def test_mixed_scale_budget_relaxation_is_monotone(self):
        outer, hole = _mixed_scale_compound(noise=0.20)
        grid = (0.01, 0.03, 0.10, 0.25, 0.40, 0.80)
        tight = optimize_compound_contours(
            [outer, hole], error_budget_percent=0.12,
            tolerance_percents=grid, **FAST)
        loose = optimize_compound_contours(
            [outer, hole], error_budget_percent=0.35,
            tolerance_percents=grid, **FAST)
        self.assertLessEqual(loose["designer_anchor_count"],
                             tight["designer_anchor_count"])
        self.assertLessEqual(loose["anchors_after"], tight["anchors_after"])
        self.assertLessEqual(tight["actual_p95_error_percent"],
                             tight["error_budget_percent"])
        self.assertLessEqual(loose["actual_p95_error_percent"],
                             loose["error_budget_percent"])
        self.assertEqual(tight["fit"]["loop_count"], 2)
        self.assertEqual(loose["fit"]["loop_count"], 2)
        self.assertEqual(tight["fit"]["fill_rule"], "evenodd")
        self.assertEqual(loose["fit"]["fill_rule"], "evenodd")

    def test_normalised_error_and_anchor_choice_are_scale_invariant(self):
        small = optimize_curve(
            _s_curve(), error_budget_percent=0.30,
            tolerance_percents=GRID, **FAST)
        large = optimize_curve(
            _s_curve(17.0), error_budget_percent=0.30,
            tolerance_percents=GRID, **FAST)
        self.assertEqual(small["anchors_after"], large["anchors_after"])
        self.assertEqual(small["segment_count_after"],
                         large["segment_count_after"])
        self.assertAlmostEqual(small["actual_max_error_percent"],
                               large["actual_max_error_percent"], places=5)
        self.assertAlmostEqual(small["actual_p95_error_percent"],
                               large["actual_p95_error_percent"], places=5)

    def test_open_closed_and_compound_hole_topology(self):
        open_line = np.column_stack((
            np.linspace(0.0, 100.0, 101),
            0.08 * np.sin(np.linspace(0.0, 12.0, 101)),
        ))
        line = optimize_curve(
            open_line, closed=False, error_budget_percent=0.15,
            tolerance_percents=GRID, **FAST)
        self.assertFalse(line["closed"])
        self.assertEqual(line["fit"]["primitive"], "line")
        self.assertEqual(line["anchors_after"], 2)

        outer = _circle(50.0, centre=(60.0, 60.0))
        hole = _circle(20.0, centre=(60.0, 60.0))[::-1]
        compound = optimize_compound_contours(
            [outer, hole], error_budget_percent=0.08,
            tolerance_percents=(0.01, 0.03, 0.06, 0.10), **FAST)
        self.assertTrue(compound["compound"])
        self.assertEqual(compound["loop_count"], 2)
        self.assertEqual(compound["fill_rule"], "evenodd")
        self.assertEqual(compound["fit"]["loop_count"], 2)
        self.assertTrue(all(item["closed"]
                            for item in compound["fit"]["contours"]))
        self.assertLessEqual(compound["anchors_after"], 4)
        one_loop_compound = optimize_compound_contours(
            [outer], error_budget_percent=0.08,
            tolerance_percents=(0.03, 0.10), **FAST)
        self.assertTrue(one_loop_compound["compound"])
        self.assertEqual(one_loop_compound["fill_rule"], "evenodd")
        self.assertEqual(one_loop_compound["fit"]["loop_count"], 1)

    def test_noisy_low_resolution_circle_prefers_native_circle(self):
        theta = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        points = np.column_stack((
            np.round(100.0 + 80.0 * np.cos(theta)),
            np.round(100.0 + 80.0 * np.sin(theta)),
        ))
        # A single, sub-tail sampling blemish must not force dozens of anchors.
        direction = points[7] - np.array([100.0, 100.0])
        points[7] += 1.6 * direction / np.linalg.norm(direction)
        result = optimize_curve(
            points, closed=True, error_budget_percent=0.50,
            tolerance_percents=GRID, **FAST)
        self.assertEqual(result["fit"]["primitive"], "circle")
        self.assertEqual(result["primitive_complexity"]["category"],
                         "native_primitive")
        self.assertLessEqual(result["designer_anchor_count"], 4)
        self.assertLessEqual(result["anchors_after"], 4)
        self.assertLessEqual(result["actual_p95_error_percent"], 0.50)
        self.assertLessEqual(result["actual_max_error_percent"], 1.50)
        self.assertLessEqual(result["over_budget_share"], 0.05)

    def test_irregular_shape_over_budget_is_not_forced_to_circle(self):
        theta = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
        radius = 70.0 * (1.0 + 0.20 * np.cos(3.0 * theta))
        points = np.column_stack((radius * np.cos(theta),
                                  radius * np.sin(theta)))
        result = optimize_curve(
            points, closed=True, error_budget_percent=0.25,
            tolerance_percents=GRID, **FAST)
        self.assertNotEqual(result["fit"].get("primitive"), "circle")
        self.assertLessEqual(result["actual_p95_error_percent"], 0.25)
        circle_rows = [
            row for row in result["candidates"]
            if row.get("primitive_complexity", {}).get("native_primitives")
            and "circle" in row["primitive_complexity"]["native_primitives"]
        ]
        self.assertTrue(all(not row["eligible"] for row in circle_rows))

    def test_measurement_and_optimizer_evidence_are_json_safe_and_deterministic(self):
        points = _s_curve()
        first = optimize_curve(
            points, error_budget_percent=0.30,
            tolerance_percents=GRID, **FAST)
        second = optimize_curve(
            points, error_budget_percent=0.30,
            tolerance_percents=GRID, **FAST)
        self.assertEqual(first, second)
        encoded = json.dumps(first, ensure_ascii=False, sort_keys=True)
        self.assertIn("geometry_only", encoded)
        measured = measure_fit_error(
            points, first["fit"], closed=False,
            error_budget_percent=0.30, **FAST)
        json.dumps(measured, ensure_ascii=False, sort_keys=True)
        self.assertIn("source_to_fit", measured)
        self.assertIn("fit_to_source", measured)
        self.assertIn("over_budget_share", measured)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            optimize_curve(np.ones((1, 2)), error_budget_percent=0.2)
        with self.assertRaises(ValueError):
            optimize_curve(np.ones((4, 2)), closed=True,
                           error_budget_percent=0.0)
        with self.assertRaises(ValueError):
            optimize_compound_contours([], error_budget_percent=0.2)
        with self.assertRaises(ValueError):
            optimize_curve(np.ones((4, 2)), closed=True,
                           error_budget_percent=0.2,
                           tolerance_percents=[])


class SalientCornerSamplingTests(unittest.TestCase):
    @staticmethod
    def reference(points, *, closed, scale, window_percent=1.5, minimum_turn_degrees=45.):
        count=len(points);window=max(scale*window_percent/100.,scale*1e-9)
        def distant(start,direction):
            current=start;travelled=0.
            for _ in range(count-1):
                nxt=current+direction
                if closed:nxt%=count
                elif nxt<0 or nxt>=count:return current
                travelled+=float(np.linalg.norm(points[nxt]-points[current]));current=nxt
                if travelled>=window:break
            return current
        result=[]
        for i in range(0 if closed else 1,count if closed else count-1):
            previous,following=distant(i,-1),distant(i,1)
            if previous==i or following==i:continue
            incoming,outgoing=points[i]-points[previous],points[following]-points[i]
            denominator=float(np.linalg.norm(incoming)*np.linalg.norm(outgoing))
            if denominator<=1e-12:continue
            cosine=float(np.clip(np.dot(incoming,outgoing)/denominator,-1.,1.))
            if math.acos(cosine)>=math.radians(minimum_turn_degrees):result.append(i)
        return result

    def test_fast_corner_indices_match_old_walk_for_open_closed_zero_and_uneven_edges(self):
        rng=np.random.default_rng(2105)
        random=np.cumsum(rng.normal(size=(113,2))*rng.uniform(.0001,7,(113,1)),axis=0)
        fixtures=[random,np.repeat(random,2,axis=0),np.zeros((30,2)),
                  np.array([[0,0],[10,0],[10,10],[0,10]],float),
                  np.vstack((np.column_stack((np.linspace(0,100,300),np.zeros(300))),[[100,30],[0,30]]))]
        for points in fixtures:
            for closed in (False,True):
                for window in (.015,1.5,35.,300.):
                    with self.subTest(count=len(points),closed=closed,window=window):
                        args=dict(closed=closed,scale=120.,window_percent=window)
                        self.assertEqual(_salient_corner_indices(points,**args),self.reference(points,**args))

    def test_floating_window_boundary_keeps_original_accumulation_tiebreak(self):
        points=np.array([[0,0],[.1,0],[.3,0],[.6,0],[.6,.3],[.6,.5],[.6,.6],[.5,.6],[.3,.6],[0,.6],[0,.3]],float)
        for closed in (False,True):
            for scale in (.3,np.nextafter(.3,0),np.nextafter(.3,1),.6):
                args=dict(closed=closed,scale=scale,window_percent=100.)
                self.assertEqual(_salient_corner_indices(points,**args),self.reference(points,**args))

    def test_dense_curve_avoids_repeated_norm_walk_without_reducing_source_points(self):
        # Counting scalar norm evaluations verifies linear work without a
        # wall-clock assertion dependent on the machine running the test.
        angles=np.linspace(0,2*math.pi,10000,endpoint=False)
        points=np.column_stack((120*np.cos(angles),80*np.sin(angles)))
        with mock.patch('geometry_error_optimizer.np.linalg.norm',wraps=np.linalg.norm) as norm:
            actual=_salient_corner_indices(points,closed=True,scale=300.)
        self.assertEqual(actual,[])
        self.assertLess(norm.call_count,6*len(points))
        self.assertEqual(len(points),10000)


if __name__ == "__main__":
    unittest.main()
