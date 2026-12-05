# -*- coding: utf-8 -*-
"""Opt-in source-evidence shape regularization (``--geometry regular``).

The stage replaces a traced outline only where the original source pixels
cannot tell it apart from a regular shape.  It runs only at the ``regular``
geometry level, after source reconstruction and before curve refit; the
existing levels never reach this module.

This file holds the stage's constants, its native mapping, the
document-level applicability checks, the decision interface generators are
judged by, the guarded transaction engine, the report and the
snapshot/restore contract.  ``DEFAULT_GENERATORS`` is empty, so a
``regular`` conversion records ``no_candidates`` and leaves the SVG bytes
unchanged.

Transactions (PLAN 2.6): each generator sub-change edits one element, or the
elements of one seam class; the sub-changes of an element are merged into one
atomic transaction.  Transactions are screened in document order against the
accumulated document by G1 (every tolerance sub-change ACCEPTs), G7e
(element invariants) and G2 (a windowed strict source-scene screen plus the
ROI ledger).  The accepted set is then checked once per document by G3 (one
exact full-canvas source check with every ROI) and the bound guards G4-G7; a
failure starts a deterministic subset search.  Work caps are deterministic;
the wall clock is only a safety stop that commits nothing.

Units: every tolerance, deviation and grid is in native source pixels (the
pixel grid of ``source_original.png``).  User units map onto that grid
through the renderer's own uniform viewBox transform,
``native = scale * user + translate``
(``source_edge_reconstruction._native_mapping``).
"""
from __future__ import annotations

import collections
import collections.abc
import copy
import dataclasses
import hashlib
import io
import json
import math
import re
import tempfile
import time
import types
import typing
import xml.etree.ElementTree as ET
from pathlib import Path


SCHEMA = "ai-vector-cleanroom.shape-regularization/v1"
# Emitted on regularized elements (``data-avc-regular-schema``).
CLAIM_SCHEMA = "shape-regularization/v1"
LEVEL = "regular"
STAGE_NAME = "shape_regularization"
# The ``_exact`` suffix gives tolerance 0 plus RGBA sha equality in
# ``vector_cleanroom.validate_svg_stage_renders``.
EXACT_STAGE_NAME = "shape_regularization_exact"

STATUSES = (
    "not_applicable", "skipped", "no_candidates", "no_change", "committed",
    "partially_committed", "rolled_back", "budget_exhausted", "error",
)
COMMITTED_STATUSES = frozenset({"committed", "partially_committed"})

# Evidence engine: region of interest and colour model.
ROI_DILATION_PX = 4
OUTSIDE_BAND_PX = (1.5, 3.0)
# Paper bins use the source_boundary_evidence unmixing model unchanged.
INSIDE_BOX_MEAN_RADIUS_PX = 5          # 11x11 ``_box_mean`` of the own core
CORE_EROSION_KERNEL_PX = 5             # ``_morph`` size 5
CORE_PROCESSED_ALPHA_MINIMUM = 240
CONTACT_DILATION_KERNEL_PX = 5         # radius 2 px around other drawables
CONTACT_ALPHA_MINIMUM = 32
CROSS_FITTED_MATERIAL_SUPPLEMENT = False
# Coverage per pixel: credible when the box count exceeds this value, the
# paper/inside contrast is large enough and the RMS residual is small.
CREDIBLE_MINIMUM_BOX_COUNT_EXCLUSIVE = 3
CREDIBLE_MINIMUM_CONTRAST_SQUARED = 2500
CREDIBLE_MAXIMUM_RMS_RESIDUAL = 12
# Bins whose outside band is another ink.  "undecidable" makes them invalid;
# an ink-ink model may be switched on only after C1's calibration passes.
INK_INK_BINS = "undecidable"
INK_INK_BAND_MAD_MAXIMUM = 6

# Evidence engine: profile and statistics.
OUTLINE_SAMPLE_STEP_PX = 0.25
PROFILE_BIN_PX = 1.0
MOVING_MEAN_WINDOW_BINS = 4
MOVING_MEAN_MINIMUM_VALID_BINS = 3
MAD_TO_SIGMA = 1.4826
GAUSSIAN_10_90_RISE_PER_SIGMA = 2.563
CRISP_EDGE_SPREAD_PX = 0.29
SYSTEMATIC_RUN_BINS = 3

# Tolerance: tau = clamp(0.5 * max(1, w / 0.29) + 3 * sigma, 0.5, 1.0).
TAU_BASE_PX = 0.5
TAU_NOISE_FACTOR = 3.0
TAU_MINIMUM_PX = 0.5
TAU_MAXIMUM_PX = 1.0

# Decision rule.
F_VALID_MINIMUM = 0.8
VERDICT_ACCEPT = "accept"
VERDICT_KEEP_DRAWN = "keep_drawn"
VERDICT_UNDECIDABLE = "undecidable"
REASON_INSUFFICIENT_EDGE_EVIDENCE = "insufficient_edge_evidence"
REASON_SYSTEMATIC_DEVIATION = "systematic_deviation"
REASON_DEVIATION_NOT_SYSTEMATIC = "deviation_not_systematic"
# Policy flag tied to the user's reading of the guidance (U2).
PROTECT_SUBTAU_SYSTEMATIC = False
SUBTAU_SYSTEMATIC_MARGIN_PX = 0.1

# Parameter snapping after ACCEPT.
SNAP_GRIDS_PX = (1.0, 0.5, 0.25)
SNAP_MAXIMUM_FRACTION_OF_GRID = 0.25
UNSNAPPED_DECIMALS = 3
SEAM_GRID_PX = 1.0

# The only ranges inside which C1's calibration may move the constants.
CALIBRATION_RANGES = types.MappingProxyType({
    "tau_minimum_px": (0.4, 0.6),
    "tau_noise_factor": (2.0, 4.0),
    "moving_mean_window_bins": (3, 6),
    "systematic_run_bins": (3, 6),
    "f_valid_minimum": (0.7, 0.9),
    "ink_ink_band_mad_maximum": (4, 8),
})

# Guard chain.
WINDOW_ANTIALIAS_PADDING_PX = 2
WINDOW_ROI_MARGIN_PX = 4
PAPER_RING_PX = 1
ROI_COST_EPSILON = 1e-6
MAXIMUM_RETRIES_PER_TRANSACTION = 2
G4_MINIMUM_RENDER_LONGEST_PX = 1200
G4_TOLERANCE_NATIVE_PX = 1.5
G6_MAXIMUM_FOREGROUND_DROP = 0.25
G6_MAXIMUM_DETAIL_P10_DROP = 1.0
# Document-level guards, bound by the caller.  Each is called as
# ``guard(before_svg_path, after_svg_path)`` and returns a dict with an
# ``accepted`` boolean; a guard that raises counts as a failure.
GUARD_KEYS = types.MappingProxyType({
    "G4": "renderer",
    "G4_exact": "renderer_exact",
    "G5": "gradient_geometry",
    "G6": "self_check",
    "G7": "dom_invariants",
})

# Deterministic work caps; the clock is only a safety stop.  Before its
# first render, every G2 attempt is charged twice, and each charge has its
# own cap:
# * maximum_render_pixels: the pixels of every window render the attempt
#   may make (G2's after-render and G7e's isolated renders), each its
#   viewport_render_plan region or, when the window crops a full render,
#   the whole native canvas, plus the ROIs its ledger re-costs;
# * maximum_screen_pixels: the window pixels its strict screen validates.
# The values come from C0 measurement M1 (synthetic flat pages of 1024, 2048
# and 2800 native px with 8, 32 and 64 injected transactions) and keep G2
# within a quarter of the safety stop.  M1 rendered at most 0.086 us per
# render pixel and re-costed ROIs at 0.074 us per pixel, so 2**30 render
# pixels take about 93 s; at 2800 px they are 136 full renders, where 256
# small transactions, each failing G2 twice before its retry passes,
# stopped at this cap after 26 s of G2.  M1's large windows screened at
# most 1.07 us per window pixel, but the small windows of that retry worst
# case (about 6.7k px each) took 1.48 to 1.53 us per pixel under load, so
# 2**25 window pixels take about 51 s and G2 stays near 93 + 51 = 144 s,
# still inside the 150 s quarter.  The 64-transaction runs charged
# at most 505M render pixels and 3.1M window pixels.  The per-attempt
# overhead that no pixel count covers is bounded by maximum_candidates and
# MAXIMUM_RETRIES_PER_TRANSACTION.
DEFAULT_CAPS = types.MappingProxyType({
    "maximum_transactions": 64,
    "maximum_candidates": 256,
    "maximum_screen_pixels": 2 ** 25,
    "maximum_render_pixels": 2 ** 30,
    "maximum_subset_probes": 12,
})
MAXIMUM_SECONDS = 600.0

# Document-level applicability.
SOURCE_OPAQUE_ALPHA_MINIMUM = 254
NOT_APPLICABLE_ALIGNMENT = "alignment"
NOT_APPLICABLE_SOURCE_PIXEL_BUDGET = "source_pixel_budget_exceeded"
NOT_APPLICABLE_SOURCE_NOT_OPAQUE = "source_not_opaque"
NOT_APPLICABLE_PAPER_NOT_CONFIDENT = "paper_not_confident"

# No generators in C0: the framework is measurable before any shape changes.
DEFAULT_GENERATORS = ()

SHAPE_TAGS = frozenset({
    "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
})
DRAWABLE_TAGS = SHAPE_TAGS | {"text", "image", "use"}
PROTECTED_CONTAINERS = frozenset({
    "defs", "clipPath", "mask", "pattern", "marker", "symbol",
})
GEOMETRY_ATTRIBUTES = types.MappingProxyType({
    "path": ("d",),
    "rect": ("x", "y", "width", "height", "rx", "ry"),
    "circle": ("cx", "cy", "r"),
    "ellipse": ("cx", "cy", "rx", "ry"),
    "line": ("x1", "y1", "x2", "y2"),
    "polyline": ("points",),
    "polygon": ("points",),
})
REGULAR_CLAIM_PREFIX = "data-avc-regular-"
SCHEMA_CLAIM_ATTRIBUTE = "data-avc-regular-schema"
# Refit claims the stage drops defensively; they may disappear, never appear.
REFIT_CLAIM_PREFIXES = ("data-avc-curve-", "data-avc-anchors-")
REFIT_CLAIM_ATTRIBUTES = frozenset({
    "data-avc-designer-anchors", "data-avc-error-budget-percent",
    "data-avc-p95-error-percent", "data-avc-max-error-percent",
})
REGULAR_ID_PREFIX = "avc-regular-"
# Hole correspondence of compound members (G7e), as source_scene_guard.
ALPHA_THRESHOLDS = (32, 128, 224)

_SVG_NS = "http://www.w3.org/2000/svg"
_INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _local(tag):
    return str(tag).rsplit("}", 1)[-1]


def tolerance_policy():
    """Return every evidence and decision constant for the report."""
    return {
        "units": "native_source_px",
        "roi_dilation_px": ROI_DILATION_PX,
        "outside_band_px": list(OUTSIDE_BAND_PX),
        "paper_bins": {
            "model": "source_boundary_evidence_unmixing",
            "inside_box_mean_radius_px": INSIDE_BOX_MEAN_RADIUS_PX,
            "core_erosion_kernel_px": CORE_EROSION_KERNEL_PX,
            "core_processed_alpha_minimum": CORE_PROCESSED_ALPHA_MINIMUM,
            "contact_dilation_kernel_px": CONTACT_DILATION_KERNEL_PX,
            "contact_alpha_minimum": CONTACT_ALPHA_MINIMUM,
            "cross_fitted_material_supplement":
                CROSS_FITTED_MATERIAL_SUPPLEMENT,
            "credible_minimum_box_count_exclusive":
                CREDIBLE_MINIMUM_BOX_COUNT_EXCLUSIVE,
            "credible_minimum_contrast_squared":
                CREDIBLE_MINIMUM_CONTRAST_SQUARED,
            "credible_maximum_rms_residual": CREDIBLE_MAXIMUM_RMS_RESIDUAL,
        },
        "INK_INK_BINS": INK_INK_BINS,
        "ink_ink_band_mad_maximum": INK_INK_BAND_MAD_MAXIMUM,
        "outline_sample_step_px": OUTLINE_SAMPLE_STEP_PX,
        "profile_bin_px": PROFILE_BIN_PX,
        "moving_mean_window_bins": MOVING_MEAN_WINDOW_BINS,
        "moving_mean_minimum_valid_bins": MOVING_MEAN_MINIMUM_VALID_BINS,
        "mad_to_sigma": MAD_TO_SIGMA,
        "gaussian_10_90_rise_per_sigma": GAUSSIAN_10_90_RISE_PER_SIGMA,
        "crisp_edge_spread_px": CRISP_EDGE_SPREAD_PX,
        "systematic_run_bins": SYSTEMATIC_RUN_BINS,
        "tau_base_px": TAU_BASE_PX,
        "tau_noise_factor": TAU_NOISE_FACTOR,
        "tau_minimum_px": TAU_MINIMUM_PX,
        "tau_maximum_px": TAU_MAXIMUM_PX,
        "f_valid_minimum": F_VALID_MINIMUM,
        "PROTECT_SUBTAU_SYSTEMATIC": PROTECT_SUBTAU_SYSTEMATIC,
        "subtau_systematic_margin_px": SUBTAU_SYSTEMATIC_MARGIN_PX,
        "snap_grids_px": list(SNAP_GRIDS_PX),
        "snap_maximum_fraction_of_grid": SNAP_MAXIMUM_FRACTION_OF_GRID,
        "unsnapped_decimals": UNSNAPPED_DECIMALS,
        "seam_grid_px": SEAM_GRID_PX,
        "calibration_ranges": {
            key: list(value) for key, value in CALIBRATION_RANGES.items()},
    }


def guard_policy():
    """Return the guard-chain constants for the report."""
    return {
        "window_antialias_padding_px": WINDOW_ANTIALIAS_PADDING_PX,
        "window_roi_margin_px": WINDOW_ROI_MARGIN_PX,
        "paper_ring_px": PAPER_RING_PX,
        "roi_cost_epsilon": ROI_COST_EPSILON,
        "maximum_retries_per_transaction": MAXIMUM_RETRIES_PER_TRANSACTION,
        "g4_minimum_render_longest_px": G4_MINIMUM_RENDER_LONGEST_PX,
        "g4_tolerance_native_px": G4_TOLERANCE_NATIVE_PX,
        "g6_maximum_foreground_drop": G6_MAXIMUM_FOREGROUND_DROP,
        "g6_maximum_detail_p10_drop": G6_MAXIMUM_DETAIL_P10_DROP,
        "stage_names": [STAGE_NAME, EXACT_STAGE_NAME],
    }


def _root_viewbox(svg_bytes):
    """Return ``(viewbox, preserve_aspect_ratio, reason)`` of the SVG root."""
    root = ET.fromstring(svg_bytes)
    if _local(root.tag) != "svg":
        return None, None, "root_is_not_svg"
    values = [value for value in re.split(
        r"[\s,]+", (root.get("viewBox") or "").strip()) if value]
    try:
        numbers = [float(value) for value in values]
    except ValueError:
        return None, None, "viewbox_invalid"
    if (len(numbers) != 4 or not all(math.isfinite(v) for v in numbers)
            or numbers[2] <= 0 or numbers[3] <= 0):
        return None, None, "viewbox_invalid"
    return numbers, root.get("preserveAspectRatio"), None


def native_mapping_record(svg_bytes, source_size):
    """Return the user-unit to native-pixel mapping of the document.

    ``native = scale * user + translate`` with ``scale = min(sw/W, sh/H)``
    and the centring ``translate``, exactly the renderer's uniform meet
    transform.  ``applicable`` also requires a ``0 0 W H`` viewBox with the
    default aspect-ratio rule, because the mapping assumes both.
    """
    from source_edge_reconstruction import _native_mapping
    from svg_renderer import native_canvas_aspect_compatible

    source_width, source_height = (int(value) for value in source_size)
    record = {
        "source_size": [source_width, source_height],
        "viewbox": None,
        "scale": None,
        "translate": None,
        "native_canvas_aspect_compatible": False,
        "applicable": False,
        "reason": None,
    }
    viewbox, aspect_rule, reason = _root_viewbox(svg_bytes)
    if viewbox is None:
        record["reason"] = reason
        return record
    origin_x, origin_y, width, height = viewbox
    record["viewbox"] = viewbox
    if source_width <= 0 or source_height <= 0:
        record["reason"] = "source_size_invalid"
        return record
    scale, translate = _native_mapping(
        (width, height), (source_width, source_height))
    record["scale"] = float(scale)
    record["translate"] = [float(translate[0]), float(translate[1])]
    compatible = bool(native_canvas_aspect_compatible(
        width, height, source_width, source_height))
    record["native_canvas_aspect_compatible"] = compatible
    if not compatible:
        record["reason"] = "native_canvas_aspect_incompatible"
    elif origin_x != 0 or origin_y != 0:
        record["reason"] = "viewbox_origin_not_zero"
    elif (aspect_rule is not None
          and " ".join(aspect_rule.split()) not in ("xMidYMid",
                                                    "xMidYMid meet")):
        record["reason"] = "preserve_aspect_ratio_not_default"
    else:
        record["applicable"] = True
    return record


def user_to_native(mapping, x, y):
    """Map one user-unit point onto the native source grid."""
    scale = float(mapping["scale"])
    tx, ty = mapping["translate"]
    return scale * float(x) + float(tx), scale * float(y) + float(ty)


def native_to_user(mapping, x, y):
    """Map one native-pixel point back into user units."""
    scale = float(mapping["scale"])
    tx, ty = mapping["translate"]
    return (float(x) - float(tx)) / scale, (float(y) - float(ty)) / scale


def native_length_to_user(mapping, length):
    """Convert a native-pixel length into user units."""
    return float(length) / float(mapping["scale"])


def _same_subtree(first, second):
    """Element equality ignoring only inter-element whitespace."""
    if (first.tag != second.tag or first.attrib != second.attrib
            or (first.text or "").strip() != (second.text or "").strip()
            or len(first) != len(second)):
        return False
    return all(
        _same_subtree(a, b) and (a.tail or "").strip() == (b.tail or "").strip()
        for a, b in zip(first, second))


def _is_refit_claim(name):
    return name in REFIT_CLAIM_ATTRIBUTES or name.startswith(
        REFIT_CLAIM_PREFIXES)


def _subpath_count(node):
    tag = _local(node.tag)
    if tag == "path":
        return len(re.findall(r"[Mm]", node.get("d") or ""))
    return 1 if tag in SHAPE_TAGS else 0


def _non_geometry_attributes(node, tags):
    excluded = {"id"}
    for tag in tags:
        excluded.update(GEOMETRY_ATTRIBUTES.get(tag, ()))
    return {
        key: value for key, value in node.attrib.items()
        if key not in excluded and not key.startswith(REGULAR_CLAIM_PREFIX)
        and not _is_refit_claim(key)
    }


def check_dom_invariants(before_svg, after_svg):
    """G7: the stage may change only drawable geometry and its own claims.

    Same drawable count and document order, ids kept (new ids only where an
    element had none), every non-geometry attribute byte-equal, nothing
    inside defs/clipPath/mask/pattern/marker/symbol touched, and the same
    subpath count per element.  ``path`` may become another shape tag; refit
    claims may be dropped but never added or changed.
    """
    result = {"accepted": False, "reasons": [], "drawables_before": 0,
              "drawables_after": 0, "changed_drawables": 0, "new_ids": []}
    try:
        before_root = ET.fromstring(before_svg)
        after_root = ET.fromstring(after_svg)
    except ET.ParseError as exc:
        result["reasons"].append(f"svg_unparseable: {exc}"[:200])
        return result
    reasons = []

    def visit(before, after, where):
        before_tag, after_tag = _local(before.tag), _local(after.tag)
        if before_tag in PROTECTED_CONTAINERS or after_tag in PROTECTED_CONTAINERS:
            if not _same_subtree(before, after):
                reasons.append(f"protected_container_changed:{where}")
            return
        if before_tag in DRAWABLE_TAGS:
            result["drawables_before"] += 1
        if after_tag in DRAWABLE_TAGS:
            result["drawables_after"] += 1
        if before_tag in DRAWABLE_TAGS or after_tag in DRAWABLE_TAGS:
            if before_tag != after_tag and not (
                    before_tag == "path" and after_tag in SHAPE_TAGS):
                reasons.append(
                    f"drawable_tag_changed:{where}:{before_tag}->{after_tag}")
            before_id, after_id = before.get("id"), after.get("id")
            if before_id is not None and after_id != before_id:
                reasons.append(f"id_changed:{where}")
            elif before_id is None and after_id is not None:
                result["new_ids"].append(after_id)
            tags = (before_tag, after_tag)
            if (_non_geometry_attributes(before, tags)
                    != _non_geometry_attributes(after, tags)):
                reasons.append(f"non_geometry_attribute_changed:{where}")
            for key, value in after.attrib.items():
                if _is_refit_claim(key) and before.get(key) != value:
                    reasons.append(f"refit_claim_added_or_changed:{where}")
            if _subpath_count(before) != _subpath_count(after):
                reasons.append(f"subpath_count_changed:{where}")
            if before.attrib != after.attrib or before_tag != after_tag:
                result["changed_drawables"] += 1
        else:
            if before_tag != after_tag:
                reasons.append(f"element_changed:{where}:{before_tag}->{after_tag}")
                return
            if before.attrib != after.attrib:
                reasons.append(f"non_drawable_attributes_changed:{where}")
            if (before.text or "").strip() != (after.text or "").strip():
                reasons.append(f"text_changed:{where}")
        if len(before) != len(after):
            reasons.append(f"child_count_changed:{where}")
            return
        for index, (first, second) in enumerate(zip(before, after)):
            visit(first, second, f"{where}/{_local(first.tag)}[{index}]")

    visit(before_root, after_root, "svg")
    seen = {}
    for node in after_root.iter():
        identifier = node.get("id")
        if identifier is not None:
            seen[identifier] = seen.get(identifier, 0) + 1
    duplicates = sorted(key for key, count in seen.items() if count > 1)
    if duplicates:
        reasons.append("duplicate_ids:" + ",".join(duplicates[:10]))
    result["reasons"] = reasons[:50]
    result["reason_count"] = len(reasons)
    result["accepted"] = not reasons
    return result


def _caps(caps):
    merged = dict(DEFAULT_CAPS)
    for key, value in dict(caps or {}).items():
        if key not in DEFAULT_CAPS:
            raise ValueError(f"unknown shape-regularization cap: {key}")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"shape-regularization cap {key} must be a "
                             "non-negative integer")
        merged[key] = value
    return merged


def new_report(*, before_sha256=None, caps=DEFAULT_CAPS,
               maximum_seconds=MAXIMUM_SECONDS, generators=()):
    """Return the report skeleton; ``status`` is set before it is returned."""
    seconds = float(maximum_seconds)
    return {
        "schema": SCHEMA,
        "status": None,
        "reason": None,
        "level": LEVEL,
        "units": None,
        "applicability": None,
        "tolerance_policy": tolerance_policy(),
        "guard_policy": guard_policy(),
        "caps": dict(caps),
        "safety_stop_seconds": seconds if math.isfinite(seconds) else None,
        "work_counters": {
            "transactions_screened": 0,
            "transactions_accepted": 0,
            "window_pixels_screened": 0,
            "render_pixels": 0,
            "subset_probes": 0,
        },
        "generators": [getattr(generator, "name", type(generator).__name__)
                       for generator in generators],
        "eligible": {},
        "candidates": [],
        "transactions": [],
        "committed": [],
        "kept_drawn": [],
        "undecidable": [],
        "rejected_by_guard": [],
        "not_attempted": [],
        "hints": [],
        "guards": {name: None for name in ("G2", "G3", "G4", "G5", "G6", "G7")},
        "subset_search": None,
        "before_sha256": before_sha256,
        "after_sha256": None,
        "elapsed_seconds": None,
    }


# --------------------------------------------------------------------------
# Decision interface (PLAN 2.4-2.5) and the generator protocol (2.6).
# --------------------------------------------------------------------------

EVIDENCE_FIELDS = ("f_valid", "sigma", "w", "max_dev", "A3")
REASON_EVIDENCE_INVALID = "evidence_invalid"
REASON_TAU_MISMATCH = "tau_mismatch"
TAU_AGREEMENT_PX = 1e-9


def tolerance(spread_px, sigma_px):
    """Return tau in native px for edge spread ``w`` and noise ``sigma``.

    ``tau = clamp(0.5 * max(1, w / 0.29) + 3 * sigma, 0.5, 1.0)`` (PLAN 2.4).
    """
    value = (TAU_BASE_PX * max(1.0, float(spread_px) / CRISP_EDGE_SPREAD_PX)
             + TAU_NOISE_FACTOR * float(sigma_px))
    return min(TAU_MAXIMUM_PX, max(TAU_MINIMUM_PX, value))


def decide(evidence):
    """Apply the decision rule of PLAN 2.5 to one profile's statistics.

    ``evidence`` holds ``f_valid``, ``sigma``, ``w``, ``max_dev`` and ``A3``
    in native px, as the evidence engine of PLAN 2.4 measures them.  tau is
    recomputed here, so G1 never trusts a generator's own verdict; a ``tau``
    the generator states must agree with it.  Returns ``verdict``,
    ``reason``, ``tau`` and ``ratio`` (``max_dev / tau``).
    """
    invalid = {"verdict": VERDICT_UNDECIDABLE,
               "reason": REASON_EVIDENCE_INVALID, "tau": None, "ratio": None}
    if not isinstance(evidence, collections.abc.Mapping):
        return invalid
    values = {}
    for name in EVIDENCE_FIELDS:
        value = evidence.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return invalid
        values[name] = float(value)
    if (not all(math.isfinite(value) for value in values.values())
            or not 0.0 <= values["f_valid"] <= 1.0
            or min(values["sigma"], values["w"], values["max_dev"],
                   values["A3"]) < 0):
        return invalid
    tau = tolerance(values["w"], values["sigma"])
    ratio = values["max_dev"] / tau
    claimed = evidence.get("tau")
    if claimed is not None and (
            isinstance(claimed, bool) or not isinstance(claimed, (int, float))
            or not abs(float(claimed) - tau) <= TAU_AGREEMENT_PX):
        return {"verdict": VERDICT_UNDECIDABLE, "reason": REASON_TAU_MISMATCH,
                "tau": tau, "ratio": ratio}
    if values["f_valid"] < F_VALID_MINIMUM:
        verdict, reason = VERDICT_UNDECIDABLE, REASON_INSUFFICIENT_EDGE_EVIDENCE
    elif values["max_dev"] <= tau:
        if PROTECT_SUBTAU_SYSTEMATIC and values["A3"] > (
                TAU_NOISE_FACTOR * values["sigma"]
                + SUBTAU_SYSTEMATIC_MARGIN_PX):
            verdict, reason = VERDICT_KEEP_DRAWN, REASON_SYSTEMATIC_DEVIATION
        else:
            verdict, reason = VERDICT_ACCEPT, None
    elif values["A3"] > tau:
        verdict, reason = VERDICT_KEEP_DRAWN, REASON_SYSTEMATIC_DEVIATION
    else:
        verdict, reason = VERDICT_UNDECIDABLE, REASON_DEVIATION_NOT_SYSTEMATIC
    return {"verdict": verdict, "reason": reason, "tau": tau, "ratio": ratio}


@dataclasses.dataclass(frozen=True)
class ElementEdit:
    """Declarative edit of one element (PLAN 2.7).

    ``tag`` is a new local tag name or ``None``; ``remove`` names attributes
    to drop, then ``attributes`` sets values in order.  The engine applies
    edits to its own copy of the document and judges the result with G7e
    and G7; generators never touch the live document.
    """

    tag: typing.Optional[str] = None
    attributes: typing.Mapping[str, str] = dataclasses.field(
        default_factory=dict)
    remove: typing.Tuple[str, ...] = ()

    def apply(self, node):
        """Apply the edit to one element in place."""
        if self.tag is not None:
            tag = str(self.tag)
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", tag):
                raise ValueError(f"invalid element tag {tag!r}")
            namespace = node.tag[:node.tag.index("}") + 1] if (
                node.tag.startswith("{")) else ""
            node.tag = namespace + tag
        for name in self.remove:
            node.attrib.pop(str(name), None)
        for name, value in self.attributes.items():
            node.set(str(name), str(value))


@dataclasses.dataclass(frozen=True)
class SubChange:
    """One generator change: edits of one element or of one seam class.

    Tolerance sub-changes carry the profile statistics ``evidence`` that G1
    judges with ``decide``.  Exact sub-changes (``exact=True``) are proven by
    native render equality instead and form the separate, all-or-nothing
    ``shape_regularization_exact`` sub-transaction.
    """

    kind: str
    edits: typing.Mapping[int, ElementEdit]
    evidence: typing.Optional[typing.Mapping[str, float]] = None
    exact: bool = False
    designer_anchors_saved: int = 0
    record: typing.Mapping[str, object] = dataclasses.field(
        default_factory=dict)


@dataclasses.dataclass
class Proposal:
    """What one generator returns from ``propose(document)``.

    ``eligible`` counts skipped elements by skip reason; ``candidates``,
    ``hints``, ``kept_drawn`` and ``undecidable`` are report rows (PLAN 2.8).
    A generator may also return a plain sequence of ``SubChange``.
    """

    sub_changes: list = dataclasses.field(default_factory=list)
    candidates: list = dataclasses.field(default_factory=list)
    eligible: dict = dataclasses.field(default_factory=dict)
    hints: list = dataclasses.field(default_factory=list)
    kept_drawn: list = dataclasses.field(default_factory=list)
    undecidable: list = dataclasses.field(default_factory=list)


class Document:
    """Read-only view of the stage input that generators propose against.

    Element keys are positions in ``root.iter()`` document order.  They stay
    valid for the whole stage because no transaction adds, removes or moves
    an element (G7).  Each generator gets its own parse.
    """

    def __init__(self, svg_bytes, native_mapping, source_rgba, reference_rgba,
                 paper):
        self.svg_bytes = bytes(svg_bytes)
        self.root = ET.fromstring(self.svg_bytes)
        self.nodes = tuple(self.root.iter())
        self._parents = {child: parent for parent in self.nodes
                         for child in parent}
        self.native_mapping = dict(native_mapping)
        self.source_rgba = source_rgba
        self.reference_rgba = reference_rgba
        self.paper = paper

    def ancestors(self, key):
        """Ancestors of one element, root first."""
        chain = []
        node = self.nodes[key]
        while node in self._parents:
            node = self._parents[node]
            chain.append(node)
        return chain[::-1]

    def shapes(self):
        """Yield ``(key, node, ancestors)`` of shapes a transaction may edit."""
        for key, node in enumerate(self.nodes):
            if key and _local(node.tag) in SHAPE_TAGS:
                ancestors = self.ancestors(key)
                if not any(_local(owner.tag) in _UNEDITABLE_CONTAINERS
                           for owner in ancestors):
                    yield key, node, ancestors

    def native_bounds(self, key):
        """Conservative native float bounds of one element, or ``None``."""
        import source_scene_window as ssw

        return ssw.element_native_bounds(self.nodes[key], self.ancestors(key),
                                         self.native_mapping)


_UNEDITABLE_CONTAINERS = PROTECTED_CONTAINERS | {"metadata"}


@dataclasses.dataclass
class StageContext:
    """Everything the transaction engine may use; built after the snapshot."""

    svg_path: Path
    original_bytes: bytes
    source_png: Path
    reference_png: Path
    source_rgba: object
    reference_rgba: object
    paper: dict
    native_mapping: dict
    guards: dict
    generators: tuple
    caps: dict
    maximum_seconds: float
    started: float
    report: dict

    def safety_stop_reached(self):
        """Wall-clock safety stop only; no decision may depend on the clock."""
        return time.monotonic() - self.started >= self.maximum_seconds


def _source_size_from_header(source_png):
    """Read the source dimensions without decoding its pixels."""
    from PIL import Image

    with Image.open(source_png) as image:
        width, height = image.size
    return int(width), int(height)


def _document_applicability(svg_bytes, source_png, reference_png,
                            native_mapping, report):
    """Return ``(reason, source, reference, paper)``; reason None = applicable.

    The order matters: the pixel budget is read from the source header and
    the mapping from the SVG root before any source pixel is decoded.
    """
    import numpy as np
    from PIL import Image
    from source_scene_guard import (MAX_SCENE_PIXELS, MAX_SCENE_SIDE,
                                    _source_masks)

    width, height = _source_size_from_header(source_png)
    applicability = {"source_size": [width, height]}
    report["applicability"] = applicability
    within_budget = (0 < width <= MAX_SCENE_SIDE and 0 < height <= MAX_SCENE_SIDE
                     and width * height <= MAX_SCENE_PIXELS)
    applicability["source_pixel_budget"] = {
        "pixels": width * height, "maximum_pixels": MAX_SCENE_PIXELS,
        "maximum_side": MAX_SCENE_SIDE, "within_budget": within_budget,
        "checked_from": "png_header"}
    if not within_budget:
        return NOT_APPLICABLE_SOURCE_PIXEL_BUDGET, None, None, None

    expected = native_mapping_record(svg_bytes, (width, height))
    for key in ("source_size", "viewbox", "scale", "translate",
                "native_canvas_aspect_compatible", "applicable"):
        if (native_mapping or {}).get(key) != expected[key]:
            raise ValueError(f"native_mapping_mismatch:{key}")
    report["units"] = {
        "scale": expected["scale"],
        "translate": expected["translate"],
        "source_size": expected["source_size"],
        "viewbox": expected["viewbox"],
        "native_canvas_aspect_compatible":
            expected["native_canvas_aspect_compatible"],
        "mapping_applicable": expected["applicable"],
        "mapping_reason": expected["reason"],
    }
    if not expected["applicable"]:
        return NOT_APPLICABLE_ALIGNMENT, None, None, None

    with Image.open(source_png) as image:
        source = np.asarray(image.convert("RGBA"))
    minimum_alpha = int(source[:, :, 3].min())
    applicability["source_minimum_alpha"] = minimum_alpha
    if minimum_alpha < SOURCE_OPAQUE_ALPHA_MINIMUM:
        return NOT_APPLICABLE_SOURCE_NOT_OPAQUE, source, None, None

    with Image.open(reference_png) as image:
        reference = np.asarray(image.convert("RGBA"))
    if reference.shape != source.shape:
        raise ValueError("processed_reference_size_mismatch")
    _foreground, _background, evidence, paper = _source_masks(source, reference)
    applicability["paper"] = evidence
    if not evidence.get("confident"):
        return NOT_APPLICABLE_PAPER_NOT_CONFIDENT, source, reference, None
    return None, source, reference, {
        "evidence": evidence,
        "rgb": [float(value) for value in paper],
    }


# --------------------------------------------------------------------------
# Transaction engine (PLAN 2.6).
# --------------------------------------------------------------------------

SUBSET_SEARCH_SCHEMA = "ai-vector-cleanroom.shape-regularization-subset-search/v1"
DOCUMENT_GUARDS = ("G3", "G4", "G5", "G6", "G7")
EXACT_GUARDS = ("G4_exact", "G5", "G7")
MAXIMUM_REPORTED_REASONS = 50
MAXIMUM_REPORTED_VALUE_CHARS = 160
_GUARD_DIGEST_KEYS = ("accepted", "status", "reason", "reasons", "triggered_by",
                      "error", "failing_rois", "stage", "tolerance_px",
                      "reason_count")


class _SafetyStop(Exception):
    """The wall-clock safety stop was reached; nothing is committed."""


class _ProbeCap(Exception):
    """The subset search reached ``maximum_subset_probes``."""


def _json_safe(value):
    """Plain JSON values only (numpy scalars and arrays become Python)."""
    if isinstance(value, collections.abc.Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value, key=repr)]
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return repr(value)[:200]


def _short(value):
    text = str(value)
    if len(text) <= MAXIMUM_REPORTED_VALUE_CHARS:
        return text
    return {"sha256": _sha(text.encode("utf-8")), "length": len(text)}


def _edit_record(edit):
    return {"tag": edit.tag,
            "attributes": {str(name): _short(value)
                           for name, value in edit.attributes.items()},
            "remove": [str(name) for name in edit.remove]}


def _state(node):
    return node.tag, dict(node.attrib)


def _set_state(node, state):
    tag, attributes = state
    node.tag = tag
    node.attrib.clear()
    node.attrib.update(attributes)


def _state_element(state):
    tag, attributes = state
    return ET.Element(tag, dict(attributes))


def _serialize(root):
    """UTF-8 bytes with an XML declaration, as the other SVG stages write."""
    ET.register_namespace("", _SVG_NS)
    ET.register_namespace("inkscape", _INKSCAPE_NS)
    output = io.BytesIO()
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output.getvalue()


def _canonical_geometry(node):
    tag = _local(node.tag)
    geometry = {name: node.get(name) for name in GEOMETRY_ATTRIBUTES.get(tag, ())
                if node.get(name) is not None}
    return json.dumps({"tag": tag, "geometry": geometry}, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _slug(kind):
    return re.sub(r"[^a-z0-9]+", "-", str(kind).lower()).strip("-") or "shape"


def _intersects(first, second):
    return (first[0] < second[2] and second[0] < first[2]
            and first[1] < second[3] and second[1] < first[3])


def _guard_digest(result):
    return {key: result[key] for key in _GUARD_DIGEST_KEYS if key in result}


def _holes_correspond(before_alpha, after_alpha, threshold):
    """True when the holes at ``threshold`` pair one to one by overlap.

    Holes are ``source_scene_guard._holes`` (4-connected, border-touching
    components excluded) and are paired by direct spatial overlap, as
    ``source_scene_guard._hole_correspondence`` pairs them.
    """
    import numpy as np
    from source_scene_guard import _holes

    before_labels, before_kept = _holes(before_alpha, threshold)
    after_labels, after_kept = _holes(after_alpha, threshold)
    before_ids = {int(value) for value in np.flatnonzero(before_kept)}
    after_ids = {int(value) for value in np.flatnonzero(after_kept)}
    if len(before_ids) != len(after_ids):
        return False
    both = before_kept[before_labels] & after_kept[after_labels]
    radix = len(after_kept)
    keys = np.unique(before_labels[both].astype(np.int64) * radix
                     + after_labels[both])
    firsts = collections.Counter(int(key) // radix for key in keys)
    seconds = collections.Counter(int(key) % radix for key in keys)
    return (set(firsts) == before_ids and set(seconds) == after_ids
            and all(count == 1 for count in firsts.values())
            and all(count == 1 for count in seconds.values()))


def _roi_ledger(current_rgba, source_rgba, window, after_window, rois,
                original_costs):
    """G2's ROI ledger: each ROI's cost once this transaction is pasted in.

    ``current_rgba`` is the native map of the accumulated document and
    ``after_window`` the transaction's render of ``window``.  Every row
    holds the ROI's cost on that map and on the original render, with the
    ROI formula of ``source_scene_guard`` (386-389); the transaction passes
    only when no cost rose by more than ``ROI_COST_EPSILON``.
    """
    import numpy as np
    import source_scene_window as ssw

    rows = []
    wx0, wy0, wx1, wy1 = window
    for roi in rois:
        x0, y0, x1, y1 = roi
        patch = np.array(current_rgba[y0:y1, x0:x1], copy=True)
        ox0, oy0 = max(x0, wx0), max(y0, wy0)
        ox1, oy1 = min(x1, wx1), min(y1, wy1)
        if ox0 < ox1 and oy0 < oy1:
            patch[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = after_window[
                oy0 - wy0:oy1 - wy0, ox0 - wx0:ox1 - wx0]
        now = ssw.roi_cost(patch, ssw.crop(source_rgba, roi),
                           (0, 0, x1 - x0, y1 - y0))
        original = original_costs[tuple(roi)]
        rows.append({"roi_xyxy": list(roi), "original": original, "now": now,
                     "nonregression": now <= original + ROI_COST_EPSILON})
    return rows


@dataclasses.dataclass
class _Unit:
    """One transaction, or the exact sub-transaction, and its outcome."""

    index: int
    changes: list
    exact: bool = False
    accepted: bool = False
    states: dict = dataclasses.field(default_factory=dict)
    kinds: dict = dataclasses.field(default_factory=dict)
    window: typing.Optional[tuple] = None
    ratio: float = 0.0
    anchors_saved: int = 0
    record: dict = dataclasses.field(default_factory=dict)


class _Engine:
    """Transactions, guards, subset search and commit of one document."""

    def __init__(self, context):
        import numpy as np
        import source_scene_window as ssw
        from execution_control import ConversionInterrupted

        self.np = np
        self.ssw = ssw
        self.interrupted = ConversionInterrupted
        self.context = context
        self.report = context.report
        self.counters = self.report["work_counters"]
        self.caps = context.caps
        self.mapping = context.native_mapping
        self.source = context.source_rgba
        self.reference = context.reference_rgba
        self.width, self.height = ssw.native_size(self.mapping)
        # The accumulated document: accepted transactions are applied here.
        self.root = ET.fromstring(context.original_bytes)
        self.nodes = list(self.root.iter())
        self.original_tags = [_local(node.tag) for node in self.nodes]
        self.original_ids = [node.get("id") for node in self.nodes]
        parents = {child: parent for parent in self.nodes for child in parent}
        self.ancestors = []
        for node in self.nodes:
            chain = []
            while node in parents:
                node = parents[node]
                chain.append(node)
            self.ancestors.append(chain[::-1])
        self.units = []
        self.exact_unit = None
        self.original_costs = {}
        self.evaluations = []
        self.files = 0
        self.g2 = {
            "screened_attempts": 0, "accepted_attempts": 0,
            "rejected_attempts": 0, "reason_counts": {},
            "window_render_modes": {}, "fallback_reasons": {},
            "ledger_rejections": 0, "pasted_map_matches_final_render": None,
            "paper_ring_rgb": None,
            "scope": "padded_window_strict_screen_is_a_filter_g3_is_authoritative",
        }

    # -- control -----------------------------------------------------------

    def check_stop(self):
        if self.context.safety_stop_reached():
            raise _SafetyStop()

    def run(self):
        self.check_stop()
        changes = self.collect()
        if not changes:
            self.report.update(status="no_candidates", reason="no_proposals")
            return
        self.form_units(changes)
        # The live SVG may be committed inside this block, so a file another
        # process still holds open must not turn its cleanup into an error.
        with tempfile.TemporaryDirectory(prefix="avc-regular-",
                                         ignore_cleanup_errors=True) as temp:
            self.temp = Path(temp)
            self.original_path = self.temp / "original.svg"
            self.original_path.write_bytes(self.context.original_bytes)
            self.original_rgba = self.ssw.full_render(
                self.context.original_bytes.decode("utf-8"), self.mapping)
            self.current_rgba = self.original_rgba.copy()
            self.paper_rgb = self.ssw.paper_ring_rgb(self.source,
                                                     self.reference)
            if self.paper_rgb is None:
                raise RuntimeError("shape-regularization paper ring unavailable")
            self.g2["paper_ring_rgb"] = list(self.paper_rgb)
            self.screen_all()
            self.finish()

    # -- proposals and transactions ------------------------------------------

    def collect(self):
        """Gather every generator's proposal; sub-changes keep their order."""
        changes = []
        report = self.report
        for generator in self.context.generators:
            name = str(getattr(generator, "name", type(generator).__name__))
            document = Document(self.context.original_bytes, self.mapping,
                                self.source, self.reference, self.context.paper)
            proposed = generator.propose(document)
            proposal = (proposed if isinstance(proposed, Proposal)
                        else Proposal(sub_changes=list(proposed or ())))
            for reason, count in dict(proposal.eligible or {}).items():
                report["eligible"][str(reason)] = (
                    report["eligible"].get(str(reason), 0) + int(count))
            for field in ("candidates", "hints", "kept_drawn", "undecidable"):
                report[field].extend(_json_safe(list(
                    getattr(proposal, field) or ())))
            for change in proposal.sub_changes or ():
                if not isinstance(change, SubChange):
                    raise TypeError(f"generator {name} proposed "
                                    f"{type(change).__name__}, not SubChange")
                if (not isinstance(change.edits, collections.abc.Mapping)
                        or not change.edits or any(
                            isinstance(key, bool) or not isinstance(key, int)
                            or not isinstance(edit, ElementEdit)
                            for key, edit in change.edits.items())):
                    raise TypeError(f"generator {name} proposed a sub-change "
                                    "without element-key edits")
                changes.append((len(changes), name, change))
        return changes

    def form_units(self, changes):
        """Exact sub-transaction first, then transactions in document order.

        Tolerance sub-changes that edit a common element are merged into one
        atomic transaction (union-find), so an element belongs to at most one
        transaction and a seam class moves as a whole.
        """
        exact = [item for item in changes if item[2].exact]
        tolerant = [item for item in changes if not item[2].exact]
        if exact:
            self.exact_unit = _Unit(index=0, changes=exact, exact=True)
            self.units.append(self.exact_unit)
        parent = list(range(len(tolerant)))

        def find(position):
            while parent[position] != position:
                parent[position] = parent[parent[position]]
                position = parent[position]
            return position

        owner = {}
        for position, (_index, _name, change) in enumerate(tolerant):
            for key in change.edits:
                if key in owner:
                    first, second = find(position), find(owner[key])
                    if first != second:
                        parent[max(first, second)] = min(first, second)
                else:
                    owner[key] = position
        groups = {}
        for position, item in enumerate(tolerant):
            groups.setdefault(find(position), []).append(item)
        for group in sorted(groups.values(), key=lambda items: (
                min(key for _i, _n, change in items for key in change.edits),
                items[0][0])):
            self.units.append(_Unit(index=len(self.units), changes=group))
        for unit in self.units:
            unit.record = self.unit_record(unit)
            self.report["transactions"].append(unit.record)

    def member_record(self, key):
        """Identity of one member in the input document."""
        known = 0 <= key < len(self.nodes)
        return {"element_index": key,
                "id": self.original_ids[key] if known else None,
                "tag": self.original_tags[key] if known else None}

    def unit_record(self, unit):
        members = sorted({key for _i, _n, change in unit.changes
                          for key in change.edits})
        rows = []
        for index, name, change in unit.changes:
            rows.append({
                "index": index, "generator": name, "kind": str(change.kind),
                "exact": bool(change.exact), "elements": sorted(change.edits),
                "edits": {str(key): _edit_record(edit)
                          for key, edit in sorted(change.edits.items())},
                "designer_anchors_saved": int(change.designer_anchors_saved),
                "evidence": (None if change.evidence is None
                             else _json_safe(dict(change.evidence))),
                "decision": None if change.exact else decide(change.evidence),
                "record": _json_safe(dict(change.record or {})),
            })
        return {"index": unit.index, "exact": unit.exact,
                "stage_name": EXACT_STAGE_NAME if unit.exact else STAGE_NAME,
                "members": [self.member_record(key) for key in members],
                "sub_changes": rows, "window": None, "roi": None,
                "attempts": [], "outcome": "pending", "cap": None}

    # -- per-transaction checks ----------------------------------------------

    def editable(self, key):
        if isinstance(key, bool) or not isinstance(key, int) or not (
                0 < key < len(self.nodes)):
            return False
        if _local(self.nodes[key].tag) not in SHAPE_TAGS:
            return False
        return not any(_local(owner.tag) in _UNEDITABLE_CONTAINERS
                       for owner in self.ancestors[key])

    def after_states(self, active):
        """Apply the active sub-changes to copies of their members.

        The engine drops refit claims and adds the schema claim (PLAN 2.7).
        Returns ``(members, states, kinds, problems)``.
        """
        members = sorted({key for _i, _n, change in active
                          for key in change.edits})
        problems = [f"member_not_editable:{key}" for key in members
                    if not self.editable(key)]
        if problems:
            return members, None, {}, problems
        work = {key: ET.Element(self.nodes[key].tag,
                                dict(self.nodes[key].attrib))
                for key in members}
        kinds = {}
        for _index, _name, change in active:
            for key, edit in change.edits.items():
                kinds.setdefault(key, str(change.kind))
                try:
                    edit.apply(work[key])
                except (TypeError, ValueError, AttributeError) as exc:
                    problems.append(f"edit_invalid:{key}:{type(exc).__name__}")
        for element in work.values():
            for name in [name for name in element.attrib if _is_refit_claim(name)]:
                del element.attrib[name]
            element.set(SCHEMA_CLAIM_ATTRIBUTE, CLAIM_SCHEMA)
        states = {key: _state(element) for key, element in work.items()}
        return members, states, kinds, problems

    def element_invariants(self, members, after):
        """G7e: same id, non-geometry attributes and subpaths per element."""
        reasons = []
        for key in members:
            before = self.nodes[key]
            element = _state_element(after[key])
            before_tag, after_tag = _local(before.tag), _local(element.tag)
            if after_tag != before_tag and not (
                    before_tag == "path" and after_tag in SHAPE_TAGS):
                reasons.append(
                    f"tag_change_not_allowed:{key}:{before_tag}->{after_tag}")
            if before.get("id") != element.get("id"):
                reasons.append(f"id_changed:{key}")
            tags = (before_tag, after_tag)
            if (_non_geometry_attributes(before, tags)
                    != _non_geometry_attributes(element, tags)):
                reasons.append(f"non_geometry_attribute_changed:{key}")
            if any(_is_refit_claim(name) for name in element.attrib):
                reasons.append(f"refit_claim_added_or_changed:{key}")
            if _subpath_count(before) != _subpath_count(element):
                reasons.append(f"subpath_count_changed:{key}")
            try:
                readable = bool(self.ssw.element_user_points(element))
            except (ValueError, TypeError, IndexError):
                readable = False
            if not readable:
                reasons.append(f"geometry_unreadable:{key}")
        return reasons

    def window_for(self, members, after):
        """Union of the members' before and after native bounds, padded.

        2 px for antialiasing plus 4 px of ROI margin, clipped to the
        canvas; an element without a conservative bound gives the canvas.
        """
        pad = WINDOW_ANTIALIAS_PADDING_PX + WINDOW_ROI_MARGIN_PX
        canvas = (0, 0, self.width, self.height)
        boxes = []
        for key in members:
            for element in (self.nodes[key], _state_element(after[key])):
                bounds = self.ssw.element_native_bounds(
                    element, self.ancestors[key], self.mapping)
                if bounds is None:
                    return canvas
                boxes.append(self.ssw.round_out(bounds))
        window = (max(0, min(box[0] for box in boxes) - pad),
                  max(0, min(box[1] for box in boxes) - pad),
                  min(self.width, max(box[2] for box in boxes) + pad),
                  min(self.height, max(box[3] for box in boxes) + pad))
        if window[0] >= window[2] or window[1] >= window[3]:
            return canvas
        return window

    def isolated_text(self, key, state):
        """One element alone, with its ancestors and defs, as SVG text."""
        root = ET.Element(self.root.tag, dict(self.root.attrib))
        for child in self.root:
            if _local(child.tag) == "defs":
                root.append(copy.deepcopy(child))
        parent = root
        for owner in self.ancestors[key][1:]:
            parent = ET.SubElement(parent, owner.tag, dict(owner.attrib))
        parent.append(_state_element(state))
        return _serialize(root).decode("utf-8")

    def isolated_renders(self, members, after, window):
        """G7e's renders: every changed compound member alone, before and after.

        Returns ``[(key, [(text, plan), (text, plan)])]``; each plan is the
        ``viewport_render_plan`` of that text for ``window``, so the render
        can be charged before it is made.
        """
        rows = []
        for key in members:
            element = _state_element(after[key])
            if (_subpath_count(element) < 2 or _canonical_geometry(element)
                    == _canonical_geometry(self.nodes[key])):
                continue
            renders = []
            for state in (_state(self.nodes[key]), after[key]):
                text = self.isolated_text(key, state)
                renders.append((text, self.ssw.viewport_render_plan(
                    text, self.mapping, window)))
            rows.append((key, renders))
        return rows

    def hole_invariants(self, isolated, window):
        """G7e for compound members: holes pair one to one at 32/128/224."""
        reasons = []
        for key, renders in isolated:
            before_alpha, after_alpha = [
                self.ssw.window_render(text, self.mapping, window,
                                       plan=plan)[:, :, 3]
                for text, plan in renders]
            for threshold in ALPHA_THRESHOLDS:
                if not _holes_correspond(before_alpha, after_alpha, threshold):
                    reasons.append(
                        f"hole_correspondence_changed:{key}:{threshold}")
        return reasons

    def accepted_units(self):
        return [unit for unit in self.units if unit.accepted and not unit.exact]

    def note_g2(self, info, reasons, ledger_failed, accepted):
        g2 = self.g2
        g2["screened_attempts"] += 1
        g2["accepted_attempts" if accepted else "rejected_attempts"] += 1
        mode = str(info.get("mode"))
        g2["window_render_modes"][mode] = g2["window_render_modes"].get(mode, 0) + 1
        if info.get("fallback_reason"):
            reason = str(info["fallback_reason"])
            g2["fallback_reasons"][reason] = g2["fallback_reasons"].get(reason, 0) + 1
        for reason in reasons:
            kind = reason.split(":", 1)[0]
            g2["reason_counts"][kind] = g2["reason_counts"].get(kind, 0) + 1
        if ledger_failed:
            g2["ledger_rejections"] += 1

    def attempt(self, unit, active, number):
        """One attempt of one transaction: G1, G7e, then G2.

        Returns ``(record, outcome)``; outcome is ``"accepted"``, ``"cap"``
        (a work cap would be exceeded; ``record["reasons"]`` names it) or
        ``None`` (rejected).  Before its first render the attempt is charged
        its window pixels and its render pixels: every window render it may
        make, at the size it renders, plus the ROIs its ledger re-costs.
        """
        record = {"attempt": number,
                  "sub_changes": [index for index, _n, _c in active],
                  "accepted": False, "gate": None, "reasons": []}
        decisions = [{"sub_change": index, **decide(change.evidence)}
                     for index, _name, change in active]
        record["G1"] = decisions
        failed = [row for row in decisions if row["verdict"] != VERDICT_ACCEPT]
        if failed:
            record.update(gate="G1", reasons=[
                f"sub_change_{row['sub_change']}:{row['verdict']}:{row['reason']}"
                for row in failed])
            return record, None
        members, after, kinds, problems = self.after_states(active)
        reasons = problems or self.element_invariants(members, after)
        if reasons:
            record.update(gate="G7e", reasons=reasons[:MAXIMUM_REPORTED_REASONS])
            return record, None
        window = self.window_for(members, after)
        area = (window[2] - window[0]) * (window[3] - window[1])
        saved = {key: _state(self.nodes[key]) for key in members}
        try:
            for key in members:
                _set_state(self.nodes[key], after[key])
            after_text = _serialize(self.root).decode("utf-8")
        finally:
            for key in members:
                _set_state(self.nodes[key], saved[key])
        plan = self.ssw.viewport_render_plan(after_text, self.mapping, window)
        isolated = self.isolated_renders(members, after, window)
        rois = [tuple(other.window) for other in self.accepted_units()
                if _intersects(other.window, window)]
        rois.append(tuple(window))
        plans = [plan] + [item for _key, renders in isolated
                          for _text, item in renders]
        charge = (sum(self.ssw.rendered_pixels(item, self.mapping)
                      for item in plans)
                  + sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rois))
        record.update(window=list(window), roi=list(window), window_pixels=area,
                      render_pixels=charge)
        for counter, cap, amount in (
                ("window_pixels_screened", "maximum_screen_pixels", area),
                ("render_pixels", "maximum_render_pixels", charge)):
            if self.counters[counter] + amount > self.caps[cap]:
                record.update(gate="cap", reasons=[cap])
                return record, "cap"
        self.counters["render_pixels"] += charge
        reasons = self.hole_invariants(isolated, window)
        if reasons:
            record.update(gate="G7e", reasons=reasons[:MAXIMUM_REPORTED_REASONS])
            return record, None
        info = {}
        after_window = self.ssw.window_render(after_text, self.mapping, window,
                                              info=info, plan=plan)
        before_window = self.ssw.crop(self.current_rgba, window)
        self.counters["window_pixels_screened"] += area
        screen = self.ssw.screen_window(before_window, after_window, self.source,
                                        self.reference, window, window,
                                        paper_rgb=self.paper_rgb)
        for roi in rois:
            if roi not in self.original_costs:
                self.original_costs[roi] = self.ssw.roi_cost(
                    self.original_rgba, self.source, roi)
        ledger = _roi_ledger(self.current_rgba, self.source, window,
                             after_window, rois, self.original_costs)
        ledger_failures = [row for row in ledger if not row["nonregression"]]
        reasons = list(screen.get("reasons") or [])
        if not screen.get("accepted") and not reasons:
            reasons.append(str(screen.get("status") or "screen_rejected"))
        reasons += [f"roi_ledger_cost_increased:{row['roi_xyxy']}"
                    for row in ledger_failures]
        record.update(
            window_render={key: info.get(key) for key in
                           ("mode", "region", "fallback_reason")},
            screen=self.ssw.summarize_scene_result(screen),
            ledger=_json_safe(ledger))
        accepted = not reasons
        self.note_g2(info, reasons, bool(ledger_failures), accepted)
        if not accepted:
            record.update(gate="G2", reasons=reasons[:MAXIMUM_REPORTED_REASONS])
            return record, None
        for key in members:
            _set_state(self.nodes[key], after[key])
        if info.get("full") is not None:
            self.current_rgba = info["full"]
        else:
            x0, y0, x1, y1 = window
            self.current_rgba[y0:y1, x0:x1] = after_window
        unit.accepted = True
        unit.states, unit.kinds, unit.window = after, kinds, window
        unit.ratio = max(row["ratio"] for row in decisions)
        unit.anchors_saved = sum(int(change.designer_anchors_saved)
                                 for _i, _n, change in active)
        record["accepted"] = True
        return record, "accepted"

    def screen_unit(self, unit):
        """Attempts of one transaction, each retry without its worst change.

        Returns ``(cap, entered)``: the cap that stopped screening or None,
        and whether any attempt ran past the cap check.
        """
        active = list(unit.changes)
        entered = False
        for number in range(MAXIMUM_RETRIES_PER_TRANSACTION + 1):
            self.check_stop()
            record, outcome = self.attempt(unit, active, number)
            unit.record["attempts"].append(record)
            if outcome == "cap":
                return record["reasons"][0], entered
            entered = True
            if (outcome == "accepted" or len(active) < 2
                    or number == MAXIMUM_RETRIES_PER_TRANSACTION):
                break

            def rank(position):
                decision = decide(active[position][2].evidence)
                ratio = (math.inf if decision["verdict"] != VERDICT_ACCEPT
                         else decision["ratio"])
                return ratio, position

            worst = max(range(len(active)), key=rank)
            record["retry_without_sub_change"] = active[worst][0]
            active = active[:worst] + active[worst + 1:]
        return None, entered

    def screen_exact(self, unit):
        """The exact sub-transaction: native render equality, G4_exact, G5, G7."""
        np = self.np
        record = {"attempt": 0,
                  "sub_changes": [index for index, _n, _c in unit.changes],
                  "accepted": False, "gate": None, "reasons": []}
        unit.record["attempts"].append(record)
        members, after, kinds, problems = self.after_states(unit.changes)
        reasons = problems or self.element_invariants(members, after)
        gate = "G7e"
        if not reasons:
            gate = "exact"
            unit.states, unit.kinds = after, kinds
            candidate = self.build_document([unit])
            path = self.write_candidate(candidate, "exact")
            rendered = self.ssw.full_render(candidate.decode("utf-8"),
                                            self.mapping)
            equal = bool(rendered.shape == self.original_rgba.shape
                         and np.array_equal(rendered, self.original_rgba))
            record["native_render_sha256"] = {
                "before": _sha(self.original_rgba.tobytes()),
                "after": _sha(np.ascontiguousarray(rendered).tobytes())}
            record["native_render_equal"] = equal
            guards = {name: self.call_guard(GUARD_KEYS[name], path)
                      for name in EXACT_GUARDS}
            record["guards"] = {name: _guard_digest(result)
                                for name, result in guards.items()}
            reasons = (([] if equal else ["native_render_sha_mismatch"])
                       + [name for name, result in guards.items()
                          if not result["accepted"]])
        if reasons:
            unit.states, unit.kinds = {}, {}
            record.update(gate=gate, reasons=reasons[:MAXIMUM_REPORTED_REASONS])
            unit.record["outcome"] = "rejected_exact"
            self.screen_rejection_entries(unit)
            return
        for key in members:
            _set_state(self.nodes[key], after[key])
        unit.accepted = True
        record["accepted"] = True
        unit.record["outcome"] = "accepted_exact"

    def screen_all(self):
        """Screen transactions in document order under the work caps."""
        cap = None
        for unit in self.units:
            if unit.exact:
                self.check_stop()
                self.screen_exact(unit)
                continue
            if cap is None:
                if (self.counters["transactions_accepted"]
                        >= self.caps["maximum_transactions"]):
                    cap = "maximum_transactions"
                elif (self.counters["transactions_screened"]
                      >= self.caps["maximum_candidates"]):
                    cap = "maximum_candidates"
            if cap is None:
                self.check_stop()
                stopped, entered = self.screen_unit(unit)
                if entered:
                    self.counters["transactions_screened"] += 1
                if unit.accepted:
                    self.counters["transactions_accepted"] += 1
                    unit.record.update(outcome="accepted_by_screen",
                                       window=list(unit.window),
                                       roi=list(unit.window))
                    continue
                if stopped is None:
                    unit.record["outcome"] = "rejected_by_screen"
                    self.screen_rejection_entries(unit)
                    continue
                cap = stopped
            unit.record.update(outcome="not_attempted", cap=cap)
            for member in unit.record["members"]:
                self.report["not_attempted"].append({
                    "id": member["id"], "element_index": member["element_index"],
                    "transaction": unit.index, "cap": cap})

    def screen_rejection_entries(self, unit):
        last = unit.record["attempts"][-1] if unit.record["attempts"] else {}
        for member in unit.record["members"]:
            self.report["rejected_by_guard"].append({
                "id": member["id"], "element_index": member["element_index"],
                "transaction": unit.index, "guard": [last.get("gate")],
                "reasons": list(last.get("reasons") or []),
                "dropped_by_subset_search": False, "probe_index": None,
                "search_record": None})

    # -- per-document guards -------------------------------------------------

    def build_document(self, units):
        """The original document with the given units' accepted states.

        Elements without an id get ``avc-regular-<kind>-<n>-<sha12>``: n is
        the document-order ordinal among regularized elements and sha12 is
        taken from the canonical geometry JSON (PLAN 2.7).
        """
        root = ET.fromstring(self.context.original_bytes)
        nodes = list(root.iter())
        kinds = {}
        for unit in units:
            for key, state in unit.states.items():
                _set_state(nodes[key], state)
                kinds[key] = unit.kinds.get(key, "shape")
        used = collections.Counter(node.get("id") for node in nodes
                                   if node.get("id") is not None)
        for ordinal, key in enumerate(sorted(kinds), start=1):
            node = nodes[key]
            if node.get("id") is not None:
                continue
            identifier = (f"{REGULAR_ID_PREFIX}{_slug(kinds[key])}-{ordinal}-"
                          f"{_sha(_canonical_geometry(node))[:12]}")
            if used[identifier]:
                raise RuntimeError(
                    f"shape-regularization id is not unique: {identifier}")
            used[identifier] += 1
            node.set("id", identifier)
        return _serialize(root)

    def write_candidate(self, candidate, label):
        self.files += 1
        path = self.temp / f"{label}-{self.files}.svg"
        path.write_bytes(candidate)
        return path

    def call_guard(self, key, candidate_path):
        """Call one bound guard; a raise or a malformed result rejects."""
        try:
            result = self.context.guards[key](self.original_path, candidate_path)
        except self.interrupted:
            raise
        except Exception as exc:
            return {"accepted": False,
                    "error": f"{type(exc).__name__}: {exc}"[:300]}
        if not isinstance(result, dict):
            return {"accepted": False, "error": "guard_returned_no_result"}
        safe = _json_safe(result)
        safe["accepted"] = result.get("accepted") is True
        return safe

    def evaluate(self, kept, *, phase, probe_index):
        """G3 then G4-G7 on the document with ``kept`` (every guard runs)."""
        units = ([self.exact_unit] if self.exact_unit is not None
                 and self.exact_unit.accepted else []) + list(kept)
        candidate = self.build_document(units)
        path = self.write_candidate(candidate, "candidate")
        final = self.ssw.full_render(candidate.decode("utf-8"), self.mapping)
        g3 = self.ssw.final_scene_check(
            self.original_rgba, final, self.source, self.reference,
            [list(unit.window) for unit in kept])
        global_result = g3.get("global") or {}
        guards = {"G3": {
            "accepted": g3.get("accepted") is True,
            "status": g3.get("status"),
            "reasons": list(g3.get("reasons") or []),
            "failing_rois": [list(box) for box in g3.get("failing_rois") or []],
            "roi_costs": _json_safe(g3.get("roi_costs") or []),
            "global": self.ssw.summarize_scene_result(global_result),
            "scope": g3.get("scope"),
        }}
        for name in DOCUMENT_GUARDS[1:]:
            guards[name] = self.call_guard(GUARD_KEYS[name], path)
        failing = [name for name in DOCUMENT_GUARDS
                   if not guards[name]["accepted"]]
        evidence = {
            "phase": phase, "probe_index": probe_index,
            "kept_transactions": [unit.index for unit in kept],
            "exact_included": bool(units) and units[0].exact,
            "candidate_svg_sha256": _sha(candidate),
            "accepted": not failing, "failing_guards": failing,
            "failing_rois": guards["G3"]["failing_rois"],
            "defect_boxes": [list(item["bbox_xyxy"]) for item in (
                global_result.get("localized_defects") or [])
                if item.get("bbox_xyxy")],
            "guards": guards,
        }
        return evidence, candidate, final

    @staticmethod
    def digest(evidence):
        row = {key: evidence[key] for key in (
            "phase", "probe_index", "kept_transactions", "exact_included",
            "candidate_svg_sha256", "accepted", "failing_guards",
            "failing_rois") if key in evidence}
        for key in ("restored_count", "restored_transactions"):
            if key in evidence:
                row[key] = evidence[key]
        row["guards"] = {name: _guard_digest(result)
                         for name, result in evidence["guards"].items()}
        return row

    def record_guards(self, evidence):
        for name in DOCUMENT_GUARDS:
            self.report["guards"][name] = evidence["guards"][name]

    def finish(self):
        """G3-G7 on the accepted set, then commit, subset search or rollback."""
        report = self.report
        kept = self.accepted_units()
        exact = self.exact_unit is not None and self.exact_unit.accepted
        report["guards"]["G2"] = dict(self.g2)
        if not kept and not exact:
            report.update(status="no_change",
                          reason="no_transaction_passed_screening")
            return
        self.check_stop()
        full, candidate, final = self.evaluate(kept, phase="full_candidate",
                                               probe_index=0)
        self.evaluations.append(full)
        self.g2["pasted_map_matches_final_render"] = bool(
            self.np.array_equal(final, self.current_rgba))
        report["guards"]["G2"] = dict(self.g2)
        if full["accepted"]:
            self.record_guards(full)
            self.commit(candidate, kept, status="committed", reason=None)
            return
        selected = self.subset_search(kept, full)
        if selected is None:
            self.record_guards(full)
            self.roll_back(kept)
            return
        subset, restored, candidate, evidence = selected
        self.record_guards(evidence)
        self.commit(candidate, subset, status="partially_committed",
                    reason="subset_search_dropped_transactions",
                    restored=restored)

    # -- subset search, commit and rollback ----------------------------------

    def subset_search(self, kept, full):
        """Deterministic restoration search modelled on refit's fallback.

        Restoration order: transactions whose windows meet a failing G3 ROI
        or defect, then descending max(max_dev/tau), then fewer designer
        anchors saved, then document order.  Restored counts are probed with
        an exponential bracket, then bisection, then one top probe at the
        largest partial count, so that a non-monotonic sequence can show and
        fail closed.  The selected bytes are rebuilt and revalidated.
        Returns ``(subset, restored, bytes, evidence)`` or ``None``.
        """
        regions = [tuple(box) for box in full["failing_rois"]] + [
            tuple(box) for box in full["defect_boxes"]]

        def touches(unit):
            return any(_intersects(unit.window, box) for box in regions)

        ranking = sorted(kept, key=lambda unit: (
            0 if touches(unit) else 1, -unit.ratio, unit.anchors_saved,
            unit.index))
        search = {
            "schema": SUBSET_SEARCH_SCHEMA, "status": "searching",
            "selection_policy": (
                "restore_transactions_meeting_failing_g3_regions_first_then_"
                "descending_max_deviation_ratio_then_fewer_designer_anchors_"
                "saved_then_document_order"),
            "search_policy": (
                "deterministic_exponential_bracket_then_bisection_then_top_"
                "confirmation_probe"),
            "search_assumption": (
                "restoring transactions moves the document toward the "
                "validated input; a tested non-monotonic sequence fails "
                "closed and the selected bytes are independently revalidated"),
            "maximum_subset_probes": self.caps["maximum_subset_probes"],
            "full_candidate": self.digest(full),
            "failing_regions": [list(box) for box in regions],
            "restoration_order": [unit.index for unit in ranking],
            "restoration_keys": [{
                "transaction": unit.index,
                "meets_failing_region": touches(unit),
                "maximum_deviation_ratio": unit.ratio,
                "designer_anchors_saved": unit.anchors_saved,
            } for unit in ranking],
            "probes": [], "tested_monotonicity": None,
            "final_revalidation": None, "selected_restored_count": None,
            "selected_restored_transactions": None,
            "selected_candidate_svg_sha256": None, "reason": None,
        }
        self.report["subset_search"] = search
        evaluations = {}

        def subset_for(count):
            restored = {unit.index for unit in ranking[:count]}
            return [unit for unit in kept if unit.index not in restored]

        def probe(count):
            if count in evaluations:
                return evaluations[count]
            if len(evaluations) >= self.caps["maximum_subset_probes"]:
                raise _ProbeCap()
            self.check_stop()
            evidence, candidate, _final = self.evaluate(
                subset_for(count), phase="probe",
                probe_index=len(evaluations) + 1)
            evidence["restored_count"] = count
            evidence["restored_transactions"] = [
                unit.index for unit in ranking[:count]]
            self.counters["subset_probes"] += 1
            self.evaluations.append(evidence)
            search["probes"].append(self.digest(evidence))
            evaluations[count] = (evidence, candidate)
            return evaluations[count]

        # Restoring every tolerant transaction still keeps an accepted exact
        # sub-transaction, which is a non-empty subset of its own (PLAN 2.6
        # drops it only on a sha mismatch), so the top count then probes the
        # exact-only document.
        exact = self.exact_unit is not None and self.exact_unit.accepted
        max_partial = len(ranking) if exact else len(ranking) - 1
        selected = None
        try:
            if max_partial < 1:
                reason = "no_nonempty_partial_subset"
            else:
                failed_lower, passing_upper, count = 0, None, 1
                while True:
                    count = min(count, max_partial)
                    if probe(count)[0]["accepted"]:
                        passing_upper = count
                        break
                    failed_lower = count
                    if count >= max_partial:
                        break
                    count = min(max_partial, count * 2)
                if passing_upper is None:
                    reason = "no_guard_passing_partial_subset"
                else:
                    while passing_upper - failed_lower > 1:
                        middle = (passing_upper + failed_lower) // 2
                        if probe(middle)[0]["accepted"]:
                            passing_upper = middle
                        else:
                            failed_lower = middle
                    probe(max_partial)
                    seen_passing, violation = False, False
                    for count in sorted(evaluations):
                        if evaluations[count][0]["accepted"]:
                            seen_passing = True
                        elif seen_passing:
                            violation = True
                            break
                    search["tested_monotonicity"] = {
                        "accepted": not violation,
                        "evaluated_restored_counts": sorted(evaluations),
                        "accepted_restored_counts": [
                            count for count in sorted(evaluations)
                            if evaluations[count][0]["accepted"]],
                    }
                    if violation:
                        reason = "non_monotonic_subset_guard_results"
                    else:
                        self.check_stop()
                        cached, cached_bytes = evaluations[passing_upper]
                        final_evidence, final_bytes, _final = self.evaluate(
                            subset_for(passing_upper),
                            phase="final_revalidation", probe_index=None)
                        stable = (final_bytes == cached_bytes and
                                  final_evidence["candidate_svg_sha256"]
                                  == cached["candidate_svg_sha256"])
                        search["final_revalidation"] = dict(
                            self.digest(final_evidence),
                            exact_candidate_bytes_stable=stable)
                        if final_evidence["accepted"] and stable:
                            selected = (subset_for(passing_upper),
                                        ranking[:passing_upper], final_bytes,
                                        final_evidence)
                            reason = None
                            search.update(
                                selected_restored_count=passing_upper,
                                selected_restored_transactions=[
                                    unit.index
                                    for unit in ranking[:passing_upper]],
                                selected_candidate_svg_sha256=(
                                    final_evidence["candidate_svg_sha256"]))
                        else:
                            reason = "selected_subset_final_revalidation_failed"
        except _ProbeCap:
            reason = "maximum_subset_probes"
        search.update(status="partial_subset_selected" if selected else
                      "all_transactions_rolled_back", reason=reason)
        return selected

    def smallest_failing(self, unit):
        """The failing evaluation with the fewest transactions holding ``unit``."""
        best = None
        for evidence in self.evaluations:
            if evidence["accepted"]:
                continue
            if unit.exact:
                if not evidence["exact_included"]:
                    continue
            elif unit.index not in evidence["kept_transactions"]:
                continue
            key = (len(evidence["kept_transactions"]), evidence["probe_index"])
            if best is None or key < best[0]:
                best = (key, evidence)
        return None if best is None else best[1]

    def guard_entries(self, unit, *, dropped, outcome):
        evidence = self.smallest_failing(unit)
        reasons = []
        guards = [] if evidence is None else list(evidence["failing_guards"])
        if evidence is not None:
            for name in guards:
                result = evidence["guards"][name]
                for reason in (result.get("reasons") or result.get(
                        "triggered_by") or [result.get("error") or "rejected"]):
                    reasons.append(f"{name}:{reason}")
        for member in unit.record["members"]:
            self.report["rejected_by_guard"].append({
                "id": member["id"], "element_index": member["element_index"],
                "transaction": unit.index, "guard": guards,
                "reasons": reasons[:MAXIMUM_REPORTED_REASONS],
                "dropped_by_subset_search": dropped,
                "probe_index": None if evidence is None else evidence["probe_index"],
                "search_record": {
                    "outcome": outcome,
                    "failing_rois": [] if evidence is None
                    else evidence["failing_rois"],
                    "restoration_rank": (
                        self.report["subset_search"]["restoration_order"].index(
                            unit.index) + 1
                        if self.report.get("subset_search") and unit.index in
                        self.report["subset_search"]["restoration_order"]
                        else None),
                },
            })

    def commit(self, candidate, kept, *, status, reason, restored=()):
        from svg_postprocess import atomic_replace_bytes

        if candidate == self.context.original_bytes:
            self.report.update(status="no_change", reason="candidate_equals_input")
            return
        atomic_replace_bytes(self.context.svg_path, candidate)
        self.report.update(status=status, reason=reason)
        nodes = list(ET.fromstring(candidate).iter())
        units = ([self.exact_unit] if self.exact_unit is not None
                 and self.exact_unit.accepted else []) + list(kept)
        for unit in units:
            unit.record["outcome"] = "committed"
            for key in sorted(unit.states):
                node = nodes[key]
                self.report["committed"].append({
                    "id": node.get("id"), "element_index": key,
                    "transaction": unit.index, "exact": unit.exact,
                    "kind": unit.kinds.get(key),
                    "tag_before": self.original_tags[key],
                    "tag_after": _local(node.tag),
                    "maximum_deviation_ratio": unit.ratio,
                    "claims": {name: value for name, value in node.attrib.items()
                               if name.startswith(REGULAR_CLAIM_PREFIX)},
                })
        for unit in restored:
            unit.record["outcome"] = "dropped_by_subset_search"
            self.guard_entries(unit, dropped=True,
                               outcome="dropped_by_subset_search")

    def roll_back(self, kept):
        search = self.report.get("subset_search") or {}
        self.report.update(status="rolled_back", reason=search.get("reason") or (
            "document_guards_failed" if not search else "subset_search_failed"))
        units = ([self.exact_unit] if self.exact_unit is not None
                 and self.exact_unit.accepted else []) + list(kept)
        for unit in units:
            unit.record["outcome"] = "rolled_back"
            self.guard_entries(unit, dropped=False, outcome="rolled_back")


def _run_transaction_engine(context):
    """Screen, guard and commit generator proposals (PLAN section 2.6).

    On entry the shell has taken the snapshot (``context.original_bytes``),
    decoded the native source and processed reference, confirmed that the
    document is applicable and that at least one generator exists.  No
    decision here depends on the clock: the work caps are counted, and
    ``context.safety_stop_reached()`` only stops the stage with
    ``budget_exhausted`` and nothing committed.  The live SVG is written
    once, with ``svg_postprocess.atomic_replace_bytes``, after G3-G7
    accept; any other outcome or exception leaves the shell to restore the
    original bytes.
    """
    engine = _Engine(context)
    try:
        engine.run()
    except _SafetyStop:
        context.report.update(status="budget_exhausted",
                              reason="maximum_seconds_safety_stop")
        for unit in engine.units:
            if unit.record.get("outcome") not in ("rejected_by_screen",
                                                  "not_attempted"):
                unit.record["outcome"] = "stopped_by_safety_stop"


def attempt_shape_regularization(svg_path, source_png, reference_png, *,
                                 native_mapping, guards,
                                 generators=DEFAULT_GENERATORS,
                                 caps=DEFAULT_CAPS,
                                 maximum_seconds=MAXIMUM_SECONDS):
    """Regularize shapes only where native source evidence supports it.

    Returns the stage report.  The SVG at ``svg_path`` is either committed
    by the transaction engine after every guard accepts, or left with its
    original bytes: any exception becomes ``status="error"`` with the
    snapshot restored, so the stage can never fail a conversion.
    """
    from execution_control import ConversionInterrupted
    from svg_postprocess import atomic_replace_bytes

    started = time.monotonic()
    svg_path = Path(svg_path)
    report = new_report()
    original_bytes = None
    try:
        original_bytes = svg_path.read_bytes()
        report["before_sha256"] = _sha(original_bytes)
        caps = _caps(caps)
        generators = tuple(generators or ())
        seconds = float(maximum_seconds)
        if math.isnan(seconds) or seconds < 0:
            raise ValueError("maximum_seconds must be a non-negative number")
        report.update({
            "caps": dict(caps),
            "safety_stop_seconds": seconds if math.isfinite(seconds) else None,
            "generators": [getattr(item, "name", type(item).__name__)
                           for item in generators],
        })
        reason, source, reference, paper = _document_applicability(
            original_bytes, source_png, reference_png, native_mapping, report)
        if reason is not None:
            report.update(status="not_applicable", reason=reason)
        elif not generators:
            report.update(status="no_candidates", reason="no_generators")
        else:
            missing = [key for key in GUARD_KEYS.values()
                       if not callable((guards or {}).get(key))]
            if missing:
                raise ValueError("shape-regularization guards missing: "
                                 + ", ".join(missing))
            context = StageContext(
                svg_path=svg_path, original_bytes=original_bytes,
                source_png=Path(source_png), reference_png=Path(reference_png),
                source_rgba=source, reference_rgba=reference, paper=paper,
                native_mapping=dict(native_mapping), guards=dict(guards),
                generators=generators, caps=dict(caps),
                maximum_seconds=seconds, started=started, report=report)
            _run_transaction_engine(context)
            if report.get("status") not in STATUSES:
                raise RuntimeError("shape-regularization engine returned no "
                                   "valid status")
    except ConversionInterrupted:
        raise
    except Exception as exc:
        report.update(status="error",
                      reason=f"{type(exc).__name__}: {exc}"[:400])
        # The finally block restores the original bytes, so nothing stays
        # committed: the rows move to attempted_commits (as source
        # reconstruction does) and no transaction keeps a committed outcome.
        report["attempted_commits"] = report["committed"]
        report["committed"] = []
        for transaction in report["transactions"]:
            if transaction.get("outcome") == "committed":
                transaction["outcome"] = "restored_after_error"
    finally:
        if original_bytes is not None and (
                report.get("status") not in COMMITTED_STATUSES):
            try:
                current = svg_path.read_bytes()
            except OSError:
                current = None
            if current != original_bytes:
                atomic_replace_bytes(svg_path, original_bytes)
    try:
        report["after_sha256"] = _sha(svg_path.read_bytes())
    except OSError as exc:
        report.update(status="error",
                      reason=f"{type(exc).__name__}: {exc}"[:400])
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return report


__all__ = [
    "CLAIM_SCHEMA", "DEFAULT_CAPS", "DEFAULT_GENERATORS", "Document",
    "EXACT_STAGE_NAME", "ElementEdit", "GUARD_KEYS", "LEVEL",
    "MAXIMUM_SECONDS", "Proposal", "SCHEMA", "STAGE_NAME", "STATUSES",
    "StageContext", "SubChange", "attempt_shape_regularization",
    "check_dom_invariants", "decide", "guard_policy", "native_length_to_user",
    "native_mapping_record", "native_to_user", "new_report", "tolerance",
    "tolerance_policy", "user_to_native",
]
