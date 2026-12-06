# -*- coding: utf-8 -*-
"""Source-evidence shape regularization (``--geometry regular``).

The stage replaces a traced outline only where the original source pixels
cannot tell it apart from a regular shape.  It runs only at the ``regular``
geometry level (the default), after source reconstruction and before curve
refit; the conservative, normal and off levels never reach this module.

This file holds the stage's constants, its native mapping, the
document-level applicability checks, the decision interface generators are
judged by, the evidence engine, the C1 rect-family generator, the guarded
transaction engine, the report and the snapshot/restore contract.
``DEFAULT_GENERATORS`` stays empty for direct callers; the ``regular`` level
of vector_cleanroom passes ``(RectFamilyGenerator,)``.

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

# Evidence engine: profile and statistics.  C1 calibration moved the window
# from PLAN 2.4's 4 bins to 5 (inside its allowed 3-6), the only constant
# it moved; the matrix and its margins are recorded in the C1 report.
OUTLINE_SAMPLE_STEP_PX = 0.25
PROFILE_BIN_PX = 1.0
MOVING_MEAN_WINDOW_BINS = 5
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
# Policy flag tied to the user's reading of the guidance (U2).  True: an
# ACCEPT also needs no same-sign run of SYSTEMATIC_RUN_BINS bins whose
# moving mean exceeds TAU_NOISE_FACTOR * sigma + SUBTAU_SYSTEMATIC_MARGIN_PX,
# so a systematic deviation below tau keeps the drawn shape.
PROTECT_SUBTAU_SYSTEMATIC = True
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

# No generators by default: the framework is measurable on its own, and the
# caller names the generators of its level (vector_cleanroom: C1's
# RectFamilyGenerator at ``regular``).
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
        "engine": engine_policy(),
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
        self._source_mask_cache = None

    def check_stop(self):
        """Raise when the stage's safety stop is reached; the engine binds it.

        A generator calls this between elements, so a long proposal stops
        with ``budget_exhausted`` like the screening does.
        """

    def source_masks(self):
        """``(foreground, background)`` of the source scene, computed once.

        These are ``source_scene_guard._source_masks`` of the source and the
        processed reference, as the evidence engine's colour model uses them.
        """
        if self._source_mask_cache is None:
            from source_scene_guard import _source_masks

            foreground, background, _evidence, _paper = _source_masks(
                self.source_rgba, self.reference_rgba)
            self._source_mask_cache = (foreground, background)
        return self._source_mask_cache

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
# Evidence engine (PLAN 2.3-2.5): source edge points, the displacement
# profile against one candidate outline, and the rect-family candidates
# (sharp rectangle, equal-radius rounded rectangle, stadium) it judges.
# Everything here is in native source pixels; user units enter only through
# the document's native mapping.
# --------------------------------------------------------------------------

INK_INK_POLICIES = ("undecidable", "model")
# Band class of one part of the perimeter (PLAN 2.4 step 2).
BAND_UNKNOWN, BAND_PAPER, BAND_INK, BAND_MIXED = 0, 1, 2, 3
BAND_CLASS_NAMES = ("unknown", "paper", "ink", "mixed")
# The computation window adds this margin to the ROI: the core erosion
# (2 px), the inside box mean (5 px) and one pixel, so every local operator
# is exact inside the ROI.
EVIDENCE_WINDOW_MARGIN_PX = 8
# Edge points farther than the band's inner edge from the traced outline
# belong to some other edge.
EDGE_POINT_TRACE_DISTANCE_PX = OUTSIDE_BAND_PX[0]
# A traced bin's band class pools its own band pixels and its neighbours'.
BAND_CLASS_NEIGHBOUR_BINS = 1
# Edge spread w: an 8-pixel coverage line across an edge within 10 degrees
# of a pixel axis is fitted by a pixel-integrated, Gaussian-blurred step;
# w is the standard deviation of that line spread (blur and pixel
# aperture), so a crisp box-filtered edge gives sqrt(1/12) = 0.289 px.
SPREAD_PROFILE_PIXELS = 8
SPREAD_PROFILE_END_MARGIN = 0.1
SPREAD_MAXIMUM_STEP_RISE = 0.1
SPREAD_MAXIMUM_TILT_DEGREES = 10.0
SPREAD_BLUR_STEP_PX = 0.025
SPREAD_BLUR_MAXIMUM_PX = 1.5
SPREAD_MAXIMUM_SAMPLES = 2000
# Rect-family fit: Huber-weighted Gauss-Newton on the signed distance.
RECT_FAMILY_KINDS = ("rect", "round_rect", "stadium")
FIT_MINIMUM_POINTS = 16
FIT_MAXIMUM_ITERATIONS = 40
FIT_HUBER_K = 1.345
FIT_MINIMUM_SCALE_PX = 0.02
# An equal-radius rounded rectangle is its own candidate only when its
# radius is at least this far from both degenerate ends (a sharp rectangle,
# a stadium): source_gradient_primitive._roundrect's radius range with one
# native pixel.
ROUND_RECT_RADIUS_MARGIN_PX = 1.0
# C1 eligibility prefilter: the traced outline lies within this distance of
# the fitted candidate, so evidence missing where the candidates differ
# (a corner whose band is mixed) never lets a far candidate through.
PREFILTER_TRACED_DISTANCE_PX = 1.5
REASON_INSUFFICIENT_EDGE_POINTS = "insufficient_edge_points"
REASON_FIT_DEGENERATE = "rect_family_fit_degenerate"
REASON_RADIUS_AMBIGUOUS = "round_rect_radius_ambiguous"
REASON_PREFILTER = "traced_outline_far_from_candidate"
REASON_ROUNDING_NOT_ACCEPTED = "rounded_fit_not_accepted"


def engine_policy():
    """Return the evidence engine's implementation constants for the report."""
    return {
        "ink_ink_policies": list(INK_INK_POLICIES),
        "evidence_window_margin_px": EVIDENCE_WINDOW_MARGIN_PX,
        "edge_point_trace_distance_px": EDGE_POINT_TRACE_DISTANCE_PX,
        "band_class_neighbour_bins": BAND_CLASS_NEIGHBOUR_BINS,
        "spread": {
            "profile_pixels": SPREAD_PROFILE_PIXELS,
            "profile_end_margin": SPREAD_PROFILE_END_MARGIN,
            "maximum_step_rise": SPREAD_MAXIMUM_STEP_RISE,
            "maximum_tilt_degrees": SPREAD_MAXIMUM_TILT_DEGREES,
            "blur_step_px": SPREAD_BLUR_STEP_PX,
            "blur_maximum_px": SPREAD_BLUR_MAXIMUM_PX,
            "maximum_samples": SPREAD_MAXIMUM_SAMPLES,
        },
        "fit": {
            "kinds": list(RECT_FAMILY_KINDS),
            "minimum_points": FIT_MINIMUM_POINTS,
            "maximum_iterations": FIT_MAXIMUM_ITERATIONS,
            "huber_k": FIT_HUBER_K,
            "minimum_scale_px": FIT_MINIMUM_SCALE_PX,
            "round_rect_radius_margin_px": ROUND_RECT_RADIUS_MARGIN_PX,
        },
        "prefilter_traced_distance_px": PREFILTER_TRACED_DISTANCE_PX,
    }


@dataclasses.dataclass(frozen=True)
class EdgeEvidence:
    """Source edge evidence of one element (PLAN 2.4 steps 1-4), native px.

    ``points`` are the sub-pixel edge points, ``classes`` the band class of
    each point's part of the perimeter, ``spreads`` the measured Gaussian
    edge spread at each point (NaN where none was measured), ``traced`` the
    traced outline as closed polylines and ``roi`` the native integer ROI.
    """

    key: int
    roi: typing.Tuple[int, int, int, int]
    window: typing.Tuple[int, int, int, int]
    traced: tuple
    points: object
    classes: object
    spreads: object
    ink_ink: str
    summary: typing.Mapping[str, object]


def _erf(values):
    """Vectorized error function (Abramowitz-Stegun 7.1.26, error < 1.5e-7)."""
    import numpy as np

    x = np.asarray(values, dtype=np.float64)
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * np.exp(-x * x))


def _integrated_step(edge, blur, samples):
    """Coverage of pixels ``0 .. samples - 1`` across one blurred step.

    The step is 1 before ``edge`` and 0 after it, blurred by a Gaussian of
    standard deviation ``blur`` and integrated over each unit pixel.  The
    arguments broadcast; the pixel is the last axis of the result.
    """
    import numpy as np

    pixel = np.arange(samples, dtype=np.float64)
    edge = np.asarray(edge, dtype=np.float64)[..., None]
    blur = np.asarray(blur, dtype=np.float64)[..., None]
    crisp = np.clip(edge - pixel, 0.0, 1.0)
    safe = np.where(blur > 0, blur, 1.0)

    def antiderivative(u):
        # The integral of the normal distribution function.
        return (u * 0.5 * (1.0 + _erf(u / math.sqrt(2.0)))
                + np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi))

    blurred = 1.0 - safe * (antiderivative((pixel + 1.0 - edge) / safe)
                            - antiderivative((pixel - edge) / safe))
    return np.where(blur > 0, blurred, crisp)


def _unmix(rgb, outside, inside):
    """Two-colour unmixing of source_boundary_evidence (F29).

    Returns ``(coverage, residual, norm)``: the clipped projection of
    ``rgb - outside`` onto ``inside - outside``, the RMS residual over the
    channels and the squared contrast.  The channel axis is the last one.
    """
    import numpy as np

    direction = inside - outside
    norm = np.sum(direction * direction, axis=-1)
    coverage = np.clip(np.sum((rgb - outside) * direction, axis=-1)
                       / np.maximum(norm, 1e-9), 0, 1)
    residual = np.sqrt(np.mean(
        (rgb - (outside + coverage[..., None] * direction)) ** 2, axis=-1))
    return coverage, residual, norm


def _line_samples(start, end, step):
    """Points after ``start`` up to ``end`` at spacing <= ``step``."""
    length = math.dist(start, end)
    count = max(1, int(math.ceil(length / step)))
    return [(start[0] + (end[0] - start[0]) * index / count,
             start[1] + (end[1] - start[1]) * index / count)
            for index in range(1, count + 1)]


def _bezier_samples(controls, step):
    """Points after the first control point of one Bezier segment.

    The derivative is bounded by the degree times the longest control leg,
    so that many parameter steps keep every chord within ``step``.
    """
    degree = len(controls) - 1
    legs = max(math.dist(controls[index], controls[index + 1])
               for index in range(degree))
    count = max(1, int(math.ceil(degree * legs / step)))
    points = []
    for index in range(1, count + 1):
        t = index / count
        work = [tuple(point) for point in controls]
        for level in range(degree, 0, -1):
            work = [((1 - t) * work[i][0] + t * work[i + 1][0],
                     (1 - t) * work[i][1] + t * work[i + 1][1])
                    for i in range(level)]
        points.append(work[0])
    points[-1] = tuple(controls[-1])
    return points


def _arc_samples(start, rx, ry, rotation, large, sweep, end, step):
    """Points after ``start`` along one SVG elliptical arc (SVG F.6.5-F.6.6)."""
    if math.dist(start, end) == 0:
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return _line_samples(start, end, step)
    phi = math.radians(rotation)
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    half_x = (start[0] - end[0]) / 2.0
    half_y = (start[1] - end[1]) / 2.0
    x1 = cos_phi * half_x + sin_phi * half_y
    y1 = -sin_phi * half_x + cos_phi * half_y
    scale = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry)
    if scale > 1:
        rx, ry = rx * math.sqrt(scale), ry * math.sqrt(scale)
    numerator = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    denominator = rx * rx * y1 * y1 + ry * ry * x1 * x1
    factor = math.sqrt(max(0.0, numerator / denominator)) if denominator else 0.0
    if bool(large) == bool(sweep):
        factor = -factor
    centre_x1 = factor * rx * y1 / ry
    centre_y1 = -factor * ry * x1 / rx
    centre_x = cos_phi * centre_x1 - sin_phi * centre_y1 + (start[0] + end[0]) / 2
    centre_y = sin_phi * centre_x1 + cos_phi * centre_y1 + (start[1] + end[1]) / 2

    def angle(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    ux, uy = (x1 - centre_x1) / rx, (y1 - centre_y1) / ry
    vx, vy = (-x1 - centre_x1) / rx, (-y1 - centre_y1) / ry
    theta = angle(1.0, 0.0, ux, uy)
    delta = angle(ux, uy, vx, vy)
    if not sweep and delta > 0:
        delta -= 2 * math.pi
    elif sweep and delta < 0:
        delta += 2 * math.pi
    count = max(1, int(math.ceil(abs(delta) * max(rx, ry) / step)))
    points = []
    for index in range(1, count + 1):
        value = theta + delta * index / count
        x, y = rx * math.cos(value), ry * math.sin(value)
        points.append((centre_x + cos_phi * x - sin_phi * y,
                       centre_y + sin_phi * x + cos_phi * y))
    points[-1] = tuple(end)
    return points


def _flatten_path_data(data, step):
    """Closed user-unit polylines of path data, spacing <= ``step``.

    Every subpath is closed, as a fill closes it; the closing point is not
    repeated.  Uses ``clean_base._parse_subpaths`` (absolute segments).
    """
    import numpy as np
    from clean_base import _parse_subpaths

    polylines = []
    for subpath in _parse_subpaths(data or ""):
        current = tuple(subpath["start"])
        points = [current]
        for segment in subpath["segs"]:
            kind, values = segment[0], [float(value) for value in segment[1:]]
            if kind == "L":
                end = (values[0], values[1])
                points.extend(_line_samples(current, end, step))
            elif kind == "C":
                end = (values[4], values[5])
                points.extend(_bezier_samples(
                    (current, (values[0], values[1]), (values[2], values[3]),
                     end), step))
            elif kind == "Q":
                end = (values[2], values[3])
                points.extend(_bezier_samples(
                    (current, (values[0], values[1]), end), step))
            elif kind == "A":
                end = (values[5], values[6])
                points.extend(_arc_samples(current, values[0], values[1],
                                           values[2], values[3], values[4],
                                           end, step))
            else:
                raise ValueError(f"evidence_unsupported_segment:{kind}")
            current = end
        start = tuple(subpath["start"])
        if math.dist(current, start) > 0:
            points.extend(_line_samples(current, start, step))
        array = np.asarray(points, dtype=np.float64)
        if len(array) > 1 and np.allclose(array[0], array[-1], rtol=0,
                                          atol=1e-12):
            array = array[:-1]
        polylines.append(array)
    return polylines


def _number_attribute(node, name, default=None):
    value = node.get(name)
    if value is None:
        if default is None:
            raise ValueError(f"evidence_attribute_missing:{name}")
        return float(default)
    text = value.strip()
    if text.endswith("px"):
        text = text[:-2]
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"evidence_attribute_not_finite:{name}")
    return number


def element_outline(node, mapping, step=OUTLINE_SAMPLE_STEP_PX):
    """Closed native polylines of one element's outline (PLAN 2.3).

    User units map to native pixels through the document's own mapping,
    ``native = scale * user + translate``.  Supports ``path`` and ``rect``
    with equal radii; anything else raises ValueError.
    """
    import numpy as np

    scale = float(mapping["scale"])
    translate = np.asarray([float(value) for value in mapping["translate"]])
    tag = _local(node.tag)
    if tag == "path":
        polylines = _flatten_path_data(node.get("d") or "", step / scale)
    elif tag == "rect":
        x = _number_attribute(node, "x", 0)
        y = _number_attribute(node, "y", 0)
        width = _number_attribute(node, "width")
        height = _number_attribute(node, "height")
        rx = node.get("rx")
        ry = node.get("ry")
        rx_value = _number_attribute(node, "rx") if rx is not None else None
        ry_value = _number_attribute(node, "ry") if ry is not None else None
        radius = rx_value if rx_value is not None else (ry_value or 0.0)
        if (rx_value is not None and ry_value is not None
                and rx_value != ry_value):
            raise ValueError("evidence_unequal_rect_radii")
        if width <= 0 or height <= 0:
            raise ValueError("evidence_rect_empty")
        polylines = [rect_family_outline(
            {"x0": x, "y0": y, "x1": x + width, "y1": y + height,
             "r": min(radius, width / 2, height / 2)}, step / scale)]
    else:
        raise ValueError(f"evidence_unsupported_element:{tag}")
    return tuple(_resample_closed(polyline * scale + translate, step)
                 for polyline in polylines if len(polyline) >= 3)


def _resample_closed(polyline, step):
    """Uniform closed resampling at spacing <= ``step`` (no repeated end)."""
    import numpy as np

    points = np.asarray(polyline, dtype=np.float64)
    closed = np.vstack((points, points[:1]))
    lengths = np.hypot(*np.diff(closed, axis=0).T)
    total = float(lengths.sum())
    if total <= 0:
        return points[:1].copy()
    count = max(3, int(math.ceil(total / step)))
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    positions = total * np.arange(count) / count
    return np.column_stack((np.interp(positions, cumulative, closed[:, 0]),
                            np.interp(positions, cumulative, closed[:, 1])))


def rect_family_outline(params, step=OUTLINE_SAMPLE_STEP_PX):
    """Closed polyline of an axis-aligned rounded rectangle, spacing <= step.

    ``params`` holds ``x0``, ``y0``, ``x1``, ``y1`` and the corner radius
    ``r`` (0 for a sharp rectangle).  Corners of a sharp rectangle are exact
    vertices.  The direction is clockwise on screen (positive shoelace area
    with y down), so the right-hand normal points outward.
    """
    import numpy as np

    x0, y0, x1, y1 = (float(params[name]) for name in ("x0", "y0", "x1", "y1"))
    radius = max(0.0, min(float(params.get("r", 0.0)), (x1 - x0) / 2,
                          (y1 - y0) / 2))
    pieces = []

    def line(start, end):
        length = math.dist(start, end)
        if length <= 1e-12:
            return
        count = max(1, int(math.ceil(length / step)))
        fraction = np.arange(count) / count
        pieces.append(np.column_stack((start[0] + fraction * (end[0] - start[0]),
                                       start[1] + fraction * (end[1] - start[1]))))

    def arc(centre_x, centre_y, start):
        if radius <= 1e-12:
            return
        count = max(1, int(math.ceil(0.5 * math.pi * radius / step)))
        angles = start + 0.5 * math.pi * np.arange(count) / count
        pieces.append(np.column_stack((centre_x + radius * np.cos(angles),
                                       centre_y + radius * np.sin(angles))))

    line((x0 + radius, y0), (x1 - radius, y0))
    arc(x1 - radius, y0 + radius, -0.5 * math.pi)
    line((x1, y0 + radius), (x1, y1 - radius))
    arc(x1 - radius, y1 - radius, 0.0)
    line((x1 - radius, y1), (x0 + radius, y1))
    arc(x0 + radius, y1 - radius, 0.5 * math.pi)
    line((x0, y1 - radius), (x0, y0 + radius))
    arc(x0 + radius, y0 + radius, math.pi)
    if not pieces:
        raise ValueError("rect_family_outline_empty")
    return np.vstack(pieces)


def _project_closed(points, outline):
    """Nearest point on one closed polyline: ``(arc, signed, total)``.

    ``arc`` is the arc length of the nearest point, ``signed`` the distance
    (outward positive, with vertex pseudo-normals) and ``total`` the
    perimeter.  A coarse nearest vertex picks a window of segments that is
    then searched exactly; the outline must be sampled densely (<= 0.25 px).
    """
    import numpy as np

    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    vertices = np.asarray(outline, dtype=np.float64).reshape(-1, 2)
    count = len(vertices)
    if count < 3:
        raise ValueError("outline_needs_three_vertices")
    vectors = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.hypot(vectors[:, 0], vectors[:, 1])
    total = float(lengths.sum())
    if not total > 0:
        raise ValueError("outline_has_no_length")
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)[:-1]))
    ends = vertices + vectors
    area = 0.5 * float(np.sum(vertices[:, 0] * ends[:, 1]
                              - ends[:, 0] * vertices[:, 1]))
    orientation = 1.0 if area >= 0 else -1.0
    safe = np.where(lengths > 0, lengths, 1.0)
    normals = orientation * np.column_stack((vectors[:, 1], -vectors[:, 0])) / safe[:, None]
    pseudo = normals + np.roll(normals, 1, axis=0)
    norm = np.hypot(pseudo[:, 0], pseudo[:, 1])
    pseudo = np.where(norm[:, None] > 1e-12, pseudo / np.where(norm > 1e-12, norm, 1.0)[:, None],
                      normals)
    if not len(points):
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), total
    stride = max(1, count // max(1, int(math.ceil(total / 2.0))))
    coarse = np.arange(0, count, stride)
    nearest = np.empty(len(points), dtype=np.int64)
    for first in range(0, len(points), 2048):
        block = points[first:first + 2048]
        squared = ((block[:, None, :] - vertices[coarse][None, :, :]) ** 2).sum(-1)
        nearest[first:first + 2048] = coarse[np.argmin(squared, axis=1)]
    half = 3 * stride + 8
    offsets = np.arange(-half, half + 1)
    arc = np.empty(len(points))
    signed = np.empty(len(points))
    for first in range(0, len(points), 2048):
        block = points[first:first + 2048]
        segments = (nearest[first:first + 2048, None] + offsets[None, :]) % count
        starts = vertices[segments]
        steps = vectors[segments]
        squared_length = (steps ** 2).sum(-1)
        t = np.clip(((block[:, None, :] - starts) * steps).sum(-1)
                    / np.where(squared_length > 0, squared_length, 1.0), 0.0, 1.0)
        closest = starts + t[..., None] * steps
        squared = ((block[:, None, :] - closest) ** 2).sum(-1)
        best = np.argmin(squared, axis=1)
        rows = np.arange(len(block))
        segment = segments[rows, best]
        fraction = t[rows, best]
        nearest_point = closest[rows, best]
        normal = np.where((fraction <= 0)[:, None], pseudo[segment],
                          np.where((fraction >= 1)[:, None],
                                   pseudo[(segment + 1) % count], normals[segment]))
        offset = block - nearest_point
        distance = np.sqrt(squared[rows, best])
        side = np.sign((offset * normal).sum(-1))
        signed[first:first + 2048] = distance * np.where(side < 0, -1.0, 1.0)
        arc[first:first + 2048] = np.mod(cumulative[segment] + fraction * lengths[segment], total)
    return arc, signed, total


def _project_traced(points, traced):
    """Nearest traced subpath of each point: ``(distance, bin, bins)``.

    Bins are PROFILE_BIN_PX of arc length per subpath, numbered over all
    subpaths; ``bins`` lists ``(first_bin, bin_count)`` per subpath.
    """
    import numpy as np

    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    distance = np.full(len(points), np.inf)
    bin_index = np.full(len(points), -1, dtype=np.int64)
    bins = []
    first = 0
    for polyline in traced:
        arc, signed, total = _project_closed(points, polyline)
        count = max(1, int(round(total / PROFILE_BIN_PX)))
        index = np.minimum((arc / (total / count)).astype(np.int64), count - 1)
        closer = np.abs(signed) < distance
        distance = np.where(closer, np.abs(signed), distance)
        bin_index = np.where(closer, first + index, bin_index)
        bins.append((first, count))
        first += count
    return distance, bin_index, bins


def _isolated_tree(node, ancestors):
    """A root holding only this element's geometry, painted opaque black."""
    import source_scene_window as ssw

    root = ET.Element(f"{{{_SVG_NS}}}svg")
    tag = _local(node.tag)
    geometry = {name: node.get(name) for name in GEOMETRY_ATTRIBUTES.get(tag, ())
                if node.get(name) is not None}
    rule = ssw._resolved(node, ancestors, "fill-rule") or "nonzero"
    ET.SubElement(root, f"{{{_SVG_NS}}}{tag}",
                  {**geometry, "fill": "#000000", "fill-rule": rule})
    return root


def _tree_without(root, key):
    """A copy of the document root with element ``key`` removed."""
    clone = copy.deepcopy(root)
    nodes = list(clone.iter())
    target = nodes[key]
    for parent in nodes:
        for child in list(parent):
            if child is target:
                parent.remove(child)
                return clone
    raise ValueError("evidence_element_not_found")


def _evidence_render(root, mapping, window):
    """RGBA of one native window of an SVG tree at the document's scale.

    Evidence only (masks and contacts); the guards use their own renders.
    """
    import numpy as np
    import resvg_py
    from PIL import Image

    x0, y0, x1, y1 = window
    scale = float(mapping["scale"])
    tx, ty = (float(value) for value in mapping["translate"])
    clone = copy.deepcopy(root)
    clone.set("width", str(x1 - x0))
    clone.set("height", str(y1 - y0))
    clone.set("viewBox", " ".join(repr(float(value)) for value in (
        (x0 - tx) / scale, (y0 - ty) / scale, (x1 - x0) / scale,
        (y1 - y0) / scale)))
    clone.attrib.pop("preserveAspectRatio", None)
    ET.register_namespace("", _SVG_NS)
    ET.register_namespace("inkscape", _INKSCAPE_NS)
    png = resvg_py.svg_to_bytes(
        svg_string=ET.tostring(clone, encoding="unicode"), width=x1 - x0,
        height=y1 - y0, background=None, skip_system_fonts=True,
        log_information=False, shape_rendering="geometric_precision")
    with Image.open(io.BytesIO(png)) as image:
        array = np.asarray(image.convert("RGBA")).copy()
    if array.shape[:2] != (y1 - y0, x1 - x0):
        raise ValueError("evidence_render_size_mismatch")
    return array


def _crossing_pixels(coverage, valid):
    """``(axis, row, column)`` of each crossing, in the helper's point order.

    Mirrors ``source_gradient_primitive._coverage_contour_points``: vertical
    neighbour pairs first, then horizontal ones, each in row-major order;
    the pair is ``(row, column)`` and the next pixel along ``axis``.
    """
    import numpy as np

    rows = []
    for axis in (0, 1):
        a = coverage[:-1, :] if axis == 0 else coverage[:, :-1]
        b = coverage[1:, :] if axis == 0 else coverage[:, 1:]
        crossing = (a > .5) != (b > .5)
        crossing &= ((valid[:-1, :] & valid[1:, :]) if axis == 0
                     else (valid[:, :-1] & valid[:, 1:]))
        yy, xx = np.where(crossing)
        rows.append(np.column_stack((np.full(len(yy), axis), yy, xx)))
    return np.concatenate(rows).astype(np.int64)


def _edge_spreads(coverage, credible, pairs, selected):
    """Gaussian edge spread at selected crossings, NaN where not measured.

    The coverage line through a crossing along its pixel axis (8 pixels,
    the pair in the middle) and the two parallel lines beside it must all
    be credible, run monotonically from near 1 to near 0, and cross at
    positions that differ by at most tan(10 degrees): the edge is straight
    and near the axis there.  The middle line is then fitted by a pixel-
    integrated Gaussian-blurred step whose position is the line's area; the
    spread is the standard deviation of blur and pixel aperture together.
    """
    import numpy as np

    spreads = np.full(len(pairs), np.nan)
    indices = np.flatnonzero(selected)
    if not len(indices):
        return spreads
    height, width = coverage.shape
    samples = SPREAD_PROFILE_PIXELS
    along = np.arange(samples) - (samples // 2 - 1)
    across = np.array([-1, 0, 1])
    axis, yy, xx = (pairs[indices, column] for column in range(3))
    vertical = (axis == 0)[:, None, None]
    rows = np.where(vertical, yy[:, None, None] + along[None, None, :],
                    yy[:, None, None] + across[None, :, None])
    columns = np.where(vertical, xx[:, None, None] + across[None, :, None],
                       xx[:, None, None] + along[None, None, :])
    inside = ((rows >= 0) & (rows < height) & (columns >= 0)
              & (columns < width)).all(axis=(1, 2))
    rows, columns = np.clip(rows, 0, height - 1), np.clip(columns, 0, width - 1)
    lines = coverage[rows, columns]
    trusted = credible[rows, columns].all(axis=(1, 2)) & inside
    middle = samples // 2 - 1
    falling = lines[:, 1, middle] > lines[:, 1, middle + 1]
    lines = np.where(falling[:, None, None], lines, lines[:, :, ::-1])
    rise = np.diff(lines, axis=-1).max(axis=(1, 2))
    ends = ((lines[:, :, 0] >= 1 - SPREAD_PROFILE_END_MARGIN).all(axis=1)
            & (lines[:, :, -1] <= SPREAD_PROFILE_END_MARGIN).all(axis=1))
    position = lines.sum(axis=-1)
    tilt = math.tan(math.radians(SPREAD_MAXIMUM_TILT_DEGREES))
    straight = ((np.abs(position[:, 0] - position[:, 1]) <= tilt)
                & (np.abs(position[:, 2] - position[:, 1]) <= tilt))
    usable = np.flatnonzero(trusted & ends & straight
                            & (rise <= SPREAD_MAXIMUM_STEP_RISE))
    if len(usable) > SPREAD_MAXIMUM_SAMPLES:
        usable = usable[np.unique(np.linspace(
            0, len(usable) - 1, SPREAD_MAXIMUM_SAMPLES).astype(np.int64))]
    if not len(usable):
        return spreads
    blur = np.arange(0.0, SPREAD_BLUR_MAXIMUM_PX + 1e-9, SPREAD_BLUR_STEP_PX)
    model = _integrated_step(position[usable, 1][:, None], blur[None, :], samples)
    error = ((model - lines[usable, 1][:, None, :]) ** 2).sum(axis=-1)
    best = blur[np.argmin(error, axis=1)]
    spreads[indices[usable]] = np.sqrt(best * best + 1.0 / 12.0)
    return spreads


def _usable_classes():
    """Band classes whose edge points the profile uses.

    Paper, and a band with no pixels at all (a sliver or notch of the trace
    narrower than the band): nothing there contradicts the paper model the
    points already passed.  A mixed band never counts; another ink counts
    only under the ink-ink model.
    """
    if INK_INK_BINS not in INK_INK_POLICIES:
        raise ValueError(f"unknown INK_INK_BINS policy {INK_INK_BINS!r}")
    return ((BAND_UNKNOWN, BAND_PAPER, BAND_INK) if INK_INK_BINS == "model"
            else (BAND_UNKNOWN, BAND_PAPER))


def edge_points(document, key):
    """Source edge evidence of one element (PLAN 2.4 steps 1-4).

    ROI: the traced outline's native bbox dilated by ROI_DILATION_PX.  The
    colour model is source_boundary_evidence's unmixing (F29) without its
    cross-fitted supplement: paper P, the inside colour I as the 11x11 box
    mean of the element's own core (its native mask eroded 5x5, foreground,
    not in contact with another drawable, processed alpha >= 240), coverage,
    RMS residual and credibility with the inherited thresholds; confident
    paper has coverage 0 and contact pixels are never credible.  Edge points
    are the 0.5-crossings of coverage between two credible 4-neighbour
    pixels of the ROI that lie within EDGE_POINT_TRACE_DISTANCE_PX of the
    traced outline.  Each carries the band class of its part of the traced
    outline (the pixels 1.5-3 px outside it): paper, another ink, mixed or
    unknown (no band pixels, as in a notch narrower than the band).  With
    ``INK_INK_BINS == "model"`` the pixels next to a uniform
    ink band are unmixed against that band's median colour B instead, with
    the same contrast and residual tests (and no contact exclusion).
    """
    import numpy as np
    from source_edge_reconstruction import _box_mean, _morph
    from source_gradient_primitive import _coverage_contour_points

    if INK_INK_BINS not in INK_INK_POLICIES:
        raise ValueError(f"unknown INK_INK_BINS policy {INK_INK_BINS!r}")
    node = document.nodes[key]
    ancestors = document.ancestors(key)
    for owner in [*ancestors, node]:
        if owner.get("transform") is not None:
            raise ValueError("evidence_transform_unsupported")
    mapping = document.native_mapping
    source = document.source_rgba
    height, width = source.shape[:2]
    traced = element_outline(node, mapping)
    if not traced:
        raise ValueError("evidence_outline_empty")
    every = np.vstack(traced)
    roi = (max(0, int(math.floor(every[:, 0].min() - ROI_DILATION_PX))),
           max(0, int(math.floor(every[:, 1].min() - ROI_DILATION_PX))),
           min(width, int(math.ceil(every[:, 0].max() + ROI_DILATION_PX))),
           min(height, int(math.ceil(every[:, 1].max() + ROI_DILATION_PX))))
    if roi[0] >= roi[2] or roi[1] >= roi[3]:
        raise ValueError("evidence_roi_outside_canvas")
    margin = EVIDENCE_WINDOW_MARGIN_PX
    window = (max(0, roi[0] - margin), max(0, roi[1] - margin),
              min(width, roi[2] + margin), min(height, roi[3] + margin))
    wx0, wy0, wx1, wy1 = window
    mask = _evidence_render(_isolated_tree(node, ancestors), mapping,
                            window)[:, :, 3] >= 128
    others = _evidence_render(_tree_without(document.root, key), mapping,
                              window)[:, :, 3]
    foreground, background = document.source_masks()
    fg = foreground[wy0:wy1, wx0:wx1]
    bg = background[wy0:wy1, wx0:wx1]
    rgb = source[wy0:wy1, wx0:wx1, :3].astype(np.float64)
    processed_alpha = document.reference_rgba[wy0:wy1, wx0:wx1, 3]
    paper = np.asarray(document.paper["rgb"], dtype=np.float64)

    # Paper model (source_boundary_evidence.py, F29), unchanged.
    contact = _morph(others >= CONTACT_ALPHA_MINIMUM, CONTACT_DILATION_KERNEL_PX)
    core = (_morph(mask, CORE_EROSION_KERNEL_PX, erode=True) & fg & ~contact
            & (processed_alpha >= CORE_PROCESSED_ALPHA_MINIMUM))
    inside, count = _box_mean(rgb, core, INSIDE_BOX_MEAN_RADIUS_PX)
    coverage, residual, norm = _unmix(rgb, paper, inside)
    coverage[bg] = 0
    credible = (((count > CREDIBLE_MINIMUM_BOX_COUNT_EXCLUSIVE)
                 & (norm >= CREDIBLE_MINIMUM_CONTRAST_SQUARED)
                 & (residual <= CREDIBLE_MAXIMUM_RMS_RESIDUAL)) | bg) & ~contact

    roi_mask = np.zeros(mask.shape, dtype=bool)
    roi_mask[roi[1] - wy0:roi[3] - wy0, roi[0] - wx0:roi[2] - wx0] = True
    reach = 2 * (int(math.ceil(OUTSIDE_BAND_PX[1])) + 1) + 1
    near = roi_mask & _morph(mask, reach) & ~_morph(mask, reach, erode=True)
    near_y, near_x = np.nonzero(near)
    centres = np.column_stack((near_x + wx0 + 0.5, near_y + wy0 + 0.5))
    near_distance, near_bin, bins = _project_traced(centres, traced)
    total_bins = sum(bin_count for _first, bin_count in bins)
    band = ((~mask[near_y, near_x]) & (near_distance >= OUTSIDE_BAND_PX[0])
            & (near_distance <= OUTSIDE_BAND_PX[1]))

    # Band class per traced bin, pooled with the neighbouring bins.
    band_bins = near_bin[band]
    band_paper = bg[near_y[band], near_x[band]]
    band_ink = fg[near_y[band], near_x[band]] & ~band_paper
    pooled_bins, pooled_pixels = [], []
    owner = np.zeros(total_bins, dtype=np.int64)
    sizes = np.ones(total_bins, dtype=np.int64)
    for first, bin_count in bins:
        owner[first:first + bin_count] = first
        sizes[first:first + bin_count] = bin_count
    pixel_index = np.arange(len(band_bins))
    for shift in range(-BAND_CLASS_NEIGHBOUR_BINS, BAND_CLASS_NEIGHBOUR_BINS + 1):
        base = owner[band_bins]
        pooled_bins.append(base + (band_bins - base + shift) % sizes[band_bins])
        pooled_pixels.append(pixel_index)
    pooled_bins = np.concatenate(pooled_bins) if pooled_bins else np.zeros(0, np.int64)
    pooled_pixels = np.concatenate(pooled_pixels) if pooled_pixels else np.zeros(0, np.int64)
    pixels_per_bin = np.bincount(pooled_bins, minlength=total_bins)
    paper_per_bin = np.bincount(pooled_bins, weights=band_paper[pooled_pixels],
                                minlength=total_bins)
    ink_per_bin = np.bincount(pooled_bins, weights=band_ink[pooled_pixels],
                              minlength=total_bins)
    classes = np.full(total_bins, BAND_MIXED, dtype=np.int64)
    classes[pixels_per_bin == 0] = BAND_UNKNOWN
    classes[(pixels_per_bin > 0) & (paper_per_bin == pixels_per_bin)] = BAND_PAPER
    ink_bins = np.flatnonzero((pixels_per_bin > 0) & (ink_per_bin == pixels_per_bin))
    classes[ink_bins] = BAND_INK
    ink_colours = np.full((total_bins, 3), np.nan)
    if INK_INK_BINS == "model" and len(ink_bins):
        band_rgb = rgb[near_y[band], near_x[band]]
        order = np.argsort(pooled_bins, kind="stable")
        sorted_bins = pooled_bins[order]
        starts = np.searchsorted(sorted_bins, ink_bins, side="left")
        stops = np.searchsorted(sorted_bins, ink_bins, side="right")
        for bin_id, start, stop in zip(ink_bins, starts, stops):
            colours = band_rgb[pooled_pixels[order[start:stop]]]
            median = np.median(colours, axis=0)
            spread = np.median(np.abs(colours - median), axis=0)
            if float(spread.max()) <= INK_INK_BAND_MAD_MAXIMUM:
                ink_colours[bin_id] = median
            else:
                classes[bin_id] = BAND_MIXED
        # Ink model: pixels next to a uniform ink band are unmixed against B.
        ink_pixel = ((near_distance <= OUTSIDE_BAND_PX[1])
                     & (classes[near_bin] == BAND_INK))
        rows, cols = near_y[ink_pixel], near_x[ink_pixel]
        outside = ink_colours[near_bin[ink_pixel]]
        ink_coverage, ink_residual, ink_norm = _unmix(rgb[rows, cols], outside,
                                                      inside[rows, cols])
        coverage[rows, cols] = ink_coverage
        credible[rows, cols] = ((count[rows, cols] > CREDIBLE_MINIMUM_BOX_COUNT_EXCLUSIVE)
                                & (ink_norm >= CREDIBLE_MINIMUM_CONTRAST_SQUARED)
                                & (ink_residual <= CREDIBLE_MAXIMUM_RMS_RESIDUAL))

    valid = credible & roi_mask
    crossings = _coverage_contour_points(coverage, valid)
    pairs = _crossing_pixels(coverage, valid)
    if len(crossings) != len(pairs):
        raise RuntimeError("evidence_crossing_order_mismatch")
    points = (np.asarray(crossings, dtype=np.float64).reshape(-1, 2)
              + np.array([wx0, wy0], dtype=np.float64))
    distance, point_bin, _bins = _project_traced(points, traced)
    keep = distance <= EDGE_POINT_TRACE_DISTANCE_PX
    point_classes = np.where(point_bin >= 0, classes[np.maximum(point_bin, 0)],
                             BAND_UNKNOWN)
    spreads = _edge_spreads(coverage, credible, pairs,
                            keep & np.isin(point_classes, _usable_classes()))
    kept_classes = point_classes[keep]
    summary = {
        "roi": list(roi),
        "window": list(window),
        "ink_ink_bins": INK_INK_BINS,
        "paper_rgb": [float(value) for value in paper],
        "core_pixels": int(core.sum()),
        "contact_pixels_in_roi": int((contact & roi_mask).sum()),
        "credible_pixels_in_roi": int(valid.sum()),
        "crossings": int(len(points)),
        "edge_points": int(keep.sum()),
        "points_by_band": {name: int(np.count_nonzero(kept_classes == code))
                           for code, name in enumerate(BAND_CLASS_NAMES)},
        "traced_bins": int(total_bins),
        "traced_bins_by_band": {name: int(np.count_nonzero(classes == code))
                                for code, name in enumerate(BAND_CLASS_NAMES)},
        "spread_samples": int(np.count_nonzero(np.isfinite(spreads[keep]))),
    }
    return EdgeEvidence(
        key=int(key), roi=roi, window=window, traced=traced,
        points=points[keep], classes=kept_classes, spreads=spreads[keep],
        ink_ink=INK_INK_BINS, summary=summary)


def edge_profile(evidence, outline):
    """Displacement profile of the edge points against one candidate outline.

    PLAN 2.4 steps 5-6: every edge point is projected onto the closed
    ``outline`` (native, sampled at <= OUTLINE_SAMPLE_STEP_PX) as arc length
    s and signed distance d (outward positive); points are binned by s into
    equal bins of about PROFILE_BIN_PX.  A bin is valid when it holds points
    and every one of them has a usable band class (``_usable_classes``:
    paper or no band; also uniform ink with ``INK_INK_BINS == "model"``);
    its value is the median d.  Returns
    the statistics ``decide`` judges (``f_valid``, ``sigma``, ``w``,
    ``max_dev``, ``A3``) with ``tau``, counts, and the per-bin arrays under
    ``profile``.
    """
    import numpy as np

    usable_codes = _usable_classes()
    points = np.asarray(evidence.points, dtype=np.float64).reshape(-1, 2)
    classes = np.asarray(evidence.classes)
    spreads = np.asarray(evidence.spreads, dtype=np.float64)
    arc, signed, total = _project_closed(points, outline)
    bin_count = max(1, int(round(total / PROFILE_BIN_PX)))
    index = np.minimum((arc / (total / bin_count)).astype(np.int64), bin_count - 1)
    usable = np.isin(classes, usable_codes)
    points_per_bin = np.bincount(index, minlength=bin_count)
    unusable_per_bin = np.bincount(index[~usable], minlength=bin_count)
    valid = (points_per_bin > 0) & (unusable_per_bin == 0)
    values = np.full(bin_count, np.nan)
    order = np.lexsort((signed, index))
    sorted_index, sorted_signed = index[order], signed[order]
    starts = np.searchsorted(sorted_index, np.arange(bin_count), side="left")
    lows = starts + (points_per_bin - 1) // 2
    highs = starts + points_per_bin // 2
    filled = np.flatnonzero(valid)
    values[filled] = 0.5 * (sorted_signed[lows[filled]] + sorted_signed[highs[filled]])

    window = int(MOVING_MEAN_WINDOW_BINS)
    offsets = range(-((window - 1) // 2), window // 2 + 1)
    total_value = np.zeros(bin_count)
    total_count = np.zeros(bin_count)
    for offset in offsets:
        shifted = np.roll(values, -offset)
        present = ~np.isnan(shifted)
        total_value += np.where(present, shifted, 0.0)
        total_count += present
    mean = np.where(total_count >= MOVING_MEAN_MINIMUM_VALID_BINS,
                    total_value / np.maximum(total_count, 1), np.nan)
    both = valid & ~np.isnan(mean)
    if both.any():
        deviation = values[both] - mean[both]
        sigma = MAD_TO_SIGMA * float(np.median(np.abs(
            deviation - np.median(deviation))))
    else:
        sigma = 0.0
    defined = ~np.isnan(mean)
    max_dev = float(np.max(np.abs(mean[defined]))) if defined.any() else 0.0
    run = int(SYSTEMATIC_RUN_BINS)
    sign = np.where(defined, np.sign(np.where(defined, mean, 0.0)), 0.0)
    magnitude = np.where(defined, np.abs(np.where(defined, mean, 0.0)), 0.0)
    level = np.full(bin_count, np.inf)
    same = np.ones(bin_count, dtype=bool)
    for offset in range(run):
        shifted_sign = np.roll(sign, -offset)
        same &= (shifted_sign == sign) & (sign != 0)
        level = np.minimum(level, np.roll(magnitude, -offset))
    a3 = float(level[same].max()) if same.any() else 0.0
    in_valid_bin = valid[index] & usable
    measured = spreads[in_valid_bin]
    measured = measured[np.isfinite(measured)]
    spread = float(np.median(measured)) if len(measured) else CRISP_EDGE_SPREAD_PX
    f_valid = float(np.count_nonzero(valid)) / bin_count
    return {
        "f_valid": f_valid,
        "sigma": sigma,
        "w": spread,
        "max_dev": max_dev,
        "A3": a3,
        "tau": tolerance(spread, sigma),
        "bins": bin_count,
        "valid_bins": int(np.count_nonzero(valid)),
        "points": int(len(points)),
        "usable_points": int(np.count_nonzero(usable)),
        "spread_samples": int(len(measured)),
        "w_source": "measured" if len(measured) else "crisp_default",
        "perimeter_px": total,
        "profile": {"d": values, "d_bar": mean, "valid": valid},
    }


def profile_evidence(stats):
    """The fields of one profile that ``decide`` and the report use."""
    return {name: float(stats[name]) for name in (*EVIDENCE_FIELDS, "tau")}


def _rect_family_sdf(points, x0, y0, x1, y1, radius):
    """Signed distance (outside positive) to an axis-aligned rounded rect."""
    import numpy as np

    centre_x, centre_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    qx = np.abs(points[:, 0] - centre_x) - ((x1 - x0) / 2.0 - radius)
    qy = np.abs(points[:, 1] - centre_y) - ((y1 - y0) / 2.0 - radius)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    return outside + np.minimum(np.maximum(qx, qy), 0.0) - radius


def rect_family_params(kind, vector):
    """``{x0, y0, x1, y1, r}`` of one kind's parameter vector."""
    values = [float(value) for value in vector]
    if kind == "rect":
        x0, y0, x1, y1 = values
        radius = 0.0
    elif kind == "round_rect":
        x0, y0, x1, y1, radius = values
    elif kind == "stadium":
        x0, y0, x1, y1 = values
        radius = min(x1 - x0, y1 - y0) / 2.0
    else:
        raise ValueError(f"unknown rect-family kind {kind!r}")
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "r": radius}


def _rect_family_vector(kind, params):
    vector = [params["x0"], params["y0"], params["x1"], params["y1"]]
    if kind == "round_rect":
        vector.append(params["r"])
    return vector


def _rect_family_valid(kind, params):
    width, height = params["x1"] - params["x0"], params["y1"] - params["y0"]
    if not (width > 0 and height > 0 and all(
            math.isfinite(value) for value in params.values())):
        return False
    if kind == "round_rect":
        return 0.0 < params["r"] < min(width, height) / 2.0
    return True


def fit_rect_family(points, kind):
    """Fit one rect-family candidate to native edge points.

    The initial sides come from source_gradient_primitive's helpers: the
    equal-radius rounded rectangle takes sides and radius from
    ``_roundrect_sides_and_radius`` (its support checks raise ValueError);
    the sharp rectangle and the stadium (``r = min(w, h) / 2``) take the
    side medians only.  A Huber-weighted Gauss-Newton fit of the signed
    distance then refines the parameters.  Returns ``{x0, y0, x1, y1, r}``.
    """
    import numpy as np
    from source_gradient_primitive import (_roundrect_side_medians,
                                           _roundrect_sides_and_radius)

    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < FIT_MINIMUM_POINTS:
        raise ValueError(REASON_INSUFFICIENT_EDGE_POINTS)
    if kind == "round_rect":
        sides = _roundrect_sides_and_radius(points, 1.0)
        initial = {"x0": sides["left"], "y0": sides["top"],
                   "x1": sides["right"], "y1": sides["bottom"],
                   "r": sides["radius"]}
    else:
        left, right, top, bottom = _roundrect_side_medians(points)
        initial = rect_family_params(kind, (left, top, right, bottom))
    if not _rect_family_valid(kind, initial):
        raise ValueError(REASON_FIT_DEGENERATE)
    vector = np.asarray(_rect_family_vector(kind, initial), dtype=np.float64)

    def residuals(values):
        params = rect_family_params(kind, values)
        return _rect_family_sdf(points, params["x0"], params["y0"],
                                params["x1"], params["y1"], params["r"])

    def loss(values, limit):
        absolute = np.abs(residuals(values))
        return float(np.sum(np.where(absolute <= limit, 0.5 * absolute ** 2,
                                     limit * (absolute - 0.5 * limit))))

    step_size = 1e-5
    for _iteration in range(FIT_MAXIMUM_ITERATIONS):
        current = residuals(vector)
        centre = float(np.median(current))
        scale = max(FIT_MINIMUM_SCALE_PX,
                    MAD_TO_SIGMA * float(np.median(np.abs(current - centre))))
        limit = FIT_HUBER_K * scale
        absolute = np.abs(current)
        weights = np.where(absolute <= limit, 1.0, limit / np.maximum(absolute, 1e-12))
        jacobian = np.empty((len(points), len(vector)))
        for column in range(len(vector)):
            delta = np.zeros(len(vector))
            delta[column] = step_size
            jacobian[:, column] = (residuals(vector + delta)
                                   - residuals(vector - delta)) / (2 * step_size)
        normal = jacobian.T @ (jacobian * weights[:, None])
        gradient = jacobian.T @ (weights * current)
        damping = 1e-9 * max(1.0, float(np.trace(normal)) / len(vector))
        try:
            step = -np.linalg.solve(normal + damping * np.eye(len(vector)),
                                    gradient)
        except np.linalg.LinAlgError:
            break
        before = loss(vector, limit)
        accepted = False
        for _halving in range(12):
            trial = vector + step
            if (_rect_family_valid(kind, rect_family_params(kind, trial))
                    and loss(trial, limit) <= before):
                vector, accepted = trial, True
                break
            step = step / 2.0
        if not accepted or float(np.max(np.abs(step))) < 1e-7:
            break
    params = rect_family_params(kind, vector)
    if not _rect_family_valid(kind, params):
        raise ValueError(REASON_FIT_DEGENERATE)
    if kind == "round_rect" and not (
            ROUND_RECT_RADIUS_MARGIN_PX <= params["r"]
            < min(params["x1"] - params["x0"], params["y1"] - params["y0"]) / 2.0
            - ROUND_RECT_RADIUS_MARGIN_PX):
        raise ValueError(REASON_RADIUS_AMBIGUOUS)
    return params


def snap_value(value, grids=SNAP_GRIDS_PX):
    """Snap one native coordinate or radius (PLAN 2.5).

    The coarsest grid g for which the nearest grid value is within
    ``SNAP_MAXIMUM_FRACTION_OF_GRID * g``; otherwise the value rounded to
    ``UNSNAPPED_DECIMALS``.  Returns ``(value, grid or None)``.
    """
    value = float(value)
    for grid in grids:
        snapped = math.floor(value / grid + 0.5) * grid
        if abs(snapped - value) <= grid * SNAP_MAXIMUM_FRACTION_OF_GRID + 1e-12:
            return float(snapped), float(grid)
    return round(value, UNSNAPPED_DECIMALS), None


def snap_rect_family(kind, params, seam_edges=()):
    """Snap a rect-family candidate's edges and radius (PLAN 2.5).

    Edges named in ``seam_edges`` (``x0``, ``y0``, ``x1``, ``y1``), shared
    with a seam partner, use the integer grid only.  A stadium's radius
    follows its snapped sides; a sharp rectangle keeps ``r = 0``.  Returns
    ``(params, grids)`` with each value's grid (None when unsnapped).
    """
    snapped, grids = {}, {}
    for name in ("x0", "y0", "x1", "y1"):
        choices = (SEAM_GRID_PX,) if name in seam_edges else SNAP_GRIDS_PX
        snapped[name], grids[name] = snap_value(params[name], choices)
    if kind == "round_rect":
        snapped["r"], grids["r"] = snap_value(params["r"])
    else:
        snapped["r"] = rect_family_params(
            kind, _rect_family_vector(kind, snapped))["r"]
        grids["r"] = None
    return snapped, grids


def round_rect_family(kind, params):
    """The unsnapped fit rounded to ``UNSNAPPED_DECIMALS``."""
    rounded = {name: round(float(params[name]), UNSNAPPED_DECIMALS)
               for name in ("x0", "y0", "x1", "y1")}
    if kind == "round_rect":
        rounded["r"] = round(float(params["r"]), UNSNAPPED_DECIMALS)
    else:
        rounded["r"] = rect_family_params(
            kind, _rect_family_vector(kind, rounded))["r"]
    return rounded


def is_circle_class(params, tau):
    """``|w - h| <= tau`` and ``r >= min(w, h) / 2 - tau`` (left to C3)."""
    width, height = params["x1"] - params["x0"], params["y1"] - params["y0"]
    return (abs(width - height) <= tau
            and params["r"] >= min(width, height) / 2.0 - tau)


def traced_distance(evidence, outline):
    """Largest distance from the traced outline to one candidate outline."""
    import numpy as np

    largest = 0.0
    for polyline in evidence.traced:
        _arc, signed, _total = _project_closed(polyline, outline)
        if len(signed):
            largest = max(largest, float(np.max(np.abs(signed))))
    return largest


def assess_rect_family(evidence, *, seam_edges=()):
    """Judge the rect-family candidates of one element, simplest first.

    Each kind of RECT_FAMILY_KINDS is fitted to the usable edge points; a
    fit farther than PREFILTER_TRACED_DISTANCE_PX from the traced outline
    is not judged (C1 eligibility).  The others are profiled and decided
    (PLAN 2.5); the first ACCEPT wins.  The winner's snapped parameters are
    profiled again and must still ACCEPT; otherwise the fit rounded to
    UNSNAPPED_DECIMALS is profiled and must ACCEPT, or the candidate fails
    closed.  Returns ``candidates`` (one row per kind tried) and
    ``selected`` (the accepted row or None).  Rows carry the native
    parameters, the traced outline's largest distance to the candidate,
    the profile evidence, the decision and whether the candidate is of the
    circle class.
    """
    import numpy as np

    usable = np.isin(np.asarray(evidence.classes), _usable_classes())
    points = np.asarray(evidence.points, dtype=np.float64)[usable]
    result = {"candidates": [], "selected": None, "usable_points": int(len(points))}
    for kind in RECT_FAMILY_KINDS:
        row = {"kind": kind}
        result["candidates"].append(row)
        try:
            params = fit_rect_family(points, kind)
        except ValueError as exc:
            row.update(status="unavailable", reason=str(exc))
            continue
        outline = rect_family_outline(params)
        distance = traced_distance(evidence, outline)
        row.update(params=params, traced_distance_px=distance)
        if distance > PREFILTER_TRACED_DISTANCE_PX:
            row.update(status="prefiltered", reason=REASON_PREFILTER)
            continue
        stats = edge_profile(evidence, outline)
        decision = decide(profile_evidence(stats))
        row.update(status="decided", evidence=profile_evidence(stats),
                   decision=decision,
                   counts={name: stats[name] for name in (
                       "bins", "valid_bins", "points", "usable_points",
                       "spread_samples", "w_source")},
                   circle_class=is_circle_class(params, decision["tau"])
                   if decision["tau"] is not None else False)
        if decision["verdict"] != VERDICT_ACCEPT:
            continue
        snapped, grids = snap_rect_family(kind, params, seam_edges)
        snapped_outline = rect_family_outline(snapped)
        snapped_stats = edge_profile(evidence, snapped_outline)
        snapped_decision = decide(profile_evidence(snapped_stats))
        row["snap"] = {"params": snapped, "grids": grids,
                       "evidence": profile_evidence(snapped_stats),
                       "decision": snapped_decision}
        if snapped_decision["verdict"] == VERDICT_ACCEPT:
            final, final_stats, final_decision, snapped_used = (
                snapped, snapped_stats, snapped_decision, True)
            final_outline = snapped_outline
        else:
            final = round_rect_family(kind, params)
            final_outline = rect_family_outline(final)
            final_stats = edge_profile(evidence, final_outline)
            final_decision = decide(profile_evidence(final_stats))
            snapped_used = False
            if final_decision["verdict"] != VERDICT_ACCEPT:
                row.update(status="rejected", reason=REASON_ROUNDING_NOT_ACCEPTED,
                           final_decision=final_decision)
                continue
        row.update(status="accepted", final=final, snapped=snapped_used,
                   final_evidence=profile_evidence(final_stats),
                   final_decision=final_decision,
                   final_traced_distance_px=traced_distance(evidence, final_outline),
                   circle_class=is_circle_class(final, final_decision["tau"]))
        result["selected"] = row
        break
    return result


# --------------------------------------------------------------------------
# C1 generator (PLAN 3, C1): sharp rectangle, equal-radius rounded rectangle
# and stadium for flat fills.  Eligibility (PLAN 2.10 plus the C1 size
# rule), seams, the emission contract (2.7) and hints.
# --------------------------------------------------------------------------

RECT_FAMILY_GENERATOR = "rect_family"
# C1 size rule: a traced bbox side below this many native px is left to C7.
MINIMUM_SIDE_PX = 8.0
# A seam: at least SEAM_MINIMUM_RUN_PX of an element's traced outline lies
# within SEAM_COINCIDENCE_PX of another drawable's outline.  The sides on a
# seam snap to the integer grid (PLAN 2.5) and move only together with every
# partner, to the same coordinate, in one sub-change; otherwise none moves.
SEAM_COINCIDENCE_PX = 0.75
SEAM_MINIMUM_RUN_PX = 3.0
# A hint needs an UNDECIDABLE candidate with max_dev within this multiple of
# tau: the rule PLAN 4 gives C3's hints, applied to C1's kinds.
HINT_MAXIMUM_RATIO = 1.5
EMITTED_MAXIMUM_DECIMALS = 6

SHAPE_CLAIM_ATTRIBUTE = "data-avc-regular-shape"
EDITS_CLAIM_ATTRIBUTE = "data-avc-regular-edits"
TOLERANCE_CLAIM_ATTRIBUTE = "data-avc-regular-tolerance-px"
DEVIATION_CLAIM_ATTRIBUTE = "data-avc-regular-max-deviation-px"
HINT_CLAIM_ATTRIBUTE = "data-avc-regular-hint"
VERDICT_CLAIM_ATTRIBUTE = "data-avc-regular-verdict"
# Geometry claims describe the emitted geometry and go stale when it
# changes; source-evidence claims describe the source and stay (PLAN 2.7).
GEOMETRY_CLAIMS = (SHAPE_CLAIM_ATTRIBUTE, EDITS_CLAIM_ATTRIBUTE,
                   TOLERANCE_CLAIM_ATTRIBUTE, DEVIATION_CLAIM_ATTRIBUTE)
SOURCE_EVIDENCE_CLAIMS = (HINT_CLAIM_ATTRIBUTE, VERDICT_CLAIM_ATTRIBUTE)
SHAPE_CLAIM_VALUES = types.MappingProxyType({
    "rect": "rect", "round_rect": "round-rect", "stadium": "stadium"})
HINT_CLAIM_VALUES = types.MappingProxyType({
    "rect": "rect", "round_rect": "round-rect", "stadium": "round-rect"})
# The handoff wording (PLAN C1 change 5); designer-facing text is U7.
HINT_TEXTS = types.MappingProxyType({
    "rect": "可能是矩形，未套用；原圖證據不足以判定。",
    "round-rect": "可能是圓角矩形，未套用；原圖證據不足以判定。",
})
# Sub-change kind of a hint: render-neutral, so it joins the exact
# sub-transaction and is proven by native render equality.
HINT_KIND = "hint"
SEAM_CLASS_KIND = "seam-class"

# ``eligible`` counts every shape element once: under ELIGIBLE when C1
# judged it, otherwise under its skip reason.
ELIGIBLE = "eligible"
SKIP_NOT_PATH = "not_path"
SKIP_GRADIENT_OWNED = "gradient_owned"
SKIP_PARTIAL_PAINT = "gradient_partial_paint"
SKIP_SOURCE_RECOVERY = "source_recovery"
SKIP_FILL_UNRESOLVED = "fill_unresolved"
SKIP_FILL_NOT_SOLID = "fill_not_solid"
SKIP_TRANSLUCENT = "translucent_paint"
SKIP_STROKED = "stroked"
SKIP_TRANSFORMED = "transformed"
SKIP_CLIPPED = "clipped"
SKIP_MASKED = "masked"
SKIP_FILTERED = "filtered"
SKIP_COMPOUND = "compound_path"
SKIP_NOT_CLOSED = "path_not_closed"
SKIP_COMMANDS = "unsupported_path_commands"
SKIP_GEOMETRY = "geometry_unreadable"
SKIP_TOO_SMALL = "below_minimum_size"
SKIP_EVIDENCE = "evidence_unavailable"
SKIP_CIRCLE_CLASS = "deferred_circle_class"
# Elements the evidence accepted that a seam keeps unchanged.
REASON_SEAM_PARTNER = "seam_partner_not_regularized"
REASON_SEAM_CLASS = "seam_class_not_regularized"
REASON_SEAM_GRID = "seam_not_on_integer_grid"
REASON_SEAM_SHARED = "seam_coordinate_not_shared"
SEAM_CORNER = "corner"

_HEX_COLOUR = re.compile(r"#(?:[0-9a-f]{3}|[0-9a-f]{6})")
_UNRESOLVED_PAINT = frozenset({"", "inherit", "currentcolor", "unset", "initial",
                               "revert", "revert-layer"})
_URL_REFERENCE = re.compile(r"url\(\s*['\"]?#([^)'\"\s]+)['\"]?\s*\)", re.I)
_PATH_COMMAND = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]")
_POINT_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _declarations(node):
    """``style`` declarations of one node, names lower-cased."""
    result = {}
    for item in (node.get("style") or "").split(";"):
        if ":" in item:
            name, value = item.split(":", 1)
            name = name.strip().lower()
            if name:
                result[name] = value.strip()
    return result


def _own_property(node, name):
    """One node's own value: a style declaration before the attribute."""
    style = _declarations(node)
    if name in style:
        return style[name]
    return node.get(name)


def _inherited_property(node, ancestors, name):
    """CSS precedence up the chain, as ``designer_quality._property``."""
    for owner in [node, *reversed(ancestors)]:
        value = _own_property(owner, name)
        if value is not None:
            return value
    return None


def _is_unit_opacity(value):
    text = str(value).strip()
    try:
        number = float(text[:-1]) / 100.0 if text.endswith("%") else float(text)
    except ValueError:
        return False
    return number == 1.0


def _single_subpath_reason(data):
    """PLAN 2.10 single-subpath rule: one M, closed by one final Z, and
    absolute M/L/C/A/Z only."""
    commands = _PATH_COMMAND.findall(data or "")
    closes = [index for index, command in enumerate(commands)
              if command in "Zz"]
    if (sum(command in "Mm" for command in commands) > 1
            or len(closes) > 1 or (closes and closes[0] != len(commands) - 1)):
        return SKIP_COMPOUND
    if (not commands or commands[0] != "M"
            or any(command not in "MLCAZ" for command in commands)):
        return SKIP_COMMANDS
    if not closes:
        return SKIP_NOT_CLOSED
    return None


def partial_paint_ids(gradient_info):
    """Ids a partial-paint gradient detail owns (PLAN 2.10 ownership).

    The gradient id, its candidate, proposal and gradient-object ids, and
    the ids of the existing paths it painted (``drawable_records``), for
    every detail whose paint-only proof is a partial selection, as
    ``source_repair_stage._is_partial_paint`` reads it.
    """
    identifiers = set()
    for detail in gradient_info or ():
        try:
            proof = detail["validation"]["geometry"]["source_paint_only"]
        except (KeyError, TypeError):
            continue
        if not isinstance(proof, collections.abc.Mapping) or (
                proof.get("partial_selection") is not True):
            continue
        identifiers.update(str(value) for value in (
            detail.get("id"), detail.get("candidate_id"),
            detail.get("proposal_id"), proof.get("gradient_object_id"))
            if value)
        identifiers.update(str(record.get("id"))
                           for record in proof.get("drawable_records") or ()
                           if isinstance(record, collections.abc.Mapping)
                           and record.get("id"))
    return frozenset(identifiers)


def rect_family_ineligibility(document, key, node, ancestors,
                              partial_paint=frozenset()):
    """The skip reason of one shape element for C1, or None when eligible.

    PLAN 2.10: a ``<path>`` (protected containers never reach here); not
    gradient-owned, not partial paint, no source recovery; the effective
    fill an explicit ``#rgb``/``#rrggbb``, fill-opacity 1, opacity 1 on the
    element and every ancestor, no stroke; no transform, clip-path, mask or
    filter on the chain; the single-subpath rule; and C1's size rule, a
    traced native bbox side of at least MINIMUM_SIDE_PX.
    """
    if _local(node.tag) != "path":
        return SKIP_NOT_PATH
    chain = [*ancestors, node]
    if (any(owner.get("data-avc-gradient-object") is not None for owner in chain)
            or node.get("data-avc-paint-only-reconstruction") is not None):
        return SKIP_GRADIENT_OWNED
    fill = _inherited_property(node, ancestors, "fill")
    if (node.get("id") in partial_paint
            or set(_URL_REFERENCE.findall(fill or "")) & set(partial_paint)):
        return SKIP_PARTIAL_PAINT
    if any(owner.get("data-avc-source-recovery") is not None for owner in chain):
        return SKIP_SOURCE_RECOVERY
    paint = (fill or "").strip().lower()
    if fill is None or paint in _UNRESOLVED_PAINT:
        return SKIP_FILL_UNRESOLVED
    if not _HEX_COLOUR.fullmatch(paint):
        return SKIP_FILL_NOT_SOLID
    fill_opacity = _inherited_property(node, ancestors, "fill-opacity")
    if fill_opacity is not None and not _is_unit_opacity(fill_opacity):
        return SKIP_TRANSLUCENT
    if any(value is not None and not _is_unit_opacity(value)
           for value in (_own_property(owner, "opacity") for owner in chain)):
        return SKIP_TRANSLUCENT
    stroke = _inherited_property(node, ancestors, "stroke")
    if stroke is not None and stroke.strip().lower() != "none":
        return SKIP_STROKED
    for name, reason in (("transform", SKIP_TRANSFORMED), ("clip-path", SKIP_CLIPPED),
                         ("mask", SKIP_MASKED), ("filter", SKIP_FILTERED)):
        for owner in chain:
            value = _own_property(owner, name)
            if value is not None and (name == "transform"
                                      or value.strip().lower() != "none"):
                return reason
    reason = _single_subpath_reason(node.get("d"))
    if reason is not None:
        return reason
    try:
        outline = element_outline(node, document.native_mapping)
    except (ValueError, TypeError, IndexError, KeyError):
        return SKIP_GEOMETRY
    if len(outline) != 1:
        return SKIP_GEOMETRY
    span = outline[0].max(axis=0) - outline[0].min(axis=0)
    if float(span.min()) < MINIMUM_SIDE_PX:
        return SKIP_TOO_SMALL
    return None


def _decimal_text(value, decimals):
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _shortest_user_number(native, scale, offset=0.0, base=0.0):
    """Shortest decimal ``u`` (at most EMITTED_MAXIMUM_DECIMALS places, no
    exponent) with ``scale * (base + u) + offset`` equal to ``native``.

    Equal means within half a unit of the last decimal, mapped to native
    px, plus float noise, so the longest form always qualifies.
    """
    exact = (float(native) - offset) / scale - base
    tolerance = 0.5 * 10.0 ** -EMITTED_MAXIMUM_DECIMALS * scale + 1e-9
    for decimals in range(EMITTED_MAXIMUM_DECIMALS + 1):
        text = _decimal_text(round(exact, decimals), decimals)
        if abs(scale * (base + float(text)) + offset - float(native)) <= tolerance:
            return text
    return _decimal_text(exact, EMITTED_MAXIMUM_DECIMALS)


def emit_rect(node, kind, params, mapping, evidence):
    """The ``ElementEdit`` that turns one path into a ``<rect>`` (PLAN 2.7).

    In place: the tag becomes ``rect``, ``d`` and any refit or earlier
    regularity claim go, every other attribute stays.  ``x``, ``y``,
    ``width`` and ``height`` (and for rounded kinds explicit, equal ``rx``
    and ``ry``) are user units in the shortest decimal that reproduces the
    native grid value through the document mapping; the far edges are
    reproduced through ``x + width`` and ``y + height``.  The geometry
    claims carry the kind, tau and max_dev in native px.  The engine adds
    the schema claim and, for an element without one, the id.
    """
    scale = float(mapping["scale"])
    tx, ty = (float(value) for value in mapping["translate"])
    x = _shortest_user_number(params["x0"], scale, tx)
    y = _shortest_user_number(params["y0"], scale, ty)
    attributes = {
        "x": x, "y": y,
        "width": _shortest_user_number(params["x1"], scale, tx, float(x)),
        "height": _shortest_user_number(params["y1"], scale, ty, float(y)),
    }
    if kind != "rect":
        radius = _shortest_user_number(params["r"], scale)
        attributes.update(rx=radius, ry=radius)
    attributes[SHAPE_CLAIM_ATTRIBUTE] = SHAPE_CLAIM_VALUES[kind]
    attributes[TOLERANCE_CLAIM_ATTRIBUTE] = f"{float(evidence['tau']):.3f}"
    attributes[DEVIATION_CLAIM_ATTRIBUTE] = f"{float(evidence['max_dev']):.3f}"
    remove = tuple(name for name in node.attrib if (
        name == "d" or name in GEOMETRY_ATTRIBUTES["rect"]
        or _is_refit_claim(name) or name.startswith(REGULAR_CLAIM_PREFIX)))
    return ElementEdit(tag="rect", attributes=attributes, remove=remove)


def _designer_anchors_saved(node, edit):
    from svg_postprocess import _designer_path_anchors, rect_designer_anchors

    element = ET.Element(node.tag, dict(node.attrib))
    edit.apply(element)
    return (int(_designer_path_anchors(node.get("d") or ""))
            - int(rect_designer_anchors(element)))


def _subtau_protected(row):
    """True when only PROTECT_SUBTAU_SYSTEMATIC kept this candidate drawn."""
    decision = row.get("decision") or {}
    evidence = row.get("evidence") or {}
    return bool(decision.get("verdict") == VERDICT_KEEP_DRAWN
                and decision.get("tau") is not None
                and evidence.get("max_dev") is not None
                and evidence["max_dev"] <= decision["tau"])


def _candidate_row(key, node, row):
    """One ``candidates[]`` report row of PLAN 2.8."""
    decision = row.get("decision") or {}
    evidence = row.get("evidence") or {}
    result = {
        "id": node.get("id"), "element_index": key, "kind": row["kind"],
        "status": row.get("status"),
        "reason": row.get("reason") or decision.get("reason"),
        "verdict": decision.get("verdict"), "tau": decision.get("tau"),
        "ratio": decision.get("ratio"),
        **{name: evidence.get(name) for name in EVIDENCE_FIELDS},
        "params": row.get("params"),
        "traced_distance_px": row.get("traced_distance_px"),
        "circle_class": bool(row.get("circle_class")),
        "subtau_protected": _subtau_protected(row),
    }
    if row.get("counts"):
        result["counts"] = row["counts"]
    if row.get("snap"):
        snap = row["snap"]
        result["snap"] = {"params": snap["params"], "grids": snap["grids"],
                          "verdict": snap["decision"]["verdict"],
                          "ratio": snap["decision"]["ratio"]}
    if row.get("status") == "accepted":
        result.update(final=row["final"], snapped=row["snapped"],
                      final_verdict=row["final_decision"]["verdict"],
                      final_ratio=row["final_decision"]["ratio"],
                      final_max_dev=row["final_evidence"]["max_dev"],
                      final_traced_distance_px=row["final_traced_distance_px"])
    return result


def _seam_outline(node, mapping):
    """Closed native polylines of one drawable for seam detection.

    ``path`` and ``rect`` use ``element_outline``; circles, ellipses and
    polygons are sampled here.  Returns None for anything else.
    """
    import numpy as np

    tag = _local(node.tag)
    if tag in ("path", "rect"):
        return element_outline(node, mapping)
    scale = float(mapping["scale"])
    tx, ty = (float(value) for value in mapping["translate"])
    if tag in ("circle", "ellipse"):
        cx = _number_attribute(node, "cx", 0)
        cy = _number_attribute(node, "cy", 0)
        if tag == "circle":
            rx = ry = abs(_number_attribute(node, "r"))
        else:
            rx = abs(_number_attribute(node, "rx"))
            ry = abs(_number_attribute(node, "ry"))
        rx, ry = rx * scale, ry * scale
        if not (rx > 0 and ry > 0):
            return None
        count = max(16, int(math.ceil(2 * math.pi * max(rx, ry)
                                      / OUTLINE_SAMPLE_STEP_PX)))
        angles = 2 * math.pi * np.arange(count) / count
        return (np.column_stack((scale * cx + tx + rx * np.cos(angles),
                                 scale * cy + ty + ry * np.sin(angles))),)
    if tag in ("polygon", "polyline"):
        numbers = [float(value) for value in
                   _POINT_NUMBER.findall(node.get("points") or "")]
        points = np.asarray(numbers[:len(numbers) // 2 * 2],
                            dtype=np.float64).reshape(-1, 2)
        if len(points) < 3:
            return None
        return (_resample_closed(points * scale + [tx, ty],
                                 OUTLINE_SAMPLE_STEP_PX),)
    return None


def _seam_sides(polyline, flags, final):
    """Sides of ``final`` (x0, y0, x1, y1) along the seam runs of ``flags``.

    Runs are circular stretches of flagged samples at least
    SEAM_MINIMUM_RUN_PX long.  Each sample of a run belongs to the nearest
    side of the candidate; a side counts when at least SEAM_MINIMUM_RUN_PX
    of samples belong to it.  A run that gives no side (it hugs a corner)
    is reported as SEAM_CORNER.
    """
    import numpy as np

    count = len(flags)
    if not count or not flags.any():
        return set()
    closed = np.vstack((polyline, polyline[:1]))
    spacing = float(np.hypot(*np.diff(closed, axis=0).T).sum()) / count
    minimum = max(1, int(math.ceil(SEAM_MINIMUM_RUN_PX / max(spacing, 1e-9))))
    if flags.all():
        selected = np.ones(count, dtype=bool)
    else:
        order = np.roll(np.arange(count), -int(np.flatnonzero(~flags)[0]))
        rolled = flags[order]
        chosen = np.zeros(count, dtype=bool)
        start = None
        for index in range(count + 1):
            value = bool(rolled[index]) if index < count else False
            if value and start is None:
                start = index
            elif not value and start is not None:
                if index - start >= minimum:
                    chosen[start:index] = True
                start = None
        selected = np.zeros(count, dtype=bool)
        selected[order] = chosen
    if not selected.any():
        return set()
    points = polyline[selected]
    names = ("x0", "y0", "x1", "y1")
    nearest = np.argmin(np.column_stack((
        np.abs(points[:, 0] - final["x0"]), np.abs(points[:, 1] - final["y0"]),
        np.abs(points[:, 0] - final["x1"]), np.abs(points[:, 1] - final["y1"]))),
        axis=1)
    sides = {names[index] for index in range(4)
             if np.count_nonzero(nearest == index) >= minimum}
    return sides or {SEAM_CORNER}


def seam_partners(document, accepted):
    """``{key: {partner key: sides}}`` for every accepted element.

    ``accepted`` maps element keys to ``(evidence, assessment)``.  A partner
    is another shape whose outline lies within SEAM_COINCIDENCE_PX of at
    least SEAM_MINIMUM_RUN_PX of the element's traced outline; ``sides``
    names the accepted candidate's sides along it.  Shapes whose outline or
    native bound the stage cannot read (a transform, an unsupported value)
    are left to the guards.
    """
    import numpy as np

    mapping = document.native_mapping
    others = []
    for key, node, ancestors in document.shapes():
        if any(owner.get("transform") is not None for owner in [*ancestors, node]):
            continue
        bounds = document.native_bounds(key)
        if bounds is not None:
            others.append((key, node, bounds))
    outlines = {}

    def outline_of(key, node):
        if key not in outlines:
            try:
                polylines = _seam_outline(node, mapping) or ()
            except (ValueError, TypeError, IndexError, KeyError):
                polylines = ()
            outlines[key] = [np.asarray(item, dtype=np.float64)
                             for item in polylines if len(item) >= 3]
        return outlines[key]

    partners = {}
    for key, (evidence, assessment) in sorted(accepted.items()):
        final = assessment["selected"]["final"]
        traced = [np.asarray(item, dtype=np.float64) for item in evidence.traced]
        every = np.vstack(traced)
        box = (float(every[:, 0].min()) - SEAM_COINCIDENCE_PX,
               float(every[:, 1].min()) - SEAM_COINCIDENCE_PX,
               float(every[:, 0].max()) + SEAM_COINCIDENCE_PX,
               float(every[:, 1].max()) + SEAM_COINCIDENCE_PX)
        found = {}
        for other, node, bounds in others:
            if other == key or not _intersects(box, bounds):
                continue
            polylines = outline_of(other, node)
            if not polylines:
                continue
            sides = set()
            for polyline in traced:
                distance = np.full(len(polyline), np.inf)
                for outline in polylines:
                    _arc, signed, _total = _project_closed(polyline, outline)
                    distance = np.minimum(distance, np.abs(signed))
                sides |= _seam_sides(polyline, distance <= SEAM_COINCIDENCE_PX,
                                     final)
            if sides:
                found[other] = frozenset(sides)
        partners[key] = found
    return partners


def _seam_problem(members, partners, reassessed):
    """Why a seam class cannot move together, or None (PLAN 2.5 seams).

    Every member must still ACCEPT with its seam sides snapped to the
    integer grid, and partners must share each seam coordinate exactly.
    """
    for key in members:
        selected = reassessed[key]["selected"]
        if selected is None or selected.get("circle_class"):
            return REASON_SEAM_CLASS
        sides = set().union(*partners[key].values())
        if SEAM_CORNER in sides:
            return REASON_SEAM_SHARED
        grids = (selected.get("snap") or {}).get("grids") or {}
        if not selected.get("snapped") or any(
                grids.get(side) != SEAM_GRID_PX for side in sides):
            return REASON_SEAM_GRID
    for key in members:
        final = reassessed[key]["selected"]["final"]
        for other, sides in partners[key].items():
            other_final = reassessed[other]["selected"]["final"]
            theirs = partners[other].get(key, frozenset())
            for axis in (("x0", "x1"), ("y0", "y1")):
                mine = [side for side in sides if side in axis]
                their = [side for side in theirs if side in axis]
                if bool(mine) != bool(their) or any(
                        final[side] != other_final[partner]
                        for side in mine for partner in their):
                    return REASON_SEAM_SHARED
    return None


class RectFamilyGenerator:
    """C1: sharp rectangles, equal-radius rounded rectangles and stadiums.

    ``propose(document)`` judges every eligible path with the evidence
    engine, simplest kind first (``assess_rect_family``).  An accepted
    candidate becomes a ``<rect>`` edit (``emit_rect``); elements whose
    outlines meet on a seam form one sub-change with the most conservative
    of their statistics, or none moves; a circle-class winner is left to
    C3 (``deferred_circle_class``, no hint).  When no candidate is accepted
    or kept drawn, the undecidable candidate with the smallest
    ``max_dev / tau`` within HINT_MAXIMUM_RATIO becomes a render-neutral
    ``data-avc-regular-hint`` in the exact sub-transaction.
    """

    name = RECT_FAMILY_GENERATOR

    def __init__(self, *, partial_paint_ids=()):
        self.partial_paint = frozenset(str(item) for item in partial_paint_ids or ()
                                       if item)

    def propose(self, document):
        proposal = Proposal()
        eligible = collections.Counter()
        accepted = {}
        for key, node, ancestors in document.shapes():
            reason = rect_family_ineligibility(document, key, node, ancestors,
                                               self.partial_paint)
            if reason is not None:
                eligible[reason] += 1
                continue
            document.check_stop()
            try:
                evidence = edge_points(document, key)
            except ValueError as exc:
                eligible[SKIP_EVIDENCE] += 1
                proposal.candidates.append({
                    "id": node.get("id"), "element_index": key, "kind": None,
                    "status": SKIP_EVIDENCE, "reason": str(exc)[:200]})
                continue
            assessment = assess_rect_family(evidence)
            rows = [_candidate_row(key, node, row)
                    for row in assessment["candidates"]]
            proposal.candidates.extend(rows)
            selected = assessment["selected"]
            if selected is not None and selected.get("circle_class"):
                eligible[SKIP_CIRCLE_CLASS] += 1
                for row in rows:
                    if row["kind"] == selected["kind"]:
                        row.update(status=SKIP_CIRCLE_CLASS,
                                   reason=SKIP_CIRCLE_CLASS)
                continue
            eligible[ELIGIBLE] += 1
            if selected is not None:
                accepted[key] = (evidence, assessment)
            else:
                self._not_accepted(proposal, key, node, assessment)
        self._accepted(proposal, document, accepted)
        proposal.eligible = dict(eligible)
        return proposal

    def _not_accepted(self, proposal, key, node, assessment):
        """Kept-drawn, undecidable and hint rows of one element."""
        decided = [row for row in assessment["candidates"] if row.get("decision")]
        keeps = [row for row in decided
                 if row["decision"]["verdict"] == VERDICT_KEEP_DRAWN]
        if keeps:
            proposal.kept_drawn.append({
                "id": node.get("id"), "element_index": key,
                "kinds": [row["kind"] for row in keeps],
                "reason": REASON_SYSTEMATIC_DEVIATION,
                "subtau_protected": all(_subtau_protected(row) for row in keeps)})
            return
        undecided = [row for row in decided
                     if row["decision"]["verdict"] == VERDICT_UNDECIDABLE]
        rejected = [row for row in assessment["candidates"]
                    if row.get("status") == "rejected"]
        if not undecided and not rejected:
            return          # no rect-family candidate came near the trace
        hint = None
        if undecided:
            best = min(undecided, key=lambda row: (
                math.inf if row["decision"]["ratio"] is None
                else row["decision"]["ratio"], RECT_FAMILY_KINDS.index(row["kind"])))
            reason, ratio = best["decision"]["reason"], best["decision"]["ratio"]
            if (ratio is not None and ratio <= HINT_MAXIMUM_RATIO
                    and not best.get("circle_class")):
                hint = HINT_CLAIM_VALUES[best["kind"]]
        else:
            best = rejected[0]
            reason, ratio = REASON_ROUNDING_NOT_ACCEPTED, None
        proposal.undecidable.append({
            "id": node.get("id"), "element_index": key, "kind": best["kind"],
            "reason": reason, "ratio": ratio, "hint": hint})
        if hint is None:
            return
        proposal.hints.append({
            "id": node.get("id"), "element_index": key, "kind": hint,
            "candidate_kind": best["kind"], "reason": reason, "ratio": ratio,
            "text": HINT_TEXTS[hint], "written": False})
        proposal.sub_changes.append(SubChange(
            kind=HINT_KIND, exact=True,
            edits={key: ElementEdit(attributes={HINT_CLAIM_ATTRIBUTE: hint})},
            record={"generator": self.name, "hint": hint,
                    "candidate_kind": best["kind"], "reason": reason,
                    "ratio": ratio}))

    def _accepted(self, proposal, document, accepted):
        """Sub-changes of the accepted elements, seam classes together."""
        if not accepted:
            return
        partners = seam_partners(document, accepted)
        parent = {key: key for key in accepted}

        def find(key):
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        for key, found in partners.items():
            for other in found:
                if other in accepted:
                    first, second = find(key), find(other)
                    if first != second:
                        parent[max(first, second)] = min(first, second)
        classes = {}
        for key in sorted(accepted):
            classes.setdefault(find(key), []).append(key)
        for members in sorted(classes.values()):
            outside = {key: sorted(other for other in partners[key]
                                   if other not in accepted) for key in members}
            if any(outside.values()):
                for key in members:
                    self._seam_blocked(
                        proposal, document, key, accepted[key][1],
                        REASON_SEAM_PARTNER if outside[key] else REASON_SEAM_CLASS,
                        sorted(partners[key]))
                continue
            if len(members) == 1:
                key = members[0]
                proposal.sub_changes.append(self._sub_change(
                    document, [(key, accepted[key][1]["selected"])]))
                continue
            reassessed = {}
            for key in members:
                sides = sorted(side for found in partners[key].values()
                               for side in found if side != SEAM_CORNER)
                reassessed[key] = assess_rect_family(
                    accepted[key][0], seam_edges=tuple(sorted(set(sides))))
            reason = _seam_problem(members, partners, reassessed)
            if reason is not None:
                for key in members:
                    self._seam_blocked(proposal, document, key, accepted[key][1],
                                       reason, sorted(partners[key]))
                continue
            proposal.sub_changes.append(self._sub_change(
                document, [(key, reassessed[key]["selected"]) for key in members],
                partners={key: {str(other): sorted(sides)
                                for other, sides in partners[key].items()}
                          for key in members}))

    @staticmethod
    def _seam_blocked(proposal, document, key, assessment, reason, partners):
        node = document.nodes[key]
        proposal.undecidable.append({
            "id": node.get("id"), "element_index": key,
            "kind": assessment["selected"]["kind"], "reason": reason,
            "ratio": assessment["selected"]["final_decision"]["ratio"],
            "hint": None,
            "seam_partners": [{"element_index": other,
                               "id": document.nodes[other].get("id")}
                              for other in partners]})

    def _sub_change(self, document, members, partners=None):
        """One sub-change: a single element, or a seam class as a whole.

        A seam class is judged on its most conservative statistics (lowest
        f_valid, w and sigma, highest max_dev and A3), so G1 accepts it only
        when every member's own profile would ACCEPT.
        """
        mapping = document.native_mapping
        edits, kinds, records, saved = {}, {}, [], 0
        for key, row in members:
            node = document.nodes[key]
            evidence = dict(row["final_evidence"])
            edit = emit_rect(node, row["kind"], row["final"], mapping, evidence)
            edits[key] = edit
            kinds[key] = SHAPE_CLAIM_VALUES[row["kind"]]
            saved += _designer_anchors_saved(node, edit)
            records.append({
                "element_index": key, "id": node.get("id"), "kind": row["kind"],
                "final": row["final"], "snapped": row["snapped"],
                "grids": (row.get("snap") or {}).get("grids"),
                "evidence": evidence, "decision": row["final_decision"],
                "traced_distance_px": row["final_traced_distance_px"]})
        if len(members) == 1:
            kind = kinds[members[0][0]]
            evidence = dict(members[0][1]["final_evidence"])
        else:
            kind = SEAM_CLASS_KIND
            finals = [row["final_evidence"] for _key, row in members]
            evidence = {"f_valid": min(item["f_valid"] for item in finals),
                        "sigma": min(item["sigma"] for item in finals),
                        "w": min(item["w"] for item in finals),
                        "max_dev": max(item["max_dev"] for item in finals),
                        "A3": max(item["A3"] for item in finals)}
        record = {"generator": self.name, "members": records,
                  "member_kinds": kinds}
        if partners is not None:
            record["seam_partners"] = partners
        return SubChange(kind=kind, edits=edits, evidence=evidence,
                         designer_anchors_saved=saved, record=record)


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
            document.check_stop = self.check_stop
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
            # A seam-class sub-change names each member's own kind.
            member_kinds = (change.record or {}).get("member_kinds") or {}
            for key, edit in change.edits.items():
                kinds.setdefault(key, str(member_kinds.get(key, change.kind)))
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
        """Write the candidate; report geometry commits and written hints.

        ``committed[]`` holds the elements whose geometry changed, each with
        the canonical geometry digest designer_quality's shape-regularity
        gate checks; a hint only marks its ``hints[]`` row as written, with
        the element's final id.
        """
        from designer_quality import regular_shape_geometry_identity
        from svg_postprocess import atomic_replace_bytes

        if candidate == self.context.original_bytes:
            self.report.update(status="no_change", reason="candidate_equals_input")
            return
        atomic_replace_bytes(self.context.svg_path, candidate)
        nodes = list(ET.fromstring(candidate).iter())
        units = ([self.exact_unit] if self.exact_unit is not None
                 and self.exact_unit.accepted else []) + list(kept)
        hinted = {}
        for unit in units:
            unit.record["outcome"] = "committed"
            for key in sorted(unit.states):
                node = nodes[key]
                if unit.kinds.get(key) == HINT_KIND:
                    hinted[key] = node.get("id")
                    continue
                self.report["committed"].append({
                    "id": node.get("id"), "element_index": key,
                    "transaction": unit.index, "exact": unit.exact,
                    "kind": unit.kinds.get(key),
                    "tag_before": self.original_tags[key],
                    "tag_after": _local(node.tag),
                    "geometry_sha256": regular_shape_geometry_identity(
                        node)["geometry_sha256"],
                    "maximum_deviation_ratio": unit.ratio,
                    "claims": {name: value for name, value in node.attrib.items()
                               if name.startswith(REGULAR_CLAIM_PREFIX)},
                })
        for row in self.report["hints"]:
            key = row.get("element_index")
            if key in hinted and nodes[key].get(HINT_CLAIM_ATTRIBUTE) == row.get("kind"):
                row.update(id=hinted[key], written=True)
        if not self.report["committed"] and hinted:
            reason = reason or "hints_only"
        self.report.update(status=status, reason=reason)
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
        for row in report["hints"]:
            if row.get("written"):
                row.update(written=False, restored_after_error=True)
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
    "EXACT_STAGE_NAME", "EdgeEvidence", "ElementEdit", "GEOMETRY_CLAIMS",
    "GUARD_KEYS", "LEVEL", "MAXIMUM_SECONDS", "Proposal", "RECT_FAMILY_KINDS",
    "RectFamilyGenerator", "SCHEMA", "SOURCE_EVIDENCE_CLAIMS", "STAGE_NAME",
    "STATUSES", "StageContext", "SubChange",
    "assess_rect_family", "attempt_shape_regularization",
    "check_dom_invariants", "decide", "edge_points", "edge_profile",
    "element_outline", "emit_rect", "engine_policy", "fit_rect_family",
    "guard_policy", "is_circle_class", "native_length_to_user",
    "native_mapping_record", "native_to_user", "new_report",
    "partial_paint_ids", "profile_evidence", "rect_family_ineligibility",
    "rect_family_outline", "rect_family_params", "round_rect_family",
    "seam_partners", "snap_rect_family", "snap_value", "tolerance",
    "tolerance_policy", "traced_distance", "user_to_native",
]
