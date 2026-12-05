"""Designer-fidelity benchmark harness: generate, convert once, export, measure.

Each suite is generated into <work>/bench/<suite>/ and rebuilt only when its
generator source (or the renderer that draws its rasters) changes. A
conversion is cached under <work>/cache/<key[:24]>/; the key covers every
product module at the repository root, the Python minor version and the
installed versions of the product's declared dependencies, the converter
arguments and the input bytes, so an unchanged input is never converted
twice. Every cached result is exported the way a designer receives it
(handoff working.svg, every decision "review") and measured with
benchmark_fidelity.

Every selected raster gives exactly one row. A raster whose conversion or
handoff export failed is scored as an empty output (every object missing, as
for a converter that wrote nothing); one that is not cached under
--no-convert, or whose evaluation raised, is a "not measured" row. A
--baseline is compared raster by raster: the main table gets a delta column
only when both runs measured the same rasters, otherwise a paired table
compares the rasters both runs measured from a converter output. Run outputs
go to <work>/runs/<label>/.

Exit codes: 0 every stage ran (conversion failures are reported, not fatal),
1 an evaluation raised, 2 usage error, 3 (--strict only) a selected raster
has no measured converter output, 130 interrupted.

usage: python -X utf8 tests/run_designer_benchmark.py --work <dir>
       [--suites standard,adversarial,composite,counterexamples] [--jobs 6]
       [--label NAME] [--baseline <summary.json>] [--converter-arg=--geometry=normal ...]
       [--only SUBSTRING ...] [--no-convert] [--strict]
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import datetime
import functools
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback

TESTS_DIR = Path(__file__).resolve().parent
REPO = TESTS_DIR.parent
for _folder in (TESTS_DIR, REPO):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

SUITES = ("standard", "adversarial", "composite", "counterexamples")
CONVERT_TIMEOUT = 600
EXPORT_DIR = "handoff_all_review"
GENERATION_SIDECAR = "generator-source.json"
KEY_SCHEMA = "designer-benchmark-conversion-key/v2"
ROW_SCHEMA = "designer-fidelity/v1"
LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
# Windows device names cannot name a folder, with or without an extension.
RESERVED_NAMES = frozenset(["CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(1, 10)),
                            *(f"LPT{n}" for n in range(1, 10))])
# Dependency lists whose installed versions are part of the conversion key.
DEPENDENCY_LISTS = ("requirements.txt", "requirements-preview.txt")
# Longest job folder name used for the converter's AVC_DATA_DIR path budget check.
LONGEST_JOB_NAME = "j9999"
POLL_SECONDS = 0.2           # how often a waiting main thread notices Ctrl+C
STOP_GRACE_SECONDS = 10.0    # interrupted conversion threads get this long to clean up
EXAMPLES_SHOWN = 6
EXIT_EVALUATION_ERROR, EXIT_USAGE, EXIT_INCOMPLETE, EXIT_INTERRUPTED = 1, 2, 3, 130
FAILURE_LISTS = (("conversion_failures", "Conversion failures, scored as empty outputs"),
                 ("export_failures", "Handoff export failures, scored as empty outputs"),
                 ("missing_from_cache", "Not in cache (--no-convert), not measured"),
                 ("evaluation_errors", "Evaluation errors, not measured"),
                 ("fidelity_not_measured", "Not measured by benchmark_fidelity"))
NOT_MEASURED_TITLES = {"not_in_cache": "not in the conversion cache (--no-convert)",
                       "evaluation_error": "evaluation raised"}


class UsageError(Exception):
    """Invalid command line or work folder; reported with exit code 2."""


# ---------------------------------------------------------------- utilities

def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path):
    return _sha256(Path(path).read_bytes())


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_text(path, text):
    """Atomic replace, so an interrupted run never leaves a truncated file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_default(value):
    # numpy scalars/arrays returned by metric code
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _write_json(path, value):
    _write_text(path, json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n")


def _allocate(parent, prefix):
    """Create a new short folder <parent>/<prefix><n>; mkdir makes it race free across processes."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    for index in range(10000):
        candidate = parent / f"{prefix}{index}"
        try:
            candidate.mkdir()
            return candidate
        except (FileExistsError, PermissionError):
            # PermissionError: a Windows folder still pending deletion.
            continue
    raise RuntimeError(f"no free scratch folder name under {parent}")


def _rename(source, target):
    """Same-volume atomic rename; retry while Windows scanners briefly hold new files."""
    for attempt in range(40):
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.25)


def _remove_tree(path):
    """Best-effort removal of a scratch folder; a leftover is harmless."""
    for _attempt in range(20):
        if not os.path.lexists(path):
            return
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.25)


def _retire(parent, paths):
    """Move stale folders out of the way (one rename each), then delete them."""
    paths = [Path(path) for path in paths if os.path.lexists(path)]
    if not paths:
        return
    retired = _allocate(parent, ".retired-")
    for index, path in enumerate(paths):
        _rename(path, retired / f"{index}-{path.name}")
    _remove_tree(retired)


def _png_size(payload):
    if payload[:8] != b"\x89PNG\r\n\x1a\n" or payload[12:16] != b"IHDR":
        raise ValueError("not a PNG file")
    return struct.unpack(">II", payload[16:24])


def _since(mark):
    return round(time.perf_counter() - mark, 3)


def _error(exc):
    return {"error": f"{type(exc).__name__}: {exc}"[:500], "traceback": traceback.format_exc()}


def _say(message):
    print(message, file=sys.stderr, flush=True)


def _examples(names, limit=EXAMPLES_SHOWN):
    names = list(names)
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _counts(counter):
    return ", ".join(f"{name} {count}" for name, count in sorted(counter.items()))


# ---------------------------------------------------------------- parallel work

def _call(function, task):
    try:
        return function(task)
    except Exception as exc:
        return _error(exc)


def _parallel(function, tasks, jobs, processes, *, cost=None, on_done=None, on_interrupt=None):
    """Results in task order, ``jobs`` at a time, heaviest ``cost`` first; ``on_done(index, result)`` follows each.

    An exception becomes an error result for its task. At most ``jobs`` tasks
    are submitted at once, so an interrupt starts nothing new: the queue is
    dropped, ``on_interrupt`` stops what is running, and the interrupt is
    re-raised. If a worker process dies, only the tasks that were in flight are
    suspects: each is retried alone in a fresh process, the rest continue.
    """
    order = sorted(range(len(tasks)), key=lambda index: -cost(tasks[index])) if cost else list(range(len(tasks)))
    results = [None] * len(tasks)

    def finish(index, result):
        results[index] = result
        if on_done:
            on_done(index, result)

    if jobs <= 1 or len(tasks) <= 1:
        try:
            for index in order:
                finish(index, _call(function, tasks[index]))
        except BaseException:
            if on_interrupt is not None:
                on_interrupt()
            raise
        return results
    workers = min(jobs, len(tasks), 61 if processes and os.name == "nt" else jobs)
    queue = deque(order)
    while queue:
        waiting = len(queue)
        suspects = _pool_round(function, tasks, queue, workers, processes, finish, on_interrupt)
        if not suspects and len(queue) == waiting:
            suspects = [queue.popleft()]  # the pool broke before any task ran: still make progress
        for index in suspects:
            finish(index, _isolated(function, tasks[index]))
    return results


def _pool_round(function, tasks, queue, workers, processes, finish, on_interrupt):
    """Run queued tasks, at most ``workers`` in flight; return the suspects if a worker process died."""
    executor = (ProcessPoolExecutor if processes else ThreadPoolExecutor)(max_workers=workers)
    inflight, suspects, broken = {}, [], False
    try:
        while (queue and not broken) or inflight:
            while queue and not broken and len(inflight) < workers:
                index = queue.popleft()
                try:
                    inflight[executor.submit(function, tasks[index])] = index
                except BrokenProcessPool:
                    queue.appendleft(index)
                    broken = True
            done, _ = wait(inflight, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)
            for future in done:
                index = inflight.pop(future)
                try:
                    result = future.result()
                except BrokenProcessPool:
                    # A dead worker fails every future in flight, healthy ones included.
                    suspects.append(index)
                    broken = True
                    continue
                except Exception as exc:
                    result = _error(exc)
                finish(index, result)
    except BaseException:
        _abandon(executor, inflight, on_interrupt)
        raise
    executor.shutdown(wait=True)
    return suspects


def _isolated(function, task):
    """Run one suspect task alone in a fresh worker process."""
    executor = ProcessPoolExecutor(max_workers=1)
    try:
        try:
            future = executor.submit(function, task)
            while not future.done():
                wait([future], timeout=POLL_SECONDS)
            result = future.result()
        except BrokenProcessPool:
            result = {"error": "worker process died while running this task (native crash or out of memory)",
                      "traceback": ""}
        except Exception as exc:
            result = _error(exc)
    except BaseException:
        _abandon(executor, {}, None)
        raise
    executor.shutdown(wait=True)
    return result


def _abandon(executor, inflight, on_interrupt):
    """Interrupted: drop the queue, stop the running work, then let the interrupt propagate."""
    terminate = getattr(executor, "terminate_workers", None)  # Python 3.14+, shuts the executor down too
    if terminate is not None:
        terminate()
    else:
        # shutdown() forgets the worker processes, so take them first; a worker
        # left running would keep the interpreter from exiting until its task ends.
        processes = list((getattr(executor, "_processes", None) or {}).values())
        executor.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            try:
                process.terminate()
            except Exception:
                pass
    # Threads cannot be killed: keep stopping what they start until they return, so they clean up.
    pending = {future for future in inflight if not future.done()}
    deadline = time.monotonic() + STOP_GRACE_SECONDS
    while True:
        if on_interrupt is not None:
            on_interrupt()
        if not isinstance(executor, ThreadPoolExecutor) or not pending or time.monotonic() > deadline:
            return
        _, pending = wait(pending, timeout=POLL_SECONDS)


# ------------------------------------------------------------ cache key

def product_hashes(repo=REPO):
    """[name, sha256] of every product module (*.py at the repository root), sorted by name."""
    files = sorted((path for path in Path(repo).glob("*.py") if path.is_file()), key=lambda path: path.name)
    return [[path.name, _file_sha256(path)] for path in files]


def code_hash(product):
    return _sha256(_canonical(product))


def conversion_environment(repo=REPO):
    """Python minor version and installed versions of the product's declared dependencies."""
    names = set()
    for listing in DEPENDENCY_LISTS:
        try:
            lines = (Path(repo) / listing).read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line.split("#", 1)[0])
            if match:
                names.add(re.sub(r"[-_.]+", "-", match.group(1)).lower())
    packages = {}
    for name in sorted(names):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": "{}.{}".format(*sys.version_info[:2]), "packages": packages}


def cache_key(product, converter_args, png_bytes, environment):
    """Content address of one conversion: product code, its environment, converter arguments, input bytes."""
    return _sha256(_canonical({"schema": KEY_SCHEMA, "product_py_sha256": product, "environment": environment,
                               "converter_args": [str(arg) for arg in converter_args],
                               "input_png_sha256": _sha256(bytes(png_bytes))}))


def default_label(code, converter_args=(), *, suites=SUITES, only=(), no_convert=False):
    """Short product code hash; converter arguments, a partial selection and --no-convert add suffixes.

    A quick --only or --no-convert check therefore never replaces the full run
    of the same code, which later serves as a baseline.
    """
    label = code[:12]
    if converter_args:
        label += "-" + _sha256(_canonical([str(arg) for arg in converter_args]))[:6]
    if set(suites) != set(SUITES) or only:
        label += "-s" + _sha256(_canonical({"suites": sorted(set(suites)), "only": sorted(set(only))}))[:6]
    if no_convert:
        label += "-nc"
    return label


# ------------------------------------------------------------ generation

def generation_stamp(generator, suite, repo=REPO):
    """Everything that determines a suite's truth SVGs and raster bytes."""
    from PIL import __version__ as pillow_version
    from svg_renderer import renderer_info
    source = Path(generator.__file__)
    return {"schema": "designer-benchmark-generation/v1", "suite": suite,
            "generator": "tests/" + source.name, "generator_sha256": _file_sha256(source),
            "svg_renderer_sha256": _file_sha256(Path(repo) / "svg_renderer.py"),
            "resvg_binding": renderer_info().get("binding_version"), "pillow": pillow_version}


def _usable_suite(destination, stamp):
    """The stored manifest if it was generated by the current sources and is complete."""
    manifest = _read_json(destination / "truth-manifest.json")
    if not isinstance(manifest, dict) or manifest.get("suite", stamp["suite"]) != stamp["suite"]:
        return None
    files = (manifest.get("generation_source_snapshot") or {}).get("files") or {}
    recorded = files.get(stamp["generator"])
    sidecar = _read_json(destination / GENERATION_SIDECAR)
    if (recorded is None and sidecar is None or recorded not in (None, stamp["generator_sha256"])
            or sidecar not in (None, stamp)):
        return None
    try:
        paths = [case["svg"] for case in manifest["cases"]]
        paths += [raster["path"] for case in manifest["cases"] for raster in case["rasters"]]
    except (KeyError, TypeError):
        return None
    return manifest if all((destination / path).is_file() for path in paths) else None


def ensure_suite(work, suite, generator, repo=REPO, say=None):
    """Return (manifest, regenerated); <work>/bench/<suite>/ is rebuilt only when stale.

    A rebuild is generated into a staging folder and swapped in whole, so an
    interrupted generation never looks like a current suite.
    """
    destination = Path(work) / "bench" / suite
    stamp = generation_stamp(generator, suite, repo)
    manifest = _usable_suite(destination, stamp)
    if manifest is not None:
        if _read_json(destination / GENERATION_SIDECAR) is None:
            _write_json(destination / GENERATION_SIDECAR, stamp)
        return manifest, False
    if say:
        say(f"[generate] {suite}: generator source changed or suite missing")
    staging = _allocate(destination.parent, f".{suite}-")
    try:
        generator.generate(staging, suite=suite)
        _write_json(staging / GENERATION_SIDECAR, stamp)
        retired = None
        if destination.exists():
            retired = _allocate(destination.parent, f".{suite}-old-")
            _rename(destination, retired / suite)
        try:
            _rename(staging, destination)
        except OSError:
            if retired is not None:
                _rename(retired / suite, destination)
            raise
        if retired is not None:
            _remove_tree(retired)
    finally:
        _remove_tree(staging)
    manifest = _read_json(destination / "truth-manifest.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("cases"), list):
        raise RuntimeError(f"the generator wrote no usable truth-manifest.json for suite {suite}")
    return manifest, True


def _selected(only, suite, case_id, stem):
    return not only or any(text in case_id or text in f"{suite}/{stem}" for text in only)


def plan_suites(work, suites, generator, only=(), repo=REPO):
    """Suites to generate or reuse. Writes nothing.

    With --only, a suite that is already generated from the current sources
    and has no matching raster is skipped, and a typo is a usage error before
    anything is generated. The cases of a missing or stale suite are only
    known after generating it.
    """
    if not only:
        return list(suites)
    plan = []
    for suite in suites:
        manifest = _usable_suite(Path(work) / "bench" / suite, generation_stamp(generator, suite, repo))
        if manifest is None or any(_selected(only, suite, str(case.get("id", "")), Path(raster["path"]).stem)
                                   for case in manifest["cases"] for raster in case["rasters"]):
            plan.append(suite)
    if not plan:
        raise UsageError("no raster matches --only " + " ".join(only))
    return plan


def select_rasters(work, suites, manifests, only=()):
    """Rasters to measure in suite, case and raster order; ``only`` matches case ids or suite/stem."""
    items = []
    for suite in suites:
        if suite not in manifests:
            continue
        folder = Path(work) / "bench" / suite
        for case in manifests[suite]["cases"]:
            truth_svg, truth_sha256 = folder / case["svg"], None
            for raster in case["rasters"]:
                png = folder / raster["path"]
                if not _selected(only, suite, case["id"], png.stem):
                    continue
                payload = png.read_bytes()
                truth_sha256 = truth_sha256 or _file_sha256(truth_svg)
                # The converter works in the raster's own pixel space.
                width, height = _png_size(payload)
                items.append({"suite": suite, "case": case, "raster": raster, "png": png, "stem": png.stem,
                              "truth_svg": truth_svg, "width": width, "height": height,
                              "variant": raster.get("variant") or "clean", "png_bytes": payload,
                              "input_sha256": _sha256(payload), "truth_sha256": truth_sha256})
    return items


# ------------------------------------------------------------ conversion

_RUNNING, _RUNNING_LOCK = set(), threading.Lock()


def _kill_tree(process):
    """Stop a converter and the worker processes it started."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        process.kill()
    except OSError:
        pass


def _kill_running_converters():
    with _RUNNING_LOCK:
        running = list(_RUNNING)
    for process in running:
        _kill_tree(process)


def run_converter(command, *, env=None, cwd=None, timeout=None, **_run_options):
    """subprocess.run(command, capture_output=True, text=True) that stops the whole process tree on timeout.

    Running converters are registered, so an interrupt stops them as well.
    """
    process = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                               start_new_session=os.name != "nt")
    with _RUNNING_LOCK:
        _RUNNING.add(process)
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(process)
            try:
                stdout, stderr = process.communicate(timeout=60)
            except subprocess.TimeoutExpired:  # a survivor outside the tree still holds the pipes
                stdout, stderr = "", ""
            raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from None
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    finally:
        with _RUNNING_LOCK:
            _RUNNING.discard(process)
        if process.poll() is None:
            _kill_tree(process)


def converter_command(input_dir, output_dir, converter_args=(), repo=REPO):
    return [sys.executable, "-X", "utf8", str(Path(repo) / "vector_cleanroom.py"),
            "--input", str(input_dir), "--output", str(output_dir), *converter_args]


def _complete_result(folder):
    return (folder.is_dir() and (folder / "report.json").is_file()
            and any(folder.glob("*_vector.svg")))


def cached_result(entry):
    """The published result_<stem> folder of a cache entry, or None."""
    entry = Path(entry)
    if entry.is_dir():
        for folder in sorted(entry.glob("result_*")):
            if _complete_result(folder):
                return folder
    return None


def _report_dicts(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _report_dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _report_dicts(item)


# Limit markers in report.json, by what stopped the work.  Deterministic: a fixed
# count cap stopped it, not a clock, so machine load did not shape that result;
# recorded in the row field "deterministic_limits" and named in an info line, never
# as a load warning.  Load-dependent: a wall clock, alone or under one reason
# string shared with a count cap; recorded in "search_limits" and named in the
# load notes.  Markers outside both tables count as load-dependent: any other
# string ending in "budget_exhausted", any string starting with "wall_clock" (such
# as a later stage's stop_reason or reason "wall_clock_budget") and any other
# curve-refit stop reason ("curve_refit_stop:<reason>").  A string is read as a
# value or as an item of a list value ("reasons": [...]); one kept as an
# exception, "<Name>: <message>", is read by its message.
#
# Not visible here: clocks that stop work without writing any marker.  The
# contour span search (gradient_contour_spans.propose_gradient_contour_spans)
# stops proposing chunks and probing spans at its perf_counter deadline and then
# reports no_economical_contour_span_candidate, no_safe_contour_span or a smaller
# committed span set; the contact refinement loop of the source reconstruction
# (source_repair_stage.attempt_source_repairs) stops at its 240 s clock without
# setting search_budget_exhausted.  A raster without a load note can still carry
# such a stop; neither path ran on any public ruler row.
DETERMINISTIC_LIMITS = {
    "curve_refit_probe_cap": "curve-refit block search, 24 probes (vector_cleanroom)",
    "native_straight_cap_search_budget_exhausted": "24 straight-cap fit attempts, no clock (stroke_engine)",
    "candidate_budget_exhausted": "16 gradient-to-solid candidates, no clock (source_flat_paint)",
    "candidate_or_total_anchor_budget_exhausted": ("256 paths or 48000 anchors; its clock has its own reason "
                                                   "(auto_prepare)"),
    "budget_exhausted": "a supervised job's 16-candidate cap, no clock (execution_control)",
}
LOAD_DEPENDENT_LIMITS = {
    "curve_refit_wall_clock": ("curve-refit block search cut by its old 45 s clock; only reports written "
                               "before its wall_clock_policy became recorded_only"),
    "curve_refit_subset_search_cut_short": ("rows.json of an older harness: curve-refit search left blocks, "
                                            "cap and clock not told apart"),
    "wall_clock_budget": "any other record whose stop_reason or reason is wall_clock_budget",
    "timed_out": "a job or stage that ran out of time",
    "search_budget_exhausted": "source reconstruction, 240 s; a true flag (source_repair_stage)",
    "source_contacts_budget_exhausted": ("edge-contact amendment, the rest of 240 s or 30 s; a contact refinement "
                                         "keeps it as \"ValueError: ...\" (source_edge_contacts)"),
    "candidate_or_time_budget_exhausted": "light cleanup, 32 candidates or 20 s, one reason (source_light_cleanup)",
    "scene_span_search_budget_exhausted": "8 probes or 45 s per scene, one reason (gradient_source_components)",
    "contour_span_search_budget_exhausted": ("probes or seconds left by the scene allowance, one reason "
                                             "(gradient_contour_spans)"),
    "native_topology_audit_budget_exhausted": "topology audit, 20 s; an item of its reasons list (source_topology_audit)",
    "per_path_time_budget_exhausted": "12 s per path (auto_prepare)",
    "total_time_budget_exhausted": "180 s in total (auto_prepare)",
}
CURVE_REFIT_SEARCH_POLICY = "bounded_divide_and_keep_verified_blocks"
CURVE_REFIT_MAX_PROBES = 24  # the converter's cap, for reports that do not record maximum_probes
# The marker of each curve-refit stop reason; any other reason gives the load-dependent
# marker "curve_refit_stop:<reason>".  "error" means the search loop itself raised; a
# failure after the loop (the final revalidation) keeps the reason the loop stopped.
CURVE_REFIT_STOP_MARKERS = {"search_space_exhausted": None, "error": None,
                            "probe_cap": "curve_refit_probe_cap", "wall_clock_budget": "curve_refit_wall_clock"}
# What rows.json of an older harness wrote for a curve-refit search that left blocks.
LEGACY_CURVE_REFIT_MARKER = "curve_refit_subset_search_cut_short"
_EXCEPTION_PREFIX = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*: ")


def curve_refit_stop_reason(record):
    """Why one curve-refit block search stopped: its stop_reason, or derived from an older report.

    Older reports carry no stop_reason, but the loop ran while blocks were
    pending, fewer than the cap's probes had run and its 45 s clock allowed,
    so: no block left means search_space_exhausted; blocks left after the cap
    means probe_cap; blocks left with fewer probes means wall_clock_budget.
    None when the record cannot tell (no remaining_block_count).  A search
    whose wall_clock_policy is "recorded_only" never consults its clock, so
    it records search_space_exhausted, probe_cap or error; wall_clock_budget
    comes only from reports written before that.
    """
    reason = record.get("stop_reason")
    if isinstance(reason, str):
        return reason
    remaining = record.get("remaining_block_count")
    if isinstance(remaining, bool) or not isinstance(remaining, int):
        return None
    if remaining <= 0:
        return "search_space_exhausted"
    cap = record.get("maximum_probes")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        cap = CURVE_REFIT_MAX_PROBES
    attempts = record.get("attempts")
    probes = len(attempts) if isinstance(attempts, list) else 0
    return "probe_cap" if probes >= cap else "wall_clock_budget"


def _record_strings(record, skip=()):
    """The string values of one report record and the string items of its list values."""
    for key, value in record.items():
        if key not in skip:
            for item in value if isinstance(value, list) else (value,):
                if isinstance(item, str):
                    yield item


def _string_marker(text):
    """The limit marker one report string names, or None."""
    prefix = _EXCEPTION_PREFIX.match(text)
    if prefix:  # "ValueError: source_contacts_budget_exhausted"
        text = text[prefix.end():]
    if text == "timed_out" or text.endswith("budget_exhausted") or text.startswith("wall_clock"):
        return text
    return None


def _limit_markers(report):
    """Counter of the limit markers of one report, before it is split by cause (see search_limit_hits)."""
    hits, seen = Counter(), set()
    for record in _report_dicts(report):
        markers = set()
        curve = record.get("policy") == CURVE_REFIT_SEARCH_POLICY
        if curve:
            reason = curve_refit_stop_reason(record)
            if reason is not None:
                markers.add(CURVE_REFIT_STOP_MARKERS.get(reason, "curve_refit_stop:" + reason))
        if record.get("search_budget_exhausted") is True:
            markers.add("search_budget_exhausted")
        # A curve-refit search's own stop_reason was read above.
        markers.update(map(_string_marker, _record_strings(record, ("stop_reason",) if curve else ())))
        markers.discard(None)
        if markers:
            content = _sha256(_canonical(record))
            for marker in markers:
                if (marker, content) not in seen:  # else a copy of a record already counted
                    seen.add((marker, content))
                    hits[marker] += 1
    return hits


def search_limit_hits(result_dir):
    """Work the converter stopped at a limit, from report.json, split by what stopped it.

    {"search_limits": {marker: count}, "deterministic_limits": {marker: count}},
    or None when the report cannot be read. "search_limits" holds the
    load-dependent markers: work a wall clock may have stopped, so on a busy
    machine the same input can give a different output. A fixed work cap
    (DETERMINISTIC_LIMITS) stopped the work, not a clock, so machine load did
    not shape that result; it goes to "deterministic_limits" and is not a load
    warning.

    Each count is the number of distinct records (canonical JSON) that carry
    the marker, not the number of places it is written. The converter keeps
    the curve-refit search twice in one report: the stage keeps it under
    subset_fallback and the proposal keeps a deep copy under
    transaction_subset_fallback. A copy is identical to its source wherever
    it is kept, while two searches differ in their probe evidence (candidate
    SVG hashes) and recorded machine time, and two skipped candidates differ
    in their IDs; two records the report cannot tell apart count once. The
    notes only use whether a raster has a marker.
    """
    try:
        report = json.loads((Path(result_dir) / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    hits = _limit_markers(report)
    return {"search_limits": {marker: count for marker, count in sorted(hits.items())
                              if marker not in DETERMINISTIC_LIMITS},
            "deterministic_limits": {marker: count for marker, count in sorted(hits.items())
                                     if marker in DETERMINISTIC_LIMITS}}


def load_dependent_limits(row):
    """The load-dependent limit markers of a row.

    New rows hold only those in "search_limits"; rows.json written by an older
    harness also listed deterministic markers there, which are left out.
    """
    return {marker: count for marker, count in (row.get("search_limits") or {}).items()
            if marker not in DETERMINISTIC_LIMITS}


def _baseline_cache(baseline):
    """The conversion cache of a baseline run (<work>/cache for <work>/runs/<label>/summary.json), or None."""
    runs = Path(baseline["path"]).parent.parent
    cache = runs.parent / "cache"
    return cache if runs.name == "runs" and cache.is_dir() else None


def baseline_load_limits(row, cache):
    """The load-dependent limit markers of a baseline row.

    rows.json written before the harness told the curve-refit probe cap from
    its clock holds curve_refit_subset_search_cut_short for either. When the
    row's conversion is still in the baseline's cache, with a current export
    that is the very working.svg the row measured (output_svg_sha256), that
    conversion's report.json is read again with the current rules. Otherwise
    the marker stays, conservatively, load-dependent.
    """
    limits = load_dependent_limits(row)
    key, measured = row.get("cache_key"), row.get("output_svg_sha256")
    if (LEGACY_CURVE_REFIT_MARKER not in limits or cache is None
            or not (isinstance(key, str) and key and isinstance(measured, str))):
        return limits
    entry = Path(cache) / key[:24]
    result, export = cached_result(entry), entry / EXPORT_DIR
    try:
        same = (result is not None and _export_current(export, result)
                and _file_sha256(export / "working.svg") == measured)
    except OSError:
        same = False
    hits = search_limit_hits(result) if same else None
    return limits if hits is None else hits["search_limits"]


def search_limit_note(rows):
    """One note naming the measured rasters that hit a load-dependent search limit (none when no raster did).

    A deterministic limit (row field "deterministic_limits") is a count cap,
    not a clock, so it is not named here; work_cap_note names it.
    """
    real = [row for row in rows if _row_class(row) == "real"]
    hit = [row for row in real if load_dependent_limits(row)]
    if not hit:
        return []
    markers = Counter(marker for row in hit for marker in load_dependent_limits(row))
    return [f"note: {len(hit)} of {len(real)} measured rasters hit a converter search limit ({_counts(markers)}); "
            f"their output can change with machine load: {_examples([_raster_name(row) for row in hit])}"]


def work_cap_note(rows):
    """One info line naming the measured rasters a fixed work cap stopped (none when no raster was).

    Not a load warning: a count cap, not a clock, decided where that work
    stopped, so the row field "deterministic_limits" is shown apart from the
    load notes.
    """
    real = [row for row in rows if _row_class(row) == "real"]
    hit = [row for row in real if row.get("deterministic_limits")]
    if not hit:
        return []
    markers = Counter(marker for row in hit for marker in row["deterministic_limits"])
    return [f"info: {len(hit)} of {len(real)} measured rasters stopped at a fixed work cap, not a clock "
            f"({_counts(markers)}): {_examples([_raster_name(row) for row in hit])}"]


def _text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def _last_line(*streams):
    for stream in streams:
        lines = [line.strip() for line in _text(stream).splitlines() if line.strip()]
        if lines:
            return lines[-1][:240]
    return ""


def _process_log(command, status, stdout, stderr):
    return (f"command: {subprocess.list2cmdline([str(part) for part in command])}\n"
            f"status: {status}\n--- stdout ---\n{_text(stdout)}\n--- stderr ---\n{_text(stderr)}\n")


def convert_one(png, entry, *, tmp_root, converter_args=(), runner=None, repo=REPO,
                timeout=CONVERT_TIMEOUT, key_record=None, stop=None):
    """Convert one PNG in a private job folder; publish result_<stem> into ``entry`` on success.

    The job folder is the process's own AVC_DATA_DIR and holds its one-image
    input folder and its output folder, so parallel conversions share no path.
    Never raises: a failure is returned with its log and leaves the cache alone.
    """
    png, entry, runner = Path(png), Path(entry), runner or run_converter
    started = time.perf_counter()
    reason, log, job = None, "", None
    command = []
    if stop is not None and stop.is_set():
        return {"status": "failed", "reason": "interrupted before the converter started", "log": "", "seconds": 0.0}
    try:
        job = _allocate(Path(tmp_root).resolve(), "j")
        inputs, outputs = job / "i", job / "o"
        inputs.mkdir()
        outputs.mkdir()
        shutil.copyfile(png, inputs / png.name)
        command = converter_command(inputs, outputs, converter_args, repo)
        env = {**os.environ, "AVC_DATA_DIR": str(job)}
        try:
            process = runner(command, env=env, cwd=str(job), timeout=timeout, capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
            log = _process_log(command, f"exit code {process.returncode}", process.stdout, process.stderr)
            produced = [folder for folder in outputs.glob("result_*") if folder.is_dir()]
            if process.returncode != 0:
                tail = _last_line(process.stderr, process.stdout)
                reason = f"exit code {process.returncode}" + (f": {tail}" if tail else "")
            elif len(produced) != 1 or not _complete_result(produced[0]):
                reason = "no complete result folder"
        except subprocess.TimeoutExpired as exc:
            reason = f"timeout after {timeout} s"
            log = _process_log(command, reason, exc.stdout, exc.stderr)
        if reason is None:
            entry.mkdir(parents=True, exist_ok=True)
            if cached_result(entry) is None:
                # An incomplete result (files deleted or quarantined) and its export are replaced.
                _retire(entry, [*entry.glob("result_*"), entry / EXPORT_DIR])
                try:
                    _rename(produced[0], entry / produced[0].name)
                except OSError:
                    if cached_result(entry) is None:
                        raise
            _write_text(entry / "convert.log", log)
            if key_record is not None:
                _write_json(entry / "cache-key.json", key_record)
    except Exception as exc:  # a broken runner or folder must not stop the other conversions
        reason = f"harness error: {type(exc).__name__}: {exc}"
        log += _process_log(command, reason, "", traceback.format_exc())
    finally:
        if job is not None:
            _remove_tree(job)
    return {"status": "failed" if reason else "converted", "reason": reason, "log": log,
            "seconds": round(time.perf_counter() - started, 3)}


def convert_missing(items, *, work, converter_args=(), jobs=1, runner=None, repo=REPO,
                    log_dir=None, code=None, environment=None, say=None):
    """Convert every uncached input once, ``jobs`` converter processes at a time, widest first.

    Returns {key: outcome}; outcome status is "cached", "converted" or "failed".
    Failure logs are written to ``log_dir``/<stem>.convert.log. On Ctrl+C no
    further converter starts, the running ones are stopped and the interrupt
    is re-raised.
    """
    cache, tmp_root = Path(work) / "cache", Path(work) / "tmp"
    outcomes, pending = {}, {}
    for item in items:
        key = item["key"]
        if key in outcomes or key in pending:
            continue
        if cached_result(cache / key[:24]) is not None:
            outcomes[key] = {"status": "cached"}
        else:
            pending[key] = item
    keys = list(pending)
    stop = threading.Event()

    def job(item):
        record = {"schema": KEY_SCHEMA, "key": item["key"], "product_code_sha256": code,
                  "environment": environment, "converter_args": list(converter_args),
                  "input": item["png"].name, "input_png_sha256": _file_sha256(item["png"])}
        return convert_one(item["png"], cache / item["key"][:24], tmp_root=tmp_root,
                           converter_args=converter_args, runner=runner, repo=repo, key_record=record, stop=stop)

    def interrupted():
        stop.set()
        _kill_running_converters()

    finished = []

    def done(index, outcome):
        finished.append(index)
        if say:
            status = outcome.get("reason") or outcome.get("error") or "ok"
            say(f"[convert {len(finished)}/{len(keys)}] {pending[keys[index]]['stem']}: {status}"
                f" ({outcome.get('seconds', 0.0):.1f}s)")

    results = _parallel(job, [pending[key] for key in keys], jobs, False,
                        cost=lambda item: item.get("width", 0), on_done=done, on_interrupt=interrupted)
    for key, outcome in zip(keys, results):
        if "status" not in outcome:  # the job itself raised
            outcome = {"status": "failed", "reason": "harness error: " + outcome["error"],
                       "log": outcome["traceback"], "seconds": 0.0}
        if outcome["status"] == "failed" and log_dir is not None:
            stem = pending[key]["stem"]
            outcome["log_file"] = f"{Path(log_dir).name}/{stem}.convert.log"
            _write_text(Path(log_dir) / f"{stem}.convert.log", outcome["log"])
        outcomes[key] = outcome
    return outcomes


# ------------------------------------------------------------ handoff export

def export_all_review(result_dir, destination):
    """Export a result like export_compare.py does, with every decision "review"."""
    from designer_handoff import build_handoff_manifest, export_handoff
    folder = Path(result_dir)
    svg = next(folder.glob("*_vector.svg"))
    source = folder / "source_original.png"
    if not source.is_file():
        source = folder / "source_reference.png"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    report["_handoff_reference_kind"] = "original" if source.name == "source_original.png" else "processed_reference"
    manifest = build_handoff_manifest(svg, report, source_png=source)
    decisions = {item["id"]: "review" for item in manifest["objects"]}
    return export_handoff(svg, source, decisions, Path(destination),
                          expected_sha256=manifest["svg_sha256"], report=report)


def _export_current(target, result):
    """True when the cached export was made from the result's current vector SVG."""
    record = _read_json(target / "handoff.json")
    vector = next(result.glob("*_vector.svg"), None)
    return (isinstance(record, dict) and vector is not None and (target / "working.svg").is_file()
            and record.get("svg_sha256") == _file_sha256(vector))


def ensure_export(entry):
    """Return (working.svg, exported_now); the export is cached next to the result and redone when stale."""
    entry = Path(entry)
    target = entry / EXPORT_DIR
    working = target / "working.svg"
    result = cached_result(entry)
    if result is None:
        raise FileNotFoundError(f"no cached conversion result in {entry}")
    if _export_current(target, result):
        return working, False
    staging = _allocate(entry, ".export-")
    try:
        export_all_review(result, staging)
        _retire(entry, [target])
        _rename(staging, target)
    finally:
        _remove_tree(staging)
    return working, True


def _export_task(entry):
    """Worker: cached working.svg of one conversion; never raises."""
    try:
        working, exported = ensure_export(entry)
        return {"working_svg": str(working), "exported": exported}
    except Exception as exc:
        return _error(exc)


# ------------------------------------------------------------ evaluation

def write_empty_output(folder, width, height):
    """What a converter that wrote nothing would hand over, in the raster's pixel space."""
    path = Path(folder) / f"empty_{width}x{height}.svg"
    if not path.is_file():
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                        f'viewBox="0 0 {width} {height}"/>\n', encoding="utf-8")
    return path


def evaluate_one(task, fidelity=None):
    """Worker: measure one raster's output against its truth; never raises."""
    started = time.perf_counter()
    scratch = None
    try:
        fidelity = fidelity or importlib.import_module("benchmark_fidelity")
        scratch = _allocate(task["tmp_root"], "e")
        row = fidelity.evaluate_raster(Path(task["truth_svg"]), Path(task["working_svg"]), width=task["width"],
                                       case=task["case"], raster=task["raster"], scratch=scratch)
        identity = task.get("identity") or {"suite": task["suite"], "case": task["case"]["id"],
                                            "width": task["width"], "variant": task["variant"],
                                            "input": task["stem"], "cache_key": task["key"]}
        return {"row": {**identity, **{key: value for key, value in dict(row).items() if key not in identity}},
                "seconds": _since(started)}
    except Exception as exc:
        return {**_error(exc), "seconds": _since(started)}
    finally:
        if scratch is not None:
            _remove_tree(scratch)


def _row_class(row):
    """real: measured from a converter output; empty: scored as an empty output; none: not measured."""
    if row.get("status") != "measured":
        return "none"
    return "empty" if row.get("scored_output") == "empty_output" else "real"


def _placeholder(identity, status, reason):
    """Row for a selected raster without a fidelity result; summarize counts it as not measured."""
    error = "; ".join(text for text in (identity.get("harness_error"), reason) if text)
    return {**identity, "scored_output": None, "schema": ROW_SCHEMA, "status": status, "harness_error": error}


def coverage_warning(rows):
    """Lines that say which selected rasters have no measured converter output (none when all have one)."""
    real = sum(_row_class(row) == "real" for row in rows)
    if real == len(rows):
        return []
    lines = [f"WARNING: {len(rows) - real} of {len(rows)} selected rasters have no measured converter output:"]
    empty = Counter("conversion failed" if row.get("conversion") == "failed" else "handoff export failed"
                    for row in rows if _row_class(row) == "empty")
    if empty:
        lines.append(f"- {_counts(empty)}: scored as empty outputs (every object missing)")
    missing = Counter(NOT_MEASURED_TITLES.get(row.get("status"),
                                              f"not measured by benchmark_fidelity ({row.get('status')})")
                      for row in rows if _row_class(row) == "none")
    if missing:
        lines.append(f"- {_counts(missing)}: not measured")
    return lines


# ------------------------------------------------------------ baseline comparison

def load_baseline(path):
    """summary.json (a run folder also works), its harness record and the rows.json beside it."""
    path = Path(path)
    summary_path = path / "summary.json" if path.is_dir() else path
    summary = _read_json(summary_path)
    if not isinstance(summary, dict):
        raise UsageError(f"--baseline is not a readable summary.json: {summary_path}")
    rows = _read_json(summary_path.with_name("rows.json"))
    if not (isinstance(rows, list) and all(isinstance(row, dict) for row in rows)):
        rows = None
    harness = summary.get("harness")
    return {"path": str(summary_path), "summary": {key: value for key, value in summary.items() if key != "harness"},
            "harness": harness if isinstance(harness, dict) else None, "rows": rows}


def _raster_name(record):
    return f"{record.get('suite')}/{record.get('input')}"


def _baseline_rows(baseline):
    """Baseline rows by suite/input; rasters an older harness left out of rows.json count as not measured."""
    rows = {_raster_name(row): row for row in baseline["rows"]}
    for name, _title in FAILURE_LISTS:
        for record in (baseline["harness"] or {}).get(name) or []:
            if isinstance(record, dict):
                rows.setdefault(_raster_name(record), {"suite": record.get("suite"), "input": record.get("input"),
                                                       "status": "not_measured_in_baseline"})
    return rows


def _same_raster(first, second):
    """False when both rows fingerprint the input or the truth and the fingerprints differ."""
    for name in ("input_sha256", "truth_sha256"):
        if first.get(name) and second.get(name) and first[name] != second[name]:
            return False
    if not (first.get("truth_sha256") and second.get("truth_sha256")):
        old, new = first.get("truth_svg_sha256"), second.get("truth_svg_sha256")
        if old and new and old != new:
            return False
    return True


def _environment_change(old, new):
    changes = [f"python {old.get('python')} -> {new.get('python')}"] if old.get("python") != new.get("python") else []
    before, after = old.get("packages") or {}, new.get("packages") or {}
    changes += [f"{name} {before.get(name)} -> {after.get(name)}" for name in sorted(set(before) | set(after))
                if before.get(name) != after.get(name)]
    return ", ".join(changes) or "details differ"


def compare_with_baseline(rows, baseline, fidelity, current):
    """Delta basis for the main table, a paired table when needed, notes, and a record for summary.json.

    The main table gets deltas only against the same rasters: same inputs and
    truth, each measured (from a converter output or as an empty output) in
    both runs or in neither. Otherwise, or when a raster has a converter
    output in one run only, a paired table compares the rasters both runs
    measured from a converter output.
    """
    old = baseline["harness"] or {}
    name = old.get("label") or baseline["path"]
    notes = []
    for field, title in (("suites", "suites"), ("only", "--only")):
        if field in old and sorted(old[field] or []) != sorted(current[field]):
            notes.append(f"note: {title} differ from the baseline: {old[field]} -> {current[field]}")
    if "converter_args" in old and old["converter_args"] != current["converter_args"]:
        notes.append(f"note: converter args differ from the baseline: {old['converter_args']} -> "
                     f"{current['converter_args']}")
    if old.get("environment") and old["environment"] != current["environment"]:
        notes.append("note: Python or dependency versions differ from the baseline: "
                     + _environment_change(old["environment"], current["environment"]))
    record = {"path": baseline["path"], "label": old.get("label")}
    if baseline["rows"] is None:
        same = not old or all(sorted(old.get(field) or []) == sorted(current[field]) for field in ("suites", "only"))
        record.update(comparable=None, rows_available=False)
        if not same:
            notes.insert(0, "WARNING: baseline not comparable: different selection, and it has no rows.json to "
                            "pair rasters with; no deltas.")
            return {"baseline": None, "paired": None, "notes": notes, "record": record}
        notes.insert(0, "WARNING: the baseline has no rows.json beside its summary.json; the deltas assume both "
                        "runs measured the same rasters.")
        return {"baseline": baseline["summary"], "paired": None, "notes": notes, "record": record}

    now = {_raster_name(row): row for row in rows}
    before = _baseline_rows(baseline)
    only_now = [key for key in now if key not in before]
    only_before = [key for key in before if key not in now]
    changed = [key for key in now if key in before and not _same_raster(before[key], now[key])]
    same = [key for key in now if key in before and key not in set(changed)]
    one_sided = [key for key in same if (_row_class(now[key]) == "none") != (_row_class(before[key]) == "none")]
    output_one_side = [key for key in same if key not in set(one_sided)
                       and _row_class(now[key]) != _row_class(before[key])]
    paired = [key for key in same if _row_class(now[key]) == "real" == _row_class(before[key])]
    comparable = not (only_now or only_before or changed or one_sided)
    result = {"baseline": None, "paired": None, "notes": notes}
    if comparable:
        try:
            result["baseline"] = fidelity.summarize([before[key] for key in same])
        except Exception as exc:  # rows from an older metric version
            notes.append(f"note: the baseline rows could not be re-summarized ({type(exc).__name__}); "
                         "using its stored summary")
            result["baseline"] = baseline["summary"]
    else:
        parts = [f"{len(keys)} {title} ({_examples(keys)})" for keys, title in (
            (only_now, "rasters only in this run"), (only_before, "only in the baseline"),
            (changed, "with a different input or truth"), (one_sided, "measured in one run only")) if keys]
        notes.insert(0, "WARNING: baseline not comparable: " + "; ".join(parts)
                     + ". The main table has no delta column.")
    if output_one_side:
        notes.append(f"note: {len(output_one_side)} rasters have a converter output in one run only and are "
                     f"scored as empty outputs in the other: {_examples(output_one_side)}")
    cache = _baseline_cache(baseline)
    limited = [key for key in paired
               if load_dependent_limits(now[key]) or baseline_load_limits(before[key], cache)]
    if limited:
        notes.append(f"note: {len(limited)} paired rasters hit a converter search limit in at least one run, so a "
                     f"difference there can come from machine load rather than code: {_examples(limited)}")
    if not comparable or output_one_side:
        if paired:
            table = fidelity.format_table(fidelity.summarize([now[key] for key in paired]),
                                          fidelity.summarize([before[key] for key in paired])).rstrip("\n")
            result["paired"] = (f"Paired comparison with baseline {name}: the {len(paired)} rasters measured "
                                f"from a converter output in both runs\n{table}")
        else:
            notes.append("note: no raster was measured from a converter output in both runs; no paired deltas.")
    record.update(comparable=comparable, rows_available=True, paired_rasters=len(paired),
                  only_in_run=only_now, only_in_baseline=only_before, different_input_or_truth=changed,
                  measured_in_one_run_only=one_sided, converter_output_in_one_run_only=output_one_side)
    result["record"] = record
    return result


# ------------------------------------------------------------ run

def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate, convert (cached), export and measure the designer benchmark.")
    parser.add_argument("--work", type=Path, required=True,
                        help="work folder for bench/, cache/, tmp/ and runs/ (short, outside the repository)")
    parser.add_argument("--suites", default=",".join(SUITES), help="comma-separated suites (default: all)")
    parser.add_argument("--jobs", type=int, default=6, help="parallel conversions and evaluations (default 6)")
    parser.add_argument("--label", help="run folder name under <work>/runs/ (default: short product code hash)")
    parser.add_argument("--baseline", type=Path, help="summary.json (or run folder) of an earlier run, for deltas")
    parser.add_argument("--converter-arg", dest="converter_args", action="append", default=[], metavar="ARG",
                        help="one vector_cleanroom.py argument; use the = form, e.g. --converter-arg=--geometry=normal")
    parser.add_argument("--only", nargs="+", action="extend", default=[], metavar="SUBSTRING",
                        help="measure only rasters whose case id or suite/stem contains one of these")
    parser.add_argument("--no-convert", action="store_true",
                        help="never run the converter; uncached rasters are reported as not measured")
    parser.add_argument("--strict", action="store_true",
                        help="exit 3 when a selected raster has no measured converter output")
    return parser


def _label_problem(label):
    if not LABEL_RE.fullmatch(label):
        return "must be 1-64 letters, digits, '.', '_' or '-', starting with a letter or digit"
    if label.endswith("."):
        return "must not end with '.' (Windows drops it and would write into another run's folder)"
    if label.split(".", 1)[0].upper() in RESERVED_NAMES:
        return "is a reserved Windows device name"
    return None


def _check_work_folder(work):
    try:
        for folder in (work, *work.parents):
            if folder.exists():
                if not folder.is_dir():
                    raise UsageError(f"--work must be a folder, but {folder} is a file")
                return
    except OSError as exc:
        raise UsageError(f"--work is not usable: {exc}") from exc


def validate_options(options, work, repo=REPO):
    """Return (suites, baseline) or raise UsageError. Writes nothing."""
    suites = list(dict.fromkeys(name.strip() for name in str(options.suites).split(",") if name.strip()))
    unknown = [name for name in suites if name not in SUITES]
    if not suites or unknown:
        raise UsageError(f"unknown suite {', '.join(unknown) or '(none)'}; choose from {', '.join(SUITES)}")
    if options.jobs < 1:
        raise UsageError("--jobs must be at least 1")
    if options.label is not None:
        problem = _label_problem(options.label)
        if problem:
            raise UsageError(f"--label {options.label!r} {problem}")
    for arg in options.converter_args:
        name = str(arg).split("=", 1)[0]
        if len(name) >= 3 and ("--input".startswith(name) or "--output".startswith(name)):
            raise UsageError(f"--converter-arg {arg!r}: the harness sets --input and --output itself")
    repo = Path(repo).resolve()
    if work == repo or repo in work.parents:
        raise UsageError(f"--work must be outside the repository: {work}")
    _check_work_folder(work)
    baseline = load_baseline(options.baseline) if options.baseline is not None else None
    if not options.no_convert:
        # The converter validates AVC_DATA_DIR at import; fail now, not per raster.
        from app_paths import DataPathError, resolve_data_dir
        try:
            resolve_data_dir(env={"AVC_DATA_DIR": str(work / "tmp" / LONGEST_JOB_NAME)}, code_dir=repo)
        except DataPathError as exc:
            raise UsageError(f"--work cannot hold converter data folders, use a shorter path: {exc}") from exc
    return suites, baseline


def _create_work(work):
    try:
        work.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UsageError(f"--work cannot be created: {exc}") from exc


def _note_replaced_run(run_dir, selection):
    """Say so when a run folder made from a different selection is about to be replaced."""
    stored = _read_json(run_dir / "summary.json")
    previous = stored.get("harness") if isinstance(stored, dict) else None
    if isinstance(previous, dict):
        differing = {name: previous[name] for name in selection if name in previous
                     and previous[name] != selection[name]}
        if differing:
            _say(f"note: replacing {run_dir}, whose run differed: {json.dumps(differing, ensure_ascii=False)}")


def _failure_notes(failures):
    lines = []
    for key, title in FAILURE_LISTS:
        if failures[key]:
            lines.append(f"{title} ({len(failures[key])}):")
            lines.extend(f"- {record['suite']}/{record['input']}"
                         + (f": {record['reason']}" if record.get("reason") else "") for record in failures[key])
    return "\n".join(lines)


def _report_text(warnings, comparison, table, notes, info=()):
    blocks = []
    lines = [*warnings, *(comparison["notes"] if comparison else []), *info]
    if lines:
        blocks.append("\n".join(lines))
    blocks.append(table)
    if comparison and comparison["paired"]:
        blocks.append(comparison["paired"])
    if notes:
        blocks.append(notes)
    return "\n\n".join(blocks)


def timing_line(timing):
    seconds = timing["seconds"]
    return (f"timing: generate {seconds['generate']:.1f}s | convert {seconds['convert']:.1f}s "
            f"({timing['conversions_run']} run, {timing['conversion_cache_hits']} cached, "
            f"{timing['conversions_failed']} failed, {timing['missing_from_cache']} missing) | "
            f"export {seconds['export']:.1f}s ({timing['exports_run']} new) | "
            f"evaluate {seconds['evaluate']:.1f}s ({timing['rasters_measured']} measured, "
            f"{timing['rasters_scored_as_empty']} scored empty, {timing['rasters_not_measured']} not measured, "
            f"{timing['evaluation_errors']} errors) | report {seconds['report']:.1f}s | total {seconds['total']:.1f}s")


def run(options, *, generator=None, fidelity=None, runner=None, repo=REPO, processes=None):
    """One benchmark run; returns the exit code. UsageError means exit 2.

    ``generator``, ``fidelity`` and ``runner`` replace generate_designer_benchmark,
    benchmark_fidelity and the converter process runner (tests). Export and
    evaluation use worker processes unless a fidelity module is injected or
    processes=False.
    """
    started_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    clock = time.perf_counter()
    repo = Path(repo).resolve()
    work = Path(options.work).expanduser().resolve()
    suites, baseline = validate_options(options, work, repo)
    only = list(dict.fromkeys(str(text) for text in options.only))
    converter_args = [str(arg) for arg in options.converter_args]
    processes = fidelity is None if processes is None else processes
    generator = generator or importlib.import_module("generate_designer_benchmark")
    fidelity = fidelity or importlib.import_module("benchmark_fidelity")
    seconds = {}

    mark = time.perf_counter()
    planned = plan_suites(work, suites, generator, only, repo)
    _create_work(work)
    manifests, regenerated = {}, []
    for suite in planned:
        manifests[suite], fresh = ensure_suite(work, suite, generator, repo, say=_say)
        if fresh:
            regenerated.append(suite)
    seconds["generate"] = _since(mark)

    items = select_rasters(work, suites, manifests, only)
    if not items:
        raise UsageError("no raster matches --only " + " ".join(only) if only else "the suites hold no raster")
    product = product_hashes(repo)
    code = code_hash(product)
    environment = conversion_environment(repo)
    for item in items:
        item["key"] = cache_key(product, converter_args, item.pop("png_bytes"), environment)
    label = options.label or default_label(code, converter_args, suites=suites, only=only,
                                           no_convert=options.no_convert)
    run_dir = work / "runs" / label
    _note_replaced_run(run_dir, {"suites": suites, "only": only, "converter_args": converter_args,
                                 "no_convert": options.no_convert})
    _remove_tree(run_dir / "failures")
    cache = work / "cache"

    mark = time.perf_counter()
    if options.no_convert:
        outcomes = {item["key"]: {"status": "cached" if cached_result(cache / item["key"][:24]) else "missing"}
                    for item in items}
    else:
        outcomes = convert_missing(items, work=work, converter_args=converter_args, jobs=options.jobs,
                                   runner=runner, repo=repo, log_dir=run_dir / "failures", code=code,
                                   environment=environment, say=_say)
    seconds["convert"] = _since(mark)

    mark = time.perf_counter()
    ready = [key for key in dict.fromkeys(item["key"] for item in items)
             if outcomes[key]["status"] in ("cached", "converted")]
    exports = dict(zip(ready, _parallel(_export_task, [str(cache / key[:24]) for key in ready],
                                        options.jobs, processes)))
    seconds["export"] = _since(mark)

    mark = time.perf_counter()
    failures = {key: [] for key, _title in FAILURE_LISTS}
    rows, tasks, positions = [None] * len(items), [], []
    empty_dir = _allocate(work / "tmp", "x")  # empty outputs that stand in for failed conversions
    try:
        for position, item in enumerate(items):
            outcome, export = outcomes[item["key"]], exports.get(item["key"]) or {}
            record = {"suite": item["suite"], "case": item["case"]["id"], "input": item["stem"]}
            identity = {"suite": item["suite"], "case": item["case"]["id"], "width": item["width"],
                        "variant": item["variant"], "input": item["stem"], "cache_key": item["key"],
                        "input_sha256": item["input_sha256"], "truth_sha256": item["truth_sha256"],
                        "conversion": "not_in_cache" if outcome["status"] == "missing" else outcome["status"]}
            if outcome["status"] == "missing":
                failures["missing_from_cache"].append(record)
                rows[position] = _placeholder(identity, "not_in_cache", NOT_MEASURED_TITLES["not_in_cache"])
                continue
            if outcome["status"] == "failed":
                failures["conversion_failures"].append({**record, "reason": outcome["reason"],
                                                        "log": outcome.get("log_file")})
                identity.update(scored_output="empty_output", harness_error="conversion failed: " + outcome["reason"])
            elif "error" in export:
                failures["export_failures"].append({**record, "reason": export["error"]})
                _write_text(run_dir / "failures" / f"{item['stem']}.export.log", export["traceback"])
                identity.update(scored_output="empty_output", harness_error="handoff export failed: " + export["error"])
            else:
                identity["scored_output"] = "working_svg"
            if outcome["status"] in ("cached", "converted"):
                limits = search_limit_hits(cached_result(cache / item["key"][:24])) or {}
                identity["search_limits"] = limits.get("search_limits")
                identity["deterministic_limits"] = limits.get("deterministic_limits")
            working = (export["working_svg"] if identity["scored_output"] == "working_svg"
                       else write_empty_output(empty_dir, item["width"], item["height"]))
            positions.append(position)
            tasks.append({"suite": item["suite"], "case": item["case"], "raster": item["raster"],
                          "stem": item["stem"], "width": item["width"], "variant": item["variant"],
                          "key": item["key"], "identity": identity, "truth_svg": str(item["truth_svg"]),
                          "working_svg": str(working), "tmp_root": str(work / "tmp")})
        evaluator = evaluate_one if processes else functools.partial(evaluate_one, fidelity=fidelity)
        finished = []

        def evaluated(index, result):
            finished.append(index)
            _say(f"[evaluate {len(finished)}/{len(tasks)}] {tasks[index]['suite']}/{tasks[index]['stem']}: "
                 f"{'ok' if 'row' in result else result['error']} ({result.get('seconds', 0.0):.1f}s)")

        results = _parallel(evaluator, tasks, options.jobs, processes, cost=lambda task: task["width"],
                            on_done=evaluated)
    finally:
        _remove_tree(empty_dir)
    evaluation_seconds = {}
    for position, task, result in zip(positions, tasks, results):
        item = items[position]
        evaluation_seconds[item["stem"]] = result.get("seconds")
        if "row" in result:
            rows[position] = result["row"]
            continue
        failures["evaluation_errors"].append({"suite": item["suite"], "case": item["case"]["id"],
                                              "input": item["stem"], "reason": result["error"]})
        _write_text(run_dir / "failures" / f"{item['stem']}.evaluate.log", result["traceback"])
        rows[position] = _placeholder(task["identity"], "evaluation_error", "evaluation raised: " + result["error"])
    for row in rows:
        if _row_class(row) == "none" and row["status"] not in NOT_MEASURED_TITLES:
            failures["fidelity_not_measured"].append({"suite": row["suite"], "case": row["case"], "input": row["input"],
                                                      "reason": row["status"] + (f": {row['error']}" if row.get("error")
                                                                                 else "")})
    seconds["evaluate"] = _since(mark)

    mark = time.perf_counter()
    _write_json(run_dir / "rows.json", rows)  # first, so the rows survive a summarize error
    summary = fidelity.summarize(rows)
    current = {"suites": suites, "only": only, "converter_args": converter_args, "environment": environment}
    comparison = compare_with_baseline(rows, baseline, fidelity, current) if baseline is not None else None
    table = fidelity.format_table(summary, comparison["baseline"] if comparison else None).rstrip("\n")
    report = _report_text(coverage_warning(rows) + search_limit_note(rows), comparison, table,
                          _failure_notes(failures), work_cap_note(rows))
    classes = Counter(_row_class(row) for row in rows)
    if failures["evaluation_errors"]:
        exit_code = EXIT_EVALUATION_ERROR
    else:
        exit_code = EXIT_INCOMPLETE if options.strict and classes["real"] < len(rows) else 0
    fidelity_file = getattr(fidelity, "__file__", None)
    harness = {"schema": "designer-benchmark-run/v2", "label": label, "product_code_sha256": code,
               "environment": environment, "converter_args": converter_args, "suites": suites, "only": only,
               "no_convert": options.no_convert, "strict": options.strict,
               "generator_sha256": _file_sha256(generator.__file__),
               "fidelity_sha256": _file_sha256(fidelity_file) if fidelity_file else None,
               "harness_sha256": _file_sha256(__file__),
               "rasters_selected": len(items), "rasters_measured": classes["real"],
               "rasters_scored_as_empty": classes["empty"], "rasters_not_measured": classes["none"],
               **failures, "baseline": comparison["record"] if comparison else None, "exit_code": exit_code}
    _write_json(run_dir / "summary.json", {**summary, "harness": harness})
    _write_text(run_dir / "summary.md", report + "\n")
    seconds["report"] = _since(mark)
    seconds["total"] = _since(clock)
    converted = [outcome for outcome in outcomes.values() if outcome["status"] in ("converted", "failed")]
    timing = {"schema": "designer-benchmark-timing/v2", "label": label, "started_at": started_at,
              "options": {"suites": suites, "jobs": options.jobs, "converter_args": converter_args, "only": only,
                          "no_convert": options.no_convert, "strict": options.strict,
                          "baseline": str(options.baseline) if options.baseline else None},
              "jobs": options.jobs, "seconds": seconds, "suites_regenerated": regenerated,
              "suites_skipped_by_only": [suite for suite in suites if suite not in planned],
              "rasters": len(items), "unique_inputs": len(outcomes),
              "conversions_run": len(converted),
              "conversion_cache_hits": sum(outcome["status"] == "cached" for outcome in outcomes.values()),
              "conversions_failed": sum(outcome["status"] == "failed" for outcome in outcomes.values()),
              "missing_from_cache": sum(outcome["status"] == "missing" for outcome in outcomes.values()),
              "exports_run": sum(bool(export.get("exported")) for export in exports.values()),
              "export_cache_hits": sum(export.get("exported") is False for export in exports.values()),
              "export_failures": sum("error" in export for export in exports.values()),
              "evaluated": len(results) - len(failures["evaluation_errors"]),
              "evaluation_errors": len(failures["evaluation_errors"]),
              "rasters_measured": classes["real"], "rasters_scored_as_empty": classes["empty"],
              "rasters_not_measured": classes["none"], "exit_code": exit_code,
              "conversion_seconds": {item["stem"]: outcomes[item["key"]]["seconds"] for item in items
                                     if "seconds" in outcomes[item["key"]]},
              "evaluation_seconds": evaluation_seconds}
    _write_json(run_dir / "timing.json", timing)
    print(report)
    print(timing_line(timing))
    print(f"run folder: {run_dir}")
    return exit_code


def main(argv=None, **hooks):
    parser = build_parser()
    try:
        options = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE
    try:
        return run(options, **hooks)
    except UsageError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    sys.exit(main())
