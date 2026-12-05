"""Benchmark harness plumbing: cache keys, parallel conversion, export, run outputs, baselines.

No real conversion runs here. The converter, the benchmark generator and the
fidelity metrics are replaced by fakes; only the handoff export is real.
"""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_designer_benchmark as harness

SVG_NS = "http://www.w3.org/2000/svg"
TINY_SVG = (f'<svg xmlns="{SVG_NS}" width="32" height="32" viewBox="0 0 32 32">'
            '<g id="object-01"><circle cx="11" cy="11" r="7" fill="#1f5f8b"/></g>'
            '<rect x="18" y="18" width="10" height="10" fill="#f2c14e"/></svg>')

STANDIN_FIDELITY = '''"""Stand-in benchmark_fidelity imported by spawned worker processes."""
import os
from pathlib import Path


def evaluate_raster(truth_svg, output_svg, *, width, case, raster, scratch=None):
    return {"schema": "designer-fidelity/v1", "status": "measured", "worker_pid": os.getpid(),
            "output_name": Path(output_svg).name, "scratch_ready": Path(scratch).is_dir()}


def summarize(rows):
    return {"rows": len(rows)}


def format_table(summary, baseline=None):
    return "| rows | %d |" % summary["rows"]
'''

CRASH_WORKER = '''"""Worker functions for process-pool failure tests."""
import os
from pathlib import Path
import time


def crash_first(task):
    if task == 0:
        os._exit(3)  # like a native crash: no exception, the process is gone
    time.sleep(0.2)
    return {"ok": task}


def sleep_and_report(task):
    """Leave <index>.pid (written whole) as the task starts, then work for a long time."""
    partial = Path(task["folder"], "%d.part" % task["index"])
    partial.write_text(str(os.getpid()))
    os.replace(partial, partial.with_suffix(".pid"))
    time.sleep(task["seconds"])
    return {"done": task["index"]}
'''


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _png(path, color=(31, 95, 139), size=32):
    from PIL import Image
    Image.new("RGB", (size, size), color).save(path)
    return Path(path)


def _fake_result(folder, stem, source="source_original.png"):
    """What a successful conversion leaves in result_<stem>/ (minus the extras)."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / f"{stem}_vector.svg").write_text(TINY_SVG, encoding="utf-8")
    (folder / "report.json").write_text("{}", encoding="utf-8")
    _png(folder / source)
    return folder


def _alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
    finally:
        kernel32.CloseHandle(handle)


# An older converter report (no stop_reason) whose curve-refit subset search stopped with blocks
# left and no probe run, so its 45 s clock stopped it, plus a timed-out contour search and a
# finished search that must not count.
LIMITED_REPORT = {
    "curve_refit": {"subset_fallback": {"bounded_subset_search": {
        "policy": "bounded_divide_and_keep_verified_blocks", "status": "no_verified_subset_within_budget",
        "remaining_block_count": 3}}},
    "gradients": [{"span_step": {"reason": "contour_span_search_budget_exhausted"}},
                  {"bounded_subset_search": {"policy": "bounded_divide_and_keep_verified_blocks",
                                             "remaining_block_count": 0}}],
    "source_repair": {"search_budget_exhausted": True, "status": "timed_out"},
}


def _curve_search(*, probes, remaining, stop_reason=None, seconds=12.5):
    """A curve-refit block-search record as the converter writes it.

    remaining None leaves out remaining_block_count, as a search whose loop raised does.
    """
    record = {"policy": "bounded_divide_and_keep_verified_blocks", "maximum_probes": 24,
              "attempts": [{"rollback_ids": [f"p{index:02d}"], "accepted": index % 3 == 0}
                           for index in range(probes)],
              "status": "no_verified_subset_within_budget", "optimality_proven": False,
              "machine_elapsed_seconds": seconds}
    if remaining is not None:
        record["remaining_block_count"] = remaining
    if stop_reason is not None:
        record["stop_reason"] = stop_reason
    return record


def _refit_report(search):
    """A report that keeps the search twice, as the converter does: in the stage and in its proposal."""
    fallback = {"status": "all_refits_rolled_back", "bounded_subset_search": search}
    return {"editability_enhancements": {"stages": {"curve_refit": {
        "before_svg_sha256": "ab" * 32, "subset_fallback": fallback,
        "proposal": {"transaction_subset_fallback": copy.deepcopy(fallback)}}}}}


# A report whose only limits are fixed work caps: a count, not a clock, stopped that work.
CAPPED_REPORT = {**_refit_report(_curve_search(probes=24, remaining=2, stop_reason="probe_cap")),
                 "strokes": {"deferred": [{"reason": "native_straight_cap_search_budget_exhausted"}]}}


class FakeConverter:
    """subprocess.run stand-in: one result_<stem> folder per one-image input folder."""

    def __init__(self, *, barrier=None, fail=None, reports=None):
        self.calls, self.lock, self.barrier, self.fail = [], threading.Lock(), barrier, fail or {}
        self.reports = reports or {}

    def __call__(self, command, **kwargs):
        inputs = Path(command[command.index("--input") + 1])
        outputs = Path(command[command.index("--output") + 1])
        names = sorted(path.name for path in inputs.iterdir())
        with self.lock:
            self.calls.append({"command": list(command), "inputs": names, "data_dir": kwargs["env"]["AVC_DATA_DIR"],
                               "timeout": kwargs["timeout"], "cwd": kwargs["cwd"]})
        if self.barrier is not None:
            self.barrier.wait()  # every job must be running at the same time
        stem = Path(names[0]).stem
        mode = self.fail.get(stem)
        if mode == "exit":
            return subprocess.CompletedProcess(command, 1, "[failed] boom", "Traceback: boom")
        if mode == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"], output="partial", stderr=b"slow")
        if mode == "crash":
            raise OSError("converter could not start")
        if mode != "empty":
            result = _fake_result(outputs / f"result_{stem}", stem)
            (outputs / f"result_{stem}.zip").write_bytes(b"PK")
            if mode == "unexportable":
                (result / f"{stem}_vector.svg").write_text("<svg", encoding="utf-8")
            if mode == "limited":
                (result / "report.json").write_text(json.dumps(LIMITED_REPORT), encoding="utf-8")
            if stem in self.reports:
                (result / "report.json").write_text(json.dumps(self.reports[stem]), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "Done.", "")


class FakeGenerator:
    """generate_designer_benchmark stand-in: two tiny one-raster cases per suite."""

    def __init__(self, folder):
        self.__file__ = str(Path(folder) / "fake_generator.py")
        Path(self.__file__).write_text("# v1\n", encoding="utf-8")
        self.calls = []

    def generate(self, destination, widths=None, *, suite="standard"):
        self.calls.append(suite)
        destination = Path(destination)
        (destination / "groundtruth").mkdir(parents=True)
        (destination / "inputs").mkdir()
        cases = []
        for index, case_id in enumerate(("x01_dot", "x02_box")):
            svg = destination / "groundtruth" / f"{case_id}.svg"
            svg.write_text(TINY_SVG, encoding="utf-8")
            png = _png(destination / "inputs" / f"{case_id}_32px.png", color=(index * 90, 60, 30))
            cases.append({"id": case_id, "svg": svg.relative_to(destination).as_posix(), "objects": [],
                          "rasters": [{"path": png.relative_to(destination).as_posix(), "width": 32,
                                       "variant": "clean", "render": {"width": 32}}]})
        snapshot = {"files": {"tests/fake_generator.py": _sha(self.__file__)}}
        (destination / "truth-manifest.json").write_text(json.dumps(
            {"suite": suite, "generation_source_snapshot": snapshot, "cases": cases}), encoding="utf-8")


class FakeFidelity:
    """benchmark_fidelity stand-in following the spec API."""

    def __init__(self, fail_case=None):
        self.evaluated, self.tables, self.fail_case = [], [], fail_case

    def evaluate_raster(self, truth_svg, output_svg, *, width, case, raster, scratch=None):
        if case["id"] == self.fail_case:
            raise ValueError("metric exploded")
        root = ET.parse(output_svg).getroot()
        drawables = [node for node in root.iter() if node.tag.rsplit("}", 1)[-1] in {"circle", "rect", "path"}]
        self.evaluated.append({"truth": Path(truth_svg).name, "output": Path(output_svg).name, "width": width,
                               "case": case["id"], "raster": raster["path"], "scratch": Path(scratch).is_dir(),
                               "view_box": root.get("viewBox"), "drawables": len(drawables)})
        return {"schema": "designer-fidelity/v1", "status": "measured", "case": "spoofed",
                "output_drawables": len(drawables)}

    def summarize(self, rows):
        return {"rows": len(rows), "measured": sum(row.get("status") == "measured" for row in rows),
                "inputs": sorted(row["input"] for row in rows)}

    def format_table(self, summary, baseline=None):
        self.tables.append((summary, baseline))
        lines = ["| metric | all |", "|---|---|", f"| rows | {summary['rows']} |",
                 f"| measured | {summary['measured']} |"]
        if baseline is not None:
            lines.append(f"| baseline rows | {baseline['rows']} |")
        return "\n".join(lines)


def _items(work, stems, args=()):
    source = Path(work) / "src"
    source.mkdir(parents=True, exist_ok=True)
    product, environment = harness.product_hashes(), harness.conversion_environment()
    items = []
    for index, stem in enumerate(stems):
        png = _png(source / f"{stem}.png", color=(index * 40, 90, 140))
        items.append({"suite": "standard", "case": {"id": stem.split("_")[0]}, "stem": stem, "png": png,
                      "key": harness.cache_key(product, list(args), png.read_bytes(), environment)})
    return items


class CacheKeyTests(unittest.TestCase):
    def test_key_tracks_product_modules_environment_arguments_and_input_only(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            (repo / "alpha.py").write_text("A = 1\n", encoding="utf-8")
            (repo / "beta.py").write_text("B = 2\n", encoding="utf-8")
            (repo / "README.md").write_text("doc\n", encoding="utf-8")
            (repo / "tests").mkdir()
            (repo / "tests" / "test_alpha.py").write_text("T = 1\n", encoding="utf-8")
            png = b"\x89PNG\r\n\x1a\n-fake-bytes"
            environment = {"python": "3.12", "packages": {"numpy": "2.3.5", "vtracer": "0.6.15"}}

            def key(args=("--geometry=normal",), payload=png, env=environment):
                return harness.cache_key(harness.product_hashes(repo), list(args), payload, env)

            base = key()
            self.assertEqual(base, key())
            self.assertEqual([name for name, _ in harness.product_hashes(repo)], ["alpha.py", "beta.py"])
            (repo / "README.md").write_text("changed doc\n", encoding="utf-8")
            (repo / "tests" / "test_alpha.py").write_text("T = 2\n", encoding="utf-8")
            self.assertEqual(base, key(), "non-product files must not invalidate conversions")
            self.assertNotEqual(base, key(args=()))
            self.assertNotEqual(base, key(args=("--geometry=off",)))
            self.assertNotEqual(base, key(payload=png + b"!"))
            self.assertNotEqual(base, key(env={**environment, "python": "3.13"}))
            self.assertNotEqual(base, key(env={**environment, "packages": {"numpy": "2.4.0", "vtracer": "0.6.15"}}))
            (repo / "beta.py").write_text("B = 3\n", encoding="utf-8")
            self.assertNotEqual(base, key())
            (repo / "beta.py").write_text("B = 2\n", encoding="utf-8")
            self.assertEqual(base, key(), "restoring the product restores the key")
            (repo / "gamma.py").write_text("", encoding="utf-8")
            self.assertNotEqual(base, key(), "a new product module invalidates conversions")
            self.assertEqual(len(base), 64)

    def test_environment_lists_the_declared_dependencies(self):
        import numpy
        import PIL
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            (repo / "requirements.txt").write_text(
                "numpy>=1.26,<3\n# comment\n-r other.txt\n\nno-such-package-for-bench==1.0\n", encoding="utf-8")
            (repo / "requirements-preview.txt").write_text("Pillow ; python_version >= '3'\n", encoding="utf-8")
            python = "{}.{}".format(*sys.version_info[:2])
            self.assertEqual(harness.conversion_environment(repo),
                             {"python": python, "packages": {"no-such-package-for-bench": None,
                                                             "numpy": numpy.__version__, "pillow": PIL.__version__}})
            self.assertEqual(harness.conversion_environment(repo / "missing"), {"python": python, "packages": {}})

    def test_default_label_separates_arguments_partial_selections_and_no_convert(self):
        code = "0123456789abcdef" * 4
        self.assertEqual(harness.default_label(code), "0123456789ab")
        self.assertEqual(harness.default_label(code, suites=list(reversed(harness.SUITES))), "0123456789ab")
        labelled = harness.default_label(code, ["--geometry=normal"])
        self.assertRegex(labelled, r"^0123456789ab-[0-9a-f]{6}$")
        self.assertNotEqual(labelled, harness.default_label(code, ["--geometry=off"]))
        partial = harness.default_label(code, suites=["standard"])
        self.assertRegex(partial, r"^0123456789ab-s[0-9a-f]{6}$")
        self.assertNotEqual(partial, harness.default_label(code, suites=["standard"], only=["01"]))
        self.assertEqual(harness.default_label(code, only=["01", "01"]), harness.default_label(code, only=["01"]))
        self.assertEqual(harness.default_label(code, no_convert=True), "0123456789ab-nc")
        for label in (labelled, partial):
            self.assertIsNone(harness._label_problem(label))


class ConversionTests(unittest.TestCase):
    def test_parallel_keeps_task_order_starts_heaviest_first_and_isolates_errors(self):
        calls = []
        results = harness._parallel(lambda task: calls.append(task) or task * 10, [1, 3, 2], 1, False,
                                    cost=lambda task: task)
        self.assertEqual((results, calls), ([10, 30, 20], [3, 2, 1]))

        def work(task):
            if task == 2:
                raise RuntimeError("boom")
            return task
        for jobs in (1, 3):
            results = harness._parallel(work, [1, 2, 3], jobs, False)
            self.assertEqual((results[0], results[2]), (1, 3))
            self.assertIn("boom", results[1]["error"])

    def test_parallel_jobs_are_isolated_and_publish_into_the_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "w"
            items = _items(work, ["a_128px", "b_128px", "c_128px"], ["--geometry=normal"])
            fake = FakeConverter(barrier=threading.Barrier(3, timeout=20))
            outcomes = harness.convert_missing(items, work=work, converter_args=["--geometry=normal"], jobs=3,
                                               runner=fake, log_dir=work / "runs" / "r" / "failures", code="c" * 64,
                                               environment={"python": "3.12", "packages": {}})
            self.assertEqual([outcomes[item["key"]]["status"] for item in items], ["converted"] * 3)
            self.assertEqual(len(fake.calls), 3)
            tmp_root = (work / "tmp").resolve()
            for call in fake.calls:
                command, data_dir = call["command"], Path(call["data_dir"])
                self.assertEqual(command[:4], [sys.executable, "-X", "utf8", str(harness.REPO / "vector_cleanroom.py")])
                self.assertEqual(command[-1], "--geometry=normal")
                self.assertEqual(len(call["inputs"]), 1)
                self.assertEqual(call["timeout"], 600)
                self.assertEqual(data_dir.parent, tmp_root)
                self.assertEqual(Path(command[command.index("--input") + 1]).parent, data_dir)
                self.assertEqual(Path(command[command.index("--output") + 1]).parent, data_dir)
            self.assertEqual(len({call["data_dir"] for call in fake.calls}), 3)
            for item in items:
                entry = work / "cache" / item["key"][:24]
                result = entry / f"result_{item['stem']}"
                self.assertEqual(harness.cached_result(entry), result)
                self.assertTrue((result / f"{item['stem']}_vector.svg").is_file())
                self.assertEqual(sorted(path.name for path in entry.iterdir()),
                                 ["cache-key.json", "convert.log", result.name])
                record = json.loads((entry / "cache-key.json").read_text(encoding="utf-8"))
                self.assertEqual((record["key"], record["input"], record["environment"]),
                                 (item["key"], item["png"].name, {"python": "3.12", "packages": {}}))
            self.assertEqual(list((work / "tmp").iterdir()), [], "job folders must be removed")
            self.assertFalse((work / "runs").exists(), "no failure log for successes")
            again = FakeConverter()
            outcomes = harness.convert_missing(items, work=work, converter_args=["--geometry=normal"], jobs=3,
                                               runner=again)
            self.assertEqual({outcome["status"] for outcome in outcomes.values()}, {"cached"})
            self.assertEqual(again.calls, [])

    def test_failures_are_recorded_isolated_and_retried(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "w"
            stems = ["ok_128px", "exit_128px", "slow_128px", "empty_128px", "crash_128px"]
            items = _items(work, stems)
            fake = FakeConverter(fail={"exit_128px": "exit", "slow_128px": "timeout",
                                       "empty_128px": "empty", "crash_128px": "crash"})
            log_dir = work / "runs" / "r" / "failures"
            outcomes = harness.convert_missing(items, work=work, jobs=2, runner=fake, log_dir=log_dir)
            by_stem = {item["stem"]: outcomes[item["key"]] for item in items}
            self.assertEqual(by_stem["ok_128px"]["status"], "converted")
            self.assertEqual(by_stem["exit_128px"]["reason"], "exit code 1: Traceback: boom")
            self.assertEqual(by_stem["slow_128px"]["reason"], "timeout after 600 s")
            self.assertEqual(by_stem["empty_128px"]["reason"], "no complete result folder")
            self.assertIn("OSError", by_stem["crash_128px"]["reason"])
            for item in items[1:]:
                self.assertEqual(by_stem[item["stem"]]["status"], "failed")
                self.assertIsNone(harness.cached_result(work / "cache" / item["key"][:24]))
                self.assertEqual(by_stem[item["stem"]]["log_file"], f"failures/{item['stem']}.convert.log")
                self.assertTrue((log_dir / f"{item['stem']}.convert.log").is_file())
            self.assertIn("boom", (log_dir / "exit_128px.convert.log").read_text(encoding="utf-8"))
            self.assertIn("slow", (log_dir / "slow_128px.convert.log").read_text(encoding="utf-8"))
            self.assertIsNotNone(harness.cached_result(work / "cache" / items[0]["key"][:24]))
            self.assertEqual(list((work / "tmp").iterdir()), [])
            retry = FakeConverter()
            harness.convert_missing(items, work=work, jobs=2, runner=retry)
            self.assertEqual(sorted(call["inputs"][0] for call in retry.calls), sorted(f"{s}.png" for s in stems[1:]))

    def test_incomplete_cached_result_is_replaced_once(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "w"
            items = _items(work, ["a_128px"])
            entry = work / "cache" / items[0]["key"][:24]
            broken = entry / "result_a_128px"
            broken.mkdir(parents=True)
            (broken / "a_128px_vector.svg").write_text(TINY_SVG, encoding="utf-8")  # report.json was lost
            stale = entry / harness.EXPORT_DIR
            stale.mkdir()
            (stale / "working.svg").write_text(TINY_SVG, encoding="utf-8")
            fake = FakeConverter()
            outcome = harness.convert_missing(items, work=work, runner=fake)[items[0]["key"]]
            self.assertEqual((outcome["status"], len(fake.calls)), ("converted", 1))
            self.assertEqual(harness.cached_result(entry), broken)
            self.assertTrue((broken / "report.json").is_file())
            self.assertEqual(sorted(path.name for path in entry.iterdir()),
                             ["cache-key.json", "convert.log", "result_a_128px"],
                             "the incomplete result and its export are gone")
            again = FakeConverter()
            self.assertEqual(harness.convert_missing(items, work=work, runner=again)[items[0]["key"]]["status"],
                             "cached")
            self.assertEqual(again.calls, [])

    def test_interrupt_starts_no_new_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "w"
            items = _items(work, [f"s{index}_128px" for index in range(8)])
            release, calls, lock = threading.Event(), [], threading.Lock()

            def blocking(command, **kwargs):
                with lock:
                    calls.append(command)
                release.wait(10)
                return FakeConverter()(command, **kwargs)

            def interrupt():
                signal.raise_signal(signal.SIGINT)
                time.sleep(0.3)
                release.set()

            previous = signal.signal(signal.SIGINT, signal.default_int_handler)
            self.addCleanup(signal.signal, signal.SIGINT, previous)
            timer = threading.Timer(0.3, interrupt)
            started = time.perf_counter()
            timer.start()
            with self.assertRaises(KeyboardInterrupt):
                harness.convert_missing(items, work=work, jobs=2, runner=blocking)
            timer.join()
            self.assertEqual(len(calls), 2, "only the conversions already running were started")
            self.assertLess(time.perf_counter() - started, 5)
            self.assertEqual(list((work / "tmp").iterdir()), [], "stopped jobs remove their folders")

    def test_run_converter_captures_output_and_stops_the_process_tree_on_timeout(self):
        done = harness.run_converter([sys.executable, "-c",
                                      "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"],
                                     timeout=60)
        self.assertEqual((done.returncode, done.stdout.strip(), done.stderr.strip()), (3, "out", "err"))
        script = ("import subprocess, sys, time\n"
                  "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                  "print(child.pid, flush=True)\n"
                  "time.sleep(60)\n")
        started = time.perf_counter()
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            harness.run_converter([sys.executable, "-c", script], timeout=3)
        self.assertLess(time.perf_counter() - started, 30)
        grandchild = int(caught.exception.stdout.split()[0])
        deadline = time.monotonic() + 10
        while _alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_alive(grandchild), "processes the converter started are stopped too")


class WorkerProcessTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.modules = self.folder / "modules"
        self.modules.mkdir()
        (self.modules / "benchmark_fidelity.py").write_text(STANDIN_FIDELITY, encoding="utf-8")
        (self.modules / "bench_crash_worker.py").write_text(CRASH_WORKER, encoding="utf-8")
        # Spawned workers receive this sys.path, so they import the stand-ins.
        sys.path.insert(0, str(self.modules))
        self.addCleanup(sys.path.remove, str(self.modules))
        self.addCleanup(sys.modules.pop, "bench_crash_worker", None)

    def test_a_dead_worker_fails_only_its_own_task(self):
        import bench_crash_worker
        results = harness._parallel(bench_crash_worker.crash_first, list(range(5)), 2, True)
        self.assertIn("worker process died", results[0]["error"])
        self.assertEqual(results[1:], [{"ok": task} for task in range(1, 5)])

    def test_interrupt_stops_the_worker_processes(self):
        import bench_crash_worker
        pids = self.folder / "pids"
        pids.mkdir()
        tasks = [{"folder": str(pids), "index": index, "seconds": 60} for index in range(6)]

        def interrupt_once_two_tasks_run():
            deadline = time.monotonic() + 60
            while len(list(pids.glob("*.pid"))) < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            signal.raise_signal(signal.SIGINT)

        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        interrupter = threading.Thread(target=interrupt_once_two_tasks_run)
        started = time.perf_counter()
        interrupter.start()
        with self.assertRaises(KeyboardInterrupt):
            harness._parallel(bench_crash_worker.sleep_and_report, tasks, 2, True)
        interrupter.join()
        self.assertLess(time.perf_counter() - started, 50, "the interrupt surfaced without waiting for the tasks")
        workers = {int(path.read_text()) for path in pids.glob("*.pid")}
        self.assertEqual((len(list(pids.glob("*.pid"))), len(workers)), (2, 2), "no queued task started")
        deadline = time.monotonic() + 10
        while any(map(_alive, workers)) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual([pid for pid in workers if _alive(pid)], [],
                         "workers still running interrupted tasks are stopped, so the interpreter can exit")

    def test_export_and_evaluation_run_in_worker_processes(self):
        spec = importlib.util.spec_from_file_location("standin_fidelity", self.modules / "benchmark_fidelity.py")
        standin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(standin)
        work = self.folder / "work"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = harness.main(["--work", str(work), "--suites", "standard", "--jobs", "2", "--label", "pool"],
                                generator=FakeGenerator(self.folder), fidelity=standin, runner=FakeConverter(),
                                processes=True)
        self.assertEqual(code, 0)
        rows = json.loads((work / "runs" / "pool" / "rows.json").read_text(encoding="utf-8"))
        self.assertEqual([(row["input"], row["output_name"], row["scratch_ready"]) for row in rows],
                         [("x01_dot_32px", "working.svg", True), ("x02_box_32px", "working.svg", True)])
        self.assertNotIn(os.getpid(), {row["worker_pid"] for row in rows}, "evaluated in worker processes")
        for row in rows:
            self.assertTrue((work / "cache" / row["cache_key"][:24] / "handoff_all_review" / "working.svg").is_file())


class ExportTests(unittest.TestCase):
    def test_export_writes_all_review_working_svg_next_to_the_result(self):
        with tempfile.TemporaryDirectory() as folder:
            from designer_handoff import build_handoff_manifest
            entry = Path(folder) / "cache" / ("ab" * 12)
            result = _fake_result(entry / "result_tiny", "tiny")
            units = [item["id"] for item in build_handoff_manifest(result / "tiny_vector.svg")["objects"]]
            self.assertEqual(len(units), 2)
            working, exported = harness.ensure_export(entry)
            self.assertTrue(exported)
            self.assertEqual(working, entry / "handoff_all_review" / "working.svg")
            root = ET.parse(working).getroot()
            self.assertEqual(root.get("data-handoff-status"), "complete-candidate-for-editing-not-final")
            actions = {node.get("id"): node.get("data-handoff-action")
                       for node in root.iter() if node.get("data-handoff-action")}
            self.assertEqual(actions, dict.fromkeys(units, "review"))
            tags = [node.tag.rsplit("}", 1)[-1] for node in root.iter()]
            self.assertEqual((tags.count("circle"), tags.count("rect"), tags.count("image")), (1, 1, 1))
            reference = next(node for node in root.iter() if node.get("data-handoff-role") == "raster-reference")
            self.assertIn("display:none", reference.get("style", ""))
            handoff = json.loads((working.parent / "handoff.json").read_text(encoding="utf-8"))
            self.assertEqual(handoff["reference_kind"], "original")
            self.assertEqual(handoff["decisions"], dict.fromkeys(units, "review"))
            stamp = working.stat().st_mtime_ns
            self.assertEqual(harness.ensure_export(entry), (working, False))
            self.assertEqual(working.stat().st_mtime_ns, stamp)
            self.assertEqual([path.name for path in entry.iterdir() if path.name.startswith(".")], [])

            processed = Path(folder) / "cache" / ("cd" * 12)
            _fake_result(processed / "result_tiny", "tiny", source="source_reference.png")
            working, _ = harness.ensure_export(processed)
            handoff = json.loads((working.parent / "handoff.json").read_text(encoding="utf-8"))
            self.assertEqual(handoff["reference_kind"], "processed_reference")

    def test_stale_export_is_redone_when_the_result_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            entry = Path(folder) / "cache" / ("ef" * 12)
            result = _fake_result(entry / "result_tiny", "tiny")
            self.assertTrue(harness.ensure_export(entry)[1])
            (result / "tiny_vector.svg").write_text(TINY_SVG.replace('r="7"', 'r="5"'), encoding="utf-8")
            working, exported = harness.ensure_export(entry)
            self.assertTrue(exported, "a replaced result gets a new export")
            text = working.read_text(encoding="utf-8")
            self.assertTrue('r="5"' in text and 'r="7"' not in text)
            self.assertEqual(harness.ensure_export(entry), (working, False))
            self.assertEqual([path.name for path in entry.iterdir() if path.name.startswith(".")], [])

    def test_missing_result_is_an_export_error_not_a_crash(self):
        with tempfile.TemporaryDirectory() as folder:
            outcome = harness._export_task(str(Path(folder) / "cache" / "empty"))
            self.assertIn("FileNotFoundError", outcome["error"])


class SearchLimitTests(unittest.TestCase):
    """Which limit stopped a converter search, and whether machine load could have moved it."""

    def hits(self, report):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "report.json").write_text(json.dumps(report), encoding="utf-8")
            return harness.search_limit_hits(folder)

    def test_recorded_stop_reason_decides_the_curve_refit_marker(self):
        cases = (("search_space_exhausted", 16, 0, {}, {}),
                 ("probe_cap", 24, 2, {}, {"curve_refit_probe_cap": 1}),
                 ("wall_clock_budget", 18, 2, {"curve_refit_wall_clock": 1}, {}),
                 # The search loop raised: no limit stopped it, and no block count was recorded.
                 ("error", 3, None, {}, {}),
                 # A reason this harness does not know may be a clock: it stays a load warning.
                 ("wall_clock_safety_stop", 5, 2, {"curve_refit_stop:wall_clock_safety_stop": 1}, {}))
        for reason, probes, remaining, load, deterministic in cases:
            with self.subTest(reason=reason):
                report = _refit_report(_curve_search(probes=probes, remaining=remaining, stop_reason=reason))
                self.assertEqual(self.hits(report), {"search_limits": load, "deterministic_limits": deterministic})

    def test_a_failure_after_the_search_loop_keeps_the_marker_of_its_stop(self):
        """The converter writes "error" only when the loop raised; a failed final revalidation keeps the loop's reason."""
        for reason, probes, load, deterministic in (("probe_cap", 24, {}, {"curve_refit_probe_cap": 1}),
                                                    ("wall_clock_budget", 9, {"curve_refit_wall_clock": 1}, {})):
            with self.subTest(reason=reason):
                search = _curve_search(probes=probes, remaining=2, stop_reason=reason)
                search.update(status="unavailable_fail_closed", error="RuntimeError('renderer failed')")
                self.assertEqual(self.hits(_refit_report(search)),
                                 {"search_limits": load, "deterministic_limits": deterministic})

    def test_older_reports_without_stop_reason_are_derived_from_the_loop_state(self):
        cases = ((16, 0, "search_space_exhausted", {}, {}),
                 (24, 2, "probe_cap", {}, {"curve_refit_probe_cap": 1}),
                 (18, 2, "wall_clock_budget", {"curve_refit_wall_clock": 1}, {}))
        for probes, remaining, reason, load, deterministic in cases:
            with self.subTest(reason=reason):
                search = _curve_search(probes=probes, remaining=remaining)
                self.assertNotIn("stop_reason", search)
                self.assertEqual(harness.curve_refit_stop_reason(search), reason)
                self.assertEqual(self.hits(_refit_report(search)),
                                 {"search_limits": load, "deterministic_limits": deterministic})
        self.assertIsNone(harness.curve_refit_stop_reason({"policy": harness.CURVE_REFIT_SEARCH_POLICY}))

    def test_a_mirrored_search_is_counted_once_and_a_different_search_again(self):
        report = _refit_report(_curve_search(probes=24, remaining=2, stop_reason="probe_cap"))
        stage = report["editability_enhancements"]["stages"]["curve_refit"]
        self.assertEqual(stage["proposal"]["transaction_subset_fallback"], stage["subset_fallback"])
        self.assertEqual(self.hits(report)["deterministic_limits"], {"curve_refit_probe_cap": 1})
        report["another_stage"] = _curve_search(probes=24, remaining=1, stop_reason="probe_cap", seconds=3.25)
        self.assertEqual(self.hits(report)["deterministic_limits"], {"curve_refit_probe_cap": 2})

    def test_any_record_stopped_by_a_wall_clock_is_load_dependent(self):
        stopped = {"schema": "some-later-stage/v1", "status": "unchanged", "stop_reason": "wall_clock_budget"}
        skipped = [{"id": f"shape-{index}", "status": "skipped", "reason": "wall_clock_budget"} for index in range(2)]
        cases = (("a stop record and its copy",
                  {"stage": stopped, "stage_copy": copy.deepcopy(stopped), "other": {"stop_reason": "probe_cap"}},
                  {"wall_clock_budget": 1}),
                 ("two skipped candidates and their copies",
                  {"stage": {"skipped": skipped}, "proposal": {"skipped": copy.deepcopy(skipped)}},
                  {"wall_clock_budget": 2}),
                 ("a clock reason this harness does not know",
                  {"stage": {"status": "unchanged", "stop_reason": "wall_clock_safety_stop"}},
                  {"wall_clock_safety_stop": 1}))
        for name, report, load in cases:
            with self.subTest(name):
                self.assertEqual(self.hits(report), {"search_limits": load, "deterministic_limits": {}})

    def test_fixed_work_cap_strings_are_reported_but_not_as_load(self):
        for marker in ("native_straight_cap_search_budget_exhausted", "candidate_budget_exhausted",
                       "candidate_or_total_anchor_budget_exhausted", "budget_exhausted"):
            with self.subTest(marker=marker):
                self.assertIn(marker, harness.DETERMINISTIC_LIMITS)
                # Counted per distinct record, like a search: two decisions, one of them also kept as a copy.
                decisions = [{"id": "a", "reason": marker}, {"id": "b", "reason": marker}]
                report = {"decisions": decisions, "proposal": {"decisions": copy.deepcopy(decisions[:1])}}
                self.assertEqual(self.hits(report), {"search_limits": {}, "deterministic_limits": {marker: 2}})

    def test_clock_and_unknown_budget_strings_stay_load_dependent(self):
        for marker in ("scene_span_search_budget_exhausted", "candidate_or_time_budget_exhausted",
                       "native_topology_audit_budget_exhausted", "per_path_time_budget_exhausted",
                       "a_future_search_budget_exhausted"):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, harness.DETERMINISTIC_LIMITS)
                self.assertEqual(self.hits({"step": {"reason": marker}}),
                                 {"search_limits": {marker: 1}, "deterministic_limits": {}})

    def test_clock_markers_are_read_in_the_shapes_the_converter_writes(self):
        cases = (  # source_topology_audit: an item of the audit's reasons list
                 ({"topology": {"status": "unavailable", "manual_review": False,
                                "reasons": ["native_topology_audit_budget_exhausted"]}},
                  "native_topology_audit_budget_exhausted"),
                 # source_repair_stage keeps the amendment's ValueError as "<Name>: <message>"
                 ({"attempts": [{"status": "rejected", "contact_refinements": [
                     {"status": "not_applied", "reason": "ValueError: source_contacts_budget_exhausted"}]}]},
                  "source_contacts_budget_exhausted"))
        for report, marker in cases:
            with self.subTest(marker=marker):
                self.assertIn(marker, harness.LOAD_DEPENDENT_LIMITS)
                self.assertEqual(self.hits(report), {"search_limits": {marker: 1}, "deterministic_limits": {}})
        self.assertEqual(self.hits({"reasons": ["source_component_split"], "error": "RuntimeError('renderer failed')"}),
                         {"search_limits": {}, "deterministic_limits": {}})

    def test_markers_are_classified_in_exactly_one_table(self):
        """Every budget marker a product module writes has a table entry; a new one must be classified."""
        self.assertFalse(set(harness.DETERMINISTIC_LIMITS) & set(harness.LOAD_DEPENDENT_LIMITS))
        written = {}
        for path in sorted(harness.REPO.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                        and node.value.endswith("budget_exhausted"):
                    written.setdefault(node.value, path.name)
        self.assertIn("native_topology_audit_budget_exhausted", written)
        unclassified = {marker: module for marker, module in written.items()
                        if marker not in harness.DETERMINISTIC_LIMITS and marker not in harness.LOAD_DEPENDENT_LIMITS}
        self.assertEqual(unclassified, {})

    def test_the_load_note_names_only_load_dependent_rows(self):
        def row(name, load, deterministic=None):
            record = {"suite": "s", "input": name, "status": "measured", "scored_output": "working_svg",
                      "search_limits": load}
            if deterministic is not None:
                record["deterministic_limits"] = deterministic
            return record
        rows = [row("capped", {}, {"curve_refit_probe_cap": 1}),
                row("clocked", {"curve_refit_wall_clock": 1}, {}),
                row("older_harness", {"candidate_budget_exhausted": 1})]
        self.assertEqual(harness.search_limit_note(rows),
                         ["note: 1 of 3 measured rasters hit a converter search limit (curve_refit_wall_clock 1); "
                          "their output can change with machine load: s/clocked"])
        self.assertEqual(harness.search_limit_note(rows[:1] + rows[2:]), [])

    def test_the_work_cap_line_names_the_rows_a_fixed_cap_stopped(self):
        rows = [{"suite": "s", "input": "capped", "status": "measured", "scored_output": "working_svg",
                 "search_limits": {}, "deterministic_limits": {"curve_refit_probe_cap": 1,
                                                               "candidate_budget_exhausted": 2}},
                {"suite": "s", "input": "clocked", "status": "measured", "scored_output": "working_svg",
                 "search_limits": {"curve_refit_wall_clock": 1}, "deterministic_limits": {}},
                {"suite": "s", "input": "older_harness", "status": "measured", "scored_output": "working_svg",
                 "search_limits": {"candidate_budget_exhausted": 1}},
                {"suite": "s", "input": "scored_empty", "status": "measured", "scored_output": "empty_output",
                 "search_limits": {}, "deterministic_limits": {"curve_refit_probe_cap": 1}}]
        self.assertEqual(harness.work_cap_note(rows),
                         ["info: 1 of 3 measured rasters stopped at a fixed work cap, not a clock "
                          "(candidate_budget_exhausted 1, curve_refit_probe_cap 1): s/capped"])
        self.assertEqual(harness.work_cap_note(rows[1:]), [])


class FidelityContractTests(unittest.TestCase):
    def test_real_summarize_counts_harness_placeholders_as_not_measured(self):
        try:
            import benchmark_fidelity as fidelity
        except Exception as exc:  # component B missing or mid-edit
            self.skipTest(f"benchmark_fidelity unavailable: {exc}")
        identity = {"suite": "standard", "case": "x01", "width": 32, "variant": "clean", "input": "x01_32px"}
        rows = [harness._placeholder(identity, "not_in_cache", "not cached"),
                {**identity, "input": "x02_32px", "schema": harness.ROW_SCHEMA, "status": "measured",
                 "objects": [], "tasks": []}]
        summary = fidelity.summarize(rows)
        self.assertEqual((summary["all"]["rasters"], summary["all"]["not_measured"]), (2, 1))
        self.assertIn("rasters not measured", fidelity.format_table(summary))


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.work = self.folder / "work"
        self.generator, self.fidelity = FakeGenerator(self.folder), FakeFidelity()

    def main(self, *argv, runner=None, fidelity=None, suites="standard"):
        stdout, stderr = io.StringIO(), io.StringIO()
        hooks = {"generator": self.generator, "fidelity": fidelity or self.fidelity}
        if runner is not None:
            hooks["runner"] = runner
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = harness.main(["--work", str(self.work), "--suites", suites, *argv], **hooks)
        return code, stdout.getvalue(), stderr.getvalue()

    def read(self, label, name):
        return json.loads((self.work / "runs" / label / name).read_text(encoding="utf-8"))

    def prepare_cache(self, stem):
        png = self.work / "bench" / "standard" / "inputs" / f"{stem}.png"
        key = harness.cache_key(harness.product_hashes(), [], png.read_bytes(), harness.conversion_environment())
        _fake_result(self.work / "cache" / key[:24] / f"result_{stem}", stem)
        return key

    def test_no_convert_rows_cover_every_selected_raster_and_generation_is_reused(self):
        code, stdout, _ = self.main("--no-convert", "--jobs", "2", "--label", "first")
        self.assertEqual(code, 0)
        rows = self.read("first", "rows.json")
        self.assertEqual([(row["input"], row["status"], row["conversion"], row["scored_output"]) for row in rows],
                         [("x01_dot_32px", "not_in_cache", "not_in_cache", None),
                          ("x02_box_32px", "not_in_cache", "not_in_cache", None)])
        self.assertIn("WARNING: 2 of 2 selected rasters have no measured converter output", stdout)
        self.assertIn("not in the conversion cache (--no-convert) 2: not measured", stdout)
        summary = self.read("first", "summary.json")
        self.assertEqual((summary["rows"], summary["measured"]), (2, 0), "placeholders reach summarize")
        self.assertEqual((summary["harness"]["rasters_selected"], summary["harness"]["rasters_not_measured"]), (2, 2))
        sidecar = json.loads((self.work / "bench" / "standard" / "generator-source.json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["generator_sha256"], _sha(self.generator.__file__))

        key = self.prepare_cache("x01_dot_32px")
        code, stdout, _ = self.main("--no-convert", "--jobs", "2", "--label", "second")
        self.assertEqual(code, 0)
        self.assertEqual(self.generator.calls, ["standard"], "unchanged generator must not regenerate")
        rows = self.read("second", "rows.json")
        bench = self.work / "bench" / "standard"
        fields = ("suite", "case", "width", "variant", "input", "cache_key", "input_sha256", "truth_sha256",
                  "conversion", "scored_output", "status")
        self.assertEqual({name: rows[0][name] for name in fields},
                         {"suite": "standard", "case": "x01_dot", "width": 32, "variant": "clean",
                          "input": "x01_dot_32px", "cache_key": key,
                          "input_sha256": _sha(bench / "inputs" / "x01_dot_32px.png"),
                          "truth_sha256": _sha(bench / "groundtruth" / "x01_dot.svg"),
                          "conversion": "cached", "scored_output": "working_svg", "status": "measured"})
        self.assertEqual(rows[0]["output_drawables"], 2)
        self.assertEqual((rows[1]["input"], rows[1]["status"]), ("x02_box_32px", "not_in_cache"))
        self.assertEqual(self.fidelity.evaluated[-1], {"truth": "x01_dot.svg", "output": "working.svg", "width": 32,
                                                       "case": "x01_dot", "raster": "inputs/x01_dot_32px.png",
                                                       "scratch": True, "view_box": "0 0 32 32", "drawables": 2})
        self.assertTrue((self.work / "cache" / key[:24] / "handoff_all_review" / "working.svg").is_file())
        summary = self.read("second", "summary.json")
        self.assertEqual((summary["rows"], summary["measured"]), (2, 1))
        self.assertEqual([item["input"] for item in summary["harness"]["missing_from_cache"]], ["x02_box_32px"])
        markdown = (self.work / "runs" / "second" / "summary.md").read_text(encoding="utf-8")
        self.assertIn("WARNING: 1 of 2 selected rasters", markdown.splitlines()[0])
        self.assertIn("| rows | 2 |", markdown)
        self.assertIn("standard/x02_box_32px", markdown)
        timing = self.read("second", "timing.json")
        self.assertEqual((timing["conversions_run"], timing["conversion_cache_hits"], timing["missing_from_cache"],
                          timing["exports_run"], timing["rasters_measured"], timing["rasters_not_measured"]),
                         (0, 1, 1, 1, 1, 1))
        self.assertTrue(set(timing["seconds"]) >= {"generate", "convert", "export", "evaluate", "report", "total"})
        self.assertIn("| rows | 2 |", stdout)
        self.assertIn("timing: generate", stdout)
        self.assertEqual(list((self.work / "tmp").iterdir()), [], "evaluation scratch must be removed")

        Path(self.generator.__file__).write_text("# v2\n", encoding="utf-8")
        code, _, _ = self.main("--no-convert", "--label", "third", "--only", "x01")
        self.assertEqual(code, 0)
        self.assertEqual(self.generator.calls, ["standard", "standard"], "changed generator must regenerate")
        timing = self.read("third", "timing.json")
        self.assertEqual((timing["rasters"], timing["exports_run"], timing["rasters_measured"]), (1, 0, 1))
        self.assertEqual(timing["suites_regenerated"], ["standard"])

    def test_failed_conversion_is_scored_as_an_empty_output(self):
        fake = FakeConverter(fail={"x02_box_32px": "exit"})
        code, stdout, _ = self.main("--jobs", "2", "--label", "conv", runner=fake)
        self.assertEqual(code, 0, "a conversion failure is a reported result, not a harness failure")
        self.assertEqual(len(fake.calls), 2)
        rows = self.read("conv", "rows.json")
        self.assertEqual([(row["input"], row["status"], row["conversion"], row["scored_output"]) for row in rows],
                         [("x01_dot_32px", "measured", "converted", "working_svg"),
                          ("x02_box_32px", "measured", "failed", "empty_output")])
        self.assertEqual(rows[1]["output_drawables"], 0)
        self.assertEqual(rows[1]["harness_error"], "conversion failed: exit code 1: Traceback: boom")
        empty = next(entry for entry in self.fidelity.evaluated if entry["case"] == "x02_box")
        self.assertEqual((empty["truth"], empty["view_box"], empty["drawables"]), ("x02_box.svg", "0 0 32 32", 0))
        info = self.read("conv", "summary.json")["harness"]
        self.assertEqual([(item["input"], item["reason"], item["log"]) for item in info["conversion_failures"]],
                         [("x02_box_32px", "exit code 1: Traceback: boom", "failures/x02_box_32px.convert.log")])
        self.assertEqual((info["rasters_measured"], info["rasters_scored_as_empty"], info["exit_code"]), (1, 1, 0))
        self.assertTrue((self.work / "runs" / "conv" / "failures" / "x02_box_32px.convert.log").is_file())
        self.assertIn("WARNING: 1 of 2 selected rasters have no measured converter output", stdout)
        self.assertIn("- conversion failed 1: scored as empty outputs (every object missing)", stdout)
        self.assertIn("Conversion failures, scored as empty outputs (1):", stdout)
        timing = self.read("conv", "timing.json")
        self.assertEqual((timing["conversions_run"], timing["conversions_failed"], timing["rasters_scored_as_empty"]),
                         (2, 1, 1))
        self.assertEqual(list((self.work / "tmp").iterdir()), [], "the empty stand-in output is removed")

        code, _, _ = self.main("--strict", "--label", "strict", runner=FakeConverter(fail={"x02_box_32px": "exit"}))
        self.assertEqual(code, 3, "--strict: a raster without a measured converter output fails the run")
        code, _, _ = self.main("--strict", "--label", "strict-ok", runner=FakeConverter())
        self.assertEqual(code, 0)

    def test_search_limits_are_recorded_per_raster_and_named_in_the_report(self):
        expected = {"contour_span_search_budget_exhausted": 1, "curve_refit_wall_clock": 1,
                    "search_budget_exhausted": 1, "timed_out": 1}
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "report.json").write_text(json.dumps(LIMITED_REPORT), encoding="utf-8")
            self.assertEqual(harness.search_limit_hits(folder),
                             {"search_limits": expected, "deterministic_limits": {}})
            (Path(folder) / "report.json").write_text("{", encoding="utf-8")
            self.assertIsNone(harness.search_limit_hits(folder))
        code, stdout, _ = self.main("--label", "lim", runner=FakeConverter(fail={"x01_dot_32px": "limited"}))
        self.assertEqual(code, 0)
        rows = self.read("lim", "rows.json")
        self.assertEqual([row["search_limits"] for row in rows], [expected, {}])
        self.assertEqual([row["deterministic_limits"] for row in rows], [{}, {}])
        self.assertIn("note: 1 of 2 measured rasters hit a converter search limit", stdout)
        self.assertIn("standard/x01_dot_32px", stdout)
        code, stdout, _ = self.main("--label", "lim2", "--baseline", str(self.work / "runs" / "lim"),
                                    runner=FakeConverter())
        self.assertEqual(code, 0)
        self.assertIn("note: 1 paired rasters hit a converter search limit in at least one run", stdout)

    def test_load_notes_name_only_load_dependent_rows(self):
        code, stdout, _ = self.main("--label", "cap", runner=FakeConverter(reports={"x01_dot_32px": CAPPED_REPORT}))
        self.assertEqual(code, 0)
        rows = self.read("cap", "rows.json")
        self.assertEqual([(row["search_limits"], row["deterministic_limits"]) for row in rows],
                         [({}, {"curve_refit_probe_cap": 1, "native_straight_cap_search_budget_exhausted": 1}),
                          ({}, {})])
        self.assertNotIn("search limit", stdout, "a fixed work cap is not a load warning")
        line = ("info: 1 of 2 measured rasters stopped at a fixed work cap, not a clock (curve_refit_probe_cap 1, "
                "native_straight_cap_search_budget_exhausted 1): standard/x01_dot_32px")
        self.assertIn(line, stdout.splitlines())
        self.assertIn(line, (self.work / "runs" / "cap" / "summary.md").read_text(encoding="utf-8").splitlines())

        # rows.json of an older harness listed every marker under search_limits.
        old_rows = self.work / "runs" / "cap" / "rows.json"
        rows[0]["search_limits"] = {"native_straight_cap_search_budget_exhausted": 1}
        for row in rows:
            row.pop("deterministic_limits")
        old_rows.write_text(json.dumps(rows), encoding="utf-8")
        code, stdout, _ = self.main("--label", "again", "--baseline", str(self.work / "runs" / "cap"),
                                    runner=FakeConverter())
        self.assertEqual(code, 0)
        self.assertNotIn("search limit", stdout)

        # Cap or clock, not told apart; without output_svg_sha256 the row cannot be tied to a cached conversion.
        rows[1]["search_limits"] = {"curve_refit_subset_search_cut_short": 1}
        old_rows.write_text(json.dumps(rows), encoding="utf-8")
        code, stdout, _ = self.main("--label", "again2", "--baseline", str(self.work / "runs" / "cap"),
                                    runner=FakeConverter())
        self.assertEqual(code, 0)
        note = next(line for line in stdout.splitlines() if "search limit" in line)
        self.assertTrue(note.startswith("note: 1 paired rasters hit a converter search limit in at least one run"))
        self.assertTrue(note.endswith(": standard/x02_box_32px"), note)

    def test_an_older_baseline_marker_is_read_again_from_the_cached_report(self):
        """rows.json of an older harness wrote curve_refit_subset_search_cut_short for a probe cap and a clock alike.

        While the baseline's cache still holds the conversion a row measured,
        its report.json decides; otherwise the old marker stays a load note.
        """
        reports = {"x01_dot_32px": CAPPED_REPORT, "x02_box_32px": LIMITED_REPORT}  # probe cap; 45 s clock
        self.assertEqual(self.main("--label", "old", runner=FakeConverter(reports=reports))[0], 0)
        baseline, cache = self.work / "runs" / "old", self.work / "cache"
        rows = self.read("old", "rows.json")
        for row in rows:  # as an older harness wrote them, with the hash benchmark_fidelity records
            row["search_limits"] = {"curve_refit_subset_search_cut_short": 1}
            row.pop("deterministic_limits")
            row["output_svg_sha256"] = _sha(cache / row["cache_key"][:24] / "handoff_all_review" / "working.svg")
        self.work = self.folder / "later"  # this run's own conversions hit no limit

        def load_note(label, baseline_rows):
            (baseline / "rows.json").write_text(json.dumps(baseline_rows), encoding="utf-8")
            code, stdout, _ = self.main("--label", label, "--baseline", str(baseline), runner=FakeConverter())
            self.assertEqual(code, 0)
            self.assertEqual([row["search_limits"] for row in self.read(label, "rows.json")], [{}, {}])
            return [line for line in stdout.splitlines() if "search limit" in line]

        self.assertEqual(load_note("cached", rows),
                         ["note: 1 paired rasters hit a converter search limit in at least one run, so a difference "
                          "there can come from machine load rather than code: standard/x02_box_32px"])
        for name, measured in (("another-output", "0" * 64), ("no-hash", None)):
            with self.subTest(name):
                changed = copy.deepcopy(rows)
                changed[0].pop("output_svg_sha256")
                if measured is not None:
                    changed[0]["output_svg_sha256"] = measured
                note = load_note(name, changed)
                self.assertEqual(len(note), 1, note)
                self.assertTrue(note[0].endswith(": standard/x01_dot_32px, standard/x02_box_32px"), note)

    def test_unexportable_output_is_scored_as_an_empty_output(self):
        code, stdout, _ = self.main("--label", "exp", runner=FakeConverter(fail={"x01_dot_32px": "unexportable"}))
        self.assertEqual(code, 0)
        row = self.read("exp", "rows.json")[0]
        self.assertEqual((row["status"], row["conversion"], row["scored_output"], row["output_drawables"]),
                         ("measured", "converted", "empty_output", 0))
        self.assertTrue(row["harness_error"].startswith("handoff export failed: "))
        self.assertIn("- handoff export failed 1: scored as empty outputs", stdout)
        self.assertTrue((self.work / "runs" / "exp" / "failures" / "x01_dot_32px.export.log").is_file())

    def test_evaluation_error_sets_exit_one_and_keeps_a_row(self):
        broken = FakeFidelity(fail_case="x01_dot")
        code, stdout, _ = self.main("--label", "eval", "--converter-arg=--geometry=normal",
                                    runner=FakeConverter(), fidelity=broken)
        self.assertEqual(code, 1)
        summary = self.read("eval", "summary.json")
        errors = summary["harness"]["evaluation_errors"]
        self.assertEqual([item["input"] for item in errors], ["x01_dot_32px"])
        self.assertIn("metric exploded", errors[0]["reason"])
        row = self.read("eval", "rows.json")[0]
        self.assertEqual((row["status"], row["scored_output"]), ("evaluation_error", None))
        self.assertIn("metric exploded", row["harness_error"])
        self.assertEqual((summary["rows"], summary["measured"]), (2, 1))
        self.assertIn("evaluation raised 1: not measured", stdout)
        self.assertTrue((self.work / "runs" / "eval" / "failures" / "x01_dot_32px.evaluate.log").is_file())
        self.assertEqual(summary["harness"]["converter_args"], ["--geometry=normal"])

    def test_baseline_with_the_same_rasters_gets_a_delta_column(self):
        self.assertEqual(self.main("--label", "base", runner=FakeConverter())[0], 0)
        code, stdout, _ = self.main("--label", "again", "--baseline", str(self.work / "runs" / "base"),
                                    runner=FakeConverter())
        self.assertEqual(code, 0)
        self.assertIn("| baseline rows | 2 |", stdout)
        self.assertNotIn("WARNING", stdout)
        self.assertNotIn("Paired comparison", stdout)
        record = self.read("again", "summary.json")["harness"]["baseline"]
        self.assertEqual((record["comparable"], record["paired_rasters"], record["label"]), (True, 2, "base"))
        self.assertEqual(self.fidelity.tables[-1][1]["inputs"], ["x01_dot_32px", "x02_box_32px"],
                         "the baseline is re-summarized from its rows")

        (self.work / "runs" / "base" / "rows.json").unlink()
        stored = self.work / "runs" / "base" / "summary.json"
        code, stdout, _ = self.main("--label", "again2", "--baseline", str(stored), runner=FakeConverter())
        self.assertEqual(code, 0)
        self.assertIn("no rows.json", stdout)
        self.assertIn("| baseline rows | 2 |", stdout)
        self.assertNotIn("harness", self.fidelity.tables[-1][1], "the harness record is not a metric")

    def test_partial_run_keeps_its_own_label_and_is_paired_with_the_full_baseline(self):
        every = ",".join(harness.SUITES)
        self.assertEqual(self.main(runner=FakeConverter(), suites=every)[0], 0)
        full = harness.default_label(harness.code_hash(harness.product_hashes()))
        self.assertEqual([path.name for path in (self.work / "runs").iterdir()], [full])
        code, stdout, _ = self.main("--only", "x01", "--baseline", str(self.work / "runs" / full),
                                    runner=FakeConverter(), suites=every)
        self.assertEqual(code, 0)
        labels = sorted(path.name for path in (self.work / "runs").iterdir())
        self.assertEqual(len(labels), 2)
        self.assertTrue(labels[1].startswith(full + "-s"), labels)
        self.assertEqual(len(self.read(full, "rows.json")), 8, "the full run is not replaced")
        self.assertIn("WARNING: baseline not comparable: 4 only in the baseline", stdout)
        self.assertIn("The main table has no delta column", stdout)
        (paired, paired_baseline), (main_summary, main_baseline) = self.fidelity.tables[-2:]
        self.assertEqual((main_summary["rows"], main_baseline), (4, None))
        self.assertEqual((paired["inputs"], paired_baseline["inputs"]), (["x01_dot_32px"] * 4, ["x01_dot_32px"] * 4))
        self.assertIn("Paired comparison with baseline " + full, stdout)
        record = self.read(labels[1], "summary.json")["harness"]["baseline"]
        self.assertEqual((record["comparable"], record["paired_rasters"], len(record["only_in_baseline"])),
                         (False, 4, 4))
        self.assertEqual(self.main("--no-convert", suites=every)[0], 0)
        self.assertIn(full + "-nc", [path.name for path in (self.work / "runs").iterdir()])

    def test_conversion_lost_against_the_baseline_is_charged_and_paired(self):
        self.assertEqual(self.main("--label", "base", runner=FakeConverter())[0], 0)
        code, stdout, _ = self.main("--label", "new", "--converter-arg=--debug", "--baseline",
                                    str(self.work / "runs" / "base"),
                                    runner=FakeConverter(fail={"x02_box_32px": "exit"}))
        self.assertEqual(code, 0)
        record = self.read("new", "summary.json")["harness"]["baseline"]
        self.assertEqual((record["comparable"], record["converter_output_in_one_run_only"], record["paired_rasters"]),
                         (True, ["standard/x02_box_32px"], 1))
        (paired, paired_baseline), (main_summary, main_baseline) = self.fidelity.tables[-2:]
        self.assertEqual((main_summary["measured"], main_baseline["measured"]), (2, 2),
                         "the lost conversion is charged as an empty output in the delta")
        self.assertEqual((paired["inputs"], paired_baseline["inputs"]), (["x01_dot_32px"], ["x01_dot_32px"]))
        self.assertIn("| baseline rows | 2 |", stdout)
        self.assertIn("note: converter args differ from the baseline: [] -> ['--debug']", stdout)
        self.assertIn("1 rasters have a converter output in one run only", stdout)
        self.assertIn("Paired comparison with baseline base: the 1 rasters", stdout)

    def test_usage_errors_exit_two_before_writing(self):
        a_file = self.folder / "a-file.txt"
        a_file.write_text("keep", encoding="utf-8")
        cases = [("--suites", "bogus"), ("--jobs", "0"), ("--label", "../escape"), ("--label", "NUL"),
                 ("--label", "con.txt"), ("--label", "Com7"), ("--label", "x."),
                 ("--baseline", str(self.folder / "missing.json")), ("--converter-arg=--output=elsewhere",)]
        for argv in cases:
            with self.subTest(argv=argv):
                code, _, stderr = self.main(*argv)
                self.assertEqual(code, 2)
                self.assertIn("usage", stderr)
                self.assertFalse(self.work.exists())
        inside_repo = harness.REPO / "bench-work-must-not-exist"
        with contextlib.redirect_stderr(io.StringIO()):
            for work in (a_file, a_file / "below", inside_repo):
                with self.subTest(work=work):
                    self.assertEqual(harness.main(["--work", str(work), "--no-convert"],
                                                  generator=self.generator, fidelity=self.fidelity), 2)
            self.assertEqual(harness.main([], generator=self.generator, fidelity=self.fidelity), 2)
        self.assertEqual(a_file.read_text(encoding="utf-8"), "keep")
        self.assertFalse(inside_repo.exists())
        self.assertFalse(self.work.exists())
        self.assertEqual(self.generator.calls, [])

    def test_only_is_matched_before_generating_when_the_suites_are_current(self):
        code, _, stderr = self.main("--no-convert", "--only", "no-such-case")
        self.assertEqual(code, 2)
        self.assertIn("no raster matches --only no-such-case", stderr)
        self.assertEqual(self.generator.calls, ["standard"], "a missing suite is generated to learn its cases")
        self.assertEqual(sorted(path.name for path in self.work.iterdir()), ["bench"])

        def snapshot():
            return sorted((str(path.relative_to(self.work)), path.stat().st_mtime_ns) for path in self.work.rglob("*"))
        before = snapshot()
        code, _, stderr = self.main("--no-convert", "--only", "still-no-such-case")
        self.assertEqual(code, 2)
        self.assertEqual(self.generator.calls, ["standard"])
        self.assertEqual(snapshot(), before, "a current suite answers --only without writing anything")

        both = "standard,adversarial"
        self.assertEqual(self.main("--no-convert", "--only", "standard/x01", "--label", "one", suites=both)[0], 0)
        self.assertEqual(self.generator.calls, ["standard", "adversarial"])
        self.assertEqual(self.main("--no-convert", "--only", "standard/x01", "--label", "two", suites=both)[0], 0)
        timing = self.read("two", "timing.json")
        self.assertEqual((timing["suites_skipped_by_only"], timing["rasters"]), (["adversarial"], 1))
        self.assertEqual(self.generator.calls, ["standard", "adversarial"])


if __name__ == "__main__":
    unittest.main()
