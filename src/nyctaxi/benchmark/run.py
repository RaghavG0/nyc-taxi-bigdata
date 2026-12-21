"""Pandas vs PySpark benchmark driver.

Every (engine, dataset, repetition) runs in a **fresh Python process** so that
caches, JIT warm-up and leftover memory from one run cannot help or hurt the
next. Peak memory is the peak of anonymous resident memory (``RssAnon``),
sampled every 50 ms from /proc:

* Pandas: the worker process.
* Spark (local mode): Python driver + JVM + any child processes. The JVM keeps
  heap it has allocated, so this is an upper bound on what Spark needed, not
  its live data size.

Datasets:

* ``real_<frac>``: the first ``frac`` of the real 1,458,644-row file
  (the Kaggle file is already in random order, so a prefix is a random sample).
* ``synthetic_x<k>``: the real file replicated ``k`` times; replica ``i`` gets
  id suffix ``_r<i>`` and its drop-off longitude moved by ``i * 1e-7`` degrees
  (~1 cm) so replicas are not content duplicates and survive de-duplication.
  **Synthetic**, used only to study scaling beyond the real data.

Run:
    python -m nyctaxi.benchmark.run --scales real_0.1 real_0.25 real_0.5 real_1.0 synthetic_x2 synthetic_x4 --repeat 3
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from nyctaxi.config import load_settings, setup_logging

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# dataset preparation
# ---------------------------------------------------------------------------
def prepare_dataset(src: str, scale: str, work_dir: Path) -> tuple[str, int, bool]:
    """Return (csv_path, n_rows, is_synthetic)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / f"{scale}.csv"
    if scale == "real_1.0":
        n = sum(1 for _ in open(src)) - 1
        return src, n, False
    if out.exists():
        n = sum(1 for _ in open(out)) - 1
        return str(out), n, scale.startswith("synthetic")
    with open(src) as fh:
        header = fh.readline()
        lines = fh.readlines()
    if scale.startswith("real_"):
        frac = float(scale.split("_")[1])
        keep = lines[: int(len(lines) * frac)]
        with open(out, "w") as fo:
            fo.write(header)
            fo.writelines(keep)
        return str(out), len(keep), False
    if scale.startswith("synthetic_x"):
        k = int(scale.split("x")[1])
        with open(out, "w") as fo:
            fo.write(header)
            for i in range(k):
                if i == 0:
                    fo.writelines(lines)
                    continue
                # Replica i: new id and the drop-off longitude moved by i * 1e-7 degrees
                # (~1 cm). Without the nudge every replica is a content duplicate and the
                # de-duplication step would shrink the data back to 1x after "clean".
                for l in lines:
                    f = l.split(",")
                    f[0] = f"{f[0]}_r{i}"
                    f[7] = repr(float(f[7]) + i * 1e-7)
                    fo.write(",".join(f))
        return str(out), len(lines) * k, True
    raise ValueError(scale)


# ---------------------------------------------------------------------------
# worker (runs in its own process)
# ---------------------------------------------------------------------------
def anon_rss(pid: int) -> int:
    """Anonymous resident memory (RssAnon, bytes) from /proc/<pid>/status.

    RssAnon is the memory a process allocated itself (heap, JVM heap, off-heap
    buffers). It excludes file-backed pages such as shared libraries, jars and
    memory-mapped Spark spill/shuffle files, which are page cache that the kernel
    can reclaim and which made plain RSS sums exceed physical RAM in a first run.
    Reading /proc/<pid>/status is cheap and does not walk the address space
    (unlike smaps/PSS, which measurably slowed the JVM while it was sampled).
    """
    with open(f"/proc/{pid}/status") as fh:
        for line in fh:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) * 1024
    return 0


class PeakRSS(threading.Thread):
    """Samples the peak of sum(RssAnon) over this process and, for Spark, its
    children (the JVM and any Python workers) every 50 ms."""

    def __init__(self, include_children: bool):
        super().__init__(daemon=True)
        import psutil

        self.proc = psutil.Process()
        self.include_children = include_children
        self.peak = 0
        self.stop_flag = False

    def rss(self) -> int:
        pids = [self.proc.pid]
        if self.include_children:
            for c in self.proc.children(recursive=True):
                try:
                    parent = c.parent()
                    # Skip processes forked by the JVM (jspawnhelper, `rm -rf` of
                    # block-manager dirs, ...). Right after fork they still map the
                    # JVM's anonymous pages copy-on-write, so counting them would
                    # count the JVM heap twice. In local mode the executors run
                    # inside the JVM; this workload starts no Python workers.
                    if parent is not None and parent.name() == "java":
                        continue
                except Exception:
                    continue
                pids.append(c.pid)
        total = 0
        for pid in pids:
            try:
                total += anon_rss(pid)
            except (FileNotFoundError, ProcessLookupError):
                pass
        return total

    def run(self):
        while not self.stop_flag:
            self.peak = max(self.peak, self.rss())
            time.sleep(0.05)


def worker(engine: str, csv: str, weather: str, out_path: str, mem_cap_gb: float | None) -> dict:
    if mem_cap_gb and engine == "pandas":
        cap = int(mem_cap_gb * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    mon = PeakRSS(include_children=(engine == "spark"))
    result = {"engine": engine}
    t_all = time.perf_counter()
    try:
        if engine == "pandas":
            from nyctaxi.benchmark.workloads import pandas_workload

            mon.start()
            base = mon.rss()
            times, rows = pandas_workload(csv, weather, out_path)
        else:
            from nyctaxi.benchmark.workloads import spark_workload
            from nyctaxi.config import load_settings
            from nyctaxi.spark.session import get_spark

            t0 = time.perf_counter()
            spark_settings = load_settings().spark
            result["spark_shuffle_partitions"] = spark_settings.shuffle_partitions
            spark = get_spark(spark_settings, app_name="benchmark")
            result["spark_startup_s"] = round(time.perf_counter() - t0, 3)
            mon.start()
            base = mon.rss()
            times, rows = spark_workload(spark, csv, weather, out_path)
            spark.stop()
        result.update(
            status="ok",
            stage_s={k: round(v, 3) for k, v in times.items()},
            total_s=round(sum(times.values()), 3),
            rows_out=rows,
            baseline_mem_mb=round(base / 2**20, 1),
        )
    except MemoryError:
        result.update(status="MemoryError", note=f"exceeded address-space cap of {mem_cap_gb} GB")
    except Exception as exc:  # record, do not hide
        msg = str(exc)
        if "UNABLE_TO_ACQUIRE_MEMORY" in msg or "OutOfMemory" in msg:
            result.update(status="SparkOutOfMemory", error=msg[:300])
        else:
            result.update(status="error", error=repr(exc)[:500])
    mon.stop_flag = True
    result["peak_mem_mb"] = round(mon.peak / 2**20, 1)
    result["wall_s_incl_startup"] = round(time.perf_counter() - t_all, 3)
    return result


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def environment() -> dict:
    import psutil

    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        cpu = platform.processor()
    versions = {}
    for mod in ("pandas", "numpy", "pyarrow", "pyspark"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    java = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()
    s = load_settings()
    return {
        "cpu": cpu,
        "logical_cores": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "java": next((l for l in java if "version" in l), None),
        "spark_master": s.spark.master,
        "spark_driver_memory": s.spark.driver_memory,
        "spark_shuffle_partitions": s.spark.shuffle_partitions,
        **versions,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scales", nargs="+", default=["real_0.1", "real_0.25", "real_0.5", "real_1.0"])
    ap.add_argument("--engines", nargs="+", default=["pandas", "spark"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--repeat-large", type=int, default=1, help="repetitions for synthetic scales")
    ap.add_argument("--pandas-mem-cap-gb", type=float, default=12.0)
    ap.add_argument("--work-dir", default="data/benchmark")
    ap.add_argument("--out", default="results/benchmark/benchmark_results.json")
    ap.add_argument("--_worker", nargs=4, metavar=("ENGINE", "CSV", "WEATHER", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args._worker:
        engine, csv, weather, out_path = args._worker
        res = worker(engine, csv, weather, out_path, args.pandas_mem_cap_gb)
        print("RESULT_JSON " + json.dumps(res))
        return

    setup_logging()
    s = load_settings()
    work = Path(args.work_dir)
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"environment": environment(), "runs": []}
    if out_file.exists():  # resume / append
        old = json.loads(out_file.read_text())
        payload["runs"] = old.get("runs", [])
        # keep the environment of the first invocation; later ones may override settings
        payload["environment"] = old.get("environment", payload["environment"])
        if payload["environment"] != environment():
            log.warning("environment differs from the one recorded in %s", out_file)
    for scale in args.scales:
        csv, n_rows, synthetic = prepare_dataset(s.trips_csv, scale, work)
        reps = args.repeat_large if synthetic else args.repeat
        for rep in range(reps):
            for engine in args.engines:
                tmp_out = work / f"out_{engine}_{scale}"
                shutil.rmtree(tmp_out, ignore_errors=True)
                if tmp_out.exists():
                    tmp_out.unlink()
                cmd = [
                    sys.executable, "-m", "nyctaxi.benchmark.run",
                    "--pandas-mem-cap-gb", str(args.pandas_mem_cap_gb),
                    "--_worker", engine, csv, s.weather_csv,
                    str(tmp_out) + (".parquet" if engine == "pandas" else ""),
                ]
                log.info("run %s %s rep %d (%d rows)", engine, scale, rep, n_rows)
                proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
                line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT_JSON ")), None)
                if line:
                    res = json.loads(line[len("RESULT_JSON "):])
                else:
                    res = {"engine": engine, "status": "crashed", "returncode": proc.returncode,
                           "stderr_tail": proc.stderr[-800:]}
                res.update(scale=scale, rep=rep, input_rows=n_rows, synthetic=synthetic,
                           input_mb=round(os.path.getsize(csv) / 2**20, 1))
                log.info("%s", {k: res.get(k) for k in ("engine", "scale", "status", "total_s", "peak_mem_mb")})
                payload["runs"].append(res)
                out_file.write_text(json.dumps(payload, indent=2))
                shutil.rmtree(tmp_out, ignore_errors=True)
                Path(str(tmp_out) + ".parquet").unlink(missing_ok=True)
    print(f"-> {out_file}")


if __name__ == "__main__":
    main()
