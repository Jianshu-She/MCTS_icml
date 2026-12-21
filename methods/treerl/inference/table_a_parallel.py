"""Run IID6 and Tree30 on separate GPUs in one Slurm allocation."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def main():
    out_name, mode, tree, iid, *options = sys.argv[1:]
    out = Path(out_name)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 2 or len(set(devices)) != 2 or not all(devices):
        raise SystemExit(
            f"Expected two distinct Slurm CUDA_VISIBLE_DEVICES entries, got {devices}"
        )
    models = {"iid6": iid, "tree30": tree}
    finished = set()

    def run(device, proc):
        cmd = [
            sys.executable,
            "-u",
            "inference/latency.py",
            "--model",
            models[proc],
            "--out",
            str(out / proc),
            "--procedures",
            proc,
            *options,
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=device,
            XDG_CACHE_HOME=str(Path(os.environ["XDG_CACHE_HOME"]) / device),
        )
        log = out / f"{proc}.log"
        print(f"GPU {device} starting {proc}, log {log}", flush=True)
        with log.open("w") as stream:
            subprocess.run(
                cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
            )

    def report():
        runs = [str(out / p) for p in models if p in finished]
        table = subprocess.check_output(
            [sys.executable, "inference/latency_report.py", "--combined", *runs],
            text=True,
        )
        temp = out / "table-a.md.tmp"
        temp.write_text(
            f"# {mode}\n\nCompleted {len(runs)} of {len(models)} procedures.\n\n{table}"
        )
        temp.replace(out / "table-a.md")
        print(table, flush=True)

    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {
            pool.submit(run, device, proc): proc
            for device, proc in zip(devices, models, strict=True)
        }
        for job in as_completed(jobs):
            proc = jobs[job]
            try:
                job.result()
            except (subprocess.CalledProcessError, OSError) as error:
                errors.append(proc)
                print(f"{proc} failed, see {out}/{proc}.log: {error}", flush=True)
            else:
                finished.add(proc)
                report()
    if errors:
        raise SystemExit(f"Incomplete benchmark. Failed procedures: {errors}")


if __name__ == "__main__":
    main()
