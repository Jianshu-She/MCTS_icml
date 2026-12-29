"""Timing for the isolated three-update pilot. The submission calculation needs only Python 3.9."""

import json
import os
import re
import sys
import time
from decimal import Decimal
from pathlib import Path
from statistics import mean


def limit(rate):
    """Whole minutes for the entire four-GPU allocation. Reserve one credit for overhead."""
    if not re.fullmatch(r"[0-9]{1,8}(\.[0-9]{1,8})?", rate) or Decimal(rate) <= 0:
        raise ValueError("Enter a positive all-in credit rate per hour for the entire job")
    hourly = Decimal(rate)
    minutes = min(180, int(Decimal(49 * 60) / hourly))
    if minutes < 1:
        raise ValueError("Even a minute exceeds the pilot allowance")
    return minutes, hourly * minutes / 60


class PilotClock:
    """Rank zero writes a record as soon as each measured phase completes."""

    def __init__(self, save_path):
        self.path = Path(save_path).parent / "timing.jsonl"
        self.start = time.monotonic()
        self.step = 1
        self.emit("startup", time.time() - float(os.environ["PILOT_START"]))

    def emit(self, phase, seconds):
        record = {"step": self.step, "phase": phase, "seconds": seconds}
        with self.path.open("a") as stream:
            print(json.dumps(record), file=stream)
        print("PILOT", record, flush=True)

    def rollout_done(self):
        import torch

        torch.cuda.synchronize()
        self.mid = time.monotonic()
        self.emit("rollout_and_scoring", self.mid - self.start)

    def update_done(self, step, status):
        import torch

        torch.cuda.synchronize()
        self.end = time.monotonic()
        if step != self.step:
            raise ValueError("Unexpected update order")
        self.emit("optimization", self.end - self.mid)
        status.update(
            pilot_rollout_seconds=self.mid - self.start,
            pilot_optimization_seconds=self.end - self.mid,
            pilot_update_seconds=self.end - self.start,
            pilot_peak_actor_gib=torch.cuda.max_memory_allocated() / 2**30,
        )

    def logged(self, step, save_steps):
        self.start = time.monotonic()
        self.emit("checkpoint_and_log" if step % save_steps == 0 else "log", self.start - self.end)
        if step == 3:
            summarize(self.path.parent)
        self.step += 1


def summarize(out):
    data = {}
    for line in (out / "timing.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row["step"], row["phase"])
        if key in data or row["seconds"] < 0:
            raise ValueError(f"Invalid timing record {row}")
        data[key] = row["seconds"]
    updates = [data[i, "rollout_and_scoring"] + data[i, "optimization"] for i in (1, 2, 3)]
    setup = data[1, "startup"]
    checkpoint = data[3, "checkpoint_and_log"]
    # One startup, one first update, then 99 warmed updates. Include 10 periodic saves.
    hours = (
        setup + updates[0] + 99 * mean(updates[1:]) + 90 * mean([data[1, "log"], data[2, "log"]]) + 10 * checkpoint
    ) / 3600
    result = {
        "startup_seconds": setup,
        "update_seconds_excluding_saves": updates,
        "warm_seconds_per_update": mean(updates[1:]),
        "checkpoint_and_log_seconds": checkpoint,
        "estimated_hours_to_step_100_checkpoint": hours,
        "estimated_credits_to_step_100_checkpoint": hours * float(os.environ["PILOT_JOB_RATE"]),
        "scope": "Excludes queue, final duplicate export and validation. Based on two warm updates.",
    }
    (out / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "limit":
        try:
            minutes, credits = limit(sys.argv[2])
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"4 H200s, {minutes} minutes, at most {credits:.2f} credits at the supplied hourly rate", file=sys.stderr)
        print(minutes)
    elif sys.argv[1] == "report":
        summarize(Path(sys.argv[2]))
    else:
        raise SystemExit("Expected limit or report")
