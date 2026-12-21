"""Start a private local Ray cluster, then run training/train_reinforce_ray.py with the given arguments.

NUM_GPUS (default 6) is the number of GPUs Ray may hand out: actor ranks + reference ranks + vLLM engines.
RAY_TEMP is an optional directory for Ray's temporary files.
"""

import os
import runpy
import sys
import tempfile
from pathlib import Path

import ray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
env = {
    k: os.environ[k]
    for k in ("PYTHONPATH", "VLLM_USE_V1", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS")
    if k in os.environ
}
ray.init(
    address="local",
    num_gpus=int(os.environ.get("NUM_GPUS", "6")),
    num_cpus=24,
    include_dashboard=False,
    _temp_dir=os.environ.get("RAY_TEMP") or tempfile.mkdtemp(prefix="ray-"),
    runtime_env={"env_vars": env},
)
try:
    script = str(HERE / "train_reinforce_ray.py")
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
finally:
    ray.shutdown()
