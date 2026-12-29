"""Start a private local Ray cluster, then run train_reinforce_ray.py from the current directory (qwen7b/build).

NUM_GPUS (default 4): GPUs Ray may hand out. RAY_TEMP: optional directory for Ray's temporary files.
"""

import os
import runpy
import sys
import tempfile

import ray

KEEP = (
    "PYTHONPATH",
    "VLLM_USE_V1",
    "TOKENIZERS_PARALLELISM",
    "OMP_NUM_THREADS",
    "RESUME_STEP",
    "RESUME_DIR",
    "INIT_FROM_UPDATE",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PILOT_START",
    "PILOT_JOB_RATE",
)
ray.init(
    address="local",
    num_gpus=int(os.environ.get("NUM_GPUS", "4")),
    num_cpus=24,
    include_dashboard=False,
    _temp_dir=os.environ.get("RAY_TEMP") or tempfile.mkdtemp(prefix="ray-"),
    runtime_env={"env_vars": {k: os.environ[k] for k in KEEP if k in os.environ}},
)
try:
    sys.argv[0] = "train_reinforce_ray.py"
    runpy.run_path("train_reinforce_ray.py", run_name="__main__")
finally:
    ray.shutdown()
