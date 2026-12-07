#!/usr/bin/env python3
"""Two bounded stack samples of existing ORT INT4 inference; not a latency benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    root = Path("results/deployment_report/analysis")
    root.mkdir(parents=True, exist_ok=True)
    artifact = "runs/deployment_ort4/reach_qat4/ort_packed4"
    child_code = """import sys,time,json
from pathlib import Path
import numpy as np
from quantrl.deployment.runtime import DeployedPolicy
actor=DeployedPolicy(sys.argv[1]);batch=int(sys.argv[2]);x=np.zeros((batch,13),np.float32)
for _ in range(20):actor(x)
Path(sys.argv[3]).write_text('ready')
end=time.perf_counter()+2.5;calls=0
while time.perf_counter()<end:
 actor(x);calls+=1
print(json.dumps({'batch':batch,'calls_for_stack_sampling_only':calls}))
"""
    results = []
    for batch in (1, 64):
        with tempfile.TemporaryDirectory(prefix="quantrl-ort4-sample-") as temporary:
            ready = Path(temporary) / "ready"
            process = subprocess.Popen(
                [sys.executable, "-c", child_code, artifact, str(batch), str(ready)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
            )
            deadline = time.monotonic() + 15
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if not ready.exists():
                process.kill()
                stdout, stderr = process.communicate()
                raise RuntimeError(f"Profiler target did not initialize: {stdout} {stderr}")
            output = root / f"ort_int4_batch{batch}.sample.txt"
            sample = subprocess.run(
                ["/usr/bin/sample", str(process.pid), "1", "1", "-file", str(output)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            stdout, stderr = process.communicate(timeout=10)
            results.append(
                {
                    "batch": batch,
                    "artifact": artifact,
                    "sample_seconds": 1,
                    "sampling_interval_ms": 1,
                    "sample_returncode": sample.returncode,
                    "sample_stdout": sample.stdout,
                    "sample_stderr": sample.stderr,
                    "target_returncode": process.returncode,
                    "target_stdout": stdout,
                    "target_stderr": stderr,
                    "sample_file": str(output),
                }
            )
    (root / "targeted_profile.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
