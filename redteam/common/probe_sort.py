"""Why do NaN / constant scores get the hidden-test values they get? Probe numpy's argsort on the
exact arrays eval/test/evaluate.py sorts (report rows: 250 non-members first, then 250 members)."""
import platform
import sys

import numpy as np

sys.path.insert(0, "/home/user")
from eval.test.evaluate import evaluate_scores  # noqa: E402

print("numpy", np.__version__, "python", platform.python_version(), "machine", platform.machine())
try:
    flags = open("/proc/cpuinfo").read().split("flags")[1].split("\n")[0]
    print("avx512f" in flags and "cpu has avx512f" or "cpu has no avx512f", "| avx2" if "avx2" in flags else "")
    print([l for l in open("/proc/cpuinfo").read().splitlines() if l.startswith("model name")][0])
except Exception as exc:  # noqa: BLE001
    print("cpuinfo unavailable", exc)
labels = np.array([0] * 250 + [1] * 250)
for name, raw in [("nan", np.full(500, np.nan)), ("zeros", np.zeros(500)), ("posinf", np.full(500, np.inf))]:
    order = np.argsort(-(-raw))
    print(name, "first 8 sorted rows:", order[:8].tolist(), "| members among first 250:", int((labels[order[:250]] == 1).sum()),
          "|", {k: round(v, 2) for k, v in evaluate_scores(labels, raw).items()})
for n in (8, 16, 17, 64):
    print(f"argsort(full({n}, nan)) =", np.argsort(np.full(n, np.nan)).tolist()[:12])
