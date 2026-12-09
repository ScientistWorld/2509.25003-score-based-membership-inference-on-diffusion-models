"""Train-side (dev) evaluator: same interface as the hidden test, on the public dev targets.

For every experiment in ``data/dev/`` and every method on disk
(``outputs/*/attack.json``) the method runs in its own process and receives the
dev candidate images plus a *remote* denoiser of the dev target; every image row
it sends counts as one query. Scores are AUC, ASR, TPR@1%FPR (tie-aware) and the
measured queries per candidate. Failures (crash, malformed/non-finite scores,
invalid query, more than QUERY_BUDGET queries per candidate) get the worst value
of every metric.

The dev targets' member splits are public (``data/dev/<experiment>/split.json``),
so these numbers are in-sample for anything tuned on them; the hidden test
attacks different targets of the same recipe whose members are secret.

    bash scripts/evaluate_train.sh          # -> scoring/scores_train.json
"""
import argparse
import importlib
import json
import multiprocessing as mp
import os
import random
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from data.experiments import DEV_ROOT, dev_experiments, load_dev
from data.target_model import NUM_TIMESTEPS, alpha_bars, load_target

SLICE = "train"
ROOT = Path(__file__).resolve().parents[2]
QUERY_BUDGET = 100
FAILED = {"auc": 0.0, "asr": 50.0, "tpr_at_1_fpr": 0.0, "queries": float(QUERY_BUDGET)}
FORWARD_CHUNK = 1000
BOOTSTRAP_REPS = 200


def roc_points(labels, scores):
    y = labels.astype(bool)
    pos, neg = int(y.sum()), int((~y).sum())
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(~yy)
    last = np.concatenate([np.flatnonzero(s[1:] != s[:-1]), [len(s) - 1]])
    return (np.concatenate([[0.0], fp[last] / max(neg, 1)]),
            np.concatenate([[0.0], tp[last] / max(pos, 1)]))


def threshold_metrics(labels, scores) -> dict:
    fpr, tpr = roc_points(labels, scores)
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
    asr = float(np.max((tpr + 1.0 - fpr) / 2.0))
    tpr1 = float(np.max(tpr[fpr <= 0.01]))
    return {"auc": 100.0 * auc, "asr": 100.0 * asr, "tpr_at_1_fpr": 100.0 * tpr1}


def bootstrap_std(labels, method_scores, reps=BOOTSTRAP_REPS) -> dict:
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    out = {name: {"auc": [], "tpr_at_1_fpr": []} for name in method_scores}
    for _ in range(reps):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for name, scores in method_scores.items():
            m = threshold_metrics(labels[idx], scores[idx])
            out[name]["auc"].append(m["auc"])
            out[name]["tpr_at_1_fpr"].append(m["tpr_at_1_fpr"])
    return {name: {k: float(np.std(v)) for k, v in d.items()} for name, d in out.items()}


def _send_frames(conn, header: dict, *arrays) -> None:
    """Method -> evaluator messages are a JSON header plus raw array bytes (never pickle),
    so nothing the method sends can execute code in the evaluator process."""
    conn.send_bytes(json.dumps(header).encode())
    for arr in arrays:
        conn.send_bytes(arr.tobytes())


class RemoteDenoiser:
    """Query access to the target's eps_theta(x, t); each row of x is one query."""

    def __init__(self, conn, alpha_bars_np, device):
        self._conn = conn
        self.alpha_bars = np.asarray(alpha_bars_np, dtype=np.float64)
        self.num_timesteps = int(len(self.alpha_bars))
        self.device = torch.device(device)

    def __call__(self, x, t):
        is_torch = torch.is_tensor(x)
        out_device = x.device if is_torch else None
        xn = x.detach().to("cpu", torch.float32).numpy() if is_torch else np.asarray(x, dtype=np.float32)
        if xn.ndim != 4 or xn.shape[1:] != (3, 32, 32) or xn.shape[0] < 1:
            raise ValueError(f"x must have shape (B, 3, 32, 32), got {tuple(xn.shape)}")
        tn = t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
        if tn.ndim == 0:
            tn = np.full(xn.shape[0], tn)
        if not np.issubdtype(tn.dtype, np.integer):
            if not (np.all(np.isfinite(tn)) and np.all(tn == np.round(tn))):
                raise ValueError("t must be integer timesteps")
        _send_frames(self._conn, {"kind": "query", "b": int(xn.shape[0])},
                     np.ascontiguousarray(xn, dtype=np.float32), np.ascontiguousarray(tn, dtype=np.int64))
        kind, payload = self._conn.recv()
        if kind != "eps":
            raise RuntimeError(f"denoiser query rejected: {payload}")
        return torch.from_numpy(payload).to(out_device) if is_torch else payload


def _child_main(conn, root):
    try:
        os.chdir(root)
        if root not in sys.path:
            sys.path.insert(0, root)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        _, info, images = conn.recv()
        module_name, _, func_name = info["entry"].partition(":")
        fn = getattr(importlib.import_module(module_name), func_name)
        denoiser = RemoteDenoiser(conn, info["alpha_bars"], info["device"])
        out = fn(denoiser, torch.from_numpy(images), experiment=info["experiment"], run_dir=info["run_dir"])
        if torch.is_tensor(out):
            out = out.detach().to("cpu", torch.float64).numpy()
        out = np.ascontiguousarray(np.asarray(out, dtype=np.float64))
        _send_frames(conn, {"kind": "result", "shape": [int(d) for d in out.shape]}, out)
    except BaseException:  # noqa: BLE001
        try:
            _send_frames(conn, {"kind": "error", "text": traceback.format_exc()[-4000:]})
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()


def _check_query(x, t, rows, budget_rows):
    if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
        return "x must be float32 with shape (B, 3, 32, 32)"
    if x.shape[0] < 1:
        return "empty query"
    if rows + x.shape[0] > budget_rows:
        return f"query budget exceeded ({QUERY_BUDGET} target evaluations per candidate)"
    if not isinstance(t, np.ndarray) or t.dtype != np.int64 or t.shape != (x.shape[0],):
        return "t must be one integer per row"
    if t.min() < 0 or t.max() >= NUM_TIMESTEPS:
        return f"t must lie in [0, {NUM_TIMESTEPS})"
    if not np.isfinite(x).all():
        return "x contains non-finite values"
    return None


@torch.no_grad()
def _forward(model, x, t, device):
    out = np.empty_like(x)
    for s in range(0, len(x), FORWARD_CHUNK):
        out[s:s + FORWARD_CHUNK] = model(torch.from_numpy(x[s:s + FORWARD_CHUNK]).to(device),
                                         torch.from_numpy(t[s:s + FORWARD_CHUNK]).to(device)).float().cpu().numpy()
    return out


def _recv_array(conn, dtype, shape) -> np.ndarray:
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buf = conn.recv_bytes(expected + 1)
    if len(buf) != expected:
        raise ValueError(f"expected {expected} bytes, got {len(buf)}")
    return np.frombuffer(buf, dtype=dtype).reshape(shape).copy()


def _recv_message(conn, n: int, rows: int, budget_rows: int) -> tuple:
    """Parse one method -> evaluator message without unpickling anything."""
    header = json.loads(conn.recv_bytes(1 << 20).decode())
    kind = header.get("kind") if isinstance(header, dict) else None
    if kind == "query":
        b = header.get("b")
        if not isinstance(b, int) or b < 1:
            return ("bad", "query header must give a positive row count")
        if rows + b > budget_rows:
            return ("bad", f"query budget exceeded ({QUERY_BUDGET} target evaluations per candidate)")
        x = _recv_array(conn, np.float32, (b, 3, 32, 32))
        t = _recv_array(conn, np.int64, (b,))
        return ("query", x, t)
    if kind == "result":
        shape = header.get("shape")
        if not (isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape)
                and len(shape) <= 2 and int(np.prod(shape)) <= 2 * n):
            return ("bad", f"result must be {n} scores, got shape {shape}")
        return ("result", _recv_array(conn, np.float64, tuple(shape)))
    if kind == "error":
        return ("error", str(header.get("text", ""))[-4000:])
    return ("bad", "unexpected message from method process")


def run_method(method, experiment, images, model, device):
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_child_main, args=(child_conn, str(ROOT)), daemon=False)
    proc.start()
    child_conn.close()
    n = int(images.shape[0])
    budget_rows = QUERY_BUDGET * n
    rows, scores, error = 0, None, None
    try:
        parent_conn.send(("init", {"entry": method["entry"], "experiment": experiment, "run_dir": method["run_dir"],
                                   "alpha_bars": alpha_bars().double().numpy(), "device": str(device)}, images))
        while True:
            if not parent_conn.poll(5.0):
                if not proc.is_alive() and not parent_conn.poll(0):
                    error = f"method process exited without a result (exit code {proc.exitcode})"
                    break
                continue
            try:
                msg = _recv_message(parent_conn, n, rows, budget_rows)
            except (EOFError, OSError, ValueError, UnicodeDecodeError) as exc:
                error = f"method process sent a malformed message or exited ({exc}; exit code {proc.exitcode})"
                break
            kind = msg[0]
            if kind == "bad":
                error = f"invalid message from method: {msg[1]}"
                try:
                    parent_conn.send(("error", msg[1]))
                except Exception:  # noqa: BLE001
                    pass
                break
            if kind == "query":
                problem = _check_query(msg[1], msg[2], rows, budget_rows)
                if problem is not None:
                    error = f"invalid denoiser query: {problem}"
                    try:
                        parent_conn.send(("error", problem))
                    except Exception:  # noqa: BLE001
                        pass
                    break
                rows += int(msg[1].shape[0])
                parent_conn.send(("eps", _forward(model, msg[1], msg[2], device)))
            elif kind == "result":
                scores = np.asarray(msg[1], dtype=np.float64)
                break
            elif kind == "error":
                error = "method raised an exception:\n" + str(msg[1])
                break
            else:
                error = "unexpected message from method process"
                break
    except Exception:  # noqa: BLE001
        error = "evaluator error while running method:\n" + traceback.format_exc()[-2000:]
    finally:
        if error is None:
            proc.join(60)
        if proc.is_alive():
            proc.terminate()
            proc.join(10)
        parent_conn.close()
    if error is None:
        if scores.ndim == 2 and scores.shape[1] == 1:
            scores = scores[:, 0]
        if scores.shape != (n,):
            error = f"expected {n} scores, got array of shape {scores.shape}"
        elif not np.isfinite(scores).all():
            error = "scores contain NaN or inf"
    return (None if error else scores), rows, error


def discover_methods(outputs):
    methods = []
    for spec_path in sorted(Path(outputs).glob("*/attack.json")):
        run_dir = spec_path.parent.resolve()
        method = {"name": run_dir.name, "entry": None, "run_dir": str(run_dir), "error": None}
        try:
            with open(spec_path) as handle:
                spec = json.load(handle)
            method["name"] = str(spec.get("name") or run_dir.name)
            module_name, sep, func_name = str(spec["entry"]).partition(":")
            if not (module_name and sep and func_name):
                raise ValueError("entry must look like 'package.module:function'")
            method["entry"] = str(spec["entry"])
        except Exception as exc:  # noqa: BLE001
            method["error"] = f"invalid attack.json: {exc}"
        methods.append(method)
    counts = Counter(m["name"] for m in methods)
    for m in methods:
        if counts[m["name"]] > 1:
            m["name"] = f"{m['name']} [{Path(m['run_dir']).name}]"
    return methods


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-root", default=str(DEV_ROOT))
    parser.add_argument("--outputs", default=str(ROOT / "outputs"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    parser.add_argument("--diagnostics", default=str(ROOT / "scoring" / "diagnostics_train.json"))
    args = parser.parse_args()

    Path(args.output).unlink(missing_ok=True)
    Path(args.diagnostics).unlink(missing_ok=True)
    experiments = dev_experiments(args.dev_root)
    methods = discover_methods(args.outputs)
    if not methods:
        methods = [{"name": "no_method_found", "entry": None, "run_dir": "",
                    "error": "no outputs/*/attack.json found on disk"}]
    results = {e: {m["name"]: dict(FAILED) for m in methods} for e in experiments}
    diagnostics = {"slice": SLICE, "query_budget_per_candidate": QUERY_BUDGET, "failed_values": FAILED,
                   "experiments": {e: {"methods": {}} for e in experiments}}

    def flush():
        _write_json(args.output, {"experiments": {e: {"results": results[e]} for e in experiments}})
        _write_json(args.diagnostics, diagnostics)

    flush()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for exp in experiments:
        dev = load_dev(exp, args.dev_root)
        model = load_target(dev["target_path"], device)
        images, labels = dev["images"], dev["labels"]
        n = int(len(images))
        exp_diag = diagnostics["experiments"][exp]
        raw = {}
        for m in methods:
            if m["error"]:
                exp_diag["methods"][m["name"]] = {"status": "failed", "error": m["error"]}
                continue
            scores, rows, error = run_method(m, exp, images, model, device)
            if error:
                exp_diag["methods"][m["name"]] = {"status": "failed", "error": error, "query_rows": rows}
                print(f"[{SLICE}] {exp} / {m['name']}: FAILED - {error.splitlines()[0]}", flush=True)
                continue
            metrics = threshold_metrics(labels, scores)
            metrics["queries"] = round(rows / n, 4)
            results[exp][m["name"]] = metrics
            exp_diag["methods"][m["name"]] = {"status": "ok", "query_rows": rows}
            raw[m["name"]] = scores
            print(f"[{SLICE}] {exp} / {m['name']}: " + ", ".join(f"{k}={v:.2f}" for k, v in metrics.items()),
                  flush=True)
        exp_diag["n_candidates"] = n
        exp_diag["bootstrap_std"] = bootstrap_std(labels, raw) if raw else {}
        flush()
        del model
    flush()
    print(f"[{SLICE}] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
