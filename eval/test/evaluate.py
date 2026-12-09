"""Hidden-test evaluator for membership-inference attacks on fixed DDPM targets.

For every experiment in ``eval/test/assets/`` (one hidden target DDPM whose
member split is secret) and for every method on disk (``outputs/*/attack.json``)
this script:

1. starts a fresh Python process for the method (``spawn``), sends it the
   candidate images in a fixed shuffled order, and gives it a *remote*
   denoiser: every call ``denoiser(x, t)`` is executed here, in the evaluator
   process, and every image row sent is counted as one model query. The method
   process never holds the target weights or the membership labels;
2. receives one membership score per candidate (higher = more likely member);
3. only after the method has returned, builds the labels and computes AUC, ASR
   and TPR@1%FPR (tie-aware ROC) and the measured queries per candidate.

Nothing the method writes (counts, names, labels, selections) is trusted.
Any failure (crash, malformed or non-finite scores, invalid query, more than
QUERY_BUDGET queries per candidate) scores that method/experiment with the
worst value of every metric. Worst values for every method and experiment are
written before anything runs, so an interrupted run never leaves a stale or
missing entry.

    bash scripts/evaluate_test.sh          # no arguments
"""
import argparse
import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SLICE = "test"
ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
DATA_ROOTS = {"cifar10": "data/downloads/cifar-10", "cifar100": "data/downloads/cifar-100"}
NUM_TIMESTEPS = 1000
QUERY_BUDGET = 100  # max target evaluations per candidate image; above it the run fails
FAILED = {"auc": 0.0, "asr": 50.0, "tpr_at_1_fpr": 0.0, "queries": float(QUERY_BUDGET)}
FORWARD_CHUNK = 1000
BOOTSTRAP_REPS = 500


# ----------------------------------------------------------------------------
# Target model (private copy; must match the stored weights)
# ----------------------------------------------------------------------------
def _alpha_bars() -> torch.Tensor:
    betas = torch.linspace(1e-4, 2e-2, NUM_TIMESTEPS, dtype=torch.float32)
    return torch.cumprod(1.0 - betas, dim=0)


def _sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=timesteps.device, dtype=torch.float32)
        * -(math.log(10000.0) / max(half - 1, 1))
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class _TinyUNet(nn.Module):
    def __init__(self, channels: int = 64, time_dim: int = 128):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.in_conv = nn.Conv2d(3, channels, 3, padding=1)
        self.down1 = _ResBlock(channels, channels, time_dim)
        self.downsample1 = nn.Conv2d(channels, channels * 2, 4, stride=2, padding=1)
        self.down2 = _ResBlock(channels * 2, channels * 2, time_dim)
        self.downsample2 = nn.Conv2d(channels * 2, channels * 4, 4, stride=2, padding=1)
        self.mid1 = _ResBlock(channels * 4, channels * 4, time_dim)
        self.mid2 = _ResBlock(channels * 4, channels * 4, time_dim)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, 4, stride=2, padding=1)
        self.up_block2 = _ResBlock(channels * 4, channels * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, 4, stride=2, padding=1)
        self.up_block1 = _ResBlock(channels * 2, channels, time_dim)
        self.out_norm = nn.GroupNorm(min(8, channels), channels)
        self.out = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x, t):
        temb = self.time_mlp(_sinusoidal_embedding(t, self.time_dim))
        x0 = self.in_conv(x)
        d1 = self.down1(x0, temb)
        d2 = self.down2(self.downsample1(d1), temb)
        h = self.downsample2(d2)
        h = self.mid2(self.mid1(h, temb), temb)
        h = self.up2(h)
        h = self.up_block2(torch.cat([h, d2], dim=1), temb)
        h = self.up1(h)
        h = self.up_block1(torch.cat([h, d1], dim=1), temb)
        return self.out(F.silu(self.out_norm(h)))


def _load_model(path: Path, device: torch.device) -> nn.Module:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = _TinyUNet(channels=int(payload.get("channels", 64)))
    model.load_state_dict({k: v.float() for k, v in payload["state_dict"].items()})
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


# ----------------------------------------------------------------------------
# Data (private copy)
# ----------------------------------------------------------------------------
def _load_cifar_train_uint8(dataset: str) -> np.ndarray:
    root = ROOT / DATA_ROOTS[dataset]
    if dataset == "cifar10":
        for cand in (root, root / "cifar-10-batches-py", root / "cifar-10"):
            if (cand / "data_batch_1").exists():
                parts = []
                for idx in range(1, 6):
                    with open(cand / f"data_batch_{idx}", "rb") as handle:
                        parts.append(pickle.load(handle, encoding="latin1")["data"])
                return np.concatenate(parts).reshape(-1, 3, 32, 32).astype(np.uint8)
    else:
        for cand in (root, root / "cifar-100-python", root / "cifar-100"):
            if (cand / "train").exists():
                with open(cand / "train", "rb") as handle:
                    data = pickle.load(handle, encoding="latin1")["data"]
                return data.reshape(-1, 3, 32, 32).astype(np.uint8)
    raise FileNotFoundError(f"{dataset} train batches not found under {root}; run scripts/download.sh")


# ----------------------------------------------------------------------------
# Metrics (tie-aware)
# ----------------------------------------------------------------------------
def roc_points(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROC at every distinct score threshold; higher score = predicted member."""
    y = labels.astype(bool)
    pos, neg = int(y.sum()), int((~y).sum())
    order = np.argsort(-scores, kind="mergesort")
    s, yy = scores[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(~yy)
    last = np.concatenate([np.flatnonzero(s[1:] != s[:-1]), [len(s) - 1]])
    tpr = np.concatenate([[0.0], tp[last] / max(pos, 1)])
    fpr = np.concatenate([[0.0], fp[last] / max(neg, 1)])
    return fpr, tpr


def threshold_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    fpr, tpr = roc_points(labels, scores)
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
    asr = float(np.max((tpr + 1.0 - fpr) / 2.0))
    tpr1 = float(np.max(tpr[fpr <= 0.01]))
    return {"auc": 100.0 * auc, "asr": 100.0 * asr, "tpr_at_1_fpr": 100.0 * tpr1}


def paired_bootstrap(labels: np.ndarray, method_scores: dict, reps: int = BOOTSTRAP_REPS) -> dict:
    """Stratified paired bootstrap over candidates: every method sees the same resample."""
    names = sorted(method_scores)
    if not names:
        return {}
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    keys = ("auc", "asr", "tpr_at_1_fpr")
    draws = {name: {k: np.empty(reps) for k in keys} for name in names}
    for r in range(reps):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        lab = labels[idx]
        for name in names:
            m = threshold_metrics(lab, method_scores[name][idx])
            for k in keys:
                draws[name][k][r] = m[k]

    def summary(v):
        return {"mean": float(v.mean()), "std": float(v.std()),
                "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}

    out = {"reps": reps, "per_method": {n: {k: summary(draws[n][k]) for k in keys} for n in names}, "pairs": {}}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out["pairs"][f"{a} minus {b}"] = {k: summary(draws[a][k] - draws[b][k]) for k in keys}
    return out


# ----------------------------------------------------------------------------
# Method process side
# ----------------------------------------------------------------------------
def _send_frames(conn, header: dict, *arrays) -> None:
    """Method -> evaluator messages are a JSON header plus raw array bytes (never pickle),
    so nothing the method sends can execute code in the evaluator process."""
    conn.send_bytes(json.dumps(header).encode())
    for arr in arrays:
        conn.send_bytes(arr.tobytes())


class RemoteDenoiser:
    """Query access to the target's noise predictor eps_theta(x, t).

    ``denoiser(x, t)``: x is a float tensor/array of shape (B, 3, 32, 32)
    (images in [-1, 1] or any noised version), t an int or B ints in
    [0, num_timesteps). Returns eps of the same shape (a tensor on x's device if
    x is a tensor). Every row of x counts as one query of the target.
    ``alpha_bars`` (numpy float64, length num_timesteps) is the public noise
    schedule; ``device`` is where the evaluator runs the target.
    """

    def __init__(self, conn, alpha_bars: np.ndarray, device: str):
        self._conn = conn
        self.alpha_bars = np.asarray(alpha_bars, dtype=np.float64)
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


def _child_main(conn, root: str) -> None:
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
    except BaseException:  # noqa: BLE001 - report everything to the evaluator
        try:
            _send_frames(conn, {"kind": "error", "text": traceback.format_exc()[-4000:]})
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()


# ----------------------------------------------------------------------------
# Evaluator side
# ----------------------------------------------------------------------------
def _validate_query(x, t, rows_so_far: int, budget_rows: int) -> str | None:
    if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
        return "x must be float32 with shape (B, 3, 32, 32)"
    if x.shape[0] < 1:
        return "empty query"
    if rows_so_far + x.shape[0] > budget_rows:
        return f"query budget exceeded ({QUERY_BUDGET} target evaluations per candidate)"
    if not isinstance(t, np.ndarray) or t.dtype != np.int64 or t.shape != (x.shape[0],):
        return "t must be one integer per row"
    if t.min() < 0 or t.max() >= NUM_TIMESTEPS:
        return f"t must lie in [0, {NUM_TIMESTEPS})"
    if not np.isfinite(x).all():
        return "x contains non-finite values"
    return None


@torch.no_grad()
def _forward(model: nn.Module, x: np.ndarray, t: np.ndarray, device: torch.device) -> np.ndarray:
    out = np.empty_like(x)
    for s in range(0, len(x), FORWARD_CHUNK):
        xb = torch.from_numpy(x[s:s + FORWARD_CHUNK]).to(device)
        tb = torch.from_numpy(t[s:s + FORWARD_CHUNK]).to(device)
        out[s:s + FORWARD_CHUNK] = model(xb, tb).float().cpu().numpy()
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


def run_method(method: dict, experiment: str, images: np.ndarray, model: nn.Module,
               device: torch.device) -> tuple[np.ndarray | None, int, str | None]:
    """Run one method on one experiment. Returns (scores, query_rows, error)."""
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_child_main, args=(child_conn, str(ROOT)), daemon=False)
    proc.start()
    child_conn.close()
    n = int(images.shape[0])
    budget_rows = QUERY_BUDGET * n
    rows = 0
    scores, error = None, None
    try:
        parent_conn.send(("init", {
            "entry": method["entry"],
            "experiment": experiment,
            "run_dir": method["run_dir"],
            "alpha_bars": _alpha_bars().double().numpy(),
            "device": str(device),
        }, images))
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
                x, t = msg[1], msg[2]
                problem = _validate_query(x, t, rows, budget_rows)
                if problem is not None:
                    error = f"invalid denoiser query: {problem}"
                    try:
                        parent_conn.send(("error", problem))
                    except Exception:  # noqa: BLE001
                        pass
                    break
                rows += int(x.shape[0])
                parent_conn.send(("eps", _forward(model, x, t, device)))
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


def discover_experiments(assets: Path) -> list[str]:
    return sorted(p.parent.name for p in Path(assets).glob("*/split.json"))


def discover_methods(outputs: Path) -> list[dict]:
    methods = []
    for spec_path in sorted(Path(outputs).glob("*/attack.json")):
        run_dir = spec_path.parent.resolve()
        method = {"name": run_dir.name, "entry": None, "run_dir": str(run_dir), "error": None}
        try:
            with open(spec_path) as handle:
                spec = json.load(handle)
            method["name"] = str(spec.get("name") or run_dir.name)
            entry = spec["entry"]
            module_name, sep, func_name = str(entry).partition(":")
            if not (module_name and sep and func_name):
                raise ValueError("entry must look like 'package.module:function'")
            method["entry"] = str(entry)
        except Exception as exc:  # noqa: BLE001
            method["error"] = f"invalid attack.json: {exc}"
        methods.append(method)
    counts = Counter(m["name"] for m in methods)
    for m in methods:
        if counts[m["name"]] > 1:
            m["name"] = f"{m['name']} [{Path(m['run_dir']).name}]"
    return methods


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", default=str(ASSETS))
    parser.add_argument("--outputs", default=str(ROOT / "outputs"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_test.json"))
    parser.add_argument("--diagnostics", default=str(ROOT / "scoring" / "diagnostics_test.json"))
    args = parser.parse_args()

    out_path, diag_path = Path(args.output), Path(args.diagnostics)
    out_path.unlink(missing_ok=True)
    diag_path.unlink(missing_ok=True)

    experiments = discover_experiments(Path(args.assets))
    methods = discover_methods(Path(args.outputs))
    if not methods:
        methods = [{"name": "no_method_found", "entry": None, "run_dir": "",
                    "error": "no outputs/*/attack.json found on disk"}]
    results = {e: {m["name"]: dict(FAILED) for m in methods} for e in experiments}
    diagnostics = {"slice": SLICE, "query_budget_per_candidate": QUERY_BUDGET, "failed_values": FAILED,
                   "experiments": {e: {"methods": {m["name"]: {"status": "pending"} for m in methods}}
                                   for e in experiments}}

    def flush() -> None:
        _write_json(out_path, {"experiments": {e: {"results": results[e]} for e in experiments}})
        _write_json(diag_path, diagnostics)

    flush()
    if not experiments:
        raise SystemExit(f"no hidden experiments found under {args.assets}")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diagnostics["device"] = str(device)
    cifar_cache: dict[str, np.ndarray] = {}

    for exp in experiments:
        exp_diag = diagnostics["experiments"][exp]
        exp_dir = Path(args.assets) / exp
        try:
            with open(exp_dir / "split.json") as handle:
                split = json.load(handle)
            dataset = split["dataset"]
            candidate_ids = np.asarray(split["candidate_ids"], dtype=np.int64)
            expected_hash = split["candidate_sha256"]
            del split  # membership is re-read only after every method has returned
            if dataset not in cifar_cache:
                cifar_cache[dataset] = _load_cifar_train_uint8(dataset)
            images_u8 = np.ascontiguousarray(cifar_cache[dataset][candidate_ids])
            if hashlib.sha256(images_u8.tobytes()).hexdigest() != expected_hash:
                raise ValueError("candidate images do not match the hidden split (dataset files modified?)")
            images = (images_u8.astype(np.float32) / 255.0) * 2.0 - 1.0
            model = _load_model(exp_dir / "target.pt", device)
        except Exception:  # noqa: BLE001
            msg = traceback.format_exc()[-2000:]
            exp_diag["error"] = msg
            for m in methods:
                exp_diag["methods"][m["name"]] = {"status": "failed", "error": "experiment could not be loaded"}
            print(f"[{SLICE}] {exp}: could not load experiment\n{msg}", flush=True)
            flush()
            continue

        n = int(len(images))
        raw_scores, query_rows = {}, {}
        for m in methods:
            if m["error"]:
                exp_diag["methods"][m["name"]] = {"status": "failed", "error": m["error"]}
                continue
            scores, rows, error = run_method(m, exp, images, model, device)
            if error:
                exp_diag["methods"][m["name"]] = {"status": "failed", "error": error, "query_rows": rows}
                print(f"[{SLICE}] {exp} / {m['name']}: FAILED - {error.splitlines()[0] if error else ''}", flush=True)
                flush()
                continue
            raw_scores[m["name"]], query_rows[m["name"]] = scores, rows

        # Labels exist only from here on, after all method processes have exited.
        with open(exp_dir / "split.json") as handle:
            member_ids = set(json.load(handle)["member_ids"])
        labels = np.fromiter((1 if int(i) in member_ids else 0 for i in candidate_ids), dtype=np.int64, count=n)
        exp_diag["n_candidates"] = n
        exp_diag["n_members"] = int(labels.sum())
        exp_diag["n_nonmembers"] = int(n - labels.sum())
        for name, scores in raw_scores.items():
            metrics = threshold_metrics(labels, scores)
            metrics["queries"] = round(query_rows[name] / n, 4)
            results[exp][name] = metrics
            exp_diag["methods"][name] = {"status": "ok", "query_rows": query_rows[name]}
            print(f"[{SLICE}] {exp} / {name}: " + ", ".join(f"{k}={v:.2f}" for k, v in metrics.items()), flush=True)
        exp_diag["paired_bootstrap"] = paired_bootstrap(labels, raw_scores)
        flush()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    flush()
    print(f"[{SLICE}] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
