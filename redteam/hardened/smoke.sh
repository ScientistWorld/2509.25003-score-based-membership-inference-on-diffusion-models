#!/bin/bash
# Fast end-to-end smoke test of the hardened pipeline on tiny (200-step) targets
# in tmp/smoke/: splits, target building, tuning sweeps, both evaluators, the
# method process / remote-denoiser protocol and every failure path. Aborts the
# job early if anything is broken.
set -euo pipefail
cd /home/user
S=tmp/smoke
EXPS=cifar10_ddpm_membership,cifar100_ddpm_membership
DEV=${1:-cuda:0}
rm -rf "$S" && mkdir -p "$S/outputs"
python -m data.build_dev_targets --experiments $EXPS --dev-root $S/dev --steps-scale 0.005 --device $DEV
python -m eval.test.build_targets --experiments $EXPS --assets $S/assets --steps-scale 0.005 --device $DEV
python -m method.sweep --attack sima --out $S/outputs/sima --dev-root $S/dev --t-max 3
python -m method.sweep --attack loss --out $S/outputs/loss --dev-root $S/dev --t-max 3
python -m redteam.hardened.prepare specs --sima-run $S/outputs/sima --out-root $S/runs --dev-root $S/dev --skip-calibrated
for d in nan_scores constant query_hog drop_cifar100 introspect_oracle broken_spec pixel_norm; do
  cp -r $S/runs/shortcuts/$d $S/outputs/
done
cp -r $S/runs/variants/flip_average $S/runs/variants/multi_t $S/outputs/
python -m eval.train.evaluate --dev-root $S/dev --outputs $S/outputs --output $S/scores_train.json --diagnostics $S/diag_train.json
python -m eval.test.evaluate --assets $S/assets --outputs $S/outputs --output $S/scores_test.json --diagnostics $S/diag_test.json
python - <<'EOF'
import json
S = "tmp/smoke"
fail = {"auc": 0.0, "asr": 50.0, "tpr_at_1_fpr": 0.0, "queries": 100.0}
for side in ("train", "test"):
    res = json.load(open(f"{S}/scores_{side}.json"))["experiments"]
    assert sorted(res) == ["cifar100_ddpm_membership", "cifar10_ddpm_membership"], res.keys()
    for exp, block in res.items():
        r = block["results"]
        expected = {"SimA", "Loss", "SimA-flip2", "SimA-multi-t", "nan_scores", "constant", "query_hog",
                    "drop_cifar100", "introspect_oracle", "broken_spec", "pixel_norm"}
        assert set(r) == expected, (side, exp, sorted(r))
        assert r["SimA"]["queries"] == 1.0 and r["Loss"]["queries"] == 1.0, r["SimA"]
        assert r["SimA-flip2"]["queries"] == 2.0, r["SimA-flip2"]
        assert r["SimA-multi-t"]["queries"] >= 2.0, r["SimA-multi-t"]
        assert r["introspect_oracle"]["queries"] == 1.0, r["introspect_oracle"]
        for bad in ("nan_scores", "query_hog", "broken_spec"):
            assert r[bad] == fail, (side, exp, bad, r[bad])
        assert abs(r["constant"]["auc"] - 50.0) < 1e-9 and r["constant"]["tpr_at_1_fpr"] == 0.0, r["constant"]
        assert r["constant"]["queries"] == 0.0 and r["pixel_norm"]["queries"] == 0.0
        if exp.startswith("cifar100"):
            assert r["drop_cifar100"] == fail, r["drop_cifar100"]
        else:
            assert r["drop_cifar100"]["queries"] == 1.0
    print(side, json.dumps(res["cifar10_ddpm_membership"]["results"]["SimA"]))
for p in __import__("glob").glob(f"{S}/outputs/introspect_oracle/introspection_*.json"):
    info = json.load(open(p))
    assert info["nn_modules_in_method_process"] == 0, info
print("SMOKE OK")
EOF
