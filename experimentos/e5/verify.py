"""Verify an E5 results directory without loading the market history or retraining models."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, f1_score, log_loss, recall_score,
)

HERE = Path(__file__).resolve().parent
HORIZONS = (600, 900, 1800)
BLOCKS = np.array_split(np.arange(34136, 40870), 4)
START = int(BLOCKS[1][0])
GAP = 51
POOL = ["p0", "p1", "p2", "p3", "logit", "flow"]
WEIGHTS = [
    "weight_baseline", "weight_specialists", "weight_divergences",
    "weight_multiscale", "weight_logit", "weight_flow",
]
FILES = {
    "metrics.csv", "blocks.csv", "splits.csv", "adaptation.csv",
    "predictions.parquet", "provenance.json",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-12, equal_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_files(directory):
    run = read_json(directory / "run.json")
    check(set(run["files"]) == FILES, "Unexpected file manifest")
    for name in sorted(FILES):
        check(digest((directory / name).read_bytes()) == run["files"][name],
              f"Checksum mismatch in {name}")
    code = (HERE / "engine.py").read_text(encoding="utf-8").encode()
    pack = HERE / "E5_inputs.npz"
    check(digest(code) == run["engine_sha256"], "Engine checksum mismatch")
    check(digest(pack.read_bytes()) == run["inputs_sha256"], "Feature package checksum mismatch")
    versions = {name: run["packages"][name] for name in (
        "numpy", "pandas", "scipy", "pyarrow", "scikit-learn", "threadpoolctl", "lightgbm"
    )}
    fingerprint = (run["sha256"] + run["inputs_sha256"] + run["engine_sha256"]
                   + str(versions) + run["python"])
    check(run["id"] == digest(fingerprint.encode())[:16], "Run ID mismatch")
    check(run["seed"] == 25122026 and run["classes"] == ["down", "up"],
          "Unexpected seed or class order")
    check(run["levels"] is None and run["reserved_splits_opened"] == [],
          "Unexpected acceptance levels or reserved split access")
    check((run["source_rows"], run["market_rows"]) == (113184000, 73567800),
          "Unexpected source size or market prefix")
    with np.load(pack, allow_pickle=False) as arrays:
        meta = json.loads(str(arrays["info"]))
        np.testing.assert_array_equal(arrays["anchor"], np.arange(7200, 40870))
        check(all(np.isfinite(arrays[k]).all() for k in ("x", "ks", "controls", "close")),
              "Nonfinite feature package values")
    check(meta == read_json(directory / "provenance.json"), "Input provenance mismatch")
    check(meta["source_sha256"] == run["sha256"] == meta["plan"]["source_sha256"],
          "Inconsistent market source references")
    check(all(t["maturity_ms"] < t["first_ms"] for t in meta["origins"]),
          "Forecast input used an immature label")
    return run


def verify_splits(rows, splits, h):
    np.testing.assert_array_equal(rows.anchor, np.arange(34136, 40870))
    expected_utc = 1680307200000 + (rows.anchor.to_numpy() + 1) * 1800000
    actual_utc = pd.to_datetime(rows.utc, utc=True).astype("datetime64[ms, UTC]").astype("int64")
    np.testing.assert_array_equal(actual_utc, expected_utc)
    np.testing.assert_array_equal(rows.scored, (rows.anchor >= START) & (rows.sign != 0))
    check(rows.sign.isin([-1, 0, 1]).all() and rows.regime.isin([0, 1, 2]).all(),
          "Invalid sign or regime code")
    check(rows[POOL].gt(0).all().all() and rows[POOL].lt(1).all().all(),
          "Invalid model probability")
    np.testing.assert_array_equal(splits.block, np.arange(1, 5))
    for s, part in zip(splits.itertuples(), BLOCKS):
        expected_role = "calibration" if s.block == 1 else "evaluation"
        check(s.role == expected_role and (s.start, s.end) == (part[0], part[-1]),
              "Walk-forward block boundaries or role changed")
        gap = (s.start - s.fit_end) * 1800 - h
        check(s.fit_start == 7200 and s.fit_end <= s.start - GAP and gap >= 86400
              and s.embargo_s == gap, "Invalid training embargo")
        check(0 < s.n_fit <= s.fit_end - s.fit_start + 1, "Invalid training count")
        current = rows[rows.block == s.block]
        np.testing.assert_array_equal(current.anchor, part)
        check(pd.Timestamp(s.start_utc) == current.utc.iloc[0]
              and pd.Timestamp(s.end_utc) == current.utc.iloc[-1], "Split clock mismatch")
        counts = np.bincount(current.regime, minlength=3)
        np.testing.assert_array_equal(counts, [s.n_regime_0, s.n_regime_1, s.n_regime_2])
        check(s.tercile_1 < s.tercile_2, "Invalid regime boundaries")


def verify_mixture(rows, updates, h):
    expected = np.concatenate([part[::336] for part in BLOCKS[1:]])
    np.testing.assert_array_equal(updates.origin, expected)
    warmup = rows[rows.block == 1]
    check(warmup[["p4", "p5", "threshold"]].isna().all().all(),
          "Calibration block must have no fitted ensemble decisions")
    for (_, u), stop in zip(updates.iterrows(), np.r_[expected[1:], 40870]):
        check(u.through == stop - 1, "Missing or overlapping decision window")
        check((u.threshold_start - u.weights_end) * 1800 - h >= 86400
              and (u.origin - u.threshold_end) * 1800 - h >= 86400, "Update embargo violated")
        end = u.origin - GAP
        recent = end - 671
        for start, finish, field in [(max(34136, end - 2687), recent - GAP, "weights"),
                                     (recent, end, "threshold")]:
            sample = rows.loc[rows.anchor.between(start, finish) & (rows.sign != 0), "anchor"]
            check((sample.min(), sample.max(), len(sample)) ==
                  (u[field + "_start"], u[field + "_end"], u["n_" + field]),
                  f"Invalid {field} fitting window")
        segment = rows[rows.anchor.between(u.origin, u.through)]
        check((segment.block == u.block).all(), "Update crosses a block boundary")
        w = u[WEIGHTS].to_numpy(dtype=float)
        check((w >= 0).all() and (w > 0).sum() == u.active_models, "Invalid model weights")
        close(w.sum(), 1)
        close(segment[POOL].to_numpy() @ w, segment.p4)
        np.testing.assert_array_equal(segment.p4, segment.p5)
        check(np.min(np.abs(np.arange(88, 113) / 200 - u.threshold)) < 1e-12,
              "Threshold outside the calibration grid")
        close(segment.threshold, u.threshold)


def verify_score(rows, record):
    scored = rows[rows.scored]
    check(record.n == len(scored) and record.flats == len(rows) - len(scored),
          "Wrong denominator or flat count")
    y = (scored.sign > 0).astype(int)
    probability = scored[f"p{record.step}"]
    label = (probability >= (scored.threshold if record.step == 5 else 0.5)).astype(int)
    matrix = confusion_matrix(y, label, labels=[0, 1])
    np.testing.assert_array_equal(matrix.ravel(), [record.tn, record.fp, record.fn, record.tp])
    recall = recall_score(y, label, labels=[0, 1], average=None)
    f1 = f1_score(y, label, labels=[0, 1], average=None)
    close(recall, [record.recall_down, record.recall_up])
    close(f1, [record.f1_down, record.f1_up])
    close([f1.mean(), balanced_accuracy_score(y, label), recall.mean(), recall.min(),
           log_loss(y, probability)],
          [record.macro_f1, record.balanced_accuracy, record.recall_macro, record.recall_min,
           record.logloss])


def main(directory):
    run = verify_files(directory)
    predictions = pd.read_parquet(directory / "predictions.parquet")
    metrics, blocks, splits, updates = [
        pd.read_csv(directory / (name + ".csv"))
        for name in ("metrics", "blocks", "splits", "adaptation")
    ]
    check(tuple(map(len, (predictions, metrics, blocks, splits, updates))) ==
          (20202, 18, 54, 12, 54), "Unexpected row counts")
    for h in HORIZONS:
        rows = predictions[predictions.h == h]
        verify_splits(rows, splits[splits.h == h], h)
        verify_mixture(rows, updates[updates.h == h], h)
        evaluation = rows[rows.block > 1]
        summary = metrics[metrics.h == h].sort_values("step")
        np.testing.assert_array_equal(summary.step, np.arange(6))
        check(summary.method.tolist() == run["steps"], "Step names or order changed")
        for record in summary.itertuples():
            verify_score(evaluation, record)
            check(record.anchors == len(evaluation) and record.nonflat_coverage == 1,
                  "Unexpected number of anchors or incomplete coverage")
            parts = blocks[(blocks.h == h) & (blocks.step == record.step)].sort_values("block")
            np.testing.assert_array_equal(parts.block, [2, 3, 4])
            for part in parts.itertuples():
                verify_score(evaluation[evaluation.block == part.block], part)
        close(summary.delta_f1, summary.macro_f1 - summary.macro_f1.iloc[0])
        close(summary.vs_previous, summary.macro_f1.diff().fillna(0))
        close(summary.logloss_gain, summary.logloss.iloc[0] - summary.logloss)
        print(f"{h // 60} minutes | {int(evaluation.scored.sum()):,} nonflat cases | 6 steps checked")
    print("Verified file integrity, chronology, ensemble predictions and classification metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "results")
    main(parser.parse_args().directory)
