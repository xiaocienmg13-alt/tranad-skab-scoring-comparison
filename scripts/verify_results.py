"""Validate the checked-in result tables without training or changing parameters."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT/"results/reference"
protocol = json.loads((REF/"protocol.json").read_text(encoding="utf-8"))
for name, digest in protocol["fixed_source_hashes"].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
assert protocol["settings"]["batch_size"] == 128
assert len(protocol["models"]) == 6
assert all(row["optimizer_updates"] == 20 for row in protocol["models"])
summary = pd.read_csv(REF/"comparison_by_seed.csv")
assert len(summary) == 18
assert not summary.duplicated(["case", "seed", "method"]).any()
for case, seed in summary[["case", "seed"]].drop_duplicates().itertuples(index=False):
    f = pd.read_csv(REF/f"{case}_seed_{seed}/point_scores.csv")
    assert f.split.iloc[:400].eq("train").all()
    assert f.split.iloc[400:500].eq("validation").all()
    assert f.split.iloc[500:].eq("test").all()
    assert f.anomaly.iloc[:500].eq(0).all()
    y = f.anomaly.iloc[500:].to_numpy(dtype=bool)
    for method in ["mse", "gauss_s", "gauss_d"]:
        row = summary.loc[(summary.case == case) & (summary.seed == seed) & (summary.method == method)].iloc[0]
        threshold = float(np.quantile(f[f"{method}_score"].iloc[400:500], .99))
        np.testing.assert_allclose(threshold, row.threshold, rtol=1e-12)
        prediction = f[f"{method}_score"].iloc[500:].to_numpy() > threshold
        np.testing.assert_array_equal(prediction.astype(int), f[f"{method}_pred"].iloc[500:].to_numpy())
        assert int((prediction & y).sum()) == row.tp
        assert int((prediction & ~y).sum()) == row.fp
        assert int((~prediction & ~y).sum()) == row.tn
        assert int((~prediction & y).sum()) == row.fn
        np.testing.assert_allclose(row.normal_false_positive_rate, row.fp/(row.fp+row.tn), rtol=1e-12)
        np.testing.assert_allclose(row.recall, row.tp/(row.tp+row.fn), rtol=1e-12)
means = pd.read_csv(REF/"comparison_mean.csv")
for row in means.itertuples(index=False):
    selected = summary.loc[(summary.case == row.case) & (summary.method == row.method)]
    assert len(selected) == 3
    for expected, column in [(row.mean_fp, "fp"), (row.mean_fpr, "normal_false_positive_rate"),
                             (row.mean_point_recall, "recall"), (row.mean_point_f1, "f1"),
                             (row.mean_first_hit_delay_s_detected_only, "first_hit_delay_s")]:
        np.testing.assert_allclose(expected, selected[column].mean(), rtol=1e-12)
print("PASS: fixed source hashes, splits, 18 confusion matrices, validation thresholds and six mean rows verified.")
