r"""Fixed TranAD; compare MSE, Gauss-S and Gauss-D on SKAB other/6 and other/10.

Run from the existing Windows project with its virtual environment:
    .\.venv\Scripts\python.exe .\TranAD_Fixed_Scores_6_10\run_fixed_scores.py
All model/training/scoring settings are fixed below. Only --out is configurable.
No CNN, contrastive learning, clipping, test-label tuning or point adjustment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_skab_scores import evaluate, gaussian_scores, make_windows, new_directory
from vendor.tranad_core import TranAD

ROOT = Path(__file__).resolve().parent
FEATURES = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
            "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]
SETTINGS = {
    "features": FEATURES, "train_rows": 400, "validation_rows": 100,
    "seeds": [1, 2, 3], "window": 10, "epochs": 5, "batch_size": 128,
    "lr": .001, "optimizer": "AdamW", "weight_decay": 1e-5,
    "scheduler": {"step_size": 5, "gamma": .9}, "dtype": "float64",
    "device": "cpu", "cpu_threads": 2, "quantile": .99,
    "gauss_window_rows": 100, "gauss_std_ddof": 1, "gauss_std_floor": 1e-6,
    "methods": ["mse", "gauss_s", "gauss_d"],
}
HASHES = {
    "vendor/tranad_core.py": "6a554cffda187df3c0ca503af068cf44af66ccd96266ab3cab187aacfc7e9282",
    "compare_skab_scores.py": "dde81e6a5ca57516137d7ca0b4770736ad98b8dd8f57c26fd0e7bd1ed8315d28",
    "data/6.csv": "eb8f05622a62c855040ea358b87be35fb1a4a3720ba0610569bab384db4b6e04",
    "data/10.csv": "72683644f6f17689f619076a66a9ec02cbc0502bd669924c4c33951d1bdad9b0",
}


def model_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_case(case):
    path = ROOT/"data"/f"{case}.csv"
    frame = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    if "RateRMS" in frame and "Volume Flow RateRMS" not in frame:
        frame = frame.rename(columns={"RateRMS": "Volume Flow RateRMS"})
    times = pd.to_datetime(frame.datetime, errors="raise")
    values = frame[FEATURES].to_numpy(dtype=np.float64)
    labels = pd.to_numeric(frame.anomaly, errors="raise").to_numpy()
    if (times.isna().any() or times.duplicated().any() or not times.is_monotonic_increasing
            or not np.isfinite(values).all() or not np.isin(labels, [0, 1]).all()):
        raise ValueError(f"Invalid readings, timestamps or labels: {path}")
    cut = SETTINGS["train_rows"]+SETTINGS["validation_rows"]
    if len(frame) <= cut or labels[:cut].any():
        raise ValueError("Fixed first 400 training and next 100 validation rows must be normal. "
                         "The script will not use labels to select a different split.")
    return frame, times, values, labels.astype(int)


def train_once(scaled, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = TranAD(len(FEATURES)).double()
    if (model.batch != SETTINGS["batch_size"] or model.n_window != 10 or len(model.transformer_encoder.layers) != 1
            or len(model.transformer_decoder1.layers) != 1
            or len(model.transformer_decoder2.layers) != 1
            or model.transformer_encoder.layers[0].self_attn.num_heads != 8
            or model.transformer_encoder.layers[0].self_attn.embed_dim != 16
            or not isinstance(model.fcn[-1], torch.nn.Sigmoid)):
        raise ValueError("The fixed TranAD model architecture has changed.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"],
                                 weight_decay=SETTINGS["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, gamma=.9)
    n_train, cut = 400, 500
    windows = [torch.from_numpy(make_windows(part, 10)).transpose(0, 1)
               for part in (scaled[:n_train], scaled[n_train:cut], scaled[cut:])]
    history = []
    initial_hash = model_hash(model)
    updates = 0
    for epoch in range(5):
        model.train()
        total = 0.
        learning_rate = optimizer.param_groups[0]["lr"]
        alpha = 1/(epoch+1)
        for batch in windows[0].split(SETTINGS["batch_size"], dim=1):
            first, second = model(batch, batch[-1:])
            loss = (alpha*(first-batch[-1:]).square()
                    +(1-alpha)*(second-batch[-1:]).square()).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*batch.shape[1]
            updates += 1
        scheduler.step()
        history.append({"epoch": epoch+1, "reconstruction_loss": total/n_train,
                        "lr_used": learning_rate, "alpha": alpha})
        print(f"  Epoch {epoch+1}/5 | reconstruction {total/n_train:.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        reconstruction = np.concatenate([
            model(batch, batch[-1:])[1][0].numpy()
            for part in windows for batch in part.split(SETTINGS["batch_size"], dim=1)
        ])
    errors = (scaled-reconstruction)**2
    if not np.isfinite(errors).all() or updates != 20:
        raise ValueError("Non-finite errors or unexpected optimizer update count.")
    return model, errors, reconstruction, history, initial_hash, updates


def metrics_for(case, seed, method, score, threshold, labels, times):
    cut = 500
    y, t = labels[cut:], times.iloc[cut:].reset_index(drop=True)
    pred = score[cut:] > threshold
    metrics = evaluate(y, pred, score[cut:], t)
    event_rows = metrics.pop("events")
    starts = np.flatnonzero((y == 1) & np.r_[True, y[:-1] == 0])
    rising = pred & ~np.r_[False, pred[:-1]]
    ends = np.flatnonzero((y == 1) & np.r_[y[1:] == 0, True])
    details = []
    for index, (a, b, event) in enumerate(zip(starts, ends, event_rows), 1):
        new_hits = np.flatnonzero(rising[a:b+1])
        new_delay = float((t.iloc[a+int(new_hits[0])]-t.iloc[a]).total_seconds()) if len(new_hits) else None
        details.append({"case": case, "seed": seed, "method": method, "event": index,
                        **event, "alarm_active_at_preceding_sample": bool(a > 0 and pred[a-1]),
                        "first_new_alarm_delay_s": new_delay,
                        "left_censored_at_test_start": bool(a == 0)})
    fp = pred & (y == 0)
    row = {"case": case, "seed": seed, "method": method, "threshold": threshold,
           **metrics, "normal_points": int((y == 0).sum()), "anomalous_points": int((y == 1).sum()),
           "fp_segments": int((fp & ~np.r_[False, fp[:-1]]).sum()),
           "events_total": len(details), "events_hit": sum(e["detected"] for e in details),
           "events_with_prior_alarm": sum(e["alarm_active_at_preceding_sample"] for e in details),
           "first_hit_delay_s": details[0]["first_detection_delay_seconds"] if len(details) == 1 else None,
           "first_new_alarm_delay_s": details[0]["first_new_alarm_delay_s"] if len(details) == 1 else None,
           "fp_before_first_event": int(fp[:starts[0]].sum()) if len(starts) else None,
           "fp_after_last_event": int(fp[ends[-1]+1:].sum()) if len(ends) else None}
    return row, details, pred


def plot_case(frame, times, case, seed, scores, thresholds, out):
    seconds = (times-times.iloc[0]).dt.total_seconds().to_numpy()
    labels = frame.anomaly.to_numpy(dtype=int)
    starts = np.flatnonzero((labels == 1) & np.r_[True, labels[:-1] == 0])
    ends = np.flatnonzero((labels == 1) & np.r_[labels[1:] == 0, True])
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    feature = "Accelerometer1RMS" if case == "other_6" else "Volume Flow RateRMS"
    axes[0].plot(seconds, frame[feature], color="#087f8c", lw=.9)
    axes[0].set_ylabel(feature)
    for ax, (method, score) in zip(axes[1:], scores.items()):
        ax.plot(seconds, score, color="#087f8c", lw=.9)
        ax.axhline(thresholds[method], color="#c66728", linestyle="--", label="Validation q99 threshold")
        ax.set_yscale("symlog", linthresh=1.)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(method+"\n(symlog scale)")
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes:
        for a, b in zip(starts, ends):
            ax.axvspan(seconds[a], seconds[b+1] if b+1 < len(seconds) else seconds[b], color="#f38b82", alpha=.2)
        for split in [400, 500]:
            ax.axvline(seconds[split], color="gray", ls=":")
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Seconds since CSV start | red: labeled anomaly | gray: split boundaries")
    fig.suptitle(f"Fixed TranAD | {case} | seed {seed} | SAME model and errors for all three scoring methods")
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(out/"scores.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for relative, expected in HASHES.items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source file differs from the fixed experiment package: {relative}")
    out = args.out or new_directory(ROOT/"fixed_scores_results")
    if out.exists():
        raise ValueError(f"Output already exists: {out}")
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    protocol = {
        "settings": SETTINGS, "fixed_source_hashes": HASHES,
        "upstream_model_commit": "7ffb98d0c18189cc3d9ab732b4cb0278200a0af0",
        "skab_commit": "b2c0d46c2971dcbfe71e26087b6d231998bb91c2",
        "training_loss": "alpha*MSE(phase1,target)+(1-alpha)*MSE(phase2,target); alpha=1/(epoch+1)",
        "model_core": "byte-identical to existing SKAB adapter core; batch_size=128 matches the author model class",
        "scaler": "per-file training-only MinMax, no clipping; zero training span replaced with 1",
        "window_alignment": "includes scored row; first-row left padding independently within train/validation/test",
        "mse": "mean over 8 channel-wise phase-2 squared reconstruction errors",
        "gauss_s": "fit per-channel error mean/std on 400 TRAINING rows; -norm.logsf(z); sum over 8 channels",
        "gauss_d": "per-channel rolling 100 rows, current included, ddof=1; -norm.logsf(z); sum over 8 channels",
        "gauss_d_history": "causal training -> validation -> test history within each file; reset between files",
        "thresholds": "each method uses its OWN scores on rows 400:500, fixed quantile .99, prediction score > threshold",
        "evaluation": "test rows >=500 only; label-based retrospective evaluation, no point adjustment",
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__},
        "changes_and_limits": [
            "Compared to the last coverage experiment: return to per-file 400/100/rest splits; no cross-file normal-source model.",
            "Compared to previous per-file pilot: restore author class batch_size=128 (previously 32); other stated model/training settings retained.",
            "The author public code has dataset-dependent learning rates but no SKAB-specific preset; lr=.001 is our declared fixed SKAB setting.",
            "The current-row window alignment and split-independent padding are retained from our adapter, not an assertion of identical author preprocessing.",
            "Only MSE/Gauss-S/Gauss-D q99 are evaluated. No contrastive loss, CNN, tail-p, q99.5, validation-max, MAML or POT.",
            "Author public model with SKAB data/threshold adapter, not a full original-paper reproduction.",
            "Three seeds rerun the same two events; they are not six independent fault events.",
            "Equal validation quantile does not guarantee equal false-positive rates on test data.",
            "First hit delay can appear short when an alarm was already active. Inspect the prior-alarm flag and first NEW alarm delay.",
            "FP segments count consecutive false-positive rows, not operational notifications.",
            "Inputs/scoring history use no future values; no test-label-based setting selection.",
            "Plots use symlog only for display. Saved scores, thresholds and evaluation are untransformed.",
            "Single-file results do not establish performance on all SKAB or all small persistent drift faults.",
        ],
        "models": [],
    }
    rows, events = [], []
    print("FIXED TranAD | other/6 and other/10 | seeds 1/2/3 | CPU float64", flush=True)
    print("Each file: first 400 normal train, next 100 normal validation, remainder test.", flush=True)
    print("Window 10 | batch 128 (author class default) | 5 epochs | AdamW lr=0.001 weight_decay=0.00001", flush=True)
    print("Only MSE/Gauss-S/Gauss-D | each threshold=its own validation q99 | NO contrast or point adjustment", flush=True)
    for number in [6, 10]:
        case = f"other_{number}"
        frame, times, raw, labels = load_case(number)
        minimum = raw[:400].min(axis=0)
        span = np.ptp(raw[:400], axis=0)
        span[span == 0] = 1
        scaled = (raw-minimum)/span
        print(f"CASE {case} | rows {len(frame)} | 400/100/{len(frame)-500} | test anomalies {labels[500:].sum()}", flush=True)
        for seed in SETTINGS["seeds"]:
            print(f"MODEL {case} | seed {seed}", flush=True)
            folder = out/f"{case}_seed_{seed}"
            folder.mkdir()
            started = time.perf_counter()
            model, errors, reconstruction, history, initial_hash, updates = train_once(scaled, seed)
            training_inference_seconds = time.perf_counter()-started
            trained_hash = model_hash(model)
            static, dynamic = gaussian_scores(errors, 400, long_window=100)
            scores = {"mse": errors.mean(axis=1), "gauss_s": static.sum(axis=1), "gauss_d": dynamic.sum(axis=1)}
            thresholds = {method: float(np.quantile(score[400:500], .99)) for method, score in scores.items()}
            points = frame.copy()
            points["split"] = ["train"]*400+["validation"]*100+["test"]*(len(frame)-500)
            for j, feature in enumerate(FEATURES):
                points[feature+"_squared_error"] = errors[:, j]
                points[feature+"_reconstruction_raw"] = reconstruction[:, j]*span[j]+minimum[j]
                points[feature+"_gauss_s"] = static[:, j]
                points[feature+"_gauss_d"] = dynamic[:, j]
            for method, score in scores.items():
                if not np.isfinite(score[400:]).all() or not np.isfinite(thresholds[method]):
                    raise ValueError(f"Non-finite validation/test scores: {method}")
                row, details, prediction = metrics_for(case, seed, method, score, thresholds[method], labels, times)
                rows.append(row)
                events.extend(details)
                points[method+"_score"] = score
                points[method+"_threshold"] = thresholds[method]
                points[method+"_pred"] = pd.array([pd.NA]*500+prediction.astype(int).tolist(), dtype="Int64")
                print(f"  {method:7s} | TP {row['tp']} FP {row['fp']} TN {row['tn']} FN {row['fn']}"
                      f" | FPR {100*row['normal_false_positive_rate']:.3f}% | recall {row['recall']:.3f}"
                      f" | first hit {row['first_hit_delay_s']} s | prior alarm {row['events_with_prior_alarm']}", flush=True)
            if model_hash(model) != trained_hash:
                raise ValueError("Model weights changed during scoring comparison.")
            points.to_csv(folder/"point_scores.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(history).to_csv(folder/"training.csv", index=False)
            np.savez(folder/"scaler.npz", minimum=minimum, span=span, features=FEATURES)
            config = {**SETTINGS, "seed": seed, "case": case,
                      "split_rows": {"train": 400, "validation": 100, "test": len(frame)-500},
                      "thresholds": thresholds}
            torch.save({"state_dict": model.state_dict(), "config": config}, folder/"model.pt")
            protocol["models"].append({"case": case, "seed": seed, "initial_state_sha256": initial_hash,
                                       "trained_state_sha256": trained_hash, "optimizer_updates": updates,
                                       "training_and_inference_seconds": training_inference_seconds})
            pd.DataFrame(rows).to_csv(out/"comparison_by_seed.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(events).to_csv(out/"event_details.csv", index=False, encoding="utf-8-sig")
            (out/"protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
            plot_case(frame, times, case, seed, scores, thresholds, folder)
    result = pd.DataFrame(rows)
    means = result.groupby(["case", "method"], sort=False).agg(
        runs=("seed", "count"), mean_fp=("fp", "mean"), mean_fpr=("normal_false_positive_rate", "mean"),
        mean_point_recall=("recall", "mean"), mean_point_f1=("f1", "mean"),
        mean_event_recall=("event_recall", "mean"),
        mean_first_hit_delay_s_detected_only=("first_hit_delay_s", "mean"),
        min_first_hit_delay_s=("first_hit_delay_s", "min"), max_first_hit_delay_s=("first_hit_delay_s", "max"),
        runs_with_prior_alarm=("events_with_prior_alarm", "sum"),
        mean_fp_segments=("fp_segments", "mean"),
    ).reset_index()
    means.to_csv(out/"comparison_mean.csv", index=False, encoding="utf-8-sig")
    print("\nMEANS OVER THREE SEEDS (same two files; seeds are repeated runs):")
    print(means.to_string(index=False))
    print(f"Saved results to: {out.resolve()}")
    print("PASS: 6 trained models, 18 scoring evaluations; fixed TranAD and validation-only q99 thresholds.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError) as exc:
        sys.exit(f"ERROR: {exc}")
