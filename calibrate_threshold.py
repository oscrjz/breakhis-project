"""Post-hoc decision threshold and test-time augmentation on saved checkpoints. No retraining.

For each run it rebuilds the exact validation and test sets that train.py used, then:
  1. predicts the probability of malignant for every validation and test image,
     once plainly and once averaged over 8 flips and rotations (TTA),
  2. picks the decision threshold that maximizes balanced accuracy on the VALIDATION set,
  3. applies that one threshold to the TEST set, which is never used for any choice.

Writes to --out-dir:
  calibration_runs.csv     one row per run and variant (base, tta, thr, tta_thr)
  calibration_summary.md   mean and sample standard deviation over seeds per experiment and variant
  probs_<run>.npz          validation and test probabilities, so the table can be rebuilt without a GPU

Example
  python calibrate_threshold.py --data-dir "$DATA_DIR" --ckpt-dir "$SAVE/checkpoints" --out-dir "$SAVE/calibration"
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

from breakhis.data import BreakHisDataset, build_index, build_transforms, find_official_folds, make_split
from breakhis.metrics import compute_metrics
from breakhis.models import build_model

DEFAULT_RUNS = [f"{e}_s{s}" for e in ["e1_mobilenet", "e2_resnet50", "e3_weighted", "e4_oversample",
                                      "e6_stain", "e7_distill", "e8_distill_stain"] for s in (0, 1, 2)]
GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--out-dir", default="calibration")
    p.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def val_test_split(df_all, cfg, folds):
    """Rebuild the validation and test sets exactly as train.py did for this run."""
    df = df_all
    if cfg.get("magnification"):
        df = df[df["magnification"] == cfg["magnification"]].reset_index(drop=True)
    split = make_split(df, cfg.get("split", "patient"), seed=cfg["seed"], fold=cfg.get("fold"),
                       folds=folds if cfg.get("fold") else None).to_numpy()
    return (df[split == "val"].reset_index(drop=True), df[split == "test"].reset_index(drop=True))


def dihedral(x, k):
    if k >= 4:
        x = torch.flip(x, dims=[3])
    return torch.rot90(x, k % 4, dims=[2, 3])


@torch.no_grad()
def predict(model, loader, device):
    """Returns plain probabilities and 8-view TTA probabilities from one pass over the images."""
    model.eval()
    plain = np.zeros(len(loader.dataset), dtype=np.float32)
    tta = np.zeros(len(loader.dataset), dtype=np.float32)
    for x, _, idx in loader:
        x = x.to(device)
        views = torch.stack([torch.softmax(model(dihedral(x, k)), 1)[:, 1] for k in range(8)])
        plain[idx.numpy()] = views[0].cpu().numpy()
        tta[idx.numpy()] = views.mean(0).cpu().numpy()
    return plain, tta


def best_threshold(y, prob):
    """Threshold with the highest balanced accuracy. Ties go to the threshold closest to 0.5."""
    scores = np.array([balanced_accuracy_score(y, (prob >= t).astype(int)) for t in GRID])
    best = np.flatnonzero(np.isclose(scores, scores.max()))
    return float(GRID[best[np.argmin(np.abs(GRID[best] - 0.5))]])


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df_all = build_index(args.data_dir)
    folds = find_official_folds(args.data_dir)
    rows = []

    for run in args.runs:
        ck_path = Path(args.ckpt_dir) / f"{run}.pt"
        npz = out / f"probs_{run}.npz"
        if not ck_path.exists():
            print(f"{run}: no checkpoint, skipped")
            continue
        ck = torch.load(ck_path, map_location=device)
        cfg = ck["args"]
        if cfg.get("split", "patient") != "patient":
            print(f"{run}: not a patient-level split, skipped")
            continue
        val, test = val_test_split(df_all, cfg, folds)
        if npz.exists():
            d = np.load(npz)
            vp, vt, tp, tt = d["val_plain"], d["val_tta"], d["test_plain"], d["test_tta"]
            print(f"{run}: loaded saved probabilities")
        else:
            model = build_model(ck["model_name"], pretrained=False).to(device)
            model.load_state_dict(ck["state_dict"])
            tf = build_transforms(cfg.get("img_size", 224), train=False)
            mk = lambda d: DataLoader(BreakHisDataset(d, tf), batch_size=args.batch_size, num_workers=args.num_workers)
            vp, vt = predict(model, mk(val), device)
            tp, tt = predict(model, mk(test), device)
            np.savez(npz, val_plain=vp, val_tta=vt, test_plain=tp, test_tta=tt)
            print(f"{run}: predicted {len(val)} validation and {len(test)} test images")

        yv, yt, pt = val["label"].to_numpy(), test["label"].to_numpy(), test["patient"].to_numpy()
        thr_plain, thr_tta = best_threshold(yv, vp), best_threshold(yv, vt)
        for variant, prob, thr in [("base", tp, 0.5), ("tta", tt, 0.5), ("thr", tp, thr_plain), ("tta_thr", tt, thr_tta)]:
            m = compute_metrics(yt, prob, pt, threshold=thr)
            rows.append({"run": run, "experiment": re.sub(r"_s\d+$", "", run), "seed": cfg["seed"],
                         "variant": variant, "threshold": thr, **m})
        r = rows[-4:]
        print(f"   test bal. acc.  base {r[0]['balanced_accuracy']:.3f}   tta {r[1]['balanced_accuracy']:.3f}   "
              f"thr {r[2]['balanced_accuracy']:.3f} (t={thr_plain:.2f})   tta+thr {r[3]['balanced_accuracy']:.3f} (t={thr_tta:.2f})")

    if not rows:
        raise SystemExit("Nothing evaluated.")
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration_runs.csv", index=False)
    cols = ["balanced_accuracy", "auroc", "benign_recall", "malignant_recall", "macro_f1",
            "patient_recognition_rate", "patient_accuracy"]
    g = df.groupby(["experiment", "variant"], sort=False)
    summ = g[cols].agg(["mean", "std"])
    table = pd.DataFrame({"runs": g.size()})
    table["thresholds"] = g["threshold"].apply(lambda s: ", ".join(f"{t:.2f}" for t in s))
    for c in cols:
        table[c] = [f"{m:.3f} ± {s:.3f}" if pd.notna(s) else f"{m:.3f}"
                    for m, s in zip(summ[(c, "mean")], summ[(c, "std")])]
    md = table.reset_index().to_markdown(index=False)
    (out / "calibration_summary.md").write_text(md + "\n")
    print("\n" + md)
    # Per-seed balanced accuracy, to see whether a change helps on every split and not only on average
    piv = df.pivot_table(index=["experiment", "seed"], columns="variant", values="balanced_accuracy")
    piv = piv[[c for c in ["base", "tta", "thr", "tta_thr"] if c in piv.columns]]
    print("\nBalanced accuracy per seed\n" + piv.round(3).to_markdown())


if __name__ == "__main__":
    main()