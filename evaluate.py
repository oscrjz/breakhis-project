"""Extra analysis on saved checkpoints. No retraining.

For each checkpoint it rebuilds the exact test split the model was trained with, then writes:
  <out-dir>/per_magnification.csv and .md   balanced accuracy and recalls at 40X, 100X, 200X, 400X
  <out-dir>/confusion.csv and .md           true/false positives and negatives per run
  <out-dir>/predictions_<run>.csv           one row per test image
  <out-dir>/tta.csv and .md                 the same metrics with test-time augmentation, if --tta is given
  <out-dir>/gradcam_<run>.png               Grad-CAM heatmaps for a few test images, for --gradcam runs

Examples
  python evaluate.py --data-dir "$DATA_DIR" --ckpt-dir "$SAVE/checkpoints" --out-dir "$SAVE/eval"
  python evaluate.py --data-dir "$DATA_DIR" --ckpt-dir "$SAVE/checkpoints" --out-dir "$SAVE/eval" \
      --runs e1_mobilenet_s0 e2_resnet50_s0 e6_stain_s0 --gradcam e1_mobilenet_s0 e6_stain_s0 --tta
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from breakhis.data import BreakHisDataset, build_index, build_transforms, find_official_folds, make_split
from breakhis.metrics import compute_metrics
from breakhis.models import build_model

MAGS = [40, 100, 200, 400]
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--out-dir", default="eval")
    p.add_argument("--runs", nargs="*", default=None, help="run names to evaluate; default = every .pt in --ckpt-dir")
    p.add_argument("--gradcam", nargs="*", default=[], help="run names to draw Grad-CAM heatmaps for")
    p.add_argument("--gradcam-n", type=int, default=4, help="images per row in the Grad-CAM figure")
    p.add_argument("--tta", action="store_true", help="also evaluate with test-time augmentation (8 flips/rotations)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def test_split(df_all, cfg, folds):
    """Rebuild the test set exactly as train.py did for this run."""
    df = df_all
    if cfg.get("magnification"):
        df = df[df["magnification"] == cfg["magnification"]].reset_index(drop=True)
    if cfg.get("limit"):
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), cfg["limit"] // 2), random_state=cfg["seed"])).reset_index(drop=True)
    split = make_split(df, cfg.get("split", "patient"), seed=cfg["seed"], fold=cfg.get("fold"),
                       folds=folds if cfg.get("fold") else None)
    return df[split.to_numpy() == "test"].reset_index(drop=True)


def dihedral(x, k):
    """k in 0..7: rotate by 90*k degrees, flipped horizontally for k >= 4."""
    if k >= 4:
        x = torch.flip(x, dims=[3])
    return torch.rot90(x, k % 4, dims=[2, 3])


@torch.no_grad()
def predict(model, loader, device, tta=False):
    model.eval()
    probs = np.zeros(len(loader.dataset), dtype=np.float32)
    for x, _, idx in loader:
        x = x.to(device)
        views = range(8) if tta else [0]
        p = torch.stack([torch.softmax(model(dihedral(x, k)), 1)[:, 1] for k in views]).mean(0)
        probs[idx.numpy()] = p.cpu().numpy()
    return probs


def recall(y, pred, cls):
    m = y == cls
    return float((pred[m] == cls).mean()) if m.any() else float("nan")


def per_mag_rows(run, df, prob):
    rows = []
    pred = (prob >= 0.5).astype(int)
    y = df["label"].to_numpy()
    for mag in MAGS + ["all"]:
        m = np.ones(len(df), bool) if mag == "all" else (df["magnification"].to_numpy() == mag)
        if not m.any():
            continue
        rb, rm = recall(y[m], pred[m], 0), recall(y[m], pred[m], 1)
        rows.append({"run": run, "magnification": mag, "images": int(m.sum()),
                     "balanced_accuracy": np.nanmean([rb, rm]), "benign_recall": rb, "malignant_recall": rm})
    return rows


def confusion_row(run, y, prob):
    pred = (prob >= 0.5).astype(int)
    # malignant = positive class
    return {"run": run,
            "true_benign": int(((y == 0) & (pred == 0)).sum()), "benign_called_malignant": int(((y == 0) & (pred == 1)).sum()),
            "malignant_called_benign": int(((y == 1) & (pred == 0)).sum()), "true_malignant": int(((y == 1) & (pred == 1)).sum())}


def gradcam_layer(model, name):
    if name == "resnet50":
        return model.layer4[-1]
    return model.features[-1]  # mobilenet_v2 and efficientnet_b0


def gradcam(model, layer, x, target):
    """Grad-CAM for a batch x and target class indices. Returns heatmaps in [0, 1] at input size."""
    acts, grads = {}, {}

    def keep(module, inputs, output):
        acts["a"] = output
        output.register_hook(lambda g: grads.__setitem__("g", g))

    handle = layer.register_forward_hook(keep)
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model(x)
        logits.gather(1, target.view(-1, 1)).sum().backward()
    handle.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy()


def draw_gradcam(run, model, name, df, prob, tf, device, n, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = (prob >= 0.5).astype(int)
    y = df["label"].to_numpy()
    rng = np.random.default_rng(0)
    groups = [("Benign, correct", (y == 0) & (pred == 0)), ("Malignant, correct", (y == 1) & (pred == 1)),
              ("Benign, called malignant", (y == 0) & (pred == 1)), ("Malignant, called benign", (y == 1) & (pred == 0))]
    groups = [(t, np.flatnonzero(m)) for t, m in groups if m.any()]
    fig, axes = plt.subplots(2 * len(groups), n, figsize=(2.2 * n, 2.3 * 2 * len(groups)), squeeze=False)
    model.eval()
    layer = gradcam_layer(model, name)
    ds = BreakHisDataset(df, tf)
    for gi, (title, idxs) in enumerate(groups):
        pick = rng.choice(idxs, size=min(n, len(idxs)), replace=False)
        x = torch.stack([ds[i][0] for i in pick]).to(device)
        cams = gradcam(model, layer, x, torch.as_tensor(pred[pick], device=device))
        for j in range(n):
            a_img, a_cam = axes[2 * gi, j], axes[2 * gi + 1, j]
            a_img.axis("off")
            a_cam.axis("off")
            if j >= len(pick):
                continue
            img = np.clip(x[j].detach().cpu().numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1)
            a_img.imshow(img)
            a_cam.imshow(img)
            a_cam.imshow(cams[j], cmap="jet", alpha=0.45)
            r = df.iloc[pick[j]]
            a_img.set_title(f"{r['subtype']} {r['magnification']}X, p={prob[pick[j]]:.2f}", fontsize=7)
        axes[2 * gi, 0].text(-0.08, 0.5, title, transform=axes[2 * gi, 0].transAxes, rotation=90,
                             ha="right", va="center", fontsize=8)
    fig.suptitle(f"Grad-CAM, {run}. Top row of each pair: image. Bottom row: regions that drove the prediction.",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(Path(args.ckpt_dir).glob("*.pt"))
    if args.runs:
        ckpts = [c for c in ckpts if c.stem in set(args.runs)]
        missing = set(args.runs) - {c.stem for c in ckpts}
        if missing:
            print("Not found, skipped:", sorted(missing))
    if not ckpts:
        raise SystemExit(f"No checkpoints found in {args.ckpt_dir}")

    df_all = build_index(args.data_dir)
    folds = find_official_folds(args.data_dir)
    mag_rows, conf_rows, tta_rows = [], [], []

    for ck_path in ckpts:
        run = ck_path.stem
        ck = torch.load(ck_path, map_location=device)
        cfg = ck["args"]
        name = ck["model_name"]
        df = test_split(df_all, cfg, folds)
        tf = build_transforms(cfg.get("img_size", 224), train=False)
        loader = DataLoader(BreakHisDataset(df, tf), batch_size=args.batch_size, num_workers=args.num_workers)
        model = build_model(name, pretrained=False).to(device)
        model.load_state_dict(ck["state_dict"])

        prob = predict(model, loader, device)
        y = df["label"].to_numpy()
        base = compute_metrics(y, prob, df["patient"].to_numpy())
        print(f"{run:22s} test images {len(df):5d}  balanced acc {base['balanced_accuracy']:.3f}  auroc {base['auroc']:.3f}")
        df.assign(prob_malignant=prob, pred=(prob >= 0.5).astype(int)).drop(columns=["path"]).to_csv(
            out / f"predictions_{run}.csv", index=False)
        mag_rows += per_mag_rows(run, df, prob)
        conf_rows.append(confusion_row(run, y, prob))

        if args.tta:
            prob_t = predict(model, loader, device, tta=True)
            t = compute_metrics(y, prob_t, df["patient"].to_numpy())
            tta_rows.append({"run": run, **{f"{k}": base[k] for k in ("balanced_accuracy", "auroc", "macro_f1")},
                             **{f"{k}_tta": t[k] for k in ("balanced_accuracy", "auroc", "macro_f1", "benign_recall",
                                                             "malignant_recall", "patient_accuracy")}})
            print(f"{'':22s} with TTA: balanced acc {t['balanced_accuracy']:.3f}  auroc {t['auroc']:.3f}")

        if run in set(args.gradcam):
            draw_gradcam(run, model, name, df, prob, tf, device, args.gradcam_n, out / f"gradcam_{run}.png")
            print(f"{'':22s} saved {out / f'gradcam_{run}.png'}")

    mags = pd.DataFrame(mag_rows)
    mags.to_csv(out / "per_magnification.csv", index=False)
    wide = mags.pivot(index="run", columns="magnification", values="balanced_accuracy")
    wide = wide[[c for c in MAGS + ["all"] if c in wide.columns]]
    wide.columns = [f"{c}X" if c != "all" else "all" for c in wide.columns]
    md = "Balanced accuracy by magnification\n\n" + wide.round(3).to_markdown()
    (out / "per_magnification.md").write_text(md + "\n")
    print("\n" + md)

    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out / "confusion.csv", index=False)
    md = "Confusion counts on test images (malignant = positive)\n\n" + conf.to_markdown(index=False)
    (out / "confusion.md").write_text(md + "\n")
    print("\n" + md)

    if tta_rows:
        tta = pd.DataFrame(tta_rows)
        tta.to_csv(out / "tta.csv", index=False)
        md = "Test-time augmentation\n\n" + tta.round(3).to_markdown(index=False)
        (out / "tta.md").write_text(md + "\n")
        print("\n" + md)


if __name__ == "__main__":
    main()
