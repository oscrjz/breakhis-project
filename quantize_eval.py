"""Post-training static int8 quantization of saved MobileNetV2 checkpoints. No retraining.

For each checkpoint it rebuilds the exact test split the model was trained with, calibrates an int8 copy on
TRAINING images only, then compares the float model and its int8 copy on that test split:
  - the same metrics as train.py (balanced accuracy, AUROC, benign recall, patient accuracy, ...)
  - file size of the weights
  - CPU ms per image, float and int8 timed back to back in the same session
  - how many test predictions change between the two

Run from the repo root, on a CPU machine:
  python quantize_eval.py --data-dir "$DATA_DIR" --ckpt-dir "$CKPT_DIR" --out-dir "$OUT" \
      --runs e1_mobilenet_s0 e1_mobilenet_s1 e1_mobilenet_s2
"""
import argparse
import copy
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import quantization as tvq

from breakhis.data import BreakHisDataset, build_index, build_transforms, find_official_folds, make_split
from breakhis.metrics import compute_metrics
from breakhis.models import build_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--out-dir", default="quant")
    p.add_argument("--runs", nargs="+", required=True, help="checkpoint names without .pt")
    p.add_argument("--calib-n", type=int, default=200, help="training images used to calibrate (half per class)")
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--timing-rounds", type=int, default=5, help="alternating float/int8 timing rounds; median is reported")
    p.add_argument("--max-test", type=int, default=None, help="smoke test: use only this many test images")
    return p.parse_args()


def pick_backend():
    engines = torch.backends.quantized.supported_engines
    for b in ("fbgemm", "x86", "qnnpack"):
        if b in engines:
            return b
    raise SystemExit(f"No int8 CPU backend available: {engines}")


def split_rows(df_all, cfg, folds, which):
    """Rows of one split, rebuilt exactly as train.py / evaluate.py do (same logic as evaluate.test_split)."""
    df = df_all
    if cfg.get("magnification"):
        df = df[df["magnification"] == cfg["magnification"]].reset_index(drop=True)
    if cfg.get("limit"):
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), cfg["limit"] // 2), random_state=cfg["seed"])).reset_index(drop=True)
    split = make_split(df, cfg.get("split", "patient"), seed=cfg["seed"], fold=cfg.get("fold"),
                       folds=folds if cfg.get("fold") else None)
    return df[split.to_numpy() == which].reset_index(drop=True)


def make_loader(df, img_size, batch_size, workers):
    ds = BreakHisDataset(df, build_transforms(img_size, train=False))
    return DataLoader(ds, batch_size=batch_size, num_workers=workers)


def build_float(ck):
    """The float model exactly as evaluate.py builds it."""
    m = build_model(ck["model_name"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def build_quantizable(ck):
    """torchvision's quantization-ready MobileNetV2: same weights and layer names, plus quant/dequant stubs."""
    if ck["model_name"] != "mobilenet_v2":
        raise SystemExit(f"only mobilenet_v2 is supported, got {ck['model_name']}")
    m = tvq.mobilenet_v2(weights=None, quantize=False)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


@torch.no_grad()
def quantize(model, calib_loader, backend):
    """Fuse conv+BN+ReLU, observe activation ranges on calibration images, convert to int8."""
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(model).eval()
    m.fuse_model(is_qat=False)
    m.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(m, inplace=True)
    for x, _, _ in calib_loader:
        m(x)
    torch.ao.quantization.convert(m, inplace=True)
    return m


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs = np.zeros(len(loader.dataset), dtype=np.float32)
    for x, _, idx in loader:
        probs[idx.numpy()] = torch.softmax(model(x), 1)[:, 1].numpy()
    return probs


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


@torch.no_grad()
def ms_per_image(model, img_size, n=30, warmup=3):
    """Same protocol as train.cpu_ms_per_image: one image, 3 warm-ups, mean of 30 runs."""
    x = torch.randn(1, 3, img_size, img_size)
    for _ in range(warmup):
        model(x)
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    return (time.perf_counter() - t) / n * 1000


def timed_pair(float_model, int8_model, img_size, rounds):
    """Alternate float and int8 so both see the same machine load; report the median of each."""
    f, q = [], []
    for _ in range(rounds):
        f.append(ms_per_image(float_model.eval(), img_size))
        q.append(ms_per_image(int8_model.eval(), img_size))
    return statistics.median(f), statistics.median(q), f, q


def main():
    args = parse_args()
    torch.set_grad_enabled(False)
    backend = pick_backend()
    torch.backends.quantized.engine = backend
    print(f"torch {torch.__version__}, int8 backend {backend}, threads {torch.get_num_threads()}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df_all = build_index(args.data_dir)
    folds = find_official_folds(args.data_dir)
    summary = []

    for run in args.runs:
        ck = torch.load(Path(args.ckpt_dir) / f"{run}.pt", map_location="cpu")
        cfg = ck["args"]
        img = cfg.get("img_size", 224)
        test_df = split_rows(df_all, cfg, folds, "test")
        if args.max_test:
            test_df = test_df.sample(min(args.max_test, len(test_df)), random_state=0).reset_index(drop=True)
        train_df = split_rows(df_all, cfg, folds, "train")
        calib_df = train_df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.calib_n // 2), random_state=0)).reset_index(drop=True)
        assert not set(calib_df["path"]) & set(test_df["path"]), "calibration images overlap the test set"
        assert not set(calib_df["patient"]) & set(test_df["patient"]), "calibration patients overlap the test set"

        test_loader = make_loader(test_df, img, args.batch_size, args.num_workers)
        calib_loader = make_loader(calib_df, img, args.batch_size, args.num_workers)

        float_model = build_float(ck)
        int8_model = quantize(build_quantizable(ck), calib_loader, backend)

        y, pat = test_df["label"].to_numpy(), test_df["patient"].to_numpy()
        p_f, p_q = predict(float_model, test_loader), predict(int8_model, test_loader)
        m_f, m_q = compute_metrics(y, p_f, pat), compute_metrics(y, p_q, pat)
        ms_f, ms_q, all_f, all_q = timed_pair(float_model, int8_model, img, args.timing_rounds)
        rec = {
            "run": run, "seed": cfg["seed"], "backend": backend, "torch": torch.__version__,
            "threads": torch.get_num_threads(), "calib_images": len(calib_df),
            "calib_patients": int(calib_df["patient"].nunique()), "test_images": len(test_df),
            "float": m_f, "int8": m_q,
            "size_mb": {"float": size_mb(float_model), "int8": size_mb(int8_model)},
            "cpu_ms": {"float": ms_f, "int8": ms_q, "float_rounds": all_f, "int8_rounds": all_q},
            "prediction_agreement": float(((p_f >= 0.5) == (p_q >= 0.5)).mean()),
            "max_abs_prob_diff": float(np.abs(p_f - p_q).max()),
        }
        (out / f"quant_{run}.json").write_text(json.dumps(rec, indent=2))
        summary.append(rec)
        print(f"{run:20s} test {len(test_df):5d} | bal acc {m_f['balanced_accuracy']:.4f} -> {m_q['balanced_accuracy']:.4f}"
              f" | auroc {m_f['auroc']:.4f} -> {m_q['auroc']:.4f}"
              f" | size {rec['size_mb']['float']:.2f} -> {rec['size_mb']['int8']:.2f} MB"
              f" | cpu {ms_f:.1f} -> {ms_q:.1f} ms | same prediction {rec['prediction_agreement']:.4f}")

    (out / "quant_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
