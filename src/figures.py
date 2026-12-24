"""Report figures: learning curves, confusion matrices, comparison bars, Grad-CAM,
misclassified examples and the leakage-audit montage. All read saved run artefacts; nothing retrains."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import common as C
from plotstyle import apply_style, PALETTE, CLASS_COLORS, TRAIN_C, VAL_C

FIG = C.ROOT / "reports" / "figures"
SHORT = ["comm.", "green.", "obliq.", "spiral", "transv.", "no_frac"]


def run_info(run: str) -> str:
    """One-line protocol summary from the saved config / result (used under every learning-curve figure)."""
    cfg = json.loads((C.RUNS / run / "config.json").read_text())
    vr = json.loads((C.RUNS / run / "val_result.json").read_text())
    ema = f"; weights evaluated as EMA ({cfg['ema']})" if cfg.get("ema") else ""
    return (f"best epoch {vr['best_epoch']} (checkpoint) of {vr['epochs_completed']} run; budget {cfg['epochs']} epochs; "
            f"early stopping patience {cfg['patience']} on validation accuracy{ema}. Training accuracy/loss are measured "
            f"in evaluation mode on a fixed 1,000-crop training subset.")


def learning_curves(run: str, out, title: str | None = None):
    apply_style()
    h = pd.read_csv(C.RUNS / run / "history.csv")
    best = json.loads((C.RUNS / run / "val_result.json").read_text())["best_epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    ax = axes[0]
    ax.plot(h.epoch, 100 * h.train_acc, color=TRAIN_C, label="Train (eval mode, 1,000-crop subset)")
    if "train_aug_acc" in h and (h.train_aug_acc > 0).any():
        ax.plot(h.epoch, 100 * h.train_aug_acc, color=TRAIN_C, ls=":", lw=1, label="Train (augmented batches)")
    ax.plot(h.epoch, 100 * h.val_acc, color=VAL_C, label="Validation (cleaned)")
    ax.axvline(best, color="#888", ls="--", lw=1, label=f"Best epoch ({best})")
    ax.set_ylim(min(10, ax.get_ylim()[0]), 104)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.set_title("Accuracy")
    ax = axes[1]
    ax.plot(h.epoch, h.train_loss, color=TRAIN_C)
    ax.plot(h.epoch, h.train_aug_loss, color=TRAIN_C, ls=":", lw=1)
    ax.plot(h.epoch, h.val_loss, color=VAL_C)
    ax.axvline(best, color="#888", ls="--", lw=1)
    vmin = int(h.epoch[h.val_loss.idxmin()])
    ax.plot([vmin], [h.val_loss.min()], "o", color=VAL_C, ms=4)
    ax.annotate(f"min val. loss (ep. {vmin})", (vmin, h.val_loss.min()), textcoords="offset points", xytext=(4, -11), fontsize=7, color="#555")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss"); ax.set_title("Loss")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.5, 0.005, run_info(run), ha="center", va="bottom", fontsize=6.8, color="#555", wrap=True)
    if title:
        fig.suptitle(title, fontweight="bold", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(out); plt.close(fig)


def compare_curves(runs: dict, out, title="Validation curves of the selected models (same cleaned validation set)"):
    """Overlay validation accuracy and loss of several runs; a dot marks each run's checkpointed (best) epoch."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for c, (label, run) in enumerate(runs.items()):
        h = pd.read_csv(C.RUNS / run / "history.csv")
        vr = json.loads((C.RUNS / run / "val_result.json").read_text())
        b = vr["best_epoch"]; hb = h[h.epoch == b].iloc[0]
        col = PALETTE[c % len(PALETTE)]
        axes[0].plot(h.epoch, 100 * h.val_acc, color=col, lw=1.3, label=f"{label} (best ep. {b} of {vr['epochs_completed']})")
        axes[0].plot([b], [100 * hb.val_acc], "o", color=col, ms=5)
        axes[1].plot(h.epoch, h.val_loss, color=col, lw=1.3)
        axes[1].plot([b], [hb.val_loss], "o", color=col, ms=5)
    axes[0].set_title("Validation accuracy"); axes[0].set_ylabel("Accuracy (%)"); axes[0].set_xlabel("Epoch")
    axes[1].set_title("Validation loss"); axes[1].set_ylabel("Cross-entropy loss"); axes[1].set_xlabel("Epoch")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(runs), fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.5, 0.005, "Dots = checkpointed epoch. Budget 150 epochs; patience 30 (baseline, plain fine-tuning) or 40 (regularised). "
             "Recipes differ (augmentation, EMA weights for the regularised run), so curve shapes, not exact values, are compared.",
             ha="center", va="bottom", fontsize=6.8, color="#555")
    fig.suptitle(title, fontweight="bold", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(out); plt.close(fig)


def confusion(cm_csv, out, title="Confusion matrix (row-normalised)"):
    apply_style()
    cm = pd.read_csv(cm_csv, index_col=0).values
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{100 * norm[i, j]:.0f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else "#222")
    ax.set_xticks(range(6), SHORT, rotation=30); ax.set_yticks(range(6), SHORT)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def bars(labels, values, out, ylabel, title, highlight=None, fmt="{:.1f}", errors=None, ylim=None, ref=None):
    apply_style()
    fig, ax = plt.subplots(figsize=(max(5.5, 0.95 * len(labels) + 2), 3.4))
    cols = [PALETTE[1] if (highlight is not None and i in highlight) else PALETTE[0] for i in range(len(labels))]
    yerr = None
    if errors is not None:
        yerr = np.array([[v - lo for v, (lo, hi) in zip(values, errors)], [hi - v for v, (lo, hi) in zip(values, errors)]])
    ax.bar(range(len(labels)), values, color=cols, yerr=yerr, capsize=3, error_kw=dict(lw=0.8, ecolor="#444"))
    for i, v in enumerate(values):
        ax.text(i, v + (0.8 if ylim is None else (ylim[1] - ylim[0]) * 0.015) + (0 if yerr is None else yerr[1][i]),
                fmt.format(v), ha="center", fontsize=8.5)
    if ref is not None:
        ax.axhline(ref[0], color="#888", ls="--", lw=1); ax.text(len(labels) - 0.5, ref[0] + 0.5, ref[1], ha="right", fontsize=7.5, color="#555")
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def per_class_bars(per_class: dict[str, pd.DataFrame], out, metric="f1-score", title="Per-class F1 (cleaned test)"):
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 3.9))
    n = len(per_class); w = 0.8 / n
    for k, (name, df) in enumerate(per_class.items()):
        vals = df.loc[C.CLASSES, metric].values
        ax.bar(np.arange(6) + (k - (n - 1) / 2) * w, vals, w, label=name, color=PALETTE[k % len(PALETTE)])
    ax.set_xticks(range(6), C.CLASSES); ax.set_ylabel(metric); ax.set_ylim(0, 1); ax.set_title(title)
    # legend below the axes so it never covers bars
    ax.legend(fontsize=7.5, ncol=min(n, 3), loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


# ---------------------------------------------------------------------------------- Grad-CAM
def gradcam(model, x_norm, target=None):
    """Grad-CAM on the last spatial feature map of a timm CNN (forward_features -> forward_head)."""
    model.eval()
    feats = model.forward_features(x_norm)
    feats.retain_grad()
    logits = model.forward_head(feats)
    cls = logits.argmax(1) if target is None else target
    logits.gather(1, cls.view(-1, 1)).sum().backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x_norm.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return cam[:, 0].detach().cpu().numpy(), F.softmax(logits, 1).detach().cpu().numpy()


def gradcam_grid(run: str, split: str, out, n_per_class=2, seed=0, only_errors=False, clean=True):
    from evaluate import load_run
    apply_style()
    dev = torch.device("cuda")
    model, norm, a = load_run(run, dev)
    model.float()
    d = C.load_cache(a["size"])
    m = (d["split"] == split) & (~d["quarantined"] if clean else True)
    X, y = d["images"][m], d["labels"][m]
    if a.get("clahe"):
        X = C.apply_clahe(X)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        from train import predict
        probs = predict(model, C.to_tensor(X).to(dev), norm)
    pred = probs.argmax(1)
    picks = []
    for c in range(6):
        pool = np.where((y == c) & ((pred != y) if only_errors else (pred == y)))[0]
        picks += list(rng.choice(pool, min(n_per_class, len(pool)), replace=False))
    xb = C.to_tensor(X[picks]).to(dev).float() / 255
    cams, pr = gradcam(model, C.normalize(xb, norm).requires_grad_(True))
    cols = 6
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 1.75, rows * 3.7))
    axes = np.atleast_2d(axes)
    for k, idx in enumerate(picks):
        r, c = divmod(k, cols)
        img = X[idx]
        axes[2 * r, c].imshow(img, cmap="gray"); axes[2 * r, c].axis("off")
        axes[2 * r, c].set_title(f"true: {C.CLASSES[y[idx]]}\npred: {C.CLASSES[pr[k].argmax()]} ({pr[k].max():.2f})", fontsize=7,
                                 color="#2a7" if pr[k].argmax() == y[idx] else "#c33")
        axes[2 * r + 1, c].imshow(img, cmap="gray"); axes[2 * r + 1, c].imshow(cams[k], cmap="jet", alpha=0.42)
        axes[2 * r + 1, c].axis("off")
    for k in range(len(picks), rows * cols):
        r, c = divmod(k, cols)
        axes[2 * r, c].axis("off"); axes[2 * r + 1, c].axis("off")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def misclassified_grid(probs_npy, labels_npy, size, split, out, n=12, seed=0, clean=True):
    apply_style()
    d = C.load_cache(size)
    m = (d["split"] == split) & (~d["quarantined"] if clean else True)
    X = d["images"][m]
    probs, y = np.load(probs_npy), np.load(labels_npy)
    pred = probs.argmax(1)
    wrong = np.where(pred != y)[0]
    # most confident errors first: these are the most informative for error analysis
    wrong = wrong[np.argsort(-probs[wrong].max(1))][:n]
    fig, axes = plt.subplots(2, n // 2, figsize=(n // 2 * 1.8, 4.4))
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(X[i], cmap="gray"); ax.axis("off")
        ax.set_title(f"true: {C.CLASSES[y[i]]}\npred: {C.CLASSES[pred[i]]} ({probs[i].max():.2f})", fontsize=7, color="#c33")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def sample_predictions(probs_npy, labels_npy, size, split, out, per_class=2, seed=1, clean=True):
    """Random (not cherry-picked) crops per true class with the predicted class and confidence."""
    apply_style()
    d = C.load_cache(size)
    m = (d["split"] == split) & (~d["quarantined"] if clean else True)
    X = d["images"][m]
    probs, y = np.load(probs_npy), np.load(labels_npy)
    rng = np.random.default_rng(seed)
    picks = [i for c in range(6) for i in rng.choice(np.where(y == c)[0], per_class, replace=False)]
    fig, axes = plt.subplots(2, 6, figsize=(10.8, 4.4))
    for ax, i in zip(axes.T.flat, picks):
        p = probs[i].argmax()
        ax.imshow(X[i], cmap="gray"); ax.axis("off")
        ax.set_title(f"true: {C.CLASSES[y[i]]}\npred: {C.CLASSES[p]} ({probs[i].max():.2f})", fontsize=7,
                     color="#2a7" if p == y[i] else "#c33")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def cv_curves(families: dict, out, k=5):
    """Held-out-fold accuracy and loss and training accuracy of every cross-validation fold model; a dot marks each
    fold model's checkpointed (best) epoch."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    pats, best_all, ran_all = [], [], []
    for c, (fam, pattern) in enumerate(families.items()):
        for f in range(k):
            run = pattern.format(f)
            h = pd.read_csv(C.RUNS / run / "history.csv")
            vr = json.loads((C.RUNS / run / "val_result.json").read_text())
            b = vr["best_epoch"]; hb = h[h.epoch == b].iloc[0]
            best_all.append(b); ran_all.append(vr["epochs_completed"]); pats.append(run)
            lab = fam if f == 0 else None
            col = PALETTE[c]
            axes[0].plot(h.epoch, 100 * h.val_acc, color=col, alpha=0.75, lw=1.1, label=lab)
            axes[0].plot([b], [100 * hb.val_acc], "o", color=col, ms=4)
            axes[1].plot(h.epoch, h.val_loss, color=col, alpha=0.75, lw=1.1, label=lab)
            axes[1].plot([b], [hb.val_loss], "o", color=col, ms=4)
            axes[2].plot(h.epoch, 100 * h.train_acc, color=col, alpha=0.75, lw=1.1, label=lab)
    for ax, t, yl in zip(axes, ["Held-out fold accuracy", "Held-out fold loss", "Training accuracy (eval mode, 1,000-crop subset)"],
                         ["Accuracy (%)", "Cross-entropy", "Accuracy (%)"]):
        ax.set_title(t); ax.set_xlabel("Epoch"); ax.set_ylabel(yl)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(families)), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.06))
    cfg = json.loads((C.RUNS / pats[0] / "config.json").read_text())
    fig.text(0.5, 0.005, f"One line per fold model; dots = checkpointed epoch (best epochs {min(best_all)}-{max(best_all)}, runs stopped after "
             f"{min(ran_all)}-{max(ran_all)} epochs). Budget {cfg['epochs']} epochs; early stopping patience {cfg['patience']} on held-out-fold "
             f"accuracy; EMA weights ({cfg['ema']}).", ha="center", va="bottom", fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(out); plt.close(fig)


def reliability(probs, y, out, title="Reliability diagram"):
    apply_style()
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, 11)
    xs, accs, cnt = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mm = (conf > lo) & (conf <= hi)
        if mm.sum() > 0:
            xs.append(conf[mm].mean()); accs.append((pred[mm] == y[mm]).mean()); cnt.append(mm.sum())
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1, label="perfect calibration")
    ax.plot(xs, accs, marker="o", color=PALETTE[0], label="model")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.set_title(title); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
