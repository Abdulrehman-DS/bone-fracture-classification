"""Train one experiment. Uses only the train split for learning and the validation split for
checkpointing / early stopping. The test split is never loaded here (see evaluate.py).

Example:
    python src/train.py --name convnext_t_224 --model convnext_tiny.fb_in22k_ft_in1k --epochs 150
"""
from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

import common as C
from models import build_model, count_params


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    p.add_argument("--frozen", action="store_true", help="frozen pretrained backbone + small head")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=40, help="early-stopping patience (epochs, on the monitor)")
    p.add_argument("--min-epochs", type=int, default=0)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--opt", default="adamw", choices=["adamw", "adam", "sgd"])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr-mult", type=float, default=1.0)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--sched", default="cosine", choices=["cosine", "none", "plateau"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--ls", type=float, default=0.0, help="label smoothing")
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--cutmix", type=float, default=0.0)
    p.add_argument("--mix-prob", type=float, default=0.0)
    p.add_argument("--aug", default="strong", choices=["none", "light", "strong"])
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay (0 = off)")
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--drop-path", type=float, default=0.0)
    p.add_argument("--class-weights", action="store_true")
    p.add_argument("--clahe", action="store_true")
    p.add_argument("--clean-train", action="store_true",
                   help="drop training crops whose original file name names a different fracture class")
    p.add_argument("--exclude-flagged", default="", choices=["", "cl", "cl_and_name"],
                   help="drop confident-learning flagged crops (runs/label_noise/flagged.csv) from training")
    p.add_argument("--monitor", default="val_acc",choices=["val_acc", "val_loss", "val_f1"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init", default="", help="initialise weights from another run's best.pt")
    p.add_argument("--cv-folds", type=int, default=0, help="k-fold CV over train+val (0 = use the fixed split)")
    p.add_argument("--cv-fold", type=int, default=0)
    return p.parse_args(argv)


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


def soft_ce(logits, target, weight=None):
    logp = F.log_softmax(logits.float(), dim=1)
    loss = -(target * logp).sum(1)
    if weight is not None:
        loss = loss * (target * weight).sum(1)
    return loss.mean()


@torch.no_grad()
def predict(model, X, norm, bs=128, tta=1):
    """X: uint8 tensor on GPU (N,1,H,W). Returns softmax probabilities (N,K) averaged over TTA views."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].float().div_(255)
        p = 0
        views = C.tta_views(xb, tta)
        for v in views:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = p + F.softmax(model(C.normalize(v, norm)).float(), 1)
        out.append(p / len(views))
    return torch.cat(out).cpu().numpy()


def metrics_from_probs(probs, y):
    pred = probs.argmax(1)
    loss = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1)).mean())
    return dict(acc=float((pred == y).mean()), loss=loss, f1=float(f1_score(y, pred, average="macro")))


def label_noise_mask(split_mask: np.ndarray) -> np.ndarray:
    """True for crops whose original upload name names a fracture class different from the box label."""
    m = C.load_manifest()
    word = m.original_name.str.lower().str.split("_").str[0].str.replace(r"[^a-z]", "", regex=True)
    named = word.where(word.isin(C.CLASSES[:5]), "")
    noisy = (named != "") & (m.cls != "no_fracture") & (named != m.cls)
    return noisy.values & split_mask


def main(argv=None):
    a = get_args(argv)
    C.seed_everything(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    out = C.RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)

    d = C.load_cache(a.size)
    imgs = C.apply_clahe(d["images"]) if a.clahe else d["images"]
    split, y_all = d["split"], d["labels"]
    tr = split == "train"
    va = (split == "val") & ~d["quarantined"]      # cleaned validation set (verified duplicates removed)
    if a.cv_folds:
        # cross-validation over train+val: this fold is held out for early stopping / checkpointing
        fold = C.cv_folds(d, a.cv_folds, seed=42)
        C.save_json({"fold_sizes": np.bincount(fold[fold >= 0]).tolist()}, out / "cv_info.json")
        tr = (fold >= 0) & (fold != a.cv_fold)
        va = fold == a.cv_fold
        np.save(out / "val_index.npy", np.where(va)[0])
        print(f"CV fold {a.cv_fold}/{a.cv_folds}: train {tr.sum()} val {va.sum()}")
    if a.clean_train:
        noisy = label_noise_mask(tr)
        print(f"clean-train: dropping {noisy.sum()} label-disagreeing training crops")
        tr = tr & ~noisy
    if a.exclude_flagged:
        # confident-learning flags from label_noise.py (OOF-based); removed from training only, never from evaluation
        fl = pd.read_csv(C.RUNS / "label_noise" / "flagged.csv")
        if a.exclude_flagged == "cl_and_name":
            fl = fl[fl.name_disagrees]
        drop = np.isin(d["crop_id"], fl.crop_id.values) & tr
        print(f"exclude-flagged ({a.exclude_flagged}): dropping {drop.sum()} flagged training crops")
        tr = tr & ~drop
    Xtr = C.to_tensor(imgs[tr]).to(dev)
    ytr = torch.from_numpy(y_all[tr]).to(dev)
    Xva = C.to_tensor(imgs[va]).to(dev)
    yva = y_all[va]
    rng = np.random.default_rng(0)
    sub = torch.from_numpy(rng.choice(len(Xtr), size=min(1000, len(Xtr)), replace=False)).to(dev)
    Xtr_eval, ytr_eval = Xtr[sub], ytr[sub].cpu().numpy()
    K = len(C.CLASSES)

    model, norm = build_model(a.model, K, a.drop, a.drop_path, frozen=a.frozen, img_size=a.size)
    if a.init:
        sd = torch.load(C.RUNS / a.init / "best.pt", map_location="cpu")
        model.load_state_dict(sd["model"])
    model = model.to(dev).to(memory_format=torch.channels_last)
    total, trainable = count_params(model)

    head_names = set()
    if hasattr(model, "get_classifier") and a.head_lr_mult != 1.0:
        head_names = {id(p) for p in model.get_classifier().parameters()}
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if id(p) not in head_names], "lr": a.lr}]
    if head_names:
        groups.append({"params": [p for p in params if id(p) in head_names], "lr": a.lr * a.head_lr_mult})
    for g in groups:
        g["base_lr"] = g["lr"]
    if a.opt == "adamw":
        opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    elif a.opt == "adam":
        opt = torch.optim.Adam(groups, weight_decay=a.wd)
    else:
        opt = torch.optim.SGD(groups, momentum=0.9, nesterov=True, weight_decay=a.wd)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8) if a.sched == "plateau" else None

    cw = None
    if a.class_weights:
        cnt = np.bincount(y_all[tr], minlength=K)
        cw = torch.tensor(cnt.sum() / (K * cnt), dtype=torch.float32, device=dev)
    ema = EMA(model, a.ema) if a.ema > 0 else None
    aug = C.GPUAugment(a.aug)
    steps_per_epoch = math.ceil(len(Xtr) / a.bs)
    total_steps = a.epochs * steps_per_epoch

    cfg = vars(a) | dict(train_n=int(len(Xtr)), val_n=int(len(Xva)), params_total=total, params_trainable=trainable,
                         norm=norm, device=torch.cuda.get_device_name(0), torch=torch.__version__)
    C.save_json(cfg, out / "config.json")
    print(f"[{a.name}] {a.model} params={total:,} trainable={trainable:,} train={len(Xtr)} val={len(Xva)}")

    hist, best, best_ep, bad, step = [], None, -1, 0, 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        run_loss, run_correct, seen = 0.0, 0, 0
        for i in range(0, len(Xtr), a.bs):
            idx = perm[i:i + a.bs]
            if len(idx) < 2:
                continue
            # learning-rate schedule (per step): linear warm-up then cosine decay
            if a.sched == "cosine":
                w = a.warmup * steps_per_epoch
                f = (step + 1) / w if step < w else 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total_steps - w)))
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * max(f, 0.0)
            elif a.sched == "none" and step < a.warmup * steps_per_epoch:
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * (step + 1) / (a.warmup * steps_per_epoch)
            xb = aug(Xtr[idx].float().div_(255))
            yb = ytr[idx]
            xb, tb = C.mix_batch(xb, yb, K, a.mixup, a.cutmix, a.mix_prob)
            if a.ls > 0:
                tb = tb * (1 - a.ls) + a.ls / K
            xb = C.normalize(xb, norm).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
            loss = soft_ce(logits, tb, cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            if ema:
                ema.update(model)
            step += 1
            run_loss += loss.item() * len(idx)
            run_correct += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)

        eval_model = ema.model if ema else model
        pv = predict(eval_model, Xva, norm)
        pt = predict(eval_model, Xtr_eval, norm)
        mv, mt = metrics_from_probs(pv, yva), metrics_from_probs(pt, ytr_eval)
        row = dict(epoch=ep + 1, lr=opt.param_groups[0]["lr"], train_aug_loss=run_loss / seen,
                   train_aug_acc=run_correct / seen, train_loss=mt["loss"], train_acc=mt["acc"],
                   val_loss=mv["loss"], val_acc=mv["acc"], val_f1=mv["f1"], seconds=time.time() - t0)
        hist.append(row)
        if plateau:
            plateau.step(mv["loss"])
        score = {"val_acc": (mv["acc"], -mv["loss"]), "val_f1": (mv["f1"], mv["acc"]),
                 "val_loss": (-mv["loss"], mv["acc"])}[a.monitor]
        improved = best is None or score > best
        if improved:
            best, best_ep, bad = score, ep + 1, 0
            torch.save({"model": eval_model.state_dict(), "epoch": ep + 1, "args": vars(a), "norm": norm},
                       out / "best.pt")
        else:
            bad += 1
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        print(f"ep {ep + 1:3d} lr {row['lr']:.2e} trL {row['train_loss']:.3f} trA {row['train_acc']:.3f} "
              f"vaL {mv['loss']:.3f} vaA {mv['acc']:.4f} vaF1 {mv['f1']:.4f} {'*' if improved else ''} "
              f"[{row['seconds']:.0f}s]", flush=True)
        if bad >= a.patience and ep + 1 >= a.min_epochs:
            print(f"early stop at epoch {ep + 1} (best {best_ep})")
            break

    # final validation evaluation of the selected checkpoint (with and without TTA); test is not touched
    sd = torch.load(out / "best.pt", map_location=dev)
    eval_model = (ema.model if ema else model)
    eval_model.load_state_dict(sd["model"])
    res = {"best_epoch": best_ep, "epochs_completed": len(hist), "train_seconds": time.time() - t0}
    for t in (1, 8):
        pv = predict(eval_model, Xva, norm, tta=t)
        res[f"val_tta{t}"] = metrics_from_probs(pv, yva)
        np.save(out / f"val_probs_tta{t}.npy", pv)
    C.save_json(res, out / "val_result.json")
    print("RESULT", a.name, res)


if __name__ == "__main__":
    main()
