#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Light finetuning for TransReID on box-cropped vehicle domain samples.

Input:
- anns json files produced by preprocess_images_id_box_mask.py
  (car_folder + image_results + box_results with normalized box)

Goal:
- Adapt TransReID from full-image domain to single-vehicle box domain.
- Keep changes lightweight (few epochs, low LR, partial unfreeze by default).
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import yaml

from model.backbones.vit_pytorch import TransReID


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRETRAIN = (
    PROJECT_ROOT
    / "saved_vehicle_model"
    / "reidModel"
    / "veri_vit_transreid_stride"
    / "transformer_40_selected.pth"
)
DEFAULT_SAVE_DIR = PROJECT_ROOT / "saved_vehicle_model" / "reidModel" / "domain_trans"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ConfigDict(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


def load_cfg(cfg_path: str) -> ConfigDict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    def rec(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = ConfigDict(v)
                rec(d[k])

    cfg = ConfigDict(cfg)
    rec(cfg)
    return cfg


def build_transforms(cfg: ConfigDict):
    return T.Compose(
        [
            T.Resize(tuple(cfg.INPUT.SIZE_TEST), antialias=True),
            T.ToTensor(),
            T.Normalize(cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD),
        ]
    )


def resolve_img_path(img_path: str, ann_file: Path, train_images_root: str = "") -> Path:
    p = Path(img_path)
    if p.is_absolute() and p.exists():
        return p

    candidates = [ann_file.parent / p, ann_file.parent.parent / p]
    if train_images_root:
        candidates.append(Path(train_images_root) / p.name)

    for c in candidates:
        if c.exists():
            return c
    return p


def load_samples(anns_dir: str, train_images_root: str = "", min_box_area_frac: float = 0.005):
    """Load (img_path, normalized_box, pseudo_id_str) from preprocess anns json."""
    anns_path = Path(anns_dir)
    ann_files = sorted(anns_path.glob("*.json"))
    samples = []

    for ann_file in ann_files:
        with open(ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        folder_pid = data.get("car_folder", ann_file.stem)
        for img_item in data.get("image_results", []):
            img_path_raw = img_item.get("original_image_filename", "")
            img_path = resolve_img_path(img_path_raw, ann_file, train_images_root)
            if not img_path.exists():
                continue

            for br in img_item.get("box_results", []):
                box = br.get("box", None)
                if box is None or len(box) != 4:
                    continue

                # Prefer explicit car_folder stored in anno when available.
                pid = br.get("anno", {}).get("car_folder", folder_pid)
                x1, y1, x2, y2 = [float(v) for v in box]
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                if bw * bh < min_box_area_frac:
                    continue
                samples.append((str(img_path), [x1, y1, x2, y2], str(pid)))

    return samples


def split_by_pid(samples, val_ratio=0.1, seed=42):
    """Split by pseudo id to avoid same-id leakage between train/val."""
    pid_to_samples: Dict[str, List[Tuple[str, List[float], str]]] = {}
    for s in samples:
        pid_to_samples.setdefault(s[2], []).append(s)

    pids = sorted(pid_to_samples.keys())
    rng = random.Random(seed)
    rng.shuffle(pids)

    val_num = max(1, int(len(pids) * val_ratio)) if len(pids) > 1 else 0
    val_pids = set(pids[:val_num])

    train_samples, val_samples = [], []
    for pid, ss in pid_to_samples.items():
        if pid in val_pids:
            val_samples.extend(ss)
        else:
            train_samples.extend(ss)

    return train_samples, val_samples


class BoxCropDataset(Dataset):
    def __init__(self, samples, pid2label, transform):
        self.samples = samples
        self.pid2label = pid2label
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, box, pid = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        x1 = int(max(0, min(w - 1, box[0] * w)))
        y1 = int(max(0, min(h - 1, box[1] * h)))
        x2 = int(max(x1 + 1, min(w, box[2] * w)))
        y2 = int(max(y1 + 1, min(h, box[3] * h)))

        crop = img.crop((x1, y1, x2, y2))
        x = self.transform(crop)
        y = self.pid2label[pid]
        return x, y


def build_backbone(cfg: ConfigDict, pretrain_path: str, device: torch.device):
    model = TransReID(
        img_size=cfg.INPUT.SIZE_TEST,
        patch_size=16,
        stride_size=cfg.MODEL.STRIDE_SIZE,
        in_chans=3,
        num_classes=0,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        camera=7 if cfg.MODEL.SIE_CAMERA else 0,
        view=3 if cfg.MODEL.SIE_VIEW else 2,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        local_feature=False,
        sie_xishu=cfg.MODEL.SIE_COE if hasattr(cfg.MODEL, "SIE_COE") else 1.0,
    )

    state = torch.load(pretrain_path, map_location="cpu", weights_only=True)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model


def set_trainable_params(backbone: nn.Module, classifier: nn.Module, train_last_n_blocks: int = 2):
    for p in backbone.parameters():
        p.requires_grad = False

    if train_last_n_blocks <= 0:
        for p in backbone.parameters():
            p.requires_grad = True
    else:
        depth = len(backbone.blocks)
        start = max(0, depth - train_last_n_blocks)
        for i in range(start, depth):
            for p in backbone.blocks[i].parameters():
                p.requires_grad = True
        for p in backbone.norm.parameters():
            p.requires_grad = True

    for p in classifier.parameters():
        p.requires_grad = True


def evaluate(backbone, classifier, loader, device):
    backbone.eval()
    classifier.eval()
    total, correct, total_loss = 0, 0, 0.0
    ce = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            feat = backbone(x, cam_label=torch.zeros(x.size(0), dtype=torch.long, device=device), view_label=torch.zeros(x.size(0), dtype=torch.long, device=device))
            logits = classifier(feat)
            loss = ce(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser("Light finetune TransReID on box domain")
    parser.add_argument("--anns_dir", type=str, required=True, help="Path to processed_results/anns")
    parser.add_argument("--cfg", type=str, required=True, help="TransReID yaml config path")
    parser.add_argument(
        "--pretrain",
        type=str,
        default=str(DEFAULT_PRETRAIN),
        help="TransReID pretrained .pth",
    )
    parser.add_argument("--save_dir", type=str, default=str(DEFAULT_SAVE_DIR))
    parser.add_argument("--train_images_root", type=str, default="", help="Optional fallback image root")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr_backbone", type=float, default=1e-5)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_last_n_blocks", type=int, default=2, help="0 means full backbone finetune")
    parser.add_argument("--min_box_area_frac", type=float, default=0.005)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pretrain_path = Path(args.pretrain)
    if not pretrain_path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrain_path}")

    cfg = load_cfg(args.cfg)
    transform = build_transforms(cfg)

    all_samples = load_samples(args.anns_dir, args.train_images_root, args.min_box_area_frac)
    if len(all_samples) == 0:
        raise RuntimeError("No valid box samples found in anns_dir.")

    train_samples, val_samples = split_by_pid(all_samples, val_ratio=args.val_ratio, seed=args.seed)
    train_pids = sorted({s[2] for s in train_samples})
    if len(train_pids) < 2:
        raise RuntimeError("Need at least 2 pseudo IDs for classification finetuning.")

    pid2label = {pid: i for i, pid in enumerate(train_pids)}
    train_samples = [s for s in train_samples if s[2] in pid2label]
    val_samples = [s for s in val_samples if s[2] in pid2label]

    train_ds = BoxCropDataset(train_samples, pid2label, transform)
    val_ds = BoxCropDataset(val_samples, pid2label, transform) if len(val_samples) > 0 else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True) if val_ds else None

    backbone = build_backbone(cfg, str(pretrain_path), device)
    classifier = nn.Linear(768, len(pid2label)).to(device)

    set_trainable_params(backbone, classifier, args.train_last_n_blocks)

    opt = torch.optim.AdamW(
        [
            {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": args.lr_backbone},
            {"params": classifier.parameters(), "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0

    print(f"[INFO] device={device}")
    print(f"[INFO] pretrain={pretrain_path}")
    print(f"[INFO] save_dir={save_dir}")
    print(f"[INFO] train_samples={len(train_samples)} | val_samples={len(val_samples)} | num_ids={len(pid2label)}")

    for epoch in range(1, args.epochs + 1):
        backbone.train()
        classifier.train()
        total_loss = 0.0
        total_num = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            cam = torch.zeros(x.size(0), dtype=torch.long, device=device)
            view = torch.zeros(x.size(0), dtype=torch.long, device=device)

            feat = backbone(x, cam_label=cam, view_label=view)
            logits = classifier(feat)
            loss = ce(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in list(backbone.parameters()) + list(classifier.parameters()) if p.requires_grad],
                max_norm=5.0,
            )
            opt.step()

            total_loss += loss.item() * x.size(0)
            total_num += x.size(0)

        train_loss = total_loss / max(total_num, 1)

        if val_loader is not None and len(val_samples) > 0:
            val_loss, val_acc = evaluate(backbone, classifier, val_loader, device)
            print(f"[EPOCH {epoch}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")
            score = val_acc
        else:
            print(f"[EPOCH {epoch}] train_loss={train_loss:.4f}")
            score = -train_loss

        if score > best_acc:
            best_acc = score
            ckpt = {
                "backbone": backbone.state_dict(),
                "classifier": classifier.state_dict(),
                "pid2label": pid2label,
                "cfg_path": args.cfg,
                "pretrain": args.pretrain,
                "epoch": epoch,
                "best_score": best_acc,
            }
            save_path = save_dir / "transreid_box_finetune_best.pth"
            torch.save(ckpt, save_path)
            print(f"[INFO] best checkpoint saved: {save_path}")

    last_path = save_dir / "transreid_box_finetune_last.pth"
    torch.save(
        {
            "backbone": backbone.state_dict(),
            "classifier": classifier.state_dict(),
            "pid2label": pid2label,
            "epoch": args.epochs,
            "best_score": best_acc,
        },
        last_path,
    )
    print(f"[DONE] last checkpoint saved: {last_path}")


if __name__ == "__main__":
    main()
