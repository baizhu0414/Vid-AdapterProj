import argparse
import json
import os
import sys
from typing import Dict, List

import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import cfg
from datasets import make_dataloader
from model import make_model

"""
功能：
分析特征向量的余弦相似度分布
区分"同车辆对"和"不同车辆对"的相似度统计
支持同时评估多个模型并对比

命令：
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_10.pth saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20.pth saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  --output_json tools/docs/eval_cos_stats.json
  
输出指标：
same_mean: 同车辆对的平均相似度（越高越好，理想接近 1.0）
same_min: 同车辆对的最小相似度（最难识别的同车辆对）
diff_mean: 不同车辆对的平均相似度（越低越好，理想接近 0）
diff_max: 不同车辆对的最大相似度（最容易混淆的不同车辆对）
mean_gap: 同车辆和不同车辆的平均相似度差距（越大越好）
hard_gap: 最难区分的边界情况差距 = same_min - diff_max（越大越好，负值表示有重叠）
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate cosine-similarity statistics for same/different vehicle pairs"
    )
    parser.add_argument("--config_file", type=str, required=True, help="Path to yml config")
    parser.add_argument(
        "--weights",
        type=str,
        nargs="+",
        required=True,
        help="Model weight paths to compare, e.g. w1.pth w2.pth ...",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="",
        help="Optional path to save computed stats in JSON",
    )
    return parser.parse_args()


def setup_cfg(config_file: str):
    cfg.defrost()
    cfg.merge_from_file(config_file)
    cfg.freeze()


def _to_list(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def extract_val_features(model, val_loader, device: torch.device):
    feats: List[torch.Tensor] = []
    pids: List[int] = []

    model.eval()
    with torch.no_grad():
        for img, pid, _camid, camids, target_view, _imgpath in val_loader:
            img = img.to(device)
            camids = camids.to(device)
            target_view = target_view.to(device)

            feat = model(img, cam_label=camids, view_label=target_view)
            feat = F.normalize(feat, dim=1)

            feats.append(feat.cpu())
            pids.extend(_to_list(pid))

    feats = torch.cat(feats, dim=0)
    return feats, pids


def cosine_stats_from_qg(feats: torch.Tensor, pids: List[int], num_query: int) -> Dict[str, float]:
    q_feats = feats[:num_query]
    g_feats = feats[num_query:]

    # Build a shared pid mapping for both query/gallery (works for str/int pids).
    unique_pids = sorted(set(pids), key=lambda x: str(x))
    pid_map = {pid: idx for idx, pid in enumerate(unique_pids)}

    q_pids = torch.tensor([pid_map[p] for p in pids[:num_query]], dtype=torch.long)
    g_pids = torch.tensor([pid_map[p] for p in pids[num_query:]], dtype=torch.long)

    sim_mat = q_feats @ g_feats.t()
    same_mask = q_pids[:, None].eq(g_pids[None, :])

    same_sims = sim_mat[same_mask]
    diff_sims = sim_mat[~same_mask]

    same_mean = same_sims.mean().item() if same_sims.numel() > 0 else float("nan")
    same_min = same_sims.min().item() if same_sims.numel() > 0 else float("nan")
    same_max = same_sims.max().item() if same_sims.numel() > 0 else float("nan")

    diff_mean = diff_sims.mean().item() if diff_sims.numel() > 0 else float("nan")
    diff_min = diff_sims.min().item() if diff_sims.numel() > 0 else float("nan")
    diff_max = diff_sims.max().item() if diff_sims.numel() > 0 else float("nan")

    return {
        "num_query": int(num_query),
        "num_gallery": int(g_feats.shape[0]),
        "same_pairs": int(same_sims.numel()),
        "diff_pairs": int(diff_sims.numel()),
        "same_mean": float(same_mean),
        "same_min": float(same_min),
        "same_max": float(same_max),
        "diff_mean": float(diff_mean),
        "diff_min": float(diff_min),
        "diff_max": float(diff_max),
        "mean_gap": float(same_mean - diff_mean),
        "hard_gap": float(same_min - diff_max),
    }


def format_row(weight: str, s: Dict[str, float]) -> str:
    return (
        f"{os.path.basename(weight):<24} "
        f"same_mean={s['same_mean']:.4f} "
        f"same_min={s['same_min']:.4f} "
        f"diff_mean={s['diff_mean']:.4f} "
        f"diff_min={s['diff_min']:.4f} "
        f"mean_gap={s['mean_gap']:.4f} "
        f"hard_gap={s['hard_gap']:.4f}"
    )


def main():
    args = parse_args()
    setup_cfg(args.config_file)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    all_stats = {}
    print("=== Cosine Similarity Statistics (Query vs Gallery) ===")
    for weight in args.weights:
        model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
        model.load_param(weight)
        model = model.to(device)

        feats, pids = extract_val_features(model, val_loader, device)
        stats = cosine_stats_from_qg(feats, pids, num_query)
        all_stats[weight] = stats

        print(format_row(weight, stats))

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_stats, f, ensure_ascii=False, indent=2)
        print(f"Saved stats to: {args.output_json}")


if __name__ == "__main__":
    main()
