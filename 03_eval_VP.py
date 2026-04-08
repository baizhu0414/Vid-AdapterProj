import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# =========================
# 基础几何函数
# =========================

def segment_length(seg):
    x1, y1 = seg["p1"]
    x2, y2 = seg["p2"]
    return float(np.hypot(x2 - x1, y2 - y1))


def segment_angle_deg(seg):
    x1, y1 = seg["p1"]
    x2, y2 = seg["p2"]
    return float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))


def segment_to_line(seg):
    x1, y1 = seg["p1"]
    x2, y2 = seg["p2"]
    p1 = np.array([x1, y1, 1.0], dtype=np.float64)
    p2 = np.array([x2, y2, 1.0], dtype=np.float64)
    l = np.cross(p1, p2)
    n = np.linalg.norm(l[:2])
    if n < 1e-8:
        return None
    return l / n


def vp_from_two_lines(l1, l2, eps=1e-8):
    vp_h = np.cross(l1, l2)
    if abs(vp_h[2]) < eps:
        return None
    return vp_h[:2] / vp_h[2]


# =========================
# 线段提取与筛选
# =========================

def detect_lsd_segments(img_bgr):
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lines, _, _, _ = lsd.detect(gray)

    segments = []
    if lines is None:
        return segments

    for line in lines:
        x1, y1, x2, y2 = line[0]
        segments.append({
            "p1": np.array([x1, y1], dtype=np.float64),
            "p2": np.array([x2, y2], dtype=np.float64),
        })
    return segments


def line_mask_overlap_ratio(p1, p2, mask, num_samples=30):
    xs = np.linspace(p1[0], p2[0], num_samples)
    ys = np.linspace(p1[1], p2[1], num_samples)

    xs = np.clip(xs.astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(ys.astype(int), 0, mask.shape[0] - 1)

    return float(mask[ys, xs].mean())


def mask_aware_split_segments(
    segments,
    mask,
    mask_dilated,
    bg_ratio_thresh=0.2,
    fg_ratio_thresh=0.6,
    num_samples=30,
):
    bg_segments = []
    fg_segments = []

    for seg in segments:
        p1, p2 = seg["p1"], seg["p2"]

        xs = np.linspace(p1[0], p2[0], num_samples)
        ys = np.linspace(p1[1], p2[1], num_samples)
        xs = np.clip(xs.astype(int), 0, mask.shape[1] - 1)
        ys = np.clip(ys.astype(int), 0, mask.shape[0] - 1)

        ratio = float(mask[ys, xs].mean())
        hit_dilated = bool(mask_dilated[ys, xs].any())

        if (not hit_dilated) and (ratio <= bg_ratio_thresh):
            bg_segments.append(seg)

        if ratio >= fg_ratio_thresh:
            fg_segments.append(seg)

    return bg_segments, fg_segments


# =========================
# 背景地平线估计
# =========================

def basic_direction_length_filter(segments, min_length=40, vertical_margin_deg=7.0):
    kept = []
    for seg in segments:
        if segment_length(seg) < min_length:
            continue
        theta = segment_angle_deg(seg)
        if abs(abs(theta) - 90.0) < vertical_margin_deg:
            continue
        kept.append(seg)
    return kept


def angle_based_clustering(segments, angle_thresh=5.0):
    clusters = []
    for seg in segments:
        ang = segment_angle_deg(seg)
        assigned = False
        for cluster in clusters:
            ref_ang = segment_angle_deg(cluster[0])
            if abs(ang - ref_ang) < angle_thresh:
                cluster.append(seg)
                assigned = True
                break
        if not assigned:
            clusters.append([seg])
    return clusters


def intersections_in_cluster(cluster, parallel_thresh_deg=2.0):
    lines = []
    for seg in cluster:
        l = segment_to_line(seg)
        if l is not None:
            lines.append(l)
    lines = np.array(lines)

    V = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            li, lj = lines[i], lines[j]

            cosv = np.clip(np.dot(li[:2], lj[:2]), -1.0, 1.0)
            angle = np.degrees(np.arccos(cosv))
            if angle < parallel_thresh_deg:
                continue

            v = np.cross(li, lj)
            if abs(v[2]) < 1e-8:
                continue
            v = v / v[2]
            V.append(v)

    return np.array(V)


def robust_vanishing_point(V):
    if len(V) == 0:
        return None
    x = np.median(V[:, 0])
    y = np.median(V[:, 1])
    return np.array([x, y, 1.0], dtype=np.float64)


def collect_horizontal_vps(clusters):
    V_h = []
    for cluster in clusters:
        V = intersections_in_cluster(cluster)
        vp = robust_vanishing_point(V)
        if vp is not None:
            V_h.append(vp)
    return np.array(V_h)


def ransac_horizon_from_vps(V_h, n_iter=2000, eps=5.0):
    if len(V_h) < 2:
        return None, 0

    best_lh = None
    best_inliers = 0

    n = len(V_h)
    for _ in range(n_iter):
        i, j = np.random.choice(n, 2, replace=False)
        lh = np.cross(V_h[i], V_h[j])
        nrm = np.linalg.norm(lh[:2])
        if nrm < 1e-8:
            continue
        lh = lh / nrm

        d = np.abs(V_h @ lh)
        inliers = int(np.sum(d < eps))

        if inliers > best_inliers:
            best_inliers = inliers
            best_lh = lh

    return best_lh, best_inliers


# =========================
# 垂直 VP 与前后景一致性
# =========================

def vertical_direction_length_filter(segments, min_length=40, vertical_margin_deg=7.0):
    kept = []
    for seg in segments:
        if segment_length(seg) < min_length:
            continue
        theta = segment_angle_deg(seg)
        if abs(abs(theta) - 90.0) > vertical_margin_deg:
            continue
        kept.append(seg)
    return kept


def count_inliers_by_distance(vp, lines, dist_thresh_px=10.0):
    inliers = []
    vx, vy = vp
    for l in lines:
        a, b, c = l
        dist = abs(a * vx + b * vy + c) / math.hypot(a, b)
        if dist < dist_thresh_px:
            inliers.append(l)
    return np.array(inliers)


def compute_vp_by_svd(lines):
    if len(lines) < 2:
        return None
    lines = np.asarray(lines, dtype=np.float64)
    norms = np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    lines = lines / np.clip(norms, 1e-8, None)
    _, _, vt = np.linalg.svd(lines)
    vp_h = vt[-1]
    if abs(vp_h[2]) < 1e-8:
        return None
    return vp_h[:2] / vp_h[2]


def ransac_vertical_vp(lines, n_iter=200, dist_thresh_px=10.0):
    if len(lines) < 2:
        return None, np.empty((0, 3), dtype=np.float64)

    best_inliers = np.empty((0, 3), dtype=np.float64)
    best_vp = None

    n = len(lines)
    for _ in range(n_iter):
        i, j = np.random.choice(n, 2, replace=False)
        vp = vp_from_two_lines(lines[i], lines[j])
        if vp is None:
            continue

        inliers = count_inliers_by_distance(vp, lines, dist_thresh_px=dist_thresh_px)
        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_vp = vp

    if len(best_inliers) >= 2:
        refined = compute_vp_by_svd(best_inliers)
        if refined is not None:
            best_vp = refined

    return best_vp, best_inliers


def compute_pitch_from_horizon(horizon_line, img_height, vfov_deg, cy=None):
    a, b, c = horizon_line
    if abs(b) < 1e-8:
        return None, None

    if cy is None:
        cy = img_height / 2.0

    hy = -c / b
    vfov_rad = np.deg2rad(vfov_deg)
    fy = (img_height / 2.0) / np.tan(vfov_rad / 2.0)

    pitch_rad_geom = np.arctan((cy - hy) / fy)
    pitch_deg = -np.rad2deg(pitch_rad_geom)
    return float(pitch_deg), float(hy)


def fg_bg_vertical_consistency(fg_segments, vertical_vp):
    if vertical_vp is None or len(fg_segments) == 0:
        return None, []

    vp = np.array(vertical_vp, dtype=np.float64)
    errors = []

    for seg in fg_segments:
        p1, p2 = seg["p1"], seg["p2"]
        d_seg = p2 - p1
        n_seg = np.linalg.norm(d_seg)
        if n_seg < 1e-8:
            continue
        d_seg = d_seg / n_seg

        mid = 0.5 * (p1 + p2)
        d_vp = vp - mid
        n_vp = np.linalg.norm(d_vp)
        if n_vp < 1e-8:
            continue
        d_vp = d_vp / n_vp

        cosv = np.clip(abs(np.dot(d_seg, d_vp)), -1.0, 1.0)
        err_deg = np.degrees(np.arccos(cosv))
        errors.append((seg, float(err_deg)))

    if len(errors) == 0:
        return None, []

    mean_err = float(np.mean([e for _, e in errors]))
    return mean_err, errors


# =========================
# 可视化
# =========================

def draw_segments(img_rgb, segments, color=(255, 0, 0), thickness=2):
    vis = img_rgb.copy()
    for seg in segments:
        x1, y1 = seg["p1"]
        x2, y2 = seg["p2"]
        cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    return vis


def draw_horizon(img_rgb, horizon_line, color=(255, 0, 0), thickness=3):
    vis = img_rgb.copy()
    if horizon_line is None:
        return vis

    h, w = vis.shape[:2]
    a, b, c = horizon_line

    pts = []
    if abs(b) > 1e-8:
        y0 = int((-c) / b)
        yw = int((-a * (w - 1) - c) / b)
        pts.extend([(0, y0), (w - 1, yw)])
    if abs(a) > 1e-8:
        x0 = int((-c) / a)
        xh = int((-b * (h - 1) - c) / a)
        pts.extend([(x0, 0), (xh, h - 1)])

    pts = [(x, y) for x, y in pts if 0 <= x < w and 0 <= y < h]
    if len(pts) >= 2:
        cv2.line(vis, pts[0], pts[1], color, thickness)

    return vis


def save_fig(path, img_rgb, title=None):
    plt.figure(figsize=(8, 8))
    plt.imshow(img_rgb)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


# =========================
# 单图评估主流程
# =========================

def evaluate_single_image(img_path, mask_path, out_dir, vfov_deg=52.42):
    out_dir.mkdir(parents=True, exist_ok=True)

    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"图像读取失败: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"mask 读取失败: {mask_path}")
    if mask.shape[:2] != (h, w):
        raise ValueError("mask 与图像尺寸不一致")

    mask = (mask > 127).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_dilated = cv2.dilate(mask, kernel, iterations=1)

    # 1) LSD
    segments = detect_lsd_segments(img_bgr)
    save_fig(out_dir / "01_lsd_lines.png", draw_segments(img_rgb, segments, (255, 0, 0), 2),
             f"LSD lines: {len(segments)}")

    # 2) Mask-aware split
    bg_segments, fg_segments = mask_aware_split_segments(segments, mask, mask_dilated)
    save_fig(out_dir / "02_bg_segments.png", draw_segments(img_rgb, bg_segments, (0, 255, 0), 2),
             f"BG segments: {len(bg_segments)}")
    save_fig(out_dir / "03_fg_segments.png", draw_segments(img_rgb, fg_segments, (255, 120, 0), 2),
             f"FG segments: {len(fg_segments)}")

    # 3) Horizon from BG
    bg_filtered = basic_direction_length_filter(bg_segments, min_length=40, vertical_margin_deg=7)
    clusters = angle_based_clustering(bg_filtered, angle_thresh=5.0)
    V_h = collect_horizontal_vps(clusters)
    lh, lh_inliers = ransac_horizon_from_vps(V_h, n_iter=2000, eps=5.0)

    vis_h = draw_horizon(draw_segments(img_rgb, bg_filtered, (0, 255, 0), 1), lh, (255, 0, 0), 3)
    save_fig(out_dir / "04_horizon.png", vis_h,
             f"Horizon | clusters={len(clusters)} Vh={len(V_h)} inliers={lh_inliers}")

    # 4) Vertical VP from BG vertical lines
    bg_vertical = vertical_direction_length_filter(bg_segments, min_length=40, vertical_margin_deg=7)
    v_lines = [segment_to_line(s) for s in bg_vertical]
    v_lines = np.array([l for l in v_lines if l is not None], dtype=np.float64)
    vvp, v_inliers = ransac_vertical_vp(v_lines, n_iter=200, dist_thresh_px=10.0)

    vis_v = draw_segments(img_rgb, bg_vertical, (255, 0, 0), 2)
    if vvp is not None:
        x, y = int(vvp[0]), int(vvp[1])
        if -5 * h <= y <= 5 * h and -5 * w <= x <= 5 * w:
            cv2.circle(vis_v, (x, y), 12, (0, 255, 255), -1)
    save_fig(out_dir / "05_vertical_vp.png", vis_v,
             f"Vertical lines={len(bg_vertical)} inliers={len(v_inliers)}")

    # 5) FG-BG perspective consistency
    fg_vertical = vertical_direction_length_filter(fg_segments, min_length=25, vertical_margin_deg=25)
    fg_v_err_mean, fg_errors = fg_bg_vertical_consistency(fg_vertical, vvp)

    vis_fg_cons = img_rgb.copy()
    for seg, err in fg_errors:
        color = (0, 255, 0) if err < 5 else ((255, 255, 0) if err < 12 else (255, 0, 0))
        x1, y1 = seg["p1"]
        x2, y2 = seg["p2"]
        cv2.line(vis_fg_cons, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    if vvp is not None:
        cv2.circle(vis_fg_cons, (int(vvp[0]), int(vvp[1])), 10, (255, 0, 255), -1)
    save_fig(out_dir / "06_fg_bg_consistency.png", vis_fg_cons,
             "FG vertical consistency (green=good, red=bad)")

    # 6) Pitch + metrics
    pitch_deg, hy = (None, None)
    if lh is not None:
        pitch_deg, hy = compute_pitch_from_horizon(lh, h, vfov_deg=vfov_deg)

    horizon_inlier_ratio = float(lh_inliers / len(V_h)) if len(V_h) > 0 else 0.0
    vertical_vp_inlier_ratio = float(len(v_inliers) / len(v_lines)) if len(v_lines) > 0 else 0.0

    # score 越高越好
    fg_consistency_score = None
    if fg_v_err_mean is not None:
        fg_consistency_score = float(np.exp(-fg_v_err_mean / 10.0))

    confidence = 0.5 * horizon_inlier_ratio + 0.5 * vertical_vp_inlier_ratio

    metrics = {
        "image": str(img_path),
        "size": {"h": h, "w": w},
        "num_lines_raw": len(segments),
        "num_bg_segments": len(bg_segments),
        "num_fg_segments": len(fg_segments),
        "num_bg_filtered": len(bg_filtered),
        "num_clusters": len(clusters),
        "num_horizontal_vps": int(len(V_h)),
        "horizon_inlier_count": int(lh_inliers),
        "horizon_inlier_ratio": horizon_inlier_ratio,
        "vertical_line_count": int(len(v_lines)),
        "vertical_vp_inlier_count": int(len(v_inliers)),
        "vertical_vp_inlier_ratio": vertical_vp_inlier_ratio,
        "pitch_deg": pitch_deg,
        "horizon_y": hy,
        "fg_vertical_line_count": len(fg_vertical),
        "fg_bg_vertical_mean_err_deg": fg_v_err_mean,
        "fg_bg_perspective_consistency_score": fg_consistency_score,
        "geometry_confidence": float(confidence),
        "vfov_deg_used": vfov_deg,
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


# =========================
# 多阶段比较
# =========================

def safe_improve(before, after, higher_better=False):
    if before is None or after is None:
        return None
    if higher_better:
        if abs(before) < 1e-8:
            return None
        return float((after - before) / abs(before))
    if abs(before) < 1e-8:
        return None
    return float((before - after) / abs(before))


def build_comparison(stages_metrics):
    names = list(stages_metrics.keys())
    comp = {"stages": names, "pairs": {}}

    def add_pair(a, b):
        ma, mb = stages_metrics.get(a), stages_metrics.get(b)
        if ma is None or mb is None:
            return

        key = f"{a}_to_{b}"
        comp["pairs"][key] = {
            "pitch_delta_abs_deg": None
            if ma["pitch_deg"] is None or mb["pitch_deg"] is None
            else float(abs(mb["pitch_deg"] - ma["pitch_deg"])),
            "fg_bg_err_improve_ratio": safe_improve(
                ma["fg_bg_vertical_mean_err_deg"],
                mb["fg_bg_vertical_mean_err_deg"],
                higher_better=False,
            ),
            "fg_bg_score_improve_ratio": safe_improve(
                ma["fg_bg_perspective_consistency_score"],
                mb["fg_bg_perspective_consistency_score"],
                higher_better=True,
            ),
            "geometry_confidence_improve_ratio": safe_improve(
                ma["geometry_confidence"], mb["geometry_confidence"], higher_better=True
            ),
        }

    add_pair("before", "registered")
    add_pair("registered", "sd")
    add_pair("before", "sd")
    return comp


def parse_args():
    parser = argparse.ArgumentParser(
        description="前后景透视一致性评估（VP/Horizon/Pitch）"
    )
    parser.add_argument("--before", type=str, required=True, help="配准前图像")
    parser.add_argument("--registered", type=str, default=None, help="点云配准后图像")
    parser.add_argument("--sd", type=str, default=None, help="SD 重绘后图像")
    parser.add_argument("--mask", type=str, required=True, help="前景mask（二值）")
    parser.add_argument("--vfov", type=float, default=52.42, help="垂直视场角，默认 52.42")
    parser.add_argument("--outdir", type=str, default="output/03_eval_VP", help="输出目录")
    return parser.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)

    stages = {
        "before": args.before,
        "registered": args.registered,
        "sd": args.sd,
    }

    stages_metrics = {}
    for name, path in stages.items():
        if path is None:
            continue
        metrics = evaluate_single_image(
            img_path=Path(path),
            mask_path=Path(args.mask),
            out_dir=out_root / name,
            vfov_deg=args.vfov,
        )
        stages_metrics[name] = metrics

    comparison = build_comparison(stages_metrics)

    with open(out_root / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    # 便于论文/报告粘贴
    csv_path = out_root / "summary.csv"
    headers = [
        "stage",
        "pitch_deg",
        "horizon_inlier_ratio",
        "vertical_vp_inlier_ratio",
        "fg_bg_vertical_mean_err_deg",
        "fg_bg_perspective_consistency_score",
        "geometry_confidence",
    ]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for stage, m in stages_metrics.items():
            row = [
                stage,
                str(m.get("pitch_deg")),
                str(m.get("horizon_inlier_ratio")),
                str(m.get("vertical_vp_inlier_ratio")),
                str(m.get("fg_bg_vertical_mean_err_deg")),
                str(m.get("fg_bg_perspective_consistency_score")),
                str(m.get("geometry_confidence")),
            ]
            f.write(",".join(row) + "\n")

    print("\n=== 评估完成 ===")
    print(f"输出目录: {out_root}")
    print(f"- 各阶段 metrics: {out_root}/<stage>/metrics.json")
    print(f"- 跨阶段比较: {out_root}/comparison.json")
    print(f"- 汇总表: {out_root}/summary.csv")


if __name__ == "__main__":
    main()

