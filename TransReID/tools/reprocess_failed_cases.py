#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reprocess failed images listed in failed_cases.jsonl and visualize before/after boxes.

Example:
python TransReID/tools/reprocess_failed_cases.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --failed_jsonl TransReID/3drealcar_dataset/processed_output/failed_cases.jsonl \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --preview_dir TransReID/3drealcar_dataset/failed_reprocess_preview \
  --max_images 200 --use_dino_fallback --allow_hf_fallback
"""

import argparse
import json
import os
import sys
from json import JSONDecodeError
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from ultralytics import YOLO


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from TransReID import preprocess_images_id_box_mask as pp


def parse_args():
    parser = argparse.ArgumentParser("Reprocess failed cases and generate before/after previews")
    parser.add_argument("--input_json", type=str, default=str(PROJECT_ROOT / "TransReID/3drealcar_dataset/processed_output/anns_nested.json"))
    parser.add_argument("--failed_jsonl", type=str, default=str(PROJECT_ROOT / "TransReID/3drealcar_dataset/processed_output/failed_cases.jsonl"))
    parser.add_argument("--image_root", type=str, default=str(PROJECT_ROOT / "TransReID/3drealcar_dataset/train_adapter_images"))
    parser.add_argument("--preview_dir", type=str, default=str(PROJECT_ROOT / "TransReID/3drealcar_dataset/failed_reprocess_preview"))
    parser.add_argument("--max_images", type=int, default=0, help="0 means all failed entries")
    parser.add_argument("--use_dino_fallback", action="store_true")
    parser.add_argument("--dino_offline", action="store_true", default=True)
    parser.add_argument("--allow_hf_fallback", action="store_true")
    parser.add_argument(
        "--dino_checkpoint",
        type=str,
        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/groundingdino_swinb_cogcoor.pth",
    )
    parser.add_argument(
        "--dino_config",
        type=str,
        default="/home/c303-2/anaconda3/envs/cy_dbsld/lib/python3.10/site-packages/groundingdino/config/GroundingDINO_SwinB_cfg.py",
    )
    parser.add_argument("--dino_model_id", type=str, default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--dino_prompt", type=str, default="car . vehicle . sedan . suv .")
    parser.add_argument("--dino_box_threshold", type=float, default=0.25)
    parser.add_argument("--dino_text_threshold", type=float, default=0.25)
    parser.add_argument("--disable_type_recognition", action="store_true")
    parser.add_argument("--type_conf_threshold", type=float, default=0.5)
    parser.add_argument("--debug_detection", action="store_true")
    parser.add_argument("--alpha", type=int, default=90)
    parser.add_argument("--line_width", type=int, default=4)
    parser.add_argument("--compare_models", action="store_true", help="Generate per-image comparison for YOLOv8n/l/x and DINO-only")
    parser.add_argument("--compare_output_dir", type=str, default=str(PROJECT_ROOT / "TransReID/3drealcar_dataset/failed_model_compare_preview"))
    parser.add_argument("--yolo_n_weights", type=str, default="yolov8n.pt")
    parser.add_argument("--yolo_l_weights", type=str, default="yolov8l.pt")
    parser.add_argument("--yolo_x_weights", type=str, default="yolov8x.pt")
    return parser.parse_args()


def load_results(path: Path, folder_count: int):
    if not path.exists():
        return [[] for _ in range(folder_count)]
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        if not isinstance(data, list):
            data = []
    except JSONDecodeError:
        data = pp.recover_groups_from_text(text)

    if len(data) < folder_count:
        data.extend([[] for _ in range(folder_count - len(data))])
    elif len(data) > folder_count:
        data = data[:folder_count]
    return data


def iter_failed_paths(failed_jsonl: Path):
    paths = []
    if not failed_jsonl.exists():
        return paths
    with open(failed_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                path_str = rec.get("image_path", "")
                if path_str:
                    paths.append(Path(path_str))
            except Exception:
                if s.startswith("/"):
                    paths.append(Path(s))
    return paths


def draw_box_with_label(image: Image.Image, box_norm, alpha: int, line_width: int, label: str):
    img = image.convert("RGBA")
    w, h = img.size
    x1 = int(max(0, min(w - 1, float(box_norm[0]) * w)))
    y1 = int(max(0, min(h - 1, float(box_norm[1]) * h)))
    x2 = int(max(x1 + 1, min(w, float(box_norm[2]) * w)))
    y2 = int(max(y1 + 1, min(h, float(box_norm[3]) * h)))

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0, alpha), outline=(255, 255, 0, 255), width=line_width)

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    draw_rgb = ImageDraw.Draw(merged)
    font_size = max(14, int(round(min(w, h) * 0.035)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
    except Exception:
        font = ImageFont.load_default()

    tx = max(0, x1)
    ty = max(0, y1 - font_size - 8)
    bbox = draw_rgb.textbbox((tx, ty), label, font=font)
    draw_rgb.rectangle([bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3], fill=(0, 0, 0))
    draw_rgb.text((tx, ty), label, fill=(255, 255, 0), font=font)
    return merged


def hstack(left: Image.Image, right: Image.Image):
    target_h = max(left.height, right.height)

    def resize_keep_h(img, h):
        if img.height == h:
            return img
        new_w = int(round(img.width * (h / img.height)))
        return img.resize((new_w, h), Image.Resampling.BILINEAR)

    l = resize_keep_h(left, target_h)
    r = resize_keep_h(right, target_h)
    canvas = Image.new("RGB", (l.width + r.width, target_h), (0, 0, 0))
    canvas.paste(l, (0, 0))
    canvas.paste(r, (l.width, 0))
    return canvas


def vstack(top: Image.Image, bottom: Image.Image):
    target_w = max(top.width, bottom.width)

    def resize_keep_w(img, w):
        if img.width == w:
            return img
        new_h = int(round(img.height * (w / img.width)))
        return img.resize((w, new_h), Image.Resampling.BILINEAR)

    t = resize_keep_w(top, target_w)
    b = resize_keep_w(bottom, target_w)
    canvas = Image.new("RGB", (target_w, t.height + b.height), (0, 0, 0))
    canvas.paste(t, (0, 0))
    canvas.paste(b, (0, t.height))
    return canvas


def save_results(path: Path, results):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def make_run_args(args):
    return SimpleNamespace(
        debug_detection=args.debug_detection,
        use_dino_fallback=args.use_dino_fallback,
        dino_prompt=args.dino_prompt,
        dino_box_threshold=args.dino_box_threshold,
        dino_text_threshold=args.dino_text_threshold,
        disable_type_recognition=args.disable_type_recognition,
        type_conf_threshold=args.type_conf_threshold,
    )


def init_dino_if_needed(args):
    if not args.use_dino_fallback:
        return
    if args.dino_offline:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    local_ok = pp.init_dino_local(args.dino_config, args.dino_checkpoint)
    if not local_ok and args.allow_hf_fallback:
        pp.init_dino_hf(args.dino_model_id)


def run_with_yolo_weights(img_path: Path, args, yolo_model) -> dict:
    old_yolo = pp.GLOBAL_YOLO
    old_run_args = pp.RUN_ARGS
    try:
        pp.GLOBAL_YOLO = yolo_model
        pp.RUN_ARGS = make_run_args(args)
        pp.RUN_ARGS.use_dino_fallback = False
        return pp.process_single_image(img_path)
    finally:
        pp.GLOBAL_YOLO = old_yolo
        pp.RUN_ARGS = old_run_args


def run_dino_only(img_path: Path, args) -> dict:
    pil = Image.open(img_path).convert("RGB")
    w_img, h_img = pil.size

    dino_boxes = []
    prompt = args.dino_prompt
    box_thr = args.dino_box_threshold
    text_thr = args.dino_text_threshold

    if pp.DINO_BACKEND == "local":
        dino_boxes = pp.predict_boxes_with_dino_local(img_path, prompt=prompt, box_threshold=box_thr, text_threshold=text_thr)
    elif pp.DINO_BACKEND == "hf":
        dino_boxes = pp.predict_boxes_with_dino_hf(pil, prompt=prompt, box_threshold=box_thr, text_threshold=text_thr)

    if not dino_boxes:
        rescue_prompt = "car . vehicle . automobile . front of car . rear of car . side view car ."
        if pp.DINO_BACKEND == "local":
            dino_boxes = pp.predict_boxes_with_dino_local(
                img_path,
                prompt=rescue_prompt,
                box_threshold=0.08,
                text_threshold=0.12,
            )
        elif pp.DINO_BACKEND == "hf":
            dino_boxes = pp.predict_boxes_with_dino_hf(
                pil,
                prompt=rescue_prompt,
                box_threshold=0.08,
                text_threshold=0.12,
            )

    best = pp.pick_best_candidate(dino_boxes, w_img, h_img) if dino_boxes else None
    if best is None:
        box_xyxy = [0.0, 0.0, float(w_img), float(h_img)]
        no_box = True
    else:
        box_xyxy = best["box"]
        no_box = False

    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    x1 = max(0, min(w_img - 1, x1))
    y1 = max(0, min(h_img - 1, y1))
    x2 = max(x1 + 1, min(w_img, x2))
    y2 = max(y1 + 1, min(h_img, y2))

    vehicle_type, type_conf, _ = pp.classify_vehicle_type(img_path, pil, [x1, y1, x2, y2])
    if no_box:
        vehicle_type = "Special Car"
        type_conf = 0.0

    return {
        "image_path": img_path.name,
        "box": [x1 / w_img, y1 / h_img, x2 / w_img, y2 / h_img],
        "type": vehicle_type,
        "type_confidence": float(type_conf),
        "no_box": no_box,
    }


def load_yolo_model_safely(weights: str):
    try:
        return YOLO(weights), None
    except Exception as e:
        return None, str(e)


def draw_model_compare_quad(src_img: Image.Image, predictions: dict, alpha: int, line_width: int):
    order = ["yolov8n", "yolov8l", "yolov8x", "dino_only"]
    panels = []
    for key in order:
        item = predictions.get(key)
        if item is None:
            label = f"{key}: unavailable"
            show_item = {"box": [0.0, 0.0, 1.0, 1.0], "type": "N/A", "type_confidence": 0.0}
            panel = draw_box_with_label(src_img, show_item["box"], alpha, line_width, label)
            panels.append(panel)
            continue

        box = item.get("box", [0.0, 0.0, 1.0, 1.0])
        label = f"{key}: {item.get('type', 'Unknown')} ({float(item.get('type_confidence', 0.0)):.2f})"
        if item.get("no_box", False):
            label += " | no_box"
        panel = draw_box_with_label(src_img, box, alpha, line_width, label)
        panels.append(panel)

    top = hstack(panels[0], panels[1])
    bottom = hstack(panels[2], panels[3])
    return vstack(top, bottom)


def main():
    args = parse_args()
    input_json = Path(args.input_json)
    failed_jsonl = Path(args.failed_jsonl)
    image_root = Path(args.image_root)
    preview_dir = Path(args.preview_dir)
    compare_output_dir = Path(args.compare_output_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    if args.compare_models:
        compare_output_dir.mkdir(parents=True, exist_ok=True)

    subfolders = sorted([p for p in image_root.iterdir() if p.is_dir()])
    folder_idx = {p.name: i for i, p in enumerate(subfolders)}
    all_results = load_results(input_json, len(subfolders))

    failed_paths = iter_failed_paths(failed_jsonl)
    if args.max_images > 0:
        failed_paths = failed_paths[: args.max_images]

    pp.RUN_ARGS = make_run_args(args)
    init_dino_if_needed(args)

    yolo_models = {}
    yolo_errors = {}
    if args.compare_models:
        yolo_models["yolov8n"], yolo_errors["yolov8n"] = load_yolo_model_safely(args.yolo_n_weights)
        yolo_models["yolov8l"], yolo_errors["yolov8l"] = load_yolo_model_safely(args.yolo_l_weights)
        yolo_models["yolov8x"], yolo_errors["yolov8x"] = load_yolo_model_safely(args.yolo_x_weights)
        for k, err in yolo_errors.items():
            if err:
                print(f"[WARN] {k} load failed: {err}")

    updated = 0
    saved_preview = 0
    skipped = 0

    for idx, img_path in enumerate(tqdm(failed_paths, desc="Reprocessing failed cases", ncols=100)):
        if not img_path.exists():
            skipped += 1
            continue

        folder_name = img_path.parent.name
        if folder_name not in folder_idx:
            skipped += 1
            continue

        gid = folder_idx[folder_name]
        group = all_results[gid] if isinstance(all_results[gid], list) else []
        existing_index_by_name = {
            item.get("image_path"): i
            for i, item in enumerate(group)
            if isinstance(item, dict) and isinstance(item.get("image_path"), str)
        }

        before_item = None
        if img_path.name in existing_index_by_name:
            before_item = group[existing_index_by_name[img_path.name]]

        try:
            new_item = pp.process_single_image(img_path)
        except Exception:
            skipped += 1
            continue

        if img_path.name in existing_index_by_name:
            group[existing_index_by_name[img_path.name]] = new_item
        else:
            group.append(new_item)
        all_results[gid] = group
        updated += 1

        try:
            src_img = Image.open(img_path).convert("RGB")
            if not isinstance(before_item, dict):
                before_item = {
                    "box": [0.0, 0.0, 1.0, 1.0],
                    "type": "Unknown",
                    "type_confidence": 0.0,
                }

            left_label = f"Before: {before_item.get('type', 'Unknown')} ({float(before_item.get('type_confidence', 0.0)):.2f})"
            right_label = f"After: {new_item.get('type', 'Unknown')} ({float(new_item.get('type_confidence', 0.0)):.2f})"

            alpha = max(0, min(255, args.alpha))
            lw = max(1, int(args.line_width))
            before_img = draw_box_with_label(src_img, before_item.get("box", [0, 0, 1, 1]), alpha, lw, left_label)
            after_img = draw_box_with_label(src_img, new_item.get("box", [0, 0, 1, 1]), alpha, lw, right_label)
            merged = hstack(before_img, after_img)

            out_name = f"{saved_preview:04d}_{folder_name}_{img_path.name}"
            merged.save(preview_dir / out_name, quality=95)
            saved_preview += 1
        except Exception:
            pass

        if args.compare_models:
            try:
                src_img_cmp = Image.open(img_path).convert("RGB")
                preds = {}
                for key in ["yolov8n", "yolov8l", "yolov8x"]:
                    mdl = yolo_models.get(key)
                    if mdl is None:
                        preds[key] = None
                        continue
                    out = run_with_yolo_weights(img_path, args, mdl)
                    out["no_box"] = bool(out.get("box") == [0.0, 0.0, 1.0, 1.0])
                    preds[key] = out

                if pp.DINO_READY:
                    preds["dino_only"] = run_dino_only(img_path, args)
                else:
                    preds["dino_only"] = None

                alpha = max(0, min(255, args.alpha))
                lw = max(1, int(args.line_width))
                quad = draw_model_compare_quad(src_img_cmp, preds, alpha, lw)
                cmp_name = f"{idx:04d}_{folder_name}_{img_path.name}"
                quad.save(compare_output_dir / cmp_name, quality=95)
            except Exception:
                pass

    save_results(input_json, all_results)

    print(f"[DONE] updated={updated} | skipped={skipped}")
    print(f"[DONE] saved_json={input_json}")
    print(f"[DONE] preview_dir={preview_dir} | preview_count={saved_preview}")
    if args.compare_models:
        print(f"[DONE] compare_output_dir={compare_output_dir}")


if __name__ == "__main__":
    main()
