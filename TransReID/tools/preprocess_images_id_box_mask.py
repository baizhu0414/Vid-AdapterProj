#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO + CLIP + BLIP + TransReID preprocessing (without SAM/mask generation).

Output format (nested list):
[
  [
    {
      "image_path": "xxx.jpg",
      "id_embedding": [...],
      "box": [x1n, y1n, x2n, y2n],
      "box_embedding": [...],
      "type": "SUV",
      "type_one_hot": [...],
      "caption": "..."
    },
    ...
  ],
  ...
]
"""

import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO


# ---------------- Config ----------------
INPUT_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images"
OUTPUT_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output"
NESTED_JSON_NAME = "anns_nested.json"

TRANSREID_CFG = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/configs/VeRi/vit_transreid_stride.yml"
TRANSREID_WEIGHT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/vit_transreid_veri.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE}")

DINO_PROCESSOR = None
DINO_MODEL = None
DINO_READY = False
DINO_BACKEND = "none"

DINO_CHECKPOINT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/groundingdino_swinb_cogcoor.pth"
DINO_CONFIG = "/home/c303-2/anaconda3/envs/cy_dbsld/lib/python3.10/site-packages/groundingdino/config/GroundingDINO_SwinB_cfg.py"
DINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

ANN_OUT = Path(OUTPUT_ROOT)
ANN_OUT.mkdir(parents=True, exist_ok=True)
NESTED_JSON_PATH = ANN_OUT / NESTED_JSON_NAME
print(f"[INFO] 输出JSON：{NESTED_JSON_PATH}")


# ---------------- CLIP vehicle type ----------------
print("\n[INFO] Loading CLIP for vehicle type classification...")
CLIP_AVAILABLE = False
try:
    from transformers import CLIPModel, CLIPProcessor

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(DEVICE)
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clip_model.eval()
    CLIP_AVAILABLE = True
    print("[INFO] CLIP loaded successfully.")
except Exception as e:
    print(f"[WARNING] CLIP load failed: {e}")

VEHICLE_TYPES = ["Sedan", "SUV", "MPV", "Van", "Lorry", "Sports Car", "Special Car"]

TYPE_PROMPT_BY_CLASS = {
    "Sedan": "sedan car . saloon car .",
    "SUV": "suv . sport utility vehicle .",
    "MPV": "mpv . minivan . multi purpose vehicle .",
    "Van": "van . cargo van .",
    "Lorry": "big truck . heavy truck . lorry .",
    "Sports Car": "sports car . supercar . race car .",
    "Special Car": "special vehicle . utility vehicle .",
}


def one_hot_by_type(label: str):
    vec = [0] * len(VEHICLE_TYPES)
    idx = VEHICLE_TYPES.index(label) if label in VEHICLE_TYPES else VEHICLE_TYPES.index("Special Car")
    vec[idx] = 1
    return vec


def classify_vehicle_type(pil_crop):
    if not CLIP_AVAILABLE:
        return "Sedan", [1] + [0] * (len(VEHICLE_TYPES) - 1)
    inputs = clip_proc(text=VEHICLE_TYPES, images=pil_crop, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        logits = clip_model(**inputs).logits_per_image[0].cpu().numpy()
    idx = int(np.argmax(logits))
    onehot = [0] * len(VEHICLE_TYPES)
    onehot[idx] = 1
    return VEHICLE_TYPES[idx], onehot


def init_dino_local(config_path: str, checkpoint_path: str):
    global DINO_MODEL, DINO_READY, DINO_BACKEND
    if DINO_READY:
        return True

    cfg = Path(config_path)
    ckpt = Path(checkpoint_path)
    if not cfg.exists() or not ckpt.exists():
        return False

    try:
        from groundingdino.util.inference import load_model

        print(f"[INFO] Loading local Grounding-DINO checkpoint: {ckpt}")
        DINO_MODEL = load_model(str(cfg), str(ckpt))
        DINO_MODEL.to(DEVICE)
        DINO_MODEL.eval()
        DINO_READY = True
        DINO_BACKEND = "local"
        print("[INFO] Local Grounding-DINO loaded.")
        return True
    except Exception as e:
        print(f"[WARNING] Local Grounding-DINO init failed: {e}")
        DINO_MODEL = None
        DINO_READY = False
        DINO_BACKEND = "none"
        return False


def init_dino_hf(model_id: str):
    global DINO_PROCESSOR, DINO_MODEL, DINO_READY, DINO_BACKEND
    if DINO_READY:
        return True
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        print(f"[INFO] Loading HF Grounding-DINO: {model_id}")
        DINO_PROCESSOR = AutoProcessor.from_pretrained(model_id)
        DINO_MODEL = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEVICE)
        DINO_MODEL.eval()
        DINO_READY = True
        DINO_BACKEND = "hf"
        print("[INFO] HF Grounding-DINO loaded.")
        return True
    except Exception as e:
        print(f"[WARNING] HF Grounding-DINO init failed: {e}")
        DINO_PROCESSOR = None
        DINO_MODEL = None
        DINO_READY = False
        DINO_BACKEND = "none"
        return False


def predict_boxes_with_dino_local(path_img: Path, prompt: str, box_threshold: float = 0.2, text_threshold: float = 0.2):
    if not DINO_READY:
        return []
    try:
        from groundingdino.util import box_ops
        from groundingdino.util.inference import load_image, predict

        image_source, image = load_image(str(path_img))
        boxes, logits, _ = predict(
            model=DINO_MODEL,
            image=image,
            caption=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=DEVICE,
        )

        if boxes is None or len(boxes) == 0:
            return []

        h, w = image_source.shape[:2]
        scale = torch.tensor([w, h, w, h], device=boxes.device, dtype=boxes.dtype)
        boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes * scale).cpu().numpy()
        out = []
        for b, s in zip(boxes_xyxy, logits):
            x1, y1, x2, y2 = [float(v) for v in b.tolist()]
            out.append({"box": [x1, y1, x2, y2], "conf": float(s.item())})
        return out
    except Exception:
        return []


def predict_boxes_with_dino_hf(pil_image: Image.Image, prompt: str, box_threshold: float = 0.2, text_threshold: float = 0.2):
    if not DINO_READY:
        return []
    try:
        inputs = DINO_PROCESSOR(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = DINO_MODEL(**inputs)

        target_sizes = torch.tensor([pil_image.size[::-1]], device=DEVICE)
        results = DINO_PROCESSOR.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=target_sizes,
        )[0]

        boxes = []
        for box, score in zip(results.get("boxes", []), results.get("scores", [])):
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            boxes.append({"box": [x1, y1, x2, y2], "conf": float(score.item())})
        return boxes
    except Exception:
        return []


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _build_scored_candidates(boxes, w_img, h_img):
    img_area = max(1.0, float(w_img * h_img))
    out = []

    for det in boxes:
        b = det.get("box", [])
        if len(b) != 4:
            continue

        x1, y1, x2, y2 = [float(v) for v in b]
        x1 = max(0.0, min(float(w_img - 1), x1))
        y1 = max(0.0, min(float(h_img - 1), y1))
        x2 = max(x1 + 1.0, min(float(w_img), x2))
        y2 = max(y1 + 1.0, min(float(h_img), y2))

        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        area_frac = (bw * bh) / img_area
        if bw < 5 or bh < 5:
            continue
        if area_frac < 0.01 or area_frac > 0.92:
            continue

        conf_score = _clip01(float(det.get("conf", 0.35)))
        cx = ((x1 + x2) * 0.5) / max(1.0, float(w_img))
        cy = ((y1 + y2) * 0.5) / max(1.0, float(h_img))
        center_dist = ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5 / 0.7071
        center_score = _clip01(1.0 - center_dist)

        target_area = 0.30
        tol = 0.28
        area_balance = _clip01(1.0 - abs(area_frac - target_area) / tol)

        size_bonus = _clip01((area_frac - 0.12) / 0.35)
        huge_penalty = 0.0
        if area_frac > 0.70:
            huge_penalty = min(0.25, (area_frac - 0.70) * 1.0)

        score = 0.42 * conf_score + 0.28 * center_score + 0.18 * area_balance + 0.12 * size_bonus - huge_penalty
        out.append(
            {
                "box": [x1, y1, x2, y2],
                "score": float(score),
                "w_ratio": float(bw / max(1.0, float(w_img))),
                "h_ratio": float(bh / max(1.0, float(h_img))),
            }
        )

    return out


def select_preferred_box(boxes, w_img, h_img, min_side_ratio=0.20):
    candidates = _build_scored_candidates(boxes, w_img, h_img)
    if not candidates:
        return None

    ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
    best = ranked[0]

    if best["w_ratio"] < min_side_ratio or best["h_ratio"] < min_side_ratio:
        for cand in ranked[1:]:
            if cand["w_ratio"] >= min_side_ratio and cand["h_ratio"] >= min_side_ratio:
                return cand["box"]
        if len(ranked) > 1:
            return ranked[1]["box"]

    return best["box"]


def classify_type_with_dino_crop(path_img: Path, pil_crop: Image.Image):
    if not DINO_READY:
        return "Special Car", one_hot_by_type("Special Car")

    best_label = "Special Car"
    best_score = 0.0

    for label in VEHICLE_TYPES:
        prompt = TYPE_PROMPT_BY_CLASS.get(label, "vehicle . car .")
        boxes = []
        if DINO_BACKEND == "local":
            tmp_path = path_img
            try:
                # local backend classification on crop: fallback to hf style when needed
                boxes = predict_boxes_with_dino_hf(pil_crop, prompt, box_threshold=0.05, text_threshold=0.05)
            except Exception:
                boxes = []
        elif DINO_BACKEND == "hf":
            boxes = predict_boxes_with_dino_hf(pil_crop, prompt, box_threshold=0.05, text_threshold=0.05)

        if not boxes:
            continue
        score = max(float(it.get("conf", 0.0)) for it in boxes)
        if score > best_score:
            best_score = score
            best_label = label

    return best_label, one_hot_by_type(best_label)


def detect_box_and_type_by_dino(path_img: Path, pil: Image.Image):
    if not DINO_READY:
        return None
    w_img, h_img = pil.size
    prompt = "car . vehicle . sedan . suv . hatchback . saloon . side view car . rear view car . front of car ."
    if DINO_BACKEND == "local":
        boxes = predict_boxes_with_dino_local(path_img, prompt=prompt, box_threshold=0.15, text_threshold=0.2)
    else:
        boxes = predict_boxes_with_dino_hf(pil, prompt=prompt, box_threshold=0.15, text_threshold=0.2)

    if not boxes:
        return None

    best = select_preferred_box(boxes, w_img, h_img, min_side_ratio=0.20)
    if best is None:
        return None

    x1, y1, x2, y2 = [int(v) for v in best]
    x1 = max(0, min(w_img - 1, x1))
    y1 = max(0, min(h_img - 1, y1))
    x2 = max(x1 + 1, min(w_img, x2))
    y2 = max(y1 + 1, min(h_img, y2))
    crop = pil.crop((x1, y1, x2, y2)).convert("RGB")
    vtype, vonehot = classify_type_with_dino_crop(path_img, crop)
    return [x1, y1, x2, y2], vtype, vonehot


# ---------------- BLIP caption ----------------
print("\n[INFO] Checking BLIP availability...")
BLIP_AVAILABLE = False
try:
    from transformers import BlipForConditionalGeneration, BlipProcessor

    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(DEVICE)
    blip_model.eval()
    BLIP_AVAILABLE = True
    print("[INFO] BLIP loaded successfully.")
except Exception as e:
    print(f"[WARNING] BLIP load failed: {e}")


def generate_caption(pil_image):
    if BLIP_AVAILABLE:
        inputs = blip_processor(images=pil_image, return_tensors="pt").to(DEVICE)
        out = blip_model.generate(**inputs, max_new_tokens=32)
        return blip_processor.decode(out[0], skip_special_tokens=True)
    return "a vehicle on the road"


# ---------------- YOLO fallback detect ----------------
print("\n[INFO] Loading YOLOv8x for fallback vehicle detection...")
GLOBAL_YOLO = YOLO("yolov8x.pt")
VEHICLE_CLS_IDS = [2, 3, 5, 7]


def predict_boxes_with_yolo(pil_image, conf=0.05):
    img_np = np.array(pil_image.convert("RGB"))
    results = GLOBAL_YOLO(img_np, conf=conf, imgsz=640, verbose=False)
    boxes = []
    for r in results:
        if not r.boxes:
            continue
        for b in r.boxes:
            cls_id = int(b.cls)
            if cls_id not in VEHICLE_CLS_IDS:
                continue
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
            score = float(b.conf[0].cpu().item()) if b.conf is not None else 0.5
            boxes.append({
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "conf": score,
                "cls_id": cls_id,
            })
    return boxes


def filter_boxes(boxes, w_img, h_img, img_path):
    best = select_preferred_box(boxes, w_img, h_img, min_side_ratio=0.20)
    if best is None:
        raise ValueError(f"[ERROR] 图片{img_path.name}无有效车辆框！")
    return [best]


# ---------------- TransReID embedding ----------------
print("\n[INFO] Loading TransReID for feature extraction...")
try:
    import torch.nn as nn
    import yaml
    from model.backbones.vit_pytorch import TransReID
except ImportError as e:
    raise ImportError(f"[FATAL ERROR] TransReID依赖缺失：{e}") from e


def load_cfg(p):
    with open(p, encoding="utf-8") as f:
        d = yaml.safe_load(f)

    class C(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__

    def rec(x):
        for k, v in x.items():
            if isinstance(v, dict):
                x[k] = C(v)
                rec(x[k])

    d = C(d)
    rec(d)
    return d


cfg_tr = load_cfg(TRANSREID_CFG)
transform_reid = T.Compose(
    [
        T.Resize(tuple(cfg_tr.INPUT.SIZE_TEST)),
        T.ToTensor(),
        T.Normalize(cfg_tr.INPUT.PIXEL_MEAN, cfg_tr.INPUT.PIXEL_STD),
    ]
)

model_tr = TransReID(
    img_size=cfg_tr.INPUT.SIZE_TEST,
    patch_size=16,
    stride_size=cfg_tr.MODEL.STRIDE_SIZE,
    in_chans=3,
    num_classes=0,
    embed_dim=768,
    depth=12,
    num_heads=12,
    mlp_ratio=4.0,
    qkv_bias=False,
    drop_rate=0.0,
    attn_drop_rate=0.0,
    camera=0,
    view=0,
    drop_path_rate=0.0,
    norm_layer=nn.LayerNorm,
    local_feature=False,
    sie_xishu=1.0,
)

try:
    state = torch.load(TRANSREID_WEIGHT, map_location="cpu", weights_only=True)
    model_tr.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=False)
    model_tr.to(DEVICE).eval()
    print("[INFO] TransReID loaded successfully.")
except Exception as e:
    raise RuntimeError(f"[FATAL ERROR] TransReID权重加载失败：{e}\\n  请检查权重路径：{TRANSREID_WEIGHT}") from e


def extract_emb(pil):
    t = transform_reid(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        f = model_tr(x=t, cam_label=torch.tensor([0]).to(DEVICE), view_label=torch.tensor([0]).to(DEVICE))
    return F.normalize(f, dim=1).squeeze(0).cpu().numpy().tolist()


# ---------------- Main processing ----------------
def process_single_image(path_img: Path):
    pil = Image.open(path_img).convert("RGB")
    w_img, h_img = pil.size

    caption = generate_caption(pil)

    dino_out = detect_box_and_type_by_dino(path_img, pil)
    if dino_out is not None:
        (x1, y1, x2, y2), vtype, vonehot = dino_out
    else:
        boxes = filter_boxes(predict_boxes_with_yolo(pil), w_img, h_img, path_img)
        x1, y1, x2, y2 = map(int, boxes[0])
        crop = pil.crop((x1, y1, x2, y2)).convert("RGB")
        vtype, vonehot = classify_type_with_dino_crop(path_img, crop)
        if vtype not in VEHICLE_TYPES:
            vtype, vonehot = classify_vehicle_type(crop)

    crop = pil.crop((x1, y1, x2, y2))

    # image-level embedding and selected box embedding
    id_emb = extract_emb(pil)
    box_emb = extract_emb(crop)

    return {
        "image_path": path_img.name,
        "id_embedding": id_emb,
        "box": [x1 / w_img, y1 / h_img, x2 / w_img, y2 / h_img],
        "box_embedding": box_emb,
        "type": vtype,
        "type_one_hot": vonehot,
        "caption": caption,
    }


if __name__ == "__main__":
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    ok_local = init_dino_local(DINO_CONFIG, DINO_CHECKPOINT)
    if not ok_local:
        init_dino_hf(DINO_MODEL_ID)

    print("\n[START] 开始预处理（无SAM/无mask，仅box与语义和ReID特征）")
    print(f"[INFO] 输入根目录：{INPUT_ROOT}")

    car_folders = [f for f in Path(INPUT_ROOT).iterdir() if f.is_dir()]
    print(f"[INFO] 检测到车辆文件夹数：{len(car_folders)}")

    all_results = []
    total_ok = 0
    total_all = 0

    for car_folder in tqdm(car_folders, desc="Processing car folders", ncols=100):
        car_results = []
        img_paths = sorted([p for p in car_folder.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]])
        if not img_paths:
            all_results.append(car_results)
            continue

        for img_path in img_paths:
            total_all += 1
            try:
                r = process_single_image(img_path)
                car_results.append(r)
                total_ok += 1
            except Exception as e:
                print(f"\n[ERROR] 处理失败：{img_path}")
                print(f"  错误类型：{type(e).__name__} | 错误信息：{e}")
                print(f"  错误堆栈：\n{traceback.format_exc()}")
                continue

        all_results.append(car_results)

    with open(NESTED_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("\n[FINISH] 预处理完成（已移除SAM/mask逻辑）")
    print(f"[STATS] 成功：{total_ok}/{total_all}")
    print(f"[STATS] 输出文件：{NESTED_JSON_PATH}")
