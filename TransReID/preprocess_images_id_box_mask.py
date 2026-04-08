#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced preprocessing with Box, Type, ID Embedding, Box Embedding, Type One-hot, and Caption.

Output JSON format:
[
  [
    {
      "image_path": "xxx.jpg",
      "id_embedding": "/path/to/id_emb/FOLDER_id_embedding.json",
      "box": [x1n, y1n, x2n, y2n],
      "type": "Sedan",
      "color": "blue",
      "box_embedding": "/path/to/box_emb/FOLDER_box_embedding.json",
      "type_one_hot": [7-dim one-hot vector],
      "caption": "a blue sedan, urban street with buildings"
    },
    ...
  ],
  ...
]

Caption生成流程:
1. LLaVA提取颜色（输入：裁剪后的车辆图片）
2. BLIP生成场景描述（输入：完整原图）
3. 组合成最终caption: "a [color] [type], [blip scene description]"
4. 同一子文件夹下所有图片的颜色会统一为多数颜色

# 处理全部数据（启用所有功能）
python TransReID/preprocess_images_id_box_mask.py --use_dino_fallback --dino_offline

# 仅处理前 1000 张图
python TransReID/preprocess_images_id_box_mask.py --max_images 1000

# 仅处理前 200 个子文件夹
python TransReID/preprocess_images_id_box_mask.py --max_folders 200 --use_dino_fallback --dino_offline --resume

# 禁用ReID、BLIP或LLaVA（加快速度）
python TransReID/preprocess_images_id_box_mask.py --disable_reid --disable_blip --disable_llava

# 从已有 anns_nested.json 继续，跳过已处理图片
python TransReID/preprocess_images_id_box_mask.py --use_dino_fallback --dino_offline --resume

# 继续时也重算已处理图片
python TransReID/preprocess_images_id_box_mask.py --resume --reprocess_existing

# 复用已有的box和type，只提取颜色和caption（适合已有box/type数据的场景）
python TransReID/preprocess_images_id_box_mask.py --resume --reprocess_existing --skip_existing_box --skip_existing_type

# 复用所有已有字段，只更新缺失的字段（最快）
python TransReID/preprocess_images_id_box_mask.py --resume --reprocess_existing --skip_all_existing

参数说明：
--resume：从现有 anns_nested.json 恢复并继续。
--reprocess_existing：即使 JSON 已有该图片，也重新计算并覆盖。
--debug_detection：打印 DETR/DINO 的详细调试日志。
--max_folders INT：本次最多处理多少个子文件夹，0 表示不限制。
--max_images INT：本次最多处理多少张图片，0 表示不限制。
--use_dino_fallback：启用 DINO 回退（满足条件时调用 DINO）。
--dino_offline：离线模式加载 DINO（设置 TRANSFORMERS_OFFLINE/HF_HUB_OFFLINE）。
--reid_model_path PATH：ReID模型权重路径。
--reid_config_file PATH：ReID配置文件路径。
--blip_model_id STR：BLIP模型HuggingFace ID（用于场景描述）。
--llava_model_id STR：LLaVA模型HuggingFace ID（用于颜色提取）。
--disable_reid：禁用ReID ID embedding提取。
--disable_blip：禁用BLIP场景描述生成。
--disable_llava：禁用LLaVA颜色提取（颜色默认为gray）。
--disable_type_recognition：关闭车型识别（type 直接走 fallback）。

复用已有字段（跳过处理，提高速度）：
--skip_existing_box：复用已有box，跳过box检测。
--skip_existing_type：复用已有type，跳过车型识别。
--skip_existing_color：复用已有color，跳过颜色提取。
--skip_existing_id_embedding：复用已有id_embedding，跳过ID embedding提取。
--skip_existing_caption：复用已有caption，跳过caption生成。
--skip_all_existing：复用所有已有字段（上述所有skip选项的快捷方式）。
"""

import argparse
import json
import math
import os
import sys
import traceback
from collections import Counter
from json import JSONDecodeError
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# 添加TransReID到路径
PROJECT_ROOT = Path(__file__).parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


INPUT_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images"
OUTPUT_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output"
OUTPUT_JSON_NAME = "anns_nested.json"

# 新增：embedding分离存储路径
ID_EMB_DIR = Path(OUTPUT_ROOT) / "id_emb"
BOX_EMB_DIR = Path(OUTPUT_ROOT) / "box_emb"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE}")

# DETR primary detector
DETR_PROCESSOR = None
DETR_MODEL = None
DETR_READY = False

# Optional DINO fallback (used when DETR misses or DETR box looks suspicious).
DINO_PROCESSOR = None
DINO_MODEL = None
DINO_READY = False
DINO_BACKEND = "none"
RUN_ARGS = None

# ReID model for ID embedding extraction
REID_MODEL = None
REID_READY = False
REID_CFG = None

# BLIP model for caption generation (scene description)
BLIP_PROCESSOR = None
BLIP_MODEL = None
BLIP_READY = False

# LLaVA model for color extraction
LLAVA_MODEL = None
LLAVA_PROCESSOR = None
LLAVA_READY = False

# 车辆颜色列表
CAR_COLORS = [
    "black", "white", "gray", "silver", "red", "blue",
    "green", "yellow", "orange", "brown", "beige", "gold"
]

OUT_PATH = Path(OUTPUT_ROOT)
OUT_PATH.mkdir(parents=True, exist_ok=True)
ID_EMB_DIR.mkdir(parents=True, exist_ok=True)
BOX_EMB_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = OUT_PATH / OUTPUT_JSON_NAME
print(f"[INFO] Output JSON: {OUTPUT_JSON}")
print(f"[INFO] ID Embedding Dir: {ID_EMB_DIR}")
print(f"[INFO] Box Embedding Dir: {BOX_EMB_DIR}")
FAILED_LOG_TXT = OUT_PATH / "failed_cases.log"
FAILED_LOG_JSONL = OUT_PATH / "failed_cases.jsonl"


# DETR uses COCO label ids: car=3, bus=6, truck=8
VEHICLE_CLS_IDS = [3, 6, 8]
# 轿车、两厢车、运动型多用途车、多用途商务车、厢式货车、卡车、特殊车辆
VEHICLE_TYPE_CLASSES = ["Sedan", "Hatchback", "SUV", "MPV", "Van", "Truck", "Special Car"]
FALLBACK_TYPE = "Special Car"
NUM_BANDS = 6  # 傅里叶编码频带数，输出维度 = 4 * 2 * NUM_BANDS = 48

TYPE_PROMPT_BY_CLASS = {
    "Sedan": "sedan car . saloon car .",
    "Hatchback": "hatchback car . compact hatchback .",
    "SUV": "suv . sport utility vehicle .",
    "MPV": "mpv . minivan . multi purpose vehicle .",
    "Van": "van . cargo van .",
    "Truck": "big truck . heavy truck . lorry ."
}

TYPE_CANDIDATES = [
    label for label in VEHICLE_TYPE_CLASSES
    if label != FALLBACK_TYPE and label in TYPE_PROMPT_BY_CLASS
]


def is_selected_k_out_of_range_error(err: Exception) -> bool:
    msg = str(err).lower()
    return "selected index k out of range" in msg or "index k out of range" in msg


def expand_crop_box(x1, y1, x2, y2, w_img, h_img, min_side=96, pad_ratio=0.08):
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    half_w = max(bw * (0.5 + pad_ratio), min_side * 0.5)
    half_h = max(bh * (0.5 + pad_ratio), min_side * 0.5)

    nx1 = int(max(0, min(w_img - 1, round(cx - half_w))))
    ny1 = int(max(0, min(h_img - 1, round(cy - half_h))))
    nx2 = int(max(nx1 + 1, min(w_img, round(cx + half_w))))
    ny2 = int(max(ny1 + 1, min(h_img, round(cy + half_h))))
    return nx1, ny1, nx2, ny2


def init_detr(model_id: str):
    global DETR_PROCESSOR, DETR_MODEL, DETR_READY
    if DETR_READY:
        return True
    try:
        from transformers import DetrForObjectDetection, DetrImageProcessor

        print(f"[INFO] Loading DETR primary model: {model_id}")
        DETR_PROCESSOR = DetrImageProcessor.from_pretrained(model_id)
        DETR_MODEL = DetrForObjectDetection.from_pretrained(model_id).to(DEVICE)
        DETR_MODEL.eval()
        DETR_READY = True
        print("[INFO] DETR primary detector is ready.")
        return True
    except Exception as e:
        print(f"[ERROR] DETR init failed: {e}")
        DETR_PROCESSOR = None
        DETR_MODEL = None
        DETR_READY = False
        return False


def predict_boxes_with_detr(pil_image, threshold=0.20):
    if not DETR_READY:
        return []
    try:
        inputs = DETR_PROCESSOR(images=pil_image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = DETR_MODEL(**inputs)

        target_sizes = torch.tensor([pil_image.size[::-1]], device=DEVICE)
        results = DETR_PROCESSOR.post_process_object_detection(outputs, threshold=threshold, target_sizes=target_sizes)[0]

        boxes = []
        for box, score, label in zip(results.get("boxes", []), results.get("scores", []), results.get("labels", [])):
            cls_id = int(label.item())
            if cls_id not in VEHICLE_CLS_IDS:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            boxes.append({"box": [x1, y1, x2, y2], "conf": float(score.item())})
        return boxes
    except Exception as e:
        print(f"[WARNING] DETR inference failed: {e}")
        return []


def init_dino_hf(model_id: str):
    global DINO_PROCESSOR, DINO_MODEL, DINO_READY, DINO_BACKEND
    if DINO_READY:
        return True
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        print(f"[INFO] Loading Grounding-DINO fallback model: {model_id}")
        DINO_PROCESSOR = AutoProcessor.from_pretrained(model_id)
        DINO_MODEL = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEVICE)
        DINO_MODEL.eval()
        DINO_READY = True
        DINO_BACKEND = "hf"
        print("[INFO] Grounding-DINO fallback is ready.")
        return True
    except Exception as e:
        print(f"[WARNING] Grounding-DINO fallback init failed: {e}")
        DINO_PROCESSOR = None
        DINO_MODEL = None
        DINO_READY = False
        DINO_BACKEND = "none"
        return False


def init_dino_local(config_path: str, checkpoint_path: str):
    global DINO_MODEL, DINO_READY, DINO_BACKEND
    if DINO_READY:
        return True

    cfg = Path(config_path) if config_path else None
    ckpt = Path(checkpoint_path) if checkpoint_path else None
    if cfg is None or ckpt is None or not cfg.exists() or not ckpt.exists():
        return False

    try:
        from groundingdino.util.inference import load_model

        print(f"[INFO] Loading local Grounding-DINO checkpoint: {ckpt}")
        DINO_MODEL = load_model(str(cfg), str(ckpt))
        DINO_MODEL.to(DEVICE)
        DINO_MODEL.eval()
        DINO_READY = True
        DINO_BACKEND = "local"
        print("[INFO] Local Grounding-DINO fallback is ready.")
        return True
    except Exception as e:
        print(f"[WARNING] Local Grounding-DINO init failed: {e}")
        DINO_MODEL = None
        DINO_READY = False
        DINO_BACKEND = "none"
        return False


def predict_boxes_with_dino_hf(pil_image, prompt: str, box_threshold: float, text_threshold: float):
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
    except Exception as e:
        print(f"[WARNING] Grounding-DINO HF inference failed: {e}")
        return []


def predict_boxes_with_dino_local(path_img: Path, prompt: str, box_threshold: float, text_threshold: float):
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
    except Exception as e:
        if is_selected_k_out_of_range_error(e):
            if RUN_ARGS is not None and RUN_ARGS.debug_detection:
                print(f"[DEBUG] Local Grounding-DINO skipped (selected-k issue): {path_img}")
        else:
            print(f"[WARNING] Local Grounding-DINO inference failed: {e}")
        return []


def classify_vehicle_type_dino_hf(pil_crop: Image.Image, conf_threshold: float):
    if not DINO_READY:
        return FALLBACK_TYPE, 0.0, "none"

    best_label = FALLBACK_TYPE
    best_score = 0.0
    try:
        for label in TYPE_CANDIDATES:
            prompt = TYPE_PROMPT_BY_CLASS[label]
            inputs = DINO_PROCESSOR(images=pil_crop, text=prompt, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                outputs = DINO_MODEL(**inputs)
            target_sizes = torch.tensor([pil_crop.size[::-1]], device=DEVICE)
            results = DINO_PROCESSOR.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.05,
                text_threshold=0.05,
                target_sizes=target_sizes,
            )[0]
            scores = results.get("scores", [])
            if len(scores) == 0:
                continue
            score_val = float(max([s.item() for s in scores]))
            if score_val > best_score:
                best_score = score_val
                best_label = label
    except Exception as e:
        print(f"[WARNING] DINO HF type classification failed: {e}")
        return FALLBACK_TYPE, 0.0, "hf_failed"

    if best_score < conf_threshold:
        return FALLBACK_TYPE, best_score, "hf_low_conf"
    return best_label, best_score, "hf"


def classify_vehicle_type_dino_local(path_img: Path, box_xyxy, conf_threshold: float):
    if not DINO_READY:
        return FALLBACK_TYPE, 0.0, "none"

    try:
        from groundingdino.util.inference import load_image, predict
    except Exception as e:
        print(f"[WARNING] Grounding-DINO local type import failed: {e}")
        return FALLBACK_TYPE, 0.0, "local_import_failed"

    try:
        image_source, image = load_image(str(path_img))
        h, w = image_source.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        x1 = max(0.0, min(float(w - 1), x1))
        y1 = max(0.0, min(float(h - 1), y1))
        x2 = max(x1 + 1.0, min(float(w), x2))
        y2 = max(y1 + 1.0, min(float(h), y2))
        x1i, y1i, x2i, y2i = expand_crop_box(x1, y1, x2, y2, w, h)
        crop = image[:, y1i:y2i, x1i:x2i]
        if crop is None or crop.numel() == 0:
            return FALLBACK_TYPE, 0.0, "local_empty_crop"

        best_label = FALLBACK_TYPE
        best_score = 0.0
        label_err_count = 0
        for label in TYPE_CANDIDATES:
            prompt = TYPE_PROMPT_BY_CLASS[label]
            try:
                boxes, logits, _ = predict(
                    model=DINO_MODEL,
                    image=crop,
                    caption=prompt,
                    box_threshold=0.05,
                    text_threshold=0.05,
                    device=DEVICE,
                )
            except Exception as e:
                label_err_count += 1
                if RUN_ARGS is not None and RUN_ARGS.debug_detection:
                    print(f"[DEBUG] Local DINO type skip label={label}: {e} | image={path_img}")
                continue
            if logits is None or len(logits) == 0:
                continue
            score_val = float(logits.max().item())
            if score_val > best_score:
                best_score = score_val
                best_label = label

        if label_err_count == len(TYPE_CANDIDATES):
            return FALLBACK_TYPE, 0.0, "local_predict_failed"

        if best_score < conf_threshold:
            return FALLBACK_TYPE, best_score, "local_low_conf"
        return best_label, best_score, "local"
    except Exception as e:
        print(f"[WARNING] DINO local type classification failed: {e}")
        return FALLBACK_TYPE, 0.0, "local_failed"


def classify_vehicle_type(path_img: Path, pil_image: Image.Image, box_xyxy):
    conf_thr = RUN_ARGS.type_conf_threshold
    if RUN_ARGS.disable_type_recognition:
        return FALLBACK_TYPE, 0.0, "disabled"
    if not DINO_READY:
        return FALLBACK_TYPE, 0.0, "dino_not_ready"

    if DINO_BACKEND == "local":
        return classify_vehicle_type_dino_local(path_img, box_xyxy, conf_threshold=conf_thr)

    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    x1 = max(0, min(pil_image.width - 1, x1))
    y1 = max(0, min(pil_image.height - 1, y1))
    x2 = max(x1 + 1, min(pil_image.width, x2))
    y2 = max(y1 + 1, min(pil_image.height, y2))
    crop = pil_image.crop((x1, y1, x2, y2)).convert("RGB")
    return classify_vehicle_type_dino_hf(crop, conf_threshold=conf_thr)


# ==================== 新增功能函数 ====================

def init_reid_model(model_path: str, config_file: str):
    """初始化ReID模型用于提取ID embedding"""
    global REID_MODEL, REID_READY, REID_CFG
    if REID_READY:
        return True

    try:
        from config import cfg
        from model import make_model

        print(f"[INFO] Loading ReID model from: {model_path}")

        # 加载配置
        cfg.defrost()
        cfg.merge_from_file(config_file)
        cfg.freeze()
        REID_CFG = cfg

        # 从checkpoint中读取num_classes（避免硬编码）
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        # 尝试从checkpoint推断num_classes
        num_classes = 1730  # 默认值
        if isinstance(checkpoint, dict):
            # 查找classifier权重来推断num_classes
            for key in checkpoint.keys():
                if 'classifier' in key and 'weight' in key:
                    num_classes = checkpoint[key].shape[0]
                    print(f"[INFO] Inferred num_classes={num_classes} from checkpoint")
                    break

        # 创建模型（使用推断的num_classes）
        # camera_num和view_num根据配置设置
        camera_num = 7 if cfg.MODEL.SIE_CAMERA else 0
        view_num = 3 if cfg.MODEL.SIE_VIEW else 0

        REID_MODEL = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
        REID_MODEL.load_param(model_path)
        REID_MODEL = REID_MODEL.to(DEVICE)
        REID_MODEL.eval()

        REID_READY = True
        print("[INFO] ReID model ready for ID embedding extraction.")
        return True
    except Exception as e:
        print(f"[ERROR] ReID model init failed: {e}")
        traceback.print_exc()
        REID_MODEL = None
        REID_READY = False
        return False


def init_blip_model(model_id: str = "Salesforce/blip-image-captioning-base"):
    """初始化BLIP模型用于生成场景描述（针对整张图片）"""
    global BLIP_PROCESSOR, BLIP_MODEL, BLIP_READY
    if BLIP_READY:
        return True

    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        print(f"[INFO] Loading BLIP model for scene description: {model_id}")
        BLIP_PROCESSOR = BlipProcessor.from_pretrained(model_id)
        BLIP_MODEL = BlipForConditionalGeneration.from_pretrained(
            model_id,
            use_safetensors=True
        ).to(DEVICE)
        BLIP_MODEL.eval()

        BLIP_READY = True
        print("[INFO] BLIP model ready for scene description.")
        return True
    except Exception as e:
        print(f"[WARNING] BLIP model init failed: {e}")
        BLIP_PROCESSOR = None
        BLIP_MODEL = None
        BLIP_READY = False
        return False


def init_llava(model_id: str = "llava-hf/llava-1.5-7b-hf"):
    """初始化LLaVA模型用于颜色识别（针对裁剪后的车辆图片）"""
    global LLAVA_MODEL, LLAVA_PROCESSOR, LLAVA_READY
    if LLAVA_READY:
        return True

    try:
        from transformers import LlavaForConditionalGeneration, AutoProcessor

        print(f"[INFO] Loading LLaVA model for color extraction: {model_id}")
        LLAVA_PROCESSOR = AutoProcessor.from_pretrained(model_id)
        LLAVA_MODEL = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        LLAVA_READY = True
        print("[INFO] LLaVA model ready for color extraction.")
        return True
    except Exception as e:
        print(f"[WARNING] LLaVA model init failed: {e}")
        LLAVA_MODEL = None
        LLAVA_PROCESSOR = None
        LLAVA_READY = False
        return False


def extract_color_from_llava(cropped_image: Image.Image) -> str:
    """
    使用LLaVA识别车辆颜色（输入裁剪后的车辆图片）

    Args:
        cropped_image: 裁剪后的车辆图片

    Returns:
        颜色名称
    """
    if not LLAVA_READY:
        return "gray"

    try:
        color_list = ", ".join(CAR_COLORS)
        prompt = f"""Look at the car in this image. What is the main color of the car?
Choose ONLY ONE from this list: {color_list}
Answer with just the color name, nothing else."""

        # LLaVA格式
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        prompt_text = LLAVA_PROCESSOR.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = LLAVA_PROCESSOR(images=cropped_image, text=prompt_text, return_tensors="pt").to(DEVICE)

        # 生成回复
        with torch.no_grad():
            outputs = LLAVA_MODEL.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                temperature=0.0
            )

        # 解码（跳过输入部分）
        generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
        response = LLAVA_PROCESSOR.decode(generated_ids, skip_special_tokens=True).strip()

        # 解析回复，匹配预定义颜色
        response_lower = response.lower()
        for color in CAR_COLORS:
            if color in response_lower:
                return color

        # 如果没有匹配，返回默认颜色
        return "gray"

    except Exception as e:
        print(f"[WARNING] LLaVA color extraction failed: {e}")
        return "gray"


def generate_blip_scene_description(full_image: Image.Image) -> str:
    """
    使用BLIP生成场景描述（输入整张原图）

    Args:
        full_image: 完整的原始图片

    Returns:
        场景描述文本
    """
    if not BLIP_READY:
        return ""

    try:
        inputs = BLIP_PROCESSOR(images=full_image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = BLIP_MODEL.generate(**inputs, max_length=50)

        blip_caption = BLIP_PROCESSOR.decode(out[0], skip_special_tokens=True)
        return blip_caption.strip()

    except Exception as e:
        print(f"[WARNING] BLIP scene description failed: {e}")
        return ""


def fourier_feats_sin_cos(box_coords: torch.Tensor, num_bands: int = NUM_BANDS) -> torch.Tensor:
    """
    box坐标傅里叶编码（正余弦），输出48维特征
    输入: box_coords [4] 单box / [B,4] 批量box (归一化坐标 0-1)
    输出: fourier [48] / [B,48] 编码特征
    """
    if box_coords.dim() == 1:
        box_coords = box_coords.unsqueeze(0)
    B = box_coords.shape[0]
    device = box_coords.device

    # 生成频率尺度: [2^0*π, 2^1*π, ..., 2^(num_bands-1)*π]
    scales = (2 ** torch.arange(num_bands, device=device).float()) * math.pi

    # box_coords: [B, 4] -> [B, 4, 1] * [num_bands] -> [B, 4, num_bands]
    coords = box_coords.unsqueeze(-1) * scales

    # 裁剪数值，防止sin/cos溢出
    coords = torch.clamp(coords, -10 * math.pi, 10 * math.pi)

    # 计算sin和cos
    sin = torch.sin(coords)  # [B, 4, num_bands]
    cos = torch.cos(coords)  # [B, 4, num_bands]

    # 拼接并展平: [B, 4, num_bands, 2] -> [B, 4*num_bands*2]
    fourier = torch.cat([sin, cos], dim=-1).view(B, -1)

    return fourier.squeeze(0) if B == 1 else fourier


def type_to_onehot(vehicle_type: str) -> list:
    """
    将车型转换为one-hot编码
    输入: vehicle_type (str) - 车型名称
    输出: one_hot (list) - 7维one-hot向量
    """
    try:
        idx = VEHICLE_TYPE_CLASSES.index(vehicle_type)
    except ValueError:
        # 如果类型不在列表中，默认为Special Car
        idx = VEHICLE_TYPE_CLASSES.index(FALLBACK_TYPE)

    one_hot = [0.0] * len(VEHICLE_TYPE_CLASSES)
    one_hot[idx] = 1.0
    return one_hot


def extract_id_embedding(pil_image: Image.Image, box_xyxy: list) -> list:
    """
    使用ReID模型提取ID embedding。
    通过 make_model 完整路径（JPM=True 时输出 3840 维，JPM=False 时输出 768 维），
    与 test.py / do_inference 推理路径严格一致。
    输入: pil_image - PIL图片, box_xyxy - box坐标 [x1, y1, x2, y2] (像素坐标)
    输出: embedding (list) - ID特征向量（当前配置下为 3840 维）
    """
    if not REID_READY:
        print("[WARNING] ReID model not ready, returning zero embedding")
        return [0.0] * 3840

    try:
        from torchvision import transforms as T

        # 裁剪box区域
        x1, y1, x2, y2 = [int(v) for v in box_xyxy]
        x1 = max(0, min(pil_image.width - 1, x1))
        y1 = max(0, min(pil_image.height - 1, y1))
        x2 = max(x1 + 1, min(pil_image.width, x2))
        y2 = max(y1 + 1, min(pil_image.height, y2))
        crop = pil_image.crop((x1, y1, x2, y2)).convert("RGB")

        # 预处理（与训练/测试时保持一致）
        transform = T.Compose([
            T.Resize(REID_CFG.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=REID_CFG.INPUT.PIXEL_MEAN, std=REID_CFG.INPUT.PIXEL_STD)
        ])

        img_tensor = transform(crop).unsqueeze(0).to(DEVICE)

        # 提取特征：直接调用完整 make_model forward，与 test.py/do_inference 路径一致。
        # JPM=True 时 eval 返回 [global, local1/4, local2/4, local3/4, local4/4] 拼接，共 3840 维。
        # JPM=False 时 eval 返回 768 维。
        with torch.no_grad():
            cam_label = torch.zeros(1, dtype=torch.long).to(DEVICE)
            view_label = torch.zeros(1, dtype=torch.long).to(DEVICE)
            feat = REID_MODEL(img_tensor, cam_label=cam_label, view_label=view_label)
            feat = F.normalize(feat, p=2, dim=1)

        return feat.cpu().squeeze(0).tolist()
    except Exception as e:
        print(f"[WARNING] ID embedding extraction failed: {e}")
        return [0.0] * 3840


def generate_caption(full_image: Image.Image, vehicle_type: str, color: str) -> str:
    """
    生成最终caption，格式: a [color] [type], [blip scene description]

    Args:
        full_image: 完整的原始图片（用于BLIP生成场景描述）
        vehicle_type: 车型
        color: 车辆颜色（由LLaVA从裁剪图提取）

    Returns:
        caption (str) - 结构化描述
    """
    # 使用BLIP生成场景描述（针对整张图）
    blip_scene = generate_blip_scene_description(full_image)

    # 组合最终caption
    if blip_scene:
        caption = f"a {color} {vehicle_type.lower()}, {blip_scene}"
    else:
        caption = f"a {color} {vehicle_type.lower()}"

    return caption


def clamp_box(box, w_img, h_img):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(float(w_img - 1), x1))
    y1 = max(0.0, min(float(h_img - 1), y1))
    x2 = max(x1 + 1.0, min(float(w_img), x2))
    y2 = max(y1 + 1.0, min(float(h_img), y2))
    return [x1, y1, x2, y2]


def box_iou_xyxy(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    union = max(1.0, area_a + area_b - inter)
    return inter / union


def eval_box_quality(box, conf, w_img, h_img):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    img_area = max(1.0, float(w_img * h_img))
    area_frac = (bw * bh) / img_area

    cx = ((x1 + x2) * 0.5) / max(1.0, float(w_img))
    cy = ((y1 + y2) * 0.5) / max(1.0, float(h_img))
    center_dist = ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5 / 0.7071
    center_score = max(0.0, min(1.0, 1.0 - center_dist))

    target_area = 0.24
    area_score = max(0.0, min(1.0, 1.0 - abs(area_frac - target_area) / target_area))

    edge_margin_x = max(6, int(0.02 * w_img))
    edge_margin_y = max(6, int(0.02 * h_img))
    edge_touch = int(x1 <= edge_margin_x) + int(y1 <= edge_margin_y) + int(x2 >= w_img - edge_margin_x) + int(y2 >= h_img - edge_margin_y)
    edge_penalty = 0.12 * edge_touch
    huge_penalty = 0.45 if area_frac >= 0.68 else 0.0

    quality = 0.45 * max(0.0, min(1.0, float(conf))) + 0.32 * center_score + 0.23 * area_score - edge_penalty - huge_penalty
    return {
        "quality": float(quality),
        "area_frac": float(area_frac),
        "center_dist": float(center_dist),
        "edge_touch": int(edge_touch),
    }


def is_box_suspicious(box, conf, w_img, h_img):
    m = eval_box_quality(box, conf, w_img, h_img)
    return bool(
        m["center_dist"] > 0.42
        or m["area_frac"] < 0.08
        or m["area_frac"] > 0.75
        or m["edge_touch"] >= 2
        or m["quality"] < 0.30
    )


def is_detr_anomalous_box(box, conf, w_img, h_img):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    w_frac = bw / max(1.0, float(w_img))
    h_frac = bh / max(1.0, float(h_img))
    area_frac = w_frac * h_frac
    aspect = bw / bh
    y2_frac = y2 / max(1.0, float(h_img))
    y1_frac = y1 / max(1.0, float(h_img))

    severe_top_strip = (
        w_frac >= 0.88
        and h_frac <= 0.38
        and aspect >= 2.35
        and 0.16 <= area_frac <= 0.40
        and y2_frac <= 0.66
        and y1_frac <= 0.14
    )

    extreme_thin_wide = (
        w_frac >= 0.93
        and h_frac <= 0.30
        and aspect >= 2.90
        and area_frac <= 0.38
    )

    tiny_side_object = (
        conf < 0.08
        and w_frac <= 0.16
        and h_frac <= 0.16
        and area_frac <= 0.025
        and eval_box_quality(box, conf, w_img, h_img)["center_dist"] > 0.52
    )
    return bool(severe_top_strip or extreme_thin_wide or tiny_side_object)


def is_dino_box_too_small(box, w_img, h_img):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    w_frac = bw / max(1.0, float(w_img))
    h_frac = bh / max(1.0, float(h_img))
    area_frac = w_frac * h_frac
    return bool(area_frac < 0.085 or (w_frac < 0.28 and h_frac < 0.24) or (w_frac < 0.34 and area_frac < 0.11))


def box_area_frac(box, w_img, h_img):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    return (bw * bh) / max(1.0, float(w_img * h_img))


def box_size_metrics(box, w_img, h_img):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    return {
        "w_frac": bw / max(1.0, float(w_img)),
        "h_frac": bh / max(1.0, float(h_img)),
        "area_frac": (bw * bh) / max(1.0, float(w_img * h_img)),
        "y2_frac": y2 / max(1.0, float(h_img)),
    }


def is_small_secondary_like_box(box, conf, w_img, h_img):
    metrics = box_size_metrics(box, w_img, h_img)
    quality = eval_box_quality(box, conf, w_img, h_img)
    return bool(
        metrics["area_frac"] <= 0.10
        and (metrics["w_frac"] <= 0.26 or metrics["h_frac"] <= 0.24)
        and (quality["center_dist"] >= 0.22 or metrics["y2_frac"] <= 0.48)
    )


def is_tiny_primary_failure_box(box, conf, w_img, h_img):
    metrics = box_size_metrics(box, w_img, h_img)
    return bool(
        is_small_secondary_like_box(box, conf, w_img, h_img)
        and metrics["area_frac"] <= 0.055
        and (metrics["w_frac"] <= 0.24 or metrics["h_frac"] <= 0.18)
    )


def pick_best_candidate(boxes, w_img, h_img):
    min_w = 0.12 * float(w_img)
    min_h = 0.12 * float(h_img)
    candidates = []
    for det in boxes:
        box = det.get("box", [])
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        bw = x2 - x1
        bh = y2 - y1
        if bw < 3 or bh < 3:
            continue
        if bw < min_w or bh < min_h:
            continue
        conf = float(det.get("conf", 0.5))
        q = eval_box_quality([x1, y1, x2, y2], conf, w_img, h_img)
        candidates.append(
            {
                "box": [x1, y1, x2, y2],
                "conf": conf,
                "quality": q["quality"],
                "area": float(bw * bh),
                "area_frac": q["area_frac"],
            }
        )

    if not candidates:
        return None

    def _clip01(v):
        return max(0.0, min(1.0, float(v)))

    def _score(c):
        conf_s = _clip01(c["conf"])
        quality_s = _clip01((c["quality"] + 0.45) / 1.45)
        target_area = 0.46
        tol = 0.34
        area_balance_s = _clip01(1.0 - abs(c["area_frac"] - target_area) / tol)
        oversize_penalty = 0.0
        if c["area_frac"] > 0.86:
            oversize_penalty = min(0.18, (c["area_frac"] - 0.86) * 1.6)
        undersize_penalty = 0.0
        if c["area_frac"] < 0.12:
            undersize_penalty = min(0.32, (0.12 - c["area_frac"]) * 2.8)

        return 0.32 * conf_s + 0.33 * quality_s + 0.35 * area_balance_s - oversize_penalty - undersize_penalty

    return max(candidates, key=_score)


def pick_relaxed_candidate(boxes, w_img, h_img):
    best = pick_best_candidate(boxes, w_img, h_img)
    if best is not None:
        return best
    if not boxes:
        return None

    raw_best = max(boxes, key=lambda d: float(d.get("conf", 0.0)))
    raw_box = raw_best.get("box", [])
    if len(raw_box) != 4:
        return None
    box = clamp_box(raw_box, w_img, h_img)
    conf = float(raw_best.get("conf", 0.0))
    q = eval_box_quality(box, conf, w_img, h_img)
    return {
        "box": box,
        "conf": conf,
        "quality": q["quality"],
        "area": float((box[2] - box[0]) * (box[3] - box[1])),
        "area_frac": q["area_frac"],
    }


def pick_main_vehicle_detr_candidate(boxes, w_img, h_img):
    best = pick_relaxed_candidate(boxes, w_img, h_img)
    if best is None:
        return None, False

    best_metrics = box_size_metrics(best["box"], w_img, h_img)
    best_small = is_small_secondary_like_box(best["box"], best["conf"], w_img, h_img)
    best_anomalous = is_detr_anomalous_box(best["box"], best["conf"], w_img, h_img)
    upgraded = False

    # When DETR already sees an almost full-car box with very high confidence, keep it even if
    # edge-touch penalties lower its quality score.
    dominant_full_candidates = []
    for det in boxes:
        raw_box = det.get("box", [])
        if len(raw_box) != 4:
            continue
        conf = float(det.get("conf", 0.0))
        cbox = clamp_box(raw_box, w_img, h_img)
        metrics = box_size_metrics(cbox, w_img, h_img)
        quality = eval_box_quality(cbox, conf, w_img, h_img)
        if metrics["area_frac"] < 0.72:
            continue
        if metrics["w_frac"] < 0.82 or metrics["h_frac"] < 0.72:
            continue
        if conf < max(0.55, best["conf"] * 0.70):
            continue
        if quality["center_dist"] > 0.22:
            continue
        if quality["edge_touch"] > 2:
            continue
        dominant_full_candidates.append(
            {
                "box": cbox,
                "conf": conf,
                "quality": quality["quality"],
                "area": float((cbox[2] - cbox[0]) * (cbox[3] - cbox[1])),
                "area_frac": metrics["area_frac"],
            }
        )

    if dominant_full_candidates and (best_metrics["area_frac"] < 0.42 or best_metrics["h_frac"] < 0.60):
        best = max(dominant_full_candidates, key=lambda c: (c["area_frac"], c["conf"], c["quality"]))
        best_metrics = box_size_metrics(best["box"], w_img, h_img)
        best_small = is_small_secondary_like_box(best["box"], best["conf"], w_img, h_img)
        best_anomalous = is_detr_anomalous_box(best["box"], best["conf"], w_img, h_img)
        upgraded = True

    # If the current best only covers part of the car, but DETR also has a much larger
    # high-confidence candidate, prefer the fuller vehicle box.
    fuller_candidates = []
    if best_metrics["area_frac"] < 0.48 or best_metrics["h_frac"] < 0.58:
        best_quality = eval_box_quality(best["box"], best["conf"], w_img, h_img)
        for det in boxes:
            raw_box = det.get("box", [])
            if len(raw_box) != 4:
                continue
            conf = float(det.get("conf", 0.0))
            cbox = clamp_box(raw_box, w_img, h_img)
            metrics = box_size_metrics(cbox, w_img, h_img)
            area_growth = 1.55
            if best_metrics["area_frac"] <= 0.16:
                area_growth = 1.35
            if metrics["area_frac"] <= best_metrics["area_frac"] * area_growth:
                continue
            if metrics["h_frac"] < max(0.42, best_metrics["h_frac"] + 0.10):
                continue
            min_conf = max(0.35, best["conf"] * 0.82)
            if best_metrics["area_frac"] <= 0.16:
                min_conf = max(0.18, best["conf"] * 0.28)
            if conf < min_conf:
                continue
            if is_detr_anomalous_box(cbox, conf, w_img, h_img):
                continue
            q = eval_box_quality(cbox, conf, w_img, h_img)
            max_quality_drop = 0.10
            if best_metrics["area_frac"] <= 0.16:
                max_quality_drop = 0.28
            if q["quality"] < best_quality["quality"] - max_quality_drop:
                continue
            fuller_candidates.append(
                {
                    "box": cbox,
                    "conf": conf,
                    "quality": q["quality"],
                    "area": float((cbox[2] - cbox[0]) * (cbox[3] - cbox[1])),
                    "area_frac": metrics["area_frac"],
                }
            )

    if fuller_candidates:
        best = max(fuller_candidates, key=lambda c: (c["area_frac"], c["quality"], c["conf"]))
        best_metrics = box_size_metrics(best["box"], w_img, h_img)
        best_small = is_small_secondary_like_box(best["box"], best["conf"], w_img, h_img)
        best_anomalous = is_detr_anomalous_box(best["box"], best["conf"], w_img, h_img)
        upgraded = True

    if (not best_small) and (not best_anomalous):
        return best, upgraded

    alternatives = []
    for det in boxes:
        raw_box = det.get("box", [])
        if len(raw_box) != 4:
            continue
        conf = float(det.get("conf", 0.0))
        cbox = clamp_box(raw_box, w_img, h_img)
        metrics = box_size_metrics(cbox, w_img, h_img)
        quality = eval_box_quality(cbox, conf, w_img, h_img)
        if is_detr_anomalous_box(cbox, conf, w_img, h_img):
            continue
        if metrics["area_frac"] < max(0.16, best_metrics["area_frac"] * 1.8):
            continue
        if metrics["w_frac"] < 0.34 or metrics["h_frac"] < 0.26:
            continue
        if conf < max(0.18, best["conf"] * 0.55):
            continue
        alternatives.append(
            {
                "box": cbox,
                "conf": conf,
                "quality": quality["quality"],
                "area": float((cbox[2] - cbox[0]) * (cbox[3] - cbox[1])),
                "area_frac": metrics["area_frac"],
            }
        )

    if not alternatives:
        return best, False

    replacement = max(alternatives, key=lambda c: (c["area_frac"], c["quality"], c["conf"]))
    if replacement["area_frac"] >= best_metrics["area_frac"] * 1.8:
        return replacement, True
    return best, upgraded


def select_box_with_detr_dino(detr_boxes, dino_boxes, w_img, h_img):
    best_detr, _ = pick_main_vehicle_detr_candidate(detr_boxes, w_img, h_img) if detr_boxes else (None, False)
    best_dino = pick_relaxed_candidate(dino_boxes, w_img, h_img) if dino_boxes else None

    if best_dino and is_dino_box_too_small(best_dino["box"], w_img, h_img):
        best_dino = None

    if best_detr and best_dino:
        detr_is_severe = is_detr_anomalous_box(best_detr["box"], best_detr["conf"], w_img, h_img)
        if is_tiny_primary_failure_box(best_detr["box"], best_detr["conf"], w_img, h_img):
            detr_is_severe = True
        if not detr_is_severe:
            return best_detr["box"], "DETR"

        iou = box_iou_xyxy(best_detr["box"], best_dino["box"])
        detr_area = box_area_frac(best_detr["box"], w_img, h_img)
        dino_area = box_area_frac(best_dino["box"], w_img, h_img)
        dino_metrics = box_size_metrics(best_dino["box"], w_img, h_img)
        if (
            detr_area <= 0.08
            and dino_area >= max(0.40, detr_area * 4.0)
            and dino_area <= 0.92
            and dino_metrics["w_frac"] >= 0.60
            and dino_metrics["h_frac"] >= 0.60
            and best_dino["conf"] >= 0.30
        ):
            return best_dino["box"], "DINO"
        if iou >= 0.25 and best_dino["quality"] >= best_detr["quality"] + 0.02 and dino_area >= detr_area * 0.82:
            wy = max(0.01, best_detr["quality"]) * 0.6
            wd = max(0.01, best_dino["quality"]) * 1.4
            s = wy + wd
            fused = [
                (wy * best_detr["box"][0] + wd * best_dino["box"][0]) / s,
                (wy * best_detr["box"][1] + wd * best_dino["box"][1]) / s,
                (wy * best_detr["box"][2] + wd * best_dino["box"][2]) / s,
                (wy * best_detr["box"][3] + wd * best_dino["box"][3]) / s,
            ]
            return clamp_box(fused, w_img, h_img), "FUSED"
        if best_dino["quality"] >= best_detr["quality"] + 0.05 and dino_area >= detr_area * 0.90:
            return best_dino["box"], "DINO"
        return best_detr["box"], "DETR"

    if best_detr:
        return best_detr["box"], "DETR"
    if best_dino:
        return best_dino["box"], "DINO"
    return [0.0, 0.0, float(w_img), float(h_img)], "FULL_IMAGE"


def detect_best_box(path_img: Path, pil: Image.Image | None = None):
    pil = pil or Image.open(path_img).convert("RGB")
    w_img, h_img = pil.size

    detr_boxes = predict_boxes_with_detr(pil, threshold=RUN_ARGS.detr_threshold)
    if not detr_boxes:
        detr_boxes = predict_boxes_with_detr(pil, threshold=max(0.05, RUN_ARGS.detr_threshold - 0.10))

    best_detr_candidate, replaced_small_secondary = pick_main_vehicle_detr_candidate(detr_boxes, w_img, h_img) if detr_boxes else (None, False)
    detr_is_anomalous = True
    detr_quality = None
    alt_replaced = False
    if best_detr_candidate is not None:
        detr_quality = eval_box_quality(best_detr_candidate["box"], best_detr_candidate["conf"], w_img, h_img)
        detr_is_anomalous = is_detr_anomalous_box(best_detr_candidate["box"], best_detr_candidate["conf"], w_img, h_img)
        if is_tiny_primary_failure_box(best_detr_candidate["box"], best_detr_candidate["conf"], w_img, h_img):
            detr_is_anomalous = True
        alt_replaced = replaced_small_secondary

        if detr_is_anomalous and detr_boxes:
            alt_boxes = []
            for det in detr_boxes:
                raw_box = det.get("box", [])
                if len(raw_box) != 4:
                    continue
                conf = float(det.get("conf", 0.0))
                cbox = clamp_box(raw_box, w_img, h_img)
                bw = max(1.0, cbox[2] - cbox[0])
                bh = max(1.0, cbox[3] - cbox[1])
                wf = bw / max(1.0, float(w_img))
                hf = bh / max(1.0, float(h_img))
                af = wf * hf
                size_ok = (wf >= 0.40 and hf >= 0.28 and af >= 0.12)
                if size_ok and (not is_detr_anomalous_box(cbox, conf, w_img, h_img)):
                    alt_boxes.append({"box": cbox, "conf": conf})

            alt_candidate = pick_relaxed_candidate(alt_boxes, w_img, h_img) if alt_boxes else None
            if alt_candidate is not None and alt_candidate["conf"] >= max(0.12, RUN_ARGS.detr_threshold - 0.08):
                best_detr_candidate = alt_candidate
                detr_quality = eval_box_quality(best_detr_candidate["box"], best_detr_candidate["conf"], w_img, h_img)
                detr_is_anomalous = False
                alt_replaced = True
                if RUN_ARGS.debug_detection:
                    print(f"[DEBUG] DETR anomalous best replaced by alternative candidate: {path_img}")

    if RUN_ARGS.debug_detection:
        if best_detr_candidate is None:
            print(f"[DEBUG] DETR empty: {path_img}")
        else:
            print(
                "[DEBUG] DETR best "
                f"q={detr_quality['quality']:.3f}, area={detr_quality['area_frac']:.3f}, "
                f"center_dist={detr_quality['center_dist']:.3f}, edge_touch={detr_quality['edge_touch']}, "
                f"anomalous={detr_is_anomalous}, image={path_img}"
            )

    dino_boxes = []
    need_dino = (best_detr_candidate is None) or detr_is_anomalous
    if RUN_ARGS.use_dino_fallback and DINO_READY and need_dino:
        dino_prompt = RUN_ARGS.dino_prompt
        dino_box_thr = RUN_ARGS.dino_box_threshold
        dino_text_thr = RUN_ARGS.dino_text_threshold

        if best_detr_candidate is None:
            dino_prompt = "car . vehicle . sedan . suv . hatchback . saloon . side view car . rear view car ."
            dino_box_thr = min(dino_box_thr, 0.15)
            dino_text_thr = min(dino_text_thr, 0.20)

        if DINO_BACKEND == "local":
            dino_boxes = predict_boxes_with_dino_local(
                path_img,
                prompt=dino_prompt,
                box_threshold=dino_box_thr,
                text_threshold=dino_text_thr,
            )
        elif DINO_BACKEND == "hf":
            dino_boxes = predict_boxes_with_dino_hf(
                pil,
                prompt=dino_prompt,
                box_threshold=dino_box_thr,
                text_threshold=dino_text_thr,
            )

        if not dino_boxes:
            retry_prompt = "car . vehicle . automobile . front of car . rear of car . side view car ."
            retry_box_thr = 0.08
            retry_text_thr = 0.12
            if DINO_BACKEND == "local":
                dino_boxes = predict_boxes_with_dino_local(
                    path_img,
                    prompt=retry_prompt,
                    box_threshold=retry_box_thr,
                    text_threshold=retry_text_thr,
                )
            elif DINO_BACKEND == "hf":
                dino_boxes = predict_boxes_with_dino_hf(
                    pil,
                    prompt=retry_prompt,
                    box_threshold=retry_box_thr,
                    text_threshold=retry_text_thr,
                )
            if dino_boxes and RUN_ARGS.debug_detection:
                print(
                    f"[DEBUG] DINO rescue hit: n={len(dino_boxes)}, "
                    f"box_thr={retry_box_thr}, text_thr={retry_text_thr}, image={path_img}"
                )

        if dino_boxes:
            why = "no-detr-box" if best_detr_candidate is None else "detr-anomalous"
            print(f"[INFO] DINO({DINO_BACKEND}) assist ({why}) produced {len(dino_boxes)} boxes: {path_img}")
        elif RUN_ARGS.debug_detection:
            print(f"[DEBUG] DINO produced 0 boxes: {path_img}")
    elif RUN_ARGS.debug_detection:
        print(f"[DEBUG] Skip DINO: need_dino={need_dino}, use_dino={RUN_ARGS.use_dino_fallback}, ready={DINO_READY}, image={path_img}")

    if best_detr_candidate is not None and not detr_is_anomalous:
        best_box = best_detr_candidate["box"]
        detection_source = "DETR_ALT" if alt_replaced else "DETR"
    elif dino_boxes:
        best_box, detection_source = select_box_with_detr_dino(detr_boxes, dino_boxes, w_img, h_img)
    elif detr_boxes:
        fallback_detr = pick_relaxed_candidate(detr_boxes, w_img, h_img)
        best_box = fallback_detr["box"] if fallback_detr is not None else [0.0, 0.0, float(w_img), float(h_img)]
        detection_source = "DETR_RELAXED"
    else:
        print(f"[FAIL] Detection failed (DETR+DINO), image: {path_img}")
        append_failure_log(path_img, stage="no_box", reason="no valid box from DETR and DINO")
        best_box = [0.0, 0.0, float(w_img), float(h_img)]
        detection_source = "FULL_IMAGE"

    return {
        "box_xyxy": best_box,
        "source": detection_source,
        "detr_anomalous": bool(detr_is_anomalous),
        "detr_box": best_detr_candidate["box"] if best_detr_candidate is not None else None,
        "dino_used": detection_source in {"DINO", "FUSED"},
        "dino_candidate_count": len(dino_boxes),
    }


def process_single_image(path_img: Path, existing_item: dict = None,
                         skip_box_detection: bool = False,
                         existing_box_emb_vec: list = None):
    """
    处理单张图片，支持复用已有字段

    Args:
        path_img: 图片路径
        existing_item: 已有的处理结果（如果存在）

    Returns:
        (result_dict, id_embedding, box_embedding)
        - result_dict: 不含embedding的结果字典
        - id_embedding: ID embedding列表
        - box_embedding: Box embedding列表
    """
    pil = Image.open(path_img).convert("RGB")
    w_img, h_img = pil.size

    # 初始化结果字典
    result = existing_item.copy() if existing_item else {}
    result["image_path"] = path_img.name

    # ========== Box检测 ==========
    if skip_box_detection and existing_item and "box" in existing_item:
        # 复用已有box
        box_norm = existing_item["box"]
        x1 = int(box_norm[0] * w_img)
        y1 = int(box_norm[1] * h_img)
        x2 = int(box_norm[2] * w_img)
        y2 = int(box_norm[3] * h_img)
        if RUN_ARGS.debug_detection:
            print(f"[DEBUG] Reusing existing box: {path_img}")
    else:
        # 重新检测box
        detect_info = detect_best_box(path_img, pil)
        best_box = detect_info["box_xyxy"]

        x1, y1, x2, y2 = [int(v) for v in best_box]
        x1 = max(0, min(w_img - 1, x1))
        y1 = max(0, min(h_img - 1, y1))
        x2 = max(x1 + 1, min(w_img, x2))
        y2 = max(y1 + 1, min(h_img, y2))

        # 归一化box坐标
        box_norm = [x1 / w_img, y1 / h_img, x2 / w_img, y2 / h_img]
        result["box"] = box_norm

    # ========== 车型识别 ==========
    if RUN_ARGS.skip_existing_type and existing_item and "type" in existing_item:
        # 复用已有type
        vehicle_type = existing_item["type"]
        if RUN_ARGS.debug_detection:
            print(f"[DEBUG] Reusing existing type: {vehicle_type}, image={path_img}")
    else:
        # 重新识别车型
        vehicle_type, type_conf, type_source = classify_vehicle_type(path_img, pil, [x1, y1, x2, y2])
        if RUN_ARGS.debug_detection:
            print(
                f"[DEBUG] TYPE label={vehicle_type}, conf={type_conf:.3f}, source={type_source}, image={path_img}"
            )
        result["type"] = vehicle_type

    # ========== 颜色提取 ==========
    if RUN_ARGS.skip_existing_color and existing_item and "color" in existing_item:
        # 复用已有color
        color = existing_item["color"]
        if RUN_ARGS.debug_detection:
            print(f"[DEBUG] Reusing existing color: {color}, image={path_img}")
    else:
        # 重新提取颜色（使用LLaVA，输入裁剪后的车辆图片）
        crop = pil.crop((x1, y1, x2, y2)).convert("RGB")
        color = extract_color_from_llava(crop)
        result["color"] = color

    # ========== ID Embedding ==========
    if RUN_ARGS.skip_existing_id_embedding and existing_item and "id_embedding" in existing_item:
        # 复用已有id_embedding（此时 existing_item["id_embedding"] 是 vector list，从 embedding json 预载入）
        id_embedding = existing_item["id_embedding"]
        if RUN_ARGS.debug_detection:
            print(f"[DEBUG] Reusing existing id_embedding, image={path_img}")
    else:
        # 重新提取ID embedding（JPM=True 时输出 3840 维，与 test.py/do_inference 一致）
        id_embedding = extract_id_embedding(pil, [x1, y1, x2, y2])

    # ========== Box Embedding ==========
    # 如果调用方已传入已有 box_embedding 向量（--skip_existing_box 且文件存在），直接复用；
    # 否则根据当前 box 坐标重新计算（48维傅里叶编码）。
    if existing_box_emb_vec is not None:
        box_embedding = existing_box_emb_vec
        if RUN_ARGS.debug_detection:
            print(f"[DEBUG] Reusing existing box_embedding, image={path_img}")
    else:
        box_tensor = torch.tensor(box_norm, dtype=torch.float32)
        box_embedding = fourier_feats_sin_cos(box_tensor).tolist()

    # ========== Type One-hot ==========
    type_one_hot = type_to_onehot(vehicle_type)
    result["type_one_hot"] = type_one_hot

    # ========== Caption生成 ==========
    if RUN_ARGS.skip_existing_caption and existing_item and "caption" in existing_item:
        caption = existing_item["caption"]
        if RUN_ARGS.debug_detection:
            print(f"[DEBUG] Reusing existing caption, image={path_img}")
    else:
        caption = generate_caption(pil, vehicle_type, color)
        result["caption"] = caption

    # 注意：result 中不包含 id_embedding / box_embedding 向量本身。
    # 调用方负责将向量写入对应 json 文件，并将 json 路径写入 result["id_embedding"] / result["box_embedding"]。
    return result, id_embedding, box_embedding


def build_fallback_record(path_img: Path, reason: str):
    """
    构建失败时的fallback记录

    Returns:
        (result_dict, id_embedding, box_embedding)
    """
    print(f"[WARN] Using fallback record for image: {path_img} | reason={reason}")
    result = {
        "image_path": path_img.name,
        "box": [0.0, 0.0, 1.0, 1.0],
        "type": FALLBACK_TYPE,
        "color": "gray",  # 默认颜色
        "type_one_hot": type_to_onehot(FALLBACK_TYPE),
        "caption": f"a gray {FALLBACK_TYPE.lower()}",
    }
    id_embedding = [0.0] * 3840  # 零向量（JPM=True 时 3840 维）
    box_embedding = [0.0] * 48   # 零向量
    return result, id_embedding, box_embedding


def enforce_group_color_consistency(group_results):
    """
    确保同一子文件夹下所有图片的颜色一致（选择多数颜色）

    Args:
        group_results: 一个子文件夹的所有图片结果列表

    Returns:
        更新后的group_results
    """
    colors = [
        item.get("color")
        for item in group_results
        if isinstance(item, dict) and isinstance(item.get("color"), str) and item.get("color")
    ]
    if not colors:
        return group_results

    # 统计颜色出现次数，选择最多的颜色
    majority_color = Counter(colors).most_common(1)[0][0]

    # 更新所有图片的颜色和caption
    for item in group_results:
        if isinstance(item, dict):
            old_color = item.get("color", "gray")
            if old_color != majority_color:
                item["color"] = majority_color
                # 更新caption中的颜色
                caption = item.get("caption", "")
                if caption:
                    # 替换caption中的颜色词
                    for color in CAR_COLORS:
                        if color in caption:
                            caption = caption.replace(color, majority_color, 1)
                            break
                    item["caption"] = caption

    return group_results


def parse_args():
    parser = argparse.ArgumentParser("Box-only preprocess (DETR + optional Grounding-DINO)")
    parser.add_argument("--resume", action="store_true", help="Resume from existing anns_nested.json")
    parser.add_argument("--reprocess_existing", action="store_true", help="Recompute images already present in existing JSON and overwrite by image_path")
    parser.add_argument("--debug_detection", action="store_true", help="Print detailed DETR/DINO decision metrics per image")
    parser.add_argument("--max_folders", type=int, default=0, help="Process at most N folders in this run (0 means all)")
    parser.add_argument("--max_images", type=int, default=0, help="Process at most N images in this run (0 means all)")
    parser.add_argument("--use_dino_fallback", action="store_true", help="When DETR has no box or DETR box is anomalous, try Grounding-DINO fallback")
    parser.add_argument("--detr_model_id", type=str, default="facebook/detr-resnet-50", help="HF model id for DETR primary detector")
    parser.add_argument("--detr_threshold", type=float, default=0.20, help="Primary DETR score threshold")
    parser.add_argument("--dino_offline", action="store_true", default=True, help="Force local DINO loading in offline mode to avoid HuggingFace network retries")
    parser.add_argument("--allow_hf_fallback", action="store_true", help="If local DINO init fails, allow fallback to HF backend")
    parser.add_argument(
        "--dino_checkpoint",
        type=str,
        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/groundingdino_swinb_cogcoor.pth",
        help="Local Grounding-DINO checkpoint path (.pth)",
    )
    parser.add_argument(
        "--dino_config",
        type=str,
        default="/home/c303-2/anaconda3/envs/cy_dbsld/lib/python3.10/site-packages/groundingdino/config/GroundingDINO_SwinB_cfg.py",
        help="Local Grounding-DINO config .py path",
    )
    parser.add_argument("--dino_model_id", type=str, default="IDEA-Research/grounding-dino-base", help="HF model id for Grounding-DINO fallback")
    parser.add_argument("--dino_prompt", type=str, default="car . vehicle . sedan . suv .", help="Prompt used by Grounding-DINO")
    parser.add_argument("--dino_box_threshold", type=float, default=0.25, help="Grounding-DINO box threshold")
    parser.add_argument("--dino_text_threshold", type=float, default=0.25, help="Grounding-DINO text threshold")
    parser.add_argument("--disable_type_recognition", action="store_true", help="Disable vehicle type recognition from detected box")
    parser.add_argument("--type_conf_threshold", type=float, default=0.5, help="Type confidence threshold; below this fallback to Special Car")

    # 新增参数
    parser.add_argument(
        "--reid_model_path",
        type=str,
        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20_selected.pth",
        help="Path to ReID model checkpoint for ID embedding extraction",
    )
    parser.add_argument(
        "--reid_config_file",
        type=str,
        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/configs/VeRi/vit_transreid_stride_box_finetune.yml",
        help="Path to ReID config file",
    )
    parser.add_argument(
        "--blip_model_id",
        type=str,
        default="Salesforce/blip-image-captioning-base",
        help="HuggingFace model ID for BLIP scene description (applied to full image)",
    )
    parser.add_argument(
        "--llava_model_id",
        type=str,
        default="llava-hf/llava-1.5-7b-hf",
        help="HuggingFace model ID for LLaVA color extraction (applied to cropped car)",
    )
    parser.add_argument("--disable_reid", action="store_true", help="Disable ReID ID embedding extraction")
    parser.add_argument("--disable_blip", action="store_true", help="Disable BLIP scene description generation")
    parser.add_argument("--disable_llava", action="store_true", help="Disable LLaVA color extraction (colors will default to gray)")

    # 跳过已有字段的处理（复用已有数据）
    parser.add_argument("--skip_existing_box", action="store_true", help="Skip box detection if already exists, reuse existing box")
    parser.add_argument("--skip_existing_type", action="store_true", help="Skip type recognition if already exists, reuse existing type")
    parser.add_argument("--skip_existing_color", action="store_true", help="Skip color extraction if already exists, reuse existing color")
    parser.add_argument("--skip_existing_id_embedding", action="store_true", help="Skip ID embedding extraction if already exists, reuse existing embedding")
    parser.add_argument("--skip_existing_caption", action="store_true", help="Skip caption generation if already exists, reuse existing caption")
    parser.add_argument("--skip_all_existing", action="store_true", help="Skip all processing for fields that already exist (shortcut for all skip_existing_* flags)")

    return parser.parse_args()


def save_results(path: Path, results):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def save_single_folder_result(path: Path, folder_idx: int, folder_result: list):
    """
    增量式保存：只更新指定文件夹的结果

    Args:
        path: anns_nested.json路径
        folder_idx: 文件夹索引
        folder_result: 该文件夹的处理结果列表
    """
    # 读取现有结果
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                all_results = json.load(f)
            if not isinstance(all_results, list):
                all_results = []
        except Exception:
            all_results = []
    else:
        all_results = []

    # 扩展到足够长度
    while len(all_results) <= folder_idx:
        all_results.append([])

    # 更新指定文件夹
    all_results[folder_idx] = folder_result

    # 原子性写入
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def get_embedding_file_paths(folder_name: str):
    id_emb_file = ID_EMB_DIR / f"{folder_name}_id_embedding.json"
    box_emb_file = BOX_EMB_DIR / f"{folder_name}_box_embedding.json"
    return id_emb_file, box_emb_file


def save_folder_embeddings(folder_name: str, id_emb_dict: dict, box_emb_dict: dict):
    """
    保存单个文件夹的embedding到独立文件

    Args:
        folder_name: 文件夹名称（如 2024_01_18_15_57_51）
        id_emb_dict: {image_name: id_embedding_list}
        box_emb_dict: {image_name: box_embedding_list}
    """
    id_emb_file, box_emb_file = get_embedding_file_paths(folder_name)

    # 保存ID embedding
    with open(id_emb_file, "w", encoding="utf-8") as f:
        json.dump(id_emb_dict, f, ensure_ascii=False, indent=2)

    # 保存Box embedding
    with open(box_emb_file, "w", encoding="utf-8") as f:
        json.dump(box_emb_dict, f, ensure_ascii=False, indent=2)


def load_folder_embeddings(folder_name: str):
    """
    加载单个文件夹的embedding

    Args:
        folder_name: 文件夹名称

    Returns:
        (id_emb_dict, box_emb_dict) 或 (None, None) 如果文件不存在
    """
    id_emb_file, box_emb_file = get_embedding_file_paths(folder_name)

    id_emb_dict = None
    box_emb_dict = None

    if id_emb_file.exists():
        try:
            with open(id_emb_file, "r", encoding="utf-8") as f:
                id_emb_dict = json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load {id_emb_file}: {e}")

    if box_emb_file.exists():
        try:
            with open(box_emb_file, "r", encoding="utf-8") as f:
                box_emb_dict = json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load {box_emb_file}: {e}")

    return id_emb_dict, box_emb_dict


def check_folder_completeness(folder_name: str, group_results: list, img_paths: list):
    """
    检查文件夹的处理完整性

    Args:
        folder_name: 文件夹名称
        group_results: anns_nested.json中该文件夹的结果
        img_paths: 该文件夹下所有图片路径列表

    Returns:
        (is_complete, missing_images, incomplete_images)
        - is_complete: 是否完整
        - missing_images: 缺失的图片名称列表
        - incomplete_images: 字段不完整的图片名称列表
    """
    # 必需字段（id_embedding / box_embedding 以文件路径字符串形式存在 anns_nested.json 中）
    required_fields = ["image_path", "box", "type", "color", "type_one_hot", "caption",
                       "id_embedding", "box_embedding"]

    # 获取已处理的图片
    processed_images = {
        item.get("image_path"): item
        for item in group_results
        if isinstance(item, dict) and isinstance(item.get("image_path"), str)
    }

    # 检查 embedding json 文件是否存在（向量层面的完整性）
    id_emb_file, box_emb_file = get_embedding_file_paths(folder_name)
    id_emb_dict, box_emb_dict = {}, {}
    if id_emb_file.exists():
        try:
            with open(id_emb_file, "r", encoding="utf-8") as f:
                id_emb_dict = json.load(f)
        except Exception:
            pass
    if box_emb_file.exists():
        try:
            with open(box_emb_file, "r", encoding="utf-8") as f:
                box_emb_dict = json.load(f)
        except Exception:
            pass

    missing_images = []
    incomplete_images = []

    for img_path in img_paths:
        img_name = img_path.name

        # 检查是否在 anns_nested.json 中
        if img_name not in processed_images:
            missing_images.append(img_name)
            continue

        item = processed_images[img_name]

        # 检查 anns_nested.json 中必需字段（包括路径引用字段）
        missing_fields = [f for f in required_fields if f not in item or item[f] is None]

        # 检查外部 embedding json 中是否包含该图片的向量
        if img_name not in id_emb_dict:
            if "id_embedding" not in missing_fields:
                missing_fields.append("id_embedding(vector_missing)")
        if img_name not in box_emb_dict:
            if "box_embedding" not in missing_fields:
                missing_fields.append("box_embedding(vector_missing)")

        if missing_fields:
            incomplete_images.append((img_name, missing_fields))

    is_complete = (len(missing_images) == 0 and len(incomplete_images) == 0)

    return is_complete, missing_images, incomplete_images


def should_process_image(img_name: str, existing_item: dict, existing_id_emb: dict,
                         existing_box_emb: dict, args, folder_box_emb_exists: bool = False) -> tuple:
    """
    判断是否需要处理该图片

    Returns:
        (should_process, reason)
        - should_process: 是否需要处理
        - reason: 原因说明
    """
    # 如果没有已有数据，必须处理
    if existing_item is None:
        return True, "new_image"

    # 如果设置了 reprocess_existing，必须处理
    if args.reprocess_existing:
        return True, "reprocess_flag"

    # 基本字段检查（box 和 type 按图片粒度判断是否存在）
    required_fields = ["image_path", "box", "type", "color", "type_one_hot", "caption"]
    missing_fields = [f for f in required_fields if f not in existing_item or existing_item[f] is None]

    # id_embedding：检查外部 json 中是否含该图片的向量
    if img_name not in existing_id_emb:
        missing_fields.append("id_embedding(vector_missing)")

    # box_embedding：按文件夹粒度判断（文件存在即视为完整，不需逐图片检查向量）
    if not folder_box_emb_exists and img_name not in existing_box_emb:
        missing_fields.append("box_embedding(vector_missing)")

    # 如果有缺失字段，需要处理
    if missing_fields:
        return True, f"missing_fields:{','.join(missing_fields)}"

    # 所有字段完整，跳过
    return False, "complete"


def init_failure_logs():
    for p in [FAILED_LOG_TXT, FAILED_LOG_JSONL]:
        with open(p, "w", encoding="utf-8") as f:
            f.write("")


def append_failure_log(path_img: Path, stage: str, reason: str):
    rec = {
        "folder": path_img.parent.name,
        "image_name": path_img.name,
        "image_path": str(path_img),
        "stage": stage,
        "reason": reason,
    }
    with open(FAILED_LOG_JSONL, "a", encoding="utf-8") as fj:
        fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(FAILED_LOG_TXT, "a", encoding="utf-8") as ft:
        ft.write(
            f"[{stage}] folder={rec['folder']} | image={rec['image_name']} | "
            f"reason={reason} | path={rec['image_path']}\n"
        )


def recover_groups_from_text(text: str):
    groups = []
    in_str = False
    escaped = False
    depth = 0
    start = None

    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == '[':
            depth += 1
            if depth == 2:
                start = i
        elif ch == ']':
            if depth == 2 and start is not None:
                segment = text[start : i + 1]
                try:
                    obj = json.loads(segment)
                    if isinstance(obj, list):
                        groups.append(obj)
                except Exception:
                    pass
                start = None
            depth -= 1
            if depth < 0:
                depth = 0

    return groups


def load_or_init_results(path: Path, folder_count: int, resume: bool):
    if resume and path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            try:
                existing = json.loads(text)
                if not isinstance(existing, list):
                    existing = []
            except JSONDecodeError as e:
                print(f"[WARN] Existing JSON is corrupted/truncated, recovering completed groups: {e}")
                existing = recover_groups_from_text(text)
                print(f"[WARN] Recovered groups: {len(existing)}")
        except Exception:
            existing = []
    else:
        existing = []

    if len(existing) < folder_count:
        existing.extend([[] for _ in range(folder_count - len(existing))])
    elif len(existing) > folder_count:
        existing = existing[:folder_count]
    return existing


def enforce_group_majority_type(group_results):
    types = [
        item.get("type")
        for item in group_results
        if isinstance(item, dict) and isinstance(item.get("type"), str) and item.get("type")
    ]
    if not types:
        return group_results

    majority_type = Counter(types).most_common(1)[0][0]
    for item in group_results:
        if isinstance(item, dict):
            item["type"] = majority_type
    return group_results


if __name__ == "__main__":
    RUN_ARGS = None
    args = parse_args()

    # 处理 --skip_all_existing 快捷选项
    if args.skip_all_existing:
        args.skip_existing_box = True
        args.skip_existing_type = True
        args.skip_existing_color = True
        args.skip_existing_id_embedding = True
        args.skip_existing_caption = True

    RUN_ARGS = args

    print("\n[START] Box-only preprocessing (DETR + optional DINO + ReID + BLIP + LLaVA)")
    print(f"[INFO] INPUT_ROOT: {INPUT_ROOT}")
    print(
        f"[INFO] resume={args.resume} | reprocess_existing={args.reprocess_existing} | "
        f"max_folders={args.max_folders} | max_images={args.max_images}"
    )
    print(f"[INFO] use_dino_fallback={args.use_dino_fallback}")
    print(
        f"[INFO] skip_existing: box={args.skip_existing_box} | type={args.skip_existing_type} | "
        f"color={args.skip_existing_color} | id_embedding={args.skip_existing_id_embedding} | "
        f"caption={args.skip_existing_caption}"
    )

    # 初始化DETR（如果需要box检测）
    if not args.skip_existing_box:
        detr_ok = init_detr(args.detr_model_id)
        if not detr_ok:
            raise RuntimeError("DETR init failed, aborting because DETR is the primary detector.")
    else:
        print("[INFO] Skipping DETR init (reusing existing boxes)")

    init_failure_logs()
    print(f"[INFO] fail logs: txt={FAILED_LOG_TXT} | jsonl={FAILED_LOG_JSONL}")

    # 初始化DINO（可选，如果需要box检测）
    if args.use_dino_fallback and not args.skip_existing_box:
        if args.dino_offline:
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            print("[INFO] DINO offline mode enabled (TRANSFORMERS_OFFLINE=1, HF_HUB_OFFLINE=1)")
        local_ok = init_dino_local(args.dino_config, args.dino_checkpoint)
        if not local_ok:
            ckpt_msg = f"checkpoint={args.dino_checkpoint}"
            cfg_msg = f"config={args.dino_config or 'MISSING'}"
            if args.allow_hf_fallback:
                print(f"[WARN] Local DINO not ready ({cfg_msg}, {ckpt_msg}), fallback to HF backend.")
                init_dino_hf(args.dino_model_id)
            else:
                print(f"[WARN] Local DINO not ready ({cfg_msg}, {ckpt_msg}), keep DETR-only (HF fallback disabled).")

    # 初始化ReID模型（如果需要ID embedding）
    if not args.disable_reid and not args.skip_existing_id_embedding:
        reid_ok = init_reid_model(args.reid_model_path, args.reid_config_file)
        if not reid_ok:
            print("[WARN] ReID model init failed, ID embeddings will be zero vectors.")
    else:
        if args.skip_existing_id_embedding:
            print("[INFO] Skipping ReID init (reusing existing ID embeddings)")
        else:
            print("[INFO] ReID disabled, ID embeddings will be zero vectors.")

    # 初始化BLIP模型（如果需要场景描述）
    if not args.disable_blip and not args.skip_existing_caption:
        blip_ok = init_blip_model(args.blip_model_id)
        if not blip_ok:
            print("[WARN] BLIP model init failed, captions will be simple type descriptions.")
    else:
        if args.skip_existing_caption:
            print("[INFO] Skipping BLIP init (reusing existing captions)")
        else:
            print("[INFO] BLIP disabled, captions will be simple type descriptions.")

    # 初始化LLaVA模型（如果需要颜色提取）
    if not args.disable_llava and not args.skip_existing_color:
        llava_ok = init_llava(args.llava_model_id)
        if not llava_ok:
            print("[WARN] LLaVA init failed, colors will default to gray.")
    else:
        if args.skip_existing_color:
            print("[INFO] Skipping LLaVA init (reusing existing colors)")
        else:
            print("[INFO] LLaVA disabled, colors will default to gray.")

    car_folders = sorted([p for p in Path(INPUT_ROOT).iterdir() if p.is_dir()])
    all_results = load_or_init_results(OUTPUT_JSON, len(car_folders), args.resume)
    total_ok = 0
    total_all = 0
    run_folder_count = 0
    run_image_count = 0
    skipped_complete = 0

    for folder_idx, car_folder in enumerate(tqdm(car_folders, desc="Processing car folders", ncols=100)):
        if args.max_folders > 0 and run_folder_count >= args.max_folders:
            print("[INFO] Reached max_folders limit, stop this run.")
            break

        folder_name = car_folder.name
        group_results = all_results[folder_idx] if isinstance(all_results[folder_idx], list) else []
        existing_index_by_name = {
            item.get("image_path"): i
            for i, item in enumerate(group_results)
            if isinstance(item, dict) and isinstance(item.get("image_path"), str)
        }

        # 加载该文件夹已有的embedding
        existing_id_emb, existing_box_emb = load_folder_embeddings(folder_name)
        if existing_id_emb is None:
            existing_id_emb = {}
        if existing_box_emb is None:
            existing_box_emb = {}

        # --skip_existing_box：只要 box_embedding json 文件存在，就复用 box 检测结果，不重跑检测器
        id_emb_file, box_emb_file = get_embedding_file_paths(folder_name)
        folder_box_emb_exists = box_emb_file.exists()
        skip_box_detection = args.skip_existing_box and folder_box_emb_exists

        img_paths = sorted([p for p in car_folder.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]])

        # 检查文件夹完整性
        is_complete, missing_imgs, incomplete_imgs = check_folder_completeness(folder_name, group_results, img_paths)

        if is_complete and args.resume and not args.reprocess_existing:
            print(f"[INFO] Folder {folder_name} is complete, skipping ({len(img_paths)} images)")
            skipped_complete += len(img_paths)
            run_folder_count += 1
            continue

        if not is_complete:
            print(f"[INFO] Folder {folder_name}: missing={len(missing_imgs)}, incomplete={len(incomplete_imgs)}")

        # 当前文件夹的embedding字典（先复制已有的）
        folder_id_emb = existing_id_emb.copy()
        folder_box_emb = existing_box_emb.copy()

        folder_processed = 0

        for img_path in img_paths:
            img_name = img_path.name

            # 获取已有数据（如果存在）
            existing_item = None
            if img_name in existing_index_by_name:
                existing_item = group_results[existing_index_by_name[img_name]]

            # 判断是否需要处理
            should_process, reason = should_process_image(
                img_name, existing_item, existing_id_emb, existing_box_emb, args,
                folder_box_emb_exists=folder_box_emb_exists
            )

            if not should_process:
                # 跳过已完整处理的图片
                continue

            if args.max_images > 0 and run_image_count >= args.max_images:
                print("[INFO] Reached max_images limit, stop this run.")
                break

            total_all += 1
            try:
                # 传递已有数据，支持复用字段。
                existing_item_with_emb = existing_item.copy() if existing_item else None
                if existing_item_with_emb:
                    # 将向量注入，供 id_embedding skip 复用
                    if img_name in existing_id_emb:
                        existing_item_with_emb["id_embedding"] = existing_id_emb[img_name]

                # 如果 --skip_existing_box 且 box_embedding json 存在，把已有向量传给 process_single_image
                existing_box_emb_vec = None
                if skip_box_detection and img_name in existing_box_emb:
                    existing_box_emb_vec = existing_box_emb[img_name]

                item, id_emb, box_emb = process_single_image(
                    img_path, existing_item_with_emb,
                    skip_box_detection=skip_box_detection,
                    existing_box_emb_vec=existing_box_emb_vec,
                )

                # 向量存入文件夹级 embedding 字典
                folder_id_emb[img_name] = id_emb
                # box_emb：若已跳过重计算且 folder_box_emb 已有该图片，保持原值，否则存新值
                if existing_box_emb_vec is None:
                    folder_box_emb[img_name] = box_emb

                # anns_nested.json 中 id_embedding / box_embedding 存文件路径字符串，不存向量
                item["id_embedding"] = str(ID_EMB_DIR / f"{folder_name}_id_embedding.json")
                item["box_embedding"] = str(BOX_EMB_DIR / f"{folder_name}_box_embedding.json")

                if img_name in existing_index_by_name:
                    group_results[existing_index_by_name[img_name]] = item
                else:
                    group_results.append(item)
                total_ok += 1
                run_image_count += 1
                folder_processed += 1
            except Exception as e:
                print(f"\n[ERROR] Failed: {img_path}")
                print(f"  {type(e).__name__}: {e}")
                print(traceback.format_exc())
                append_failure_log(img_path, stage="exception", reason=f"{type(e).__name__}: {e}")
                fb, fb_id_emb, fb_box_emb = build_fallback_record(img_path, str(e))

                # 保存fallback的embedding（向量存外部 json）
                folder_id_emb[img_name] = fb_id_emb
                folder_box_emb[img_name] = fb_box_emb

                # anns_nested.json 中存路径
                fb["id_embedding"] = str(ID_EMB_DIR / f"{folder_name}_id_embedding.json")
                fb["box_embedding"] = str(BOX_EMB_DIR / f"{folder_name}_box_embedding.json")

                if img_name in existing_index_by_name:
                    group_results[existing_index_by_name[img_name]] = fb
                else:
                    group_results.append(fb)
                total_ok += 1
                run_image_count += 1
                folder_processed += 1

        # 只有处理了图片才需要保存
        if folder_processed > 0:
            group_results = enforce_group_majority_type(group_results)
            group_results = enforce_group_color_consistency(group_results)

            # 增量式保存：只保存当前文件夹
            save_single_folder_result(OUTPUT_JSON, folder_idx, group_results)

            # 保存 embedding：
            # - id_embedding 每次都写（新提取的向量）
            # - box_embedding 若已跳过重计算（skip_box_detection=True），则不覆盖已有文件
            id_emb_file, box_emb_file = get_embedding_file_paths(folder_name)
            with open(id_emb_file, "w", encoding="utf-8") as f:
                json.dump(folder_id_emb, f, ensure_ascii=False, indent=2)
            if not skip_box_detection:
                # 重新计算了 box_emb，写入文件
                with open(box_emb_file, "w", encoding="utf-8") as f:
                    json.dump(folder_box_emb, f, ensure_ascii=False, indent=2)
            print(f"[INFO] Saved folder {folder_name}: processed {folder_processed} images")

        run_folder_count += 1

        if args.max_images > 0 and run_image_count >= args.max_images:
            break

    print("\n[FINISH] Done")
    print(f"[STATS] success={total_ok}/{total_all}")
    print(f"[STATS] skipped_complete={skipped_complete}")
    print(f"[STATS] processed_this_run: folders={run_folder_count}, images={run_image_count}")
    print(f"[STATS] output={OUTPUT_JSON}")
    print(f"[STATS] id_emb_dir={ID_EMB_DIR}")
    print(f"[STATS] box_emb_dir={BOX_EMB_DIR}")
    print(f"[STATS] fail_logs: {FAILED_LOG_TXT} | {FAILED_LOG_JSONL}")
