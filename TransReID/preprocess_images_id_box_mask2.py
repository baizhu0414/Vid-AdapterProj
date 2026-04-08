# 待测试获取mask结果准不准。目的是为了进行TransReID微调的时候能够提升准确率。

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preprocess_images_id_box_mask2_semanticType.py
【核心修改】：1. 强制优先选择画面中间的主体车辆 2. embeddings字段置空
恢复SAM实例分割掩码 + 【画框开关选项】 + 显式报错 + 原结构完全保留
YOLO检测 + SAM掩码 + CLIP语义分类
【已彻底移除所有宽高比过滤相关冗余代码】
"""

import os
import sys
import json
import traceback
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from tqdm import tqdm
import torchvision.transforms.functional as TF
from ultralytics import YOLO
import cv2  # 提前导入，统一依赖管理

# --------- 配置区（清理宽高比冗余配置 + 保留画框/核心掩码配置，其余完全保留原始配置） ---------
INPUT_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/test"
OUTPUT_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/test_out"

# SAM原始配置
SAM_CHECKPOINT_PATH = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"

# 仅保留有用的掩码阈值（已移除所有框宽高/宽高比/面积占比过滤，无冗余配置）
MIN_MASK_PIXELS = 500
MIN_MASK_AREA_FRAC = 0.01  # 预留配置，当前代码未使用，保留避免后续兼容问题

# ============== 新增：掩码画框开关 + 样式配置 ==============
DRAW_BOX_ON_MASK = False  # 核心开关：True=开启画框，False=关闭（原逻辑）
BOX_COLOR = 255          # 框颜色：255=白色（适配黑白掩码，最明显）
BOX_LINE_WIDTH = 8       # 框线宽：根据图片分辨率调整，1920x1440用8合适，小图可改4/6
# ==========================================================

# ============== 新增：中心优先筛选权重配置 ==============
# 位置权重越高，越优先选画面中间的车辆；面积权重越高，越优先选大尺寸车辆
# 推荐：位置权重0.6~0.7，面积权重0.3~0.4，确保中间主体优先
POSITION_WEIGHT = 0.6
AREA_WEIGHT = 0.4
# ==========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device: {DEVICE}")
# 清理后配置打印：仅保留有用的掩码阈值，无宽高比/框尺寸相关冗余信息
print(f"[CONFIG] 有效过滤阈值：掩码像素{MIN_MASK_PIXELS} | 掩码面积占比{MIN_MASK_AREA_FRAC}（预留）")
# 打印画框开关状态
print(f"[CONFIG] 掩码画框功能：{'开启' if DRAW_BOX_ON_MASK else '关闭'} | 框颜色：{BOX_COLOR} | 线宽：{BOX_LINE_WIDTH}")
# 打印中心优先筛选配置
print(f"[CONFIG] 主体车辆筛选：位置权重{POSITION_WEIGHT} | 面积权重{AREA_WEIGHT}（强制优先画面中间车辆）")

# 输出目录（结构和原代码完全一致）
MASK_OUT = Path(OUTPUT_ROOT) / "masks"
ANN_OUT = Path(OUTPUT_ROOT) / "anns"
for d in [MASK_OUT, ANN_OUT]:
    d.mkdir(parents=True, exist_ok=True)
print(f"[INFO] 结果保存结构（原结构）：\n  掩码：{MASK_OUT}\n  标注：{ANN_OUT}")

# ===================== 新增：掩码画框工具函数（不破坏原掩码，高效绘制） =====================
def draw_box_on_mask(mask, box, line_width=BOX_LINE_WIDTH, color=BOX_COLOR):
    """
    在SAM掩码上绘制YOLO检测框（直接操作numpy数组，高效无损耗）
    :param mask: SAM生成的np.uint8掩码数组 (H, W)
    :param box: 绝对坐标框 [x1, y1, x2, y2]（int）
    :param line_width: 框线宽
    :param color: 框颜色（255=白色，0=黑色）
    :return: 绘制了框的掩码数组（和原掩码同尺寸、同类型）
    """
    x1, y1, x2, y2 = map(int, box)
    H, W = mask.shape
    # 边界保护：防止框坐标越界（和原逻辑一致）
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(W-1, x2)
    y2 = min(H-1, y2)
    
    # 绘制上下左右四条边（numpy直接赋值，比PIL Draw更高效，适配掩码）
    mask[y1:y1+line_width, x1:x2] = color  # 上边
    mask[y2-line_width:y2, x1:x2] = color  # 下边
    mask[y1:y2, x1:x1+line_width] = color  # 左边
    mask[y1:y2, x2-line_width:x2] = color  # 右边
    
    return mask

# ===================== CLIP车辆类型分类器（完全保留原始逻辑） =====================
print("\n[INFO] Loading CLIP for vehicle type classification...")
CLIP_AVAILABLE = False
try:
    from transformers import CLIPProcessor, CLIPModel
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(DEVICE)
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clip_model.eval()
    CLIP_AVAILABLE = True
    print("[INFO] CLIP loaded successfully.")
except Exception as e:
    print(f"[WARNING] CLIP load failed: {e}")

VEHICLE_TYPES = ["Sedan","SUV","MPV","Pickup","Van","Big Truck","Sports Car","Bus"]

def classify_vehicle_type(pil_crop):
    if not CLIP_AVAILABLE:
        return "Sedan", [1] + [0]*(len(VEHICLE_TYPES)-1)
    inputs = clip_proc(text=VEHICLE_TYPES, images=pil_crop, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        logits = clip_model(**inputs).logits_per_image[0].cpu().numpy()
    idx = int(np.argmax(logits))
    onehot = [0]*len(VEHICLE_TYPES)
    onehot[idx] = 1
    return VEHICLE_TYPES[idx], onehot

# ===================== BLIP Caption（完全保留原始逻辑） =====================
print("\n[INFO] Checking BLIP availability...")
BLIP_AVAILABLE = False
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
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

# ===================== YOLO 检测（固定conf=0.1，角度车专用，无宽高比相关逻辑） =====================
print("\n[INFO] Loading YOLOv8n for vehicle detection...")
GLOBAL_YOLO = YOLO('yolov8n.pt')
VEHICLE_CLS_IDS = [2,3,5,7]

def predict_boxes_with_yolo(pil_image, conf=0.05):  # 核心：置信度降到0.05，提高局部车辆检出率
    img_np = np.array(pil_image.convert("RGB"))
    # 增加imgsz=640，让YOLO更好地适配局部特征
    results = GLOBAL_YOLO(img_np, conf=conf, imgsz=640, verbose=False)
    boxes = []
    det_count = 0
    for r in results:
        if r.boxes:
            for b in r.boxes:
                cls_id = int(b.cls)
                if cls_id in VEHICLE_CLS_IDS:  # 保留车辆类别，无其他限制
                    x1,y1,x2,y2 = b.xyxy[0].cpu().numpy()
                    boxes.append([float(x1),float(y1),float(x2),float(y2)])
                    det_count += 1
    print(f"  → YOLO检测到：{det_count}个车辆目标（原始框数：{len(boxes)}）| 置信度阈值：{conf}（局部车辆专用）")
    return boxes


# ===================== 过滤box（核心修改：中心位置优先，彻底无宽高比过滤） =====================
def calculate_iou(box1, box2):
    x1,y1,x2,y2 = box1
    x1b,y1b,x2b,y2b = box2
    inter = max(0,min(x2,x2b)-max(x1,x1b))*max(0,min(y2,y2b)-max(y1,y1b))
    a1=(x2-x1)*(y2-y1); a2=(x2b-x1b)*(y2b-y1b)
    return inter/(a1+a2-inter+1e-6)

def filter_boxes(boxes,W,H, img_path):
    img_area=W*H; res=[]
    print(f"  → 【全量YOLO检测框详情】共{len(boxes)}个车辆框：")
    
    # 1. 先过滤宽高<5的无效框
    valid_boxes = []
    for i, b in enumerate(boxes):
        x1,y1,x2,y2=b; w=x2-x1; h=y2-y1
        area_frac = (w*h)/img_area if img_area>0 else 0
        print(f"    框{i+1}：坐标({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) | 尺寸{w:.0f}x{h:.0f} | 面积占比{area_frac:.4f}")
        if w<5 or h<5:
            print(f"  → 过滤原始框{i+1}：尺寸完全无效({w:.0f}x{h:.0f}<5x5)")
            continue
        valid_boxes.append(b)
    
    if not valid_boxes:
        raise ValueError(f"[ERROR] 图片{img_path.name}无有效车辆框！")
    
    # ===================== 核心修改：中心位置优先的综合评分逻辑 =====================
    # 图像中心坐标
    img_center_x = W / 2
    img_center_y = H / 2
    # 图像对角线长度（用于归一化中心距离）
    max_diagonal = np.sqrt(W**2 + H**2)
    
    box_scores = []
    print(f"\n  → 【中心优先评分计算】位置权重:{POSITION_WEIGHT} | 面积权重:{AREA_WEIGHT}")
    for i, b in enumerate(valid_boxes):
        x1,y1,x2,y2 = b
        w = x2 - x1
        h = y2 - y1
        # 1. 计算面积占比得分（0~1）
        area_frac = (w * h) / img_area
        area_score = min(area_frac, 1.0)  # 归一化到0~1
        
        # 2. 计算中心距离得分（0~1，距离越近得分越高）
        box_center_x = (x1 + x2) / 2
        box_center_y = (y1 + y2) / 2
        # 计算框中心到图像中心的欧氏距离
        center_distance = np.sqrt((box_center_x - img_center_x)**2 + (box_center_y - img_center_y)**2)
        # 归一化距离，转换为得分：距离越近，得分越高
        normalized_distance = center_distance / max_diagonal
        position_score = 1 - normalized_distance  # 0~1，中心位置得分为1
        
        # 3. 计算综合得分
        total_score = position_score * POSITION_WEIGHT + area_score * AREA_WEIGHT
        box_scores.append((b, total_score, position_score, area_score))
        
        print(f"    框{i+1}：位置得分{position_score:.4f} | 面积得分{area_score:.4f} | 综合得分{total_score:.4f}")
    
    # 按综合得分降序排序，选得分最高的框（永远优先中间的主体车辆）
    box_scores.sort(key=lambda x: x[1], reverse=True)
    final_box, final_score, final_pos_score, final_area_score = box_scores[0]
    # ==================================================================================
    
    final = [final_box]
    # 打印最终保留的主体车辆框
    w, h = final_box[2]-final_box[0], final_box[3]-final_box[1]
    area_frac = (w*h)/img_area if img_area>0 else 0
    print(f"\n  → 最终保留【画面中间主体车辆框】：")
    print(f"    坐标({final_box[0]:.0f},{final_box[1]:.0f},{final_box[2]:.0f},{final_box[3]:.0f}) | 尺寸{w:.0f}x{h:.0f} | 面积占比{area_frac:.4f}")
    print(f"    综合得分{final_score:.4f} | 位置得分{final_pos_score:.4f} | 面积得分{final_area_score:.4f}")
    return final

# ===================== SAM 实例分割（5x5开运算断粘连 + 连通域拆分，保留大车，无宽高比相关逻辑） =====================
print("\n[INFO] Loading SAM for instance segmentation...")
try:
    from segment_anything import sam_model_registry, SamPredictor
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT_PATH).to(DEVICE)
    sam_predictor = SamPredictor(sam)
    print(f"[INFO] SAM loaded successfully! | 模型类型：{SAM_MODEL_TYPE} | 权重：{Path(SAM_CHECKPOINT_PATH).name}")
    print(f"[INFO] SAM后处理：开启【5x5形态学开运算断粘连】+ 连通域分析，仅保留面积最大车辆")
except Exception as e:
    raise ImportError(f"[FATAL ERROR] SAM加载失败，无法继续运行：{e}\n  请检查SAM权重路径：{SAM_CHECKPOINT_PATH}") from e

def predict_mask(pil,box, img_path):
    print(f"  → SAM开始生成掩码：基于原始Box做实例分割（框含粘连车辆，后续自动断连+过滤）...")
    # 原有SAM分割逻辑不变
    sam_predictor.set_image(np.array(pil))
    masks,_,_=sam_predictor.predict(box=np.array(box)[None,:],multimask_output=True)
    # 选择SAM输出中像素总数最多的原始掩码
    raw_mask = masks[np.argmax([np.sum(x) for x in masks])].astype(np.uint8)
    raw_pixels = raw_mask.sum()
    print(f"  → SAM原始掩码生成完成：总像素数={raw_pixels}（含框内粘连车辆）")

    # 转换为OpenCV可处理的二值图
    mask_255 = raw_mask * 255

    # 5x5形态学开运算：断开较粗的像素粘连（你验证过的有效参数）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask_opened = cv2.morphologyEx(mask_255, cv2.MORPH_OPEN, kernel)
    opened_pixels = np.count_nonzero(mask_opened)
    print(f"  → 形态学开运算完成：断粘连后前景像素数={opened_pixels}（主体无丢失）")

    # 连通域分析：拆分独立目标（8邻域，更贴合车辆连通性）
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_opened, connectivity=8)
    print(f"  → SAM掩码连通域分析：共检测到{num_labels-1}个独立车辆目标（排除背景，已断粘连）")

    # 提取所有前景连通域的面积并排序
    foreground_areas = [(i, stats[i, 4]) for i in range(1, num_labels)]
    foreground_areas_sorted = sorted(foreground_areas, key=lambda x: x[1], reverse=True)
    for i, (label_id, area) in enumerate(foreground_areas_sorted):
        print(f"    独立目标{i+1}：面积={area} | 占开运算后总像素比={area/opened_pixels:.2f}")

    # 仅保留面积最大的连通域（大车），其他目标置0
    if not foreground_areas_sorted:
        # 极端情况回退到原始掩码
        final_mask = raw_mask
        print(f"  → 警告：开运算后无前景，使用原始掩码")
    else:
        max_label_id = foreground_areas_sorted[0][0]
        final_mask = np.where(labels == max_label_id, 1, 0).astype(np.uint8)
    
    final_pixels = final_mask.sum()
    print(f"  → 过滤完成：仅保留面积最大主车辆（大车）| 最终有效像素数={final_pixels}")

    # 掩码像素校验，避免无效掩码
    if final_pixels < MIN_MASK_PIXELS:
        raise ValueError(
            f"[ERROR] 图片{img_path.name}SAM掩码有效像素不足！\n"
            f"  过滤后大车像素：{final_pixels} < 阈值：{MIN_MASK_PIXELS}\n"
            f"  框坐标：({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f})"
        )
    return final_mask

# ===================== 主处理函数（核心修改：embeddings置空，原结构/JSON完全不变） =====================
def process_single_image(path_img, car_folder, idx):
    print(f"\n[PROCESS] 处理图片：{car_folder}/{path_img.name} (idx:{idx:04d})")
    pil=Image.open(path_img).convert("RGB"); W,H=pil.size
    print(f"  → 图片基础信息：尺寸{W}x{H} | 格式{path_img.suffix}")
    caption=generate_caption(pil)
    print(f"  → 图片描述：{caption}")

    # YOLO检测+框过滤（核心：中心位置优先）
    boxes=filter_boxes(predict_boxes_with_yolo(pil),W,H, path_img)
    x1,y1,x2,y2=map(int,boxes[0])
    current_box = [x1, y1, x2, y2]  # 保存当前有效框，用于画框

    # SAM生成掩码（断粘连+过滤小目标）
    mask=predict_mask(pil, current_box, path_img)

    # 保存掩码：根据开关判断是否绘制框，原路径/命名/格式完全不变
    car_mask_dir=MASK_OUT/car_folder; car_mask_dir.mkdir(exist_ok=True,parents=True)
    mask_path=car_mask_dir/f"{idx:04d}_box0_mask.png"
    
    # 核心：画框逻辑（开关控制，不影响原掩码数据）
    mask_to_save = mask * 255  # 原逻辑：0→0，1→255
    if DRAW_BOX_ON_MASK:
        mask_to_save = draw_box_on_mask(mask_to_save, current_box)  # 绘制白色框
        print(f"  → 已在掩码上绘制YOLO检测框：线宽{BOX_LINE_WIDTH} | 颜色{BOX_COLOR}（白色）")
    
    # 保存掩码（和原逻辑完全一致）
    Image.fromarray(mask_to_save).save(mask_path)
    print(f"  → 掩码保存成功：{mask_path.relative_to(OUTPUT_ROOT)}（原结构路径）")

    # 裁剪+CLIP分类
    crop=pil.crop((x1,y1,x2,y2))
    vtype,vonehot=classify_vehicle_type(crop)
    # 按要求：embeddings字段置空，移除TransReID特征提取
    emb = []
    print(f"  → 车辆分类结果：{vtype} | embeddings已按要求置空")

    # 返回结果：JSON结构与原代码完全一致，无任何修改
    return {
        "original_image_filename": str(Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/test") / car_folder / path_img.name),
        "box_results":[{
            "box":[x1/W,y1/H,x2/W,y2/H],
            "anno":{
                "type":vtype,
                "type_onehot":vonehot,
                "caption":caption,
                "car_folder":car_folder
            },
            "embeddings":emb,
            "mask_path":str(mask_path.relative_to(OUTPUT_ROOT))
        }]
    }

# ===================== 主循环（完全保留原结构，日志优化，无宽高比冗余） =====================
if __name__=="__main__":
    print(f"\n[START] 开始预处理（核心优化：中心优先选主体车辆 | embeddings置空 | 已彻底移除宽高比过滤）")
    print(f"[INFO] 输入根目录：{INPUT_ROOT} | 输出根目录：{OUTPUT_ROOT}")
    car_folders = [f for f in Path(INPUT_ROOT).iterdir() if f.is_dir()]
    print(f"[INFO] 检测到车辆文件夹数：{len(car_folders)}（原始遍历逻辑）")
    
    for car_folder in tqdm(car_folders, desc="Processing car folders", ncols=100):
        if not car_folder.is_dir(): continue
        car_name = car_folder.name
        results=[]
        img_paths = sorted([p for p in car_folder.glob("*.*") if p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp']])
        if not img_paths:
            print(f"\n[WARNING] 文件夹{car_name}无有效图片文件，跳过！")
            continue
        for idx,img_path in enumerate(img_paths):
            try:
                r=process_single_image(img_path, car_name, idx)
                if r: results.append(r)
            except Exception as e:
                print(f"\n[ERROR] 处理图片{img_path.name}失败！")
                print(f"  错误类型：{type(e).__name__} | 错误信息：{e}")
                print(f"  错误堆栈：\n{traceback.format_exc()}")
                print(f"  → 跳过该图片，继续处理下一张\n")
                continue
        # 保存标注JSON：结构/命名与原代码完全一致
        ann_path = ANN_OUT/f"{car_name}.json"
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump({
                "car_folder":car_name,
                "total_images":len(results),
                "image_results":results
            },f,indent=2)
        print(f"\n[DONE] 文件夹{car_name}处理完成：{len(results)}/{len(img_paths)}张成功")
        print(f"[INFO] 标注JSON保存成功：{ann_path}（原结构：anns/{car_name}.json）")
    
    # 最终统计
    total_anns = len(list(ANN_OUT.glob("*.json")))
    total_masks = len(list(MASK_OUT.rglob("*.png")))
    print(f"\n[FINISH] 所有预处理完成（核心优化：中心优先选主体车辆 | embeddings置空）")
    print(f"[STATS] 成功生成标注JSON：{total_anns}个 | 成功生成SAM掩码：{total_masks}张")
    print(f"[INFO] 所有结果均为原始结构，可直接对接后续流程！")