import os
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor
from groundingdino.util.inference import load_model, load_image, predict
from groundingdino.util import box_ops

# -------------------------- 配置 --------------------------
SAM_CHECKPOINT_PATH = "sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"

GROUNDING_DINO_CONFIG = "/home/c303-2/anaconda3/envs/cy_dbsld/lib/python3.10/site-packages/groundingdino/config/GroundingDINO_SwinB_cfg.py"
GROUNDING_DINO_WEIGHTS = "groundingdino_swinb_cogcoor.pth"

ROOT_PATH = "./input/imgs"
IMAGE_PATH = os.path.join(ROOT_PATH, "test_vp_sam.png")
TEXT_PROMPT = "military vehicle"
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25

ROOT_PATH_SAVE = "./output/imgs"
os.makedirs(ROOT_PATH_SAVE, exist_ok=True)
MASK_SAVE_PATH = os.path.join(ROOT_PATH_SAVE, "mask.jpg")
IMAGE_NO_MASK_SAVE_PATH = os.path.join(ROOT_PATH_SAVE, "image_no_mask.jpg")
OVERLAY_MASK_SAVE_PATH = os.path.join(ROOT_PATH_SAVE, "overlay_mask.jpg")
OBJECT_ON_WHITE_SAVE_PATH = os.path.join(ROOT_PATH_SAVE, "object_on_white.jpg")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------- 加载模型 --------------------------
# 1. SAM
sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT_PATH)
sam.to(DEVICE)
predictor = SamPredictor(sam)

# 2. GroundingDINO
dino = load_model(GROUNDING_DINO_CONFIG, GROUNDING_DINO_WEIGHTS)
dino.to(DEVICE)

# -------------------------- 读取图像 --------------------------
# 参考文章使用方式
image_source = cv2.imread(IMAGE_PATH)  # 直接读取BGR图像
image = cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB)  # 转换为RGB
h, w, _ = image_source.shape
print(f"原始图像形状: {h}x{w}")

# -------------------------- 文本检测 --------------------------
# 参考文章使用方式
image_dino = load_image(IMAGE_PATH)  # 返回(image_source, image_pil)
boxes, logits, phrases = predict(
    model=dino,
    image=image_dino[1],  # 使用PIL图像
    caption=TEXT_PROMPT,
    box_threshold=BOX_THRESHOLD,
    text_threshold=TEXT_THRESHOLD,
    device=DEVICE,
)

if len(boxes) == 0:
    raise ValueError("文本未检出任何区域，请尝试提高 box_threshold 或更换 prompt。")

# 参考文章中的框转换方式(DINO返回的框是归一化的xyxy格式，但参考文章显示需要转换为像素坐标的xyxy格式)
boxes = boxes * torch.tensor([w, h, w, h])
boxes = box_ops.box_cxcywh_to_xyxy(boxes).cpu().numpy()
print(f"检测到的边界框: {boxes}")

# -------------------------- SAM 分割 --------------------------
# 参考文章使用方式
predictor.set_image(image)  # 使用RGB图像

# 对每个检测框进行分割
all_masks = []
for box in boxes:
    # 参考文章中的输入格式
    input_box = np.array(box)
    
    # 参考文章使用点提示
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2
    point_coords = np.array([[center_x, center_y]])
    point_labels = np.array([1])
    
    # 参考文章中的预测调用
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        box=input_box[None, :],
        multimask_output=True,  # 输出多个掩码
    )
    
    # 选择分数最高的掩码
    if len(scores) > 0:
        best_idx = np.argmax(scores)
        all_masks.append(masks[best_idx])

if len(all_masks) == 0:
    raise ValueError("SAM未生成有效掩码")

# 合并所有掩码
main_mask = np.zeros((h, w), dtype=bool)
for mask in all_masks:
    # 调整掩码大小
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h)) > 0.5
    main_mask = np.logical_or(main_mask, mask)

# -------------------------- 保存结果 --------------------------
# 1. 保存掩码
mask_vis = (main_mask * 255).astype(np.uint8)
cv2.imwrite(MASK_SAVE_PATH, mask_vis)

# 2. 保存白底镂空图
white_bg = np.ones_like(image_source) * 255
result_img = white_bg.copy()
result_img[~main_mask] = image_source[~main_mask]
cv2.imwrite(IMAGE_NO_MASK_SAVE_PATH, result_img)

# 3. 保存原图+蒙版
color_mask = np.zeros_like(image_source)
color_mask[main_mask] = [30, 144, 255]  # BGR格式的橙色
overlay = cv2.addWeighted(image_source, 0.7, color_mask, 0.3, 0)
cv2.imwrite(OVERLAY_MASK_SAVE_PATH, overlay)

# 4. 保存蒙版抠出的物体，背景为白色
white_bg_obj = np.ones_like(image_source) * 255  # 白色背景
object_img = white_bg_obj.copy()
object_img[main_mask] = image_source[main_mask]
cv2.imwrite(OBJECT_ON_WHITE_SAVE_PATH, object_img)

print("\n处理完成！")