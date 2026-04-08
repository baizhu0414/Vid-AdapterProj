#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Box裁剪相关的工具函数

用于训练时裁剪车辆box区域并padding成方形
"""

import json
from pathlib import Path
from PIL import Image
import numpy as np


class BoxAnnotationLoader:
    """加载和查询box标注"""

    def __init__(self, box_json_path):
        """
        Args:
            box_json_path: box_annotations.json路径
        """
        self.box_json_path = Path(box_json_path)
        self.annotations = self._load_annotations()

    def _load_annotations(self):
        """加载box标注文件"""
        if not self.box_json_path.exists():
            raise FileNotFoundError(f"Box annotations not found: {self.box_json_path}")

        with open(self.box_json_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        # 如果是嵌套list格式，转换为dict
        if isinstance(raw_data, list):
            annotations = {}
            total_count = 0
            for group in raw_data:
                if isinstance(group, list):
                    for item in group:
                        if isinstance(item, dict) and 'image_path' in item and 'box' in item:
                            # 提取image_key（去掉可能的路径前缀，只保留文件名）
                            img_path = item['image_path']
                            # 如果路径包含文件夹，保留最后两级（folder/image.jpg）
                            parts = Path(img_path).parts
                            if len(parts) >= 2:
                                image_key = f"{parts[-2]}/{parts[-1]}"
                            else:
                                image_key = parts[-1] if parts else img_path

                            annotations[image_key] = {"box": item['box']}
                            total_count += 1
            print(f"[INFO] Loaded {total_count} box annotations from {self.box_json_path}")
            return annotations

        # 如果已经是dict格式，直接返回
        print(f"[INFO] Loaded {len(raw_data)} box annotations from {self.box_json_path}")
        return raw_data

    def get_box(self, image_key):
        """
        获取图片的box标注

        Args:
            image_key: 图片key，格式为 "folder_name/image_name.jpg"

        Returns:
            box: [x1, y1, x2, y2] 归一化坐标，如果不存在返回None
        """
        anno = self.annotations.get(image_key, None)
        if anno is None:
            return None
        return anno.get("box", None)

    def has_box(self, image_key):
        """检查图片是否有box标注"""
        return image_key in self.annotations


def crop_box_from_image(img, box_norm, expand_ratio=0.1):
    """
    从图片中裁剪box区域并扩展

    Args:
        img: PIL Image
        box_norm: [x1, y1, x2, y2] 归一化坐标 (0-1)
        expand_ratio: 扩展比例，例如0.1表示扩展10%

    Returns:
        crop: PIL Image，裁剪后的图片
    """
    if box_norm is None:
        return img

    w, h = img.size
    x1, y1, x2, y2 = box_norm

    # 转换为像素坐标
    x1_px = int(x1 * w)
    y1_px = int(y1 * h)
    x2_px = int(x2 * w)
    y2_px = int(y2 * h)

    # 计算box宽高
    box_w = x2_px - x1_px
    box_h = y2_px - y1_px

    # 扩展box
    expand_w = int(box_w * expand_ratio / 2)
    expand_h = int(box_h * expand_ratio / 2)

    x1_exp = max(0, x1_px - expand_w)
    y1_exp = max(0, y1_px - expand_h)
    x2_exp = min(w, x2_px + expand_w)
    y2_exp = min(h, y2_px + expand_h)

    # 裁剪
    crop = img.crop((x1_exp, y1_exp, x2_exp, y2_exp))
    return crop


def pad_to_square(img, fill_value=0):
    """
    将图片padding成方形（保持长宽比）

    Args:
        img: PIL Image
        fill_value: padding填充值 (0=黑色, 128=灰色, 255=白色)

    Returns:
        square_img: PIL Image，方形图片
    """
    w, h = img.size

    # 如果已经是方形，直接返回
    if w == h:
        return img

    max_side = max(w, h)

    # 创建方形画布
    fill_color = (fill_value, fill_value, fill_value)
    square_img = Image.new('RGB', (max_side, max_side), fill_color)

    # 居中粘贴原图
    paste_x = (max_side - w) // 2
    paste_y = (max_side - h) // 2
    square_img.paste(img, (paste_x, paste_y))

    return square_img


def process_image_with_box(img, box_norm, expand_ratio=0.1, padding_mode='square', fill_value=0, min_size=64):
    """
    处理图片：裁剪box + padding成方形

    Args:
        img: PIL Image
        box_norm: [x1, y1, x2, y2] 归一化坐标
        expand_ratio: box扩展比例
        padding_mode: 'square' 或 'stretch'
        fill_value: padding填充值
        min_size: 最小box尺寸

    Returns:
        processed_img: PIL Image
        is_valid: bool，是否有效
    """
    # 如果没有box，返回原图
    if box_norm is None:
        if padding_mode == 'square':
            return pad_to_square(img, fill_value), True
        return img, True

    # 1. 裁剪box区域
    crop = crop_box_from_image(img, box_norm, expand_ratio)

    # 2. 检查裁剪后的尺寸
    if crop.width < min_size or crop.height < min_size:
        # box太小，使用原图
        if padding_mode == 'square':
            return pad_to_square(img, fill_value), False
        return img, False

    # 3. Padding成方形或直接返回
    if padding_mode == 'square':
        return pad_to_square(crop, fill_value), True
    else:
        return crop, True


def extract_image_key_from_path(img_path, root_dir):
    """
    从图片路径提取image_key

    Args:
        img_path: 完整图片路径，如 "/path/to/train/car_001/001.jpg"
        root_dir: 根目录，如 "/path/to"

    Returns:
        image_key: "car_001/001.jpg"
    """
    img_path = Path(img_path)
    root_dir = Path(root_dir)

    try:
        # 获取相对路径
        rel_path = img_path.relative_to(root_dir)
        # 提取最后两级：folder_name/image_name.jpg
        parts = rel_path.parts
        if len(parts) >= 2:
            return f"{parts[-2]}/{parts[-1]}"
        else:
            return str(rel_path)
    except ValueError:
        # 如果路径不在root_dir下，尝试直接提取
        parts = img_path.parts
        if len(parts) >= 2:
            return f"{parts[-2]}/{parts[-1]}"
        return img_path.name


# 测试代码
if __name__ == "__main__":
    # 测试padding功能
    import matplotlib.pyplot as plt

    # 创建测试图片（矩形）
    test_img = Image.new('RGB', (400, 300), (255, 0, 0))

    # Padding成方形
    square_img = pad_to_square(test_img, fill_value=0)

    print(f"Original size: {test_img.size}")
    print(f"Square size: {square_img.size}")

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(test_img)
    axes[0].set_title("Original (400x300)")
    axes[0].axis('off')

    axes[1].imshow(square_img)
    axes[1].set_title("Padded Square (400x400)")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig("test_padding.png")
    print("Saved test_padding.png")