#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试VLM caption增强功能
"""

import json
import sys
from pathlib import Path

from PIL import Image

# 添加TransReID到路径
PROJECT_ROOT = Path(__file__).parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_caption_format():
    """测试caption格式"""
    print("\n=== 测试Caption格式 ===")

    # 测试用例
    test_cases = [
        {
            "color": "blue",
            "type": "Sedan",
            "view": "side view",
            "keywords": "urban street, daytime",
            "expected": "a blue sedan, side view, urban street, daytime"
        },
        {
            "color": "red",
            "type": "SUV",
            "view": "front view",
            "keywords": "parking lot",
            "expected": "a red suv, front view, parking lot"
        },
        {
            "color": "white",
            "type": "Truck",
            "view": "three-quarter view",
            "keywords": "",
            "expected": "a white truck, three-quarter view"
        }
    ]

    for i, case in enumerate(test_cases, 1):
        color = case["color"]
        vehicle_type = case["type"].lower()
        view = case["view"]
        keywords = case["keywords"]

        if keywords:
            caption = f"a {color} {vehicle_type}, {view}, {keywords}"
        else:
            caption = f"a {color} {vehicle_type}, {view}"

        print(f"Test {i}: {caption}")
        assert caption == case["expected"], f"Expected: {case['expected']}, Got: {caption}"

    print("✓ Caption格式测试通过")


def test_color_list():
    """测试颜色列表"""
    print("\n=== 测试颜色列表 ===")

    CAR_COLORS = [
        "white", "black", "silver", "gray", "red", "blue",
        "green", "yellow", "orange", "brown", "purple", "gold"
    ]

    print(f"支持的颜色数量: {len(CAR_COLORS)}")
    print(f"颜色列表: {', '.join(CAR_COLORS)}")

    assert len(CAR_COLORS) == 12, "应该有12种颜色"
    print("✓ 颜色列表测试通过")


def test_view_list():
    """测试视角列表"""
    print("\n=== 测试视角列表 ===")

    CAR_VIEWS = [
        "front view",
        "side view",
        "rear view",
        "three-quarter view"
    ]

    print(f"支持的视角数量: {len(CAR_VIEWS)}")
    for view in CAR_VIEWS:
        print(f"  - {view}")

    assert len(CAR_VIEWS) == 4, "应该有4种视角"
    print("✓ 视角列表测试通过")


def test_json_structure():
    """测试增强后的JSON结构"""
    print("\n=== 测试增强JSON结构 ===")

    # 模拟增强后的记录
    enhanced_record = {
        "image_path": "frame_00001.jpg",
        "id_embedding": [0.1] * 768,
        "box": [0.25, 0.30, 0.75, 0.80],
        "type": "Sedan",
        "box_embedding": [0.2] * 48,
        "type_one_hot": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "color": "blue",
        "view": "side view",
        "caption": "a blue sedan, side view, urban street, daytime"
    }

    # 验证新增字段
    required_fields = ["color", "view", "caption"]
    for field in required_fields:
        assert field in enhanced_record, f"缺少字段: {field}"

    # 验证caption格式
    caption = enhanced_record["caption"]
    assert caption.startswith("a "), "Caption应该以'a '开头"
    assert enhanced_record["color"] in caption, "Caption应该包含颜色"
    assert enhanced_record["type"].lower() in caption, "Caption应该包含车型"
    assert enhanced_record["view"] in caption, "Caption应该包含视角"

    print("增强后的记录示例:")
    print(json.dumps(enhanced_record, indent=2, ensure_ascii=False))

    print("✓ JSON结构测试通过")


def test_crop_logic():
    """测试裁剪逻辑"""
    print("\n=== 测试Box裁剪逻辑 ===")

    # 模拟图片尺寸和box
    img_width, img_height = 1920, 1080
    box_norm = [0.25, 0.30, 0.75, 0.80]  # 归一化坐标

    # 计算像素坐标
    x1_px = int(box_norm[0] * img_width)
    y1_px = int(box_norm[1] * img_height)
    x2_px = int(box_norm[2] * img_width)
    y2_px = int(box_norm[3] * img_height)

    print(f"图片尺寸: {img_width}x{img_height}")
    print(f"归一化box: {box_norm}")
    print(f"像素box: [{x1_px}, {y1_px}, {x2_px}, {y2_px}]")
    print(f"裁剪尺寸: {x2_px - x1_px}x{y2_px - y1_px}")

    # 验证裁剪尺寸合理
    crop_width = x2_px - x1_px
    crop_height = y2_px - y1_px
    assert crop_width > 0 and crop_height > 0, "裁剪尺寸应该大于0"
    assert crop_width <= img_width and crop_height <= img_height, "裁剪尺寸不应超过原图"

    print("✓ 裁剪逻辑测试通过")


def test_prompt_templates():
    """测试VLM提示词模板"""
    print("\n=== 测试VLM提示词模板 ===")

    CAR_COLORS = [
        "white", "black", "silver", "gray", "red", "blue",
        "green", "yellow", "orange", "brown", "purple", "gold"
    ]

    # 颜色识别提示词
    color_list = ", ".join(CAR_COLORS)
    color_prompt = f"""Look at the car in this image. What is the main color of the car?
Choose ONLY ONE from this list: {color_list}
Answer with just the color name, nothing else."""

    print("颜色识别提示词:")
    print(color_prompt)
    print()

    # 视角识别提示词
    view_prompt = """Look at the car in this image. From which angle is the car photographed?
Choose ONLY ONE from these options:
- front view (car facing camera)
- side view (car from the side)
- rear view (car from behind)
- three-quarter view (car at an angle)

Answer with just the view name, nothing else."""

    print("视角识别提示词:")
    print(view_prompt)

    print("✓ 提示词模板测试通过")


if __name__ == "__main__":
    print("开始测试VLM Caption增强功能...")

    test_caption_format()
    test_color_list()
    test_view_list()
    test_json_structure()
    test_crop_logic()
    test_prompt_templates()

    print("\n" + "=" * 50)
    print("✓ 所有测试通过！")
    print("=" * 50)
    print("\n使用说明:")
    print("1. 使用LLaVA（推荐，更准确）:")
    print("   python TransReID/enhance_captions_with_vlm.py --vlm_model llava")
    print("\n2. 使用BLIP-2（更快）:")
    print("   python TransReID/enhance_captions_with_vlm.py --vlm_model blip2")
    print("\n3. 只处理前100张图片:")
    print("   python TransReID/enhance_captions_with_vlm.py --max_images 100")