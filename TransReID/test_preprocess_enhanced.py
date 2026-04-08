#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试增强的预处理脚本功能
"""

import json
import sys
from pathlib import Path

import torch

# 添加TransReID到路径
PROJECT_ROOT = Path(__file__).parent.absolute()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocess_images_id_box_mask import (
    fourier_feats_sin_cos,
    type_to_onehot,
    VEHICLE_TYPE_CLASSES,
)


def test_fourier_encoding():
    """测试傅里叶编码"""
    print("\n=== 测试傅里叶编码 ===")

    # 测试单个box
    box = torch.tensor([0.25, 0.30, 0.75, 0.80])
    embedding = fourier_feats_sin_cos(box)
    print(f"输入box: {box.tolist()}")
    print(f"输出维度: {embedding.shape}")
    print(f"输出前10维: {embedding[:10].tolist()}")
    assert embedding.shape[0] == 48, f"期望48维，实际{embedding.shape[0]}维"

    # 测试批量box
    boxes = torch.tensor([[0.1, 0.2, 0.5, 0.6], [0.3, 0.4, 0.7, 0.8]])
    embeddings = fourier_feats_sin_cos(boxes)
    print(f"\n批量输入: {boxes.shape}")
    print(f"批量输出: {embeddings.shape}")
    assert embeddings.shape == (2, 48), f"期望(2, 48)，实际{embeddings.shape}"

    print("✓ 傅里叶编码测试通过")


def test_type_onehot():
    """测试车型one-hot编码"""
    print("\n=== 测试车型One-hot编码 ===")

    for vehicle_type in VEHICLE_TYPE_CLASSES:
        one_hot = type_to_onehot(vehicle_type)
        print(f"{vehicle_type:15s} -> {one_hot}")
        assert len(one_hot) == 7, f"期望7维，实际{len(one_hot)}维"
        assert sum(one_hot) == 1.0, f"期望和为1，实际{sum(one_hot)}"

    # 测试未知类型
    unknown_onehot = type_to_onehot("Unknown Type")
    print(f"{'Unknown Type':15s} -> {unknown_onehot} (fallback to Special Car)")
    assert unknown_onehot == type_to_onehot("Special Car")

    print("✓ One-hot编码测试通过")


def test_json_structure():
    """测试JSON输出结构"""
    print("\n=== 测试JSON输出结构 ===")

    # 模拟一个完整的输出记录
    sample_record = {
        "image_path": "frame_00001.jpg",
        "id_embedding": [0.1] * 768,
        "box": [0.25, 0.30, 0.75, 0.80],
        "type": "Sedan",
        "box_embedding": [0.2] * 48,
        "type_one_hot": type_to_onehot("Sedan"),
        "caption": "a blue sedan, side view, urban street, daytime.",
    }

    # 验证字段
    required_fields = [
        "image_path",
        "id_embedding",
        "box",
        "type",
        "box_embedding",
        "type_one_hot",
        "caption",
    ]

    for field in required_fields:
        assert field in sample_record, f"缺少字段: {field}"

    # 验证维度
    assert len(sample_record["id_embedding"]) == 768, "ID embedding应为768维"
    assert len(sample_record["box"]) == 4, "Box应为4维"
    assert len(sample_record["box_embedding"]) == 48, "Box embedding应为48维"
    assert len(sample_record["type_one_hot"]) == 7, "Type one-hot应为7维"

    # 打印示例
    print("示例记录结构:")
    print(json.dumps(sample_record, indent=2, ensure_ascii=False))

    print("✓ JSON结构测试通过")


if __name__ == "__main__":
    print("开始测试增强预处理功能...")

    test_fourier_encoding()
    test_type_onehot()
    test_json_structure()

    print("\n" + "=" * 50)
    print("✓ 所有测试通过！")
    print("=" * 50)
