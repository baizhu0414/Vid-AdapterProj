#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试box裁剪配置是否正确
"""

import sys
from pathlib import Path

# 添加TransReID到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import cfg

def test_config():
    """测试配置文件是否正确加载"""
    print("=" * 80)
    print("测试Box裁剪配置")
    print("=" * 80)

    # 加载配置文件
    config_file = "TransReID/configs/VeRi/vit_transreid_stride_box_finetune.yml"
    print(f"\n[1] 加载配置文件: {config_file}")

    try:
        cfg.merge_from_file(config_file)
        print("✅ 配置文件加载成功")
    except Exception as e:
        print(f"❌ 配置文件加载失败: {e}")
        return False

    # 检查box裁剪配置
    print("\n[2] 检查Box裁剪配置:")
    print(f"  USE_BOX_CROP: {cfg.INPUT.USE_BOX_CROP}")
    print(f"  BOX_JSON_PATH: {cfg.INPUT.BOX_JSON_PATH}")
    print(f"  BOX_PADDING_MODE: {cfg.INPUT.BOX_PADDING_MODE}")
    print(f"  BOX_EXPAND_RATIO: {cfg.INPUT.BOX_EXPAND_RATIO}")
    print(f"  BOX_MIN_SIZE: {cfg.INPUT.BOX_MIN_SIZE}")
    print(f"  BOX_FILL_VALUE: {cfg.INPUT.BOX_FILL_VALUE}")

    # 检查预训练模型路径
    print("\n[3] 检查预训练模型:")
    print(f"  PRETRAIN_PATH: {cfg.MODEL.PRETRAIN_PATH}")
    pretrain_path = Path(cfg.MODEL.PRETRAIN_PATH)
    if pretrain_path.exists():
        print(f"  ✅ 预训练模型存在")
    else:
        print(f"  ❌ 预训练模型不存在")

    # 检查box标注文件
    print("\n[4] 检查Box标注文件:")
    box_json_path = Path(cfg.INPUT.BOX_JSON_PATH)
    if box_json_path.exists():
        print(f"  ✅ Box标注文件存在: {box_json_path}")
    else:
        print(f"  ⚠️  Box标注文件不存在: {box_json_path}")
        print(f"  需要先运行: python TransReID/tools/prepare_box_annotations.py")

    # 检查输出目录
    print("\n[5] 检查输出目录:")
    output_dir = Path(cfg.OUTPUT_DIR)
    print(f"  OUTPUT_DIR: {output_dir}")
    if not output_dir.exists():
        print(f"  ⚠️  输出目录不存在，训练时会自动创建")

    # 检查训练参数
    print("\n[6] 训练参数:")
    print(f"  MAX_EPOCHS: {cfg.SOLVER.MAX_EPOCHS}")
    print(f"  BASE_LR: {cfg.SOLVER.BASE_LR}")
    print(f"  IMS_PER_BATCH: {cfg.SOLVER.IMS_PER_BATCH}")
    print(f"  CHECKPOINT_PERIOD: {cfg.SOLVER.CHECKPOINT_PERIOD}")
    print(f"  EVAL_PERIOD: {cfg.SOLVER.EVAL_PERIOD}")

    print("\n" + "=" * 80)
    print("✅ 配置测试完成")
    print("=" * 80)

    return True


if __name__ == "__main__":
    success = test_config()
    sys.exit(0 if success else 1)