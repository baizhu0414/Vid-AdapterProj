#!/bin/bash
# 一键评估脚本：对比全图训练和 Box 微调模型

set -e  # 遇到错误立即退出

echo "=========================================="
echo "  TransReID 模型评估脚本"
echo "=========================================="
echo ""

# 配置路径
FULL_IMAGE_CONFIG="configs/VeRi/vit_transreid_stride.yml"
BOX_CROP_CONFIG="configs/VeRi/vit_transreid_stride_box_finetune.yml"
FULL_IMAGE_WEIGHT="saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth"
BOX_CROP_WEIGHT="saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20.pth"
RESULT_DIR="eval_results"

# 创建结果目录
mkdir -p "$RESULT_DIR"

# 检查模型文件是否存在
if [ ! -f "$FULL_IMAGE_WEIGHT" ]; then
    echo "❌ 全图训练模型不存在: $FULL_IMAGE_WEIGHT"
    exit 1
fi

if [ ! -f "$BOX_CROP_WEIGHT" ]; then
    echo "⚠️  Box 微调模型不存在: $BOX_CROP_WEIGHT"
    echo "   跳过 Box 微调模型评估"
    SKIP_BOX_CROP=true
else
    SKIP_BOX_CROP=false
fi

echo "📁 结果保存目录: $RESULT_DIR"
echo ""

# ========== 评估全图训练模型 ==========
echo "=========================================="
echo "  [1/4] 评估全图训练模型"
echo "=========================================="
echo "配置文件: $FULL_IMAGE_CONFIG"
echo "模型权重: $FULL_IMAGE_WEIGHT"
echo ""

python test.py \
  --config_file "$FULL_IMAGE_CONFIG" \
  TEST.WEIGHT "$FULL_IMAGE_WEIGHT" \
  > "$RESULT_DIR/full_image_test.log" 2>&1

echo "✅ 完成！日志: $RESULT_DIR/full_image_test.log"
echo ""

# 提取关键指标
echo "📊 关键指标："
grep -E "mAP|Rank-1|Rank-5|Rank-10" "$RESULT_DIR/full_image_test.log" | head -5 || echo "  (未找到指标，请查看日志)"
echo ""

# ========== 评估 Box 微调模型 ==========
if [ "$SKIP_BOX_CROP" = false ]; then
    echo "=========================================="
    echo "  [2/4] 评估 Box 微调模型"
    echo "=========================================="
    echo "配置文件: $BOX_CROP_CONFIG"
    echo "模型权重: $BOX_CROP_WEIGHT"
    echo ""

    python test.py \
      --config_file "$BOX_CROP_CONFIG" \
      TEST.WEIGHT "$BOX_CROP_WEIGHT" \
      > "$RESULT_DIR/box_crop_test.log" 2>&1

    echo "✅ 完成！日志: $RESULT_DIR/box_crop_test.log"
    echo ""

    # 提取关键指标
    echo "📊 关键指标："
    grep -E "mAP|Rank-1|Rank-5|Rank-10" "$RESULT_DIR/box_crop_test.log" | head -5 || echo "  (未找到指标，请查看日志)"
    echo ""
else
    echo "⏭️  跳过 Box 微调模型评估"
    echo ""
fi

# ========== 特征相似度分析 - 全图 ==========
echo "=========================================="
echo "  [3/4] 分析全图模型特征相似度"
echo "=========================================="
echo ""

python tools/eval_pair_cosine_stats.py \
  --config_file "$FULL_IMAGE_CONFIG" \
  --weights "$FULL_IMAGE_WEIGHT" \
  --output_json "$RESULT_DIR/full_image_cosine_stats.json"

echo ""
echo "✅ 完成！结果: $RESULT_DIR/full_image_cosine_stats.json"
echo ""

# ========== 特征相似度分析 - Box 裁剪 ==========
if [ "$SKIP_BOX_CROP" = false ]; then
    echo "=========================================="
    echo "  [4/4] 分析 Box 微调模型特征相似度"
    echo "=========================================="
    echo ""

    python tools/eval_pair_cosine_stats.py \
      --config_file "$BOX_CROP_CONFIG" \
      --weights "$BOX_CROP_WEIGHT" \
      --output_json "$RESULT_DIR/box_crop_cosine_stats.json"

    echo ""
    echo "✅ 完成！结果: $RESULT_DIR/box_crop_cosine_stats.json"
    echo ""
else
    echo "⏭️  跳过 Box 微调模型特征相似度分析"
    echo ""
fi

# ========== 生成对比报告 ==========
echo "=========================================="
echo "  生成对比报告"
echo "=========================================="
echo ""

if [ "$SKIP_BOX_CROP" = false ]; then
    python -c "
import json
import sys

try:
    # 加载特征相似度统计
    with open('$RESULT_DIR/full_image_cosine_stats.json', 'r') as f:
        full = json.load(f)
    with open('$RESULT_DIR/box_crop_cosine_stats.json', 'r') as f:
        box = json.load(f)

    full_stats = list(full.values())[0]
    box_stats = list(box.values())[0]

    print('=' * 60)
    print('  特征相似度对比')
    print('=' * 60)
    print(f'{"指标":<15} {"全图训练":<12} {"Box微调":<12} {"变化":<12}')
    print('-' * 60)

    metrics = [
        ('same_mean', '同车平均', True),
        ('same_min', '同车最小', True),
        ('diff_mean', '异车平均', False),
        ('diff_max', '异车最大', False),
        ('mean_gap', '平均差距', True),
        ('hard_gap', '边界差距', True),
    ]

    for key, name, higher_better in metrics:
        full_val = full_stats[key]
        box_val = box_stats[key]
        diff = box_val - full_val

        # 判断是否改善
        improved = (diff > 0) if higher_better else (diff < 0)
        symbol = '✅' if improved else '⚠️'

        print(f'{name:<15} {full_val:>11.4f} {box_val:>11.4f} {diff:>+11.4f} {symbol}')

    print('=' * 60)
    print()

except Exception as e:
    print(f'⚠️  无法生成对比报告: {e}', file=sys.stderr)
    sys.exit(0)
"
fi

# ========== 总结 ==========
echo "=========================================="
echo "  评估完成！"
echo "=========================================="
echo ""
echo "📁 所有结果保存在: $RESULT_DIR/"
echo ""
echo "📄 文件列表："
echo "  - full_image_test.log              (全图模型检索评估日志)"
if [ "$SKIP_BOX_CROP" = false ]; then
    echo "  - box_crop_test.log                (Box微调模型检索评估日志)"
fi
echo "  - full_image_cosine_stats.json     (全图模型特征相似度)"
if [ "$SKIP_BOX_CROP" = false ]; then
    echo "  - box_crop_cosine_stats.json       (Box微调模型特征相似度)"
fi
echo ""
echo "📊 查看详细结果："
echo "  less $RESULT_DIR/full_image_test.log"
if [ "$SKIP_BOX_CROP" = false ]; then
    echo "  less $RESULT_DIR/box_crop_test.log"
fi
echo ""
echo "🎉 评估完成！"
