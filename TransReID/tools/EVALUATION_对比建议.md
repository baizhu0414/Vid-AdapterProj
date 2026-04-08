# TransReID 评估快速参考

## ✅ 核心答案

**问题：test.py 和 eval_pair_cosine_stats.py 能否正确使用 box 裁剪进行评估？**

**答案：能！两个脚本都已经支持 box 裁剪。**

它们通过配置文件的 `USE_BOX_CROP` 参数自动控制是否使用 box 裁剪。

## 🎯 快速使用

### 方式1: 一键评估（推荐）

```bash
cd /media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID

# 运行一键评估脚本
./eval_all.sh

# 查看结果
ls -lh eval_results/
```

### 方式2: 手动评估

#### 评估全图训练模型（不使用 box 裁剪）

```bash
# 标准检索评估
python test.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth

# 特征相似度分析
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth \
  --output_json eval_results/full_image_cosine_stats.json
```

#### 评估 Box 微调模型（使用 box 裁剪）

```bash
# 标准检索评估
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth

# 特征相似度分析
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  --output_json eval_results/box_crop_cosine_stats.json
```

## 📊 关键参数说明

### 配置文件控制

| 配置文件 | USE_BOX_CROP | 用途 |
|---------|--------------|------|
| `vit_transreid_stride.yml` | False | 评估全图训练模型 |
| `vit_transreid_stride_box_finetune.yml` | True | 评估 Box 微调模型 |

### 命令行参数

**test.py:**
```bash
python test.py \
  --config_file <配置文件> \
  TEST.WEIGHT <模型权重路径>
```

**eval_pair_cosine_stats.py:**
```bash
python tools/eval_pair_cosine_stats.py \
  --config_file <配置文件> \
  --weights <模型1> <模型2> ... \
  --output_json <输出JSON路径>
```

## 📈 评估指标

### test.py 输出

- **mAP**: 平均精度均值（越高越好）
- **Rank-1**: 第一个结果正确的概率（最重要）
- **Rank-5**: 前5个结果中有正确的概率
- **Rank-10**: 前10个结果中有正确的概率

### eval_pair_cosine_stats.py 输出

- **same_mean**: 同车辆对平均相似度（越高越好，理想 ~1.0）
- **diff_mean**: 不同车辆对平均相似度（越低越好，理想 ~0）
- **mean_gap**: 平均相似度差距（越大越好）
- **hard_gap**: 边界情况差距（越大越好）

## ⚠️ 重要提示

### 1. 配置文件必须匹配

✅ **正确：**
- 全图训练 → 全图评估（`vit_transreid_stride.yml`）
- Box 微调 → Box 裁剪评估（`vit_transreid_stride_box_finetune.yml`）

❌ **错误：**
- 全图训练 → Box 裁剪评估（性能会变化）
- Box 微调 → 全图评估（性能会下降）

### 2. Box 标注文件

确保 `box_annotations_split.json` 存在：

```bash
ls -lh TransReID/3drealcar_dataset/processed_output/box_annotations_split.json
```

### 3. 预期性能提升

- mAP: +2-5%
- Rank-1: +2-5%
- same_mean: 提升
- diff_mean: 降低
- mean_gap: 增大

## 🔍 查看结果

```bash
# 查看检索评估结果
grep -E "mAP|Rank-1" eval_results/full_image_test.log
grep -E "mAP|Rank-1" eval_results/box_crop_test.log

# 查看特征相似度结果
cat eval_results/full_image_cosine_stats.json | python -m json.tool
cat eval_results/box_crop_cosine_stats.json | python -m json.tool

# 对比两者
python -c "
import json
with open('eval_results/full_image_cosine_stats.json', 'r') as f:
    full = json.load(f)
with open('eval_results/box_crop_cosine_stats.json', 'r') as f:
    box = json.load(f)

full_stats = list(full.values())[0]
box_stats = list(box.values())[0]

print('same_mean:', full_stats['same_mean'], '->', box_stats['same_mean'])
print('diff_mean:', full_stats['diff_mean'], '->', box_stats['diff_mean'])
print('mean_gap:', full_stats['mean_gap'], '->', box_stats['mean_gap'])
"
```

## 📚 详细文档

完整的评估指南请查看：[EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)
