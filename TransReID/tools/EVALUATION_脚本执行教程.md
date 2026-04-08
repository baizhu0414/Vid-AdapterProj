# TransReID 模型评估指南

## 📊 评估工具说明

### 1. test.py - 标准 ReID 检索评估

**功能：**
- 计算标准的 ReID 检索指标（Rank-1, Rank-5, Rank-10, mAP）
- 使用 CMC (Cumulative Matching Characteristics) 曲线评估
- 评估单个模型的检索性能

**评价指标：**
- **mAP** (mean Average Precision): 平均精度均值，衡量整体检索质量
- **Rank-1**: 第一个结果就是正确匹配的概率（最重要）
- **Rank-5**: 前 5 个结果中有正确匹配的概率
- **Rank-10**: 前 10 个结果中有正确匹配的概率

### 2. eval_pair_cosine_stats.py - 特征相似度分析

**功能：**
- 分析特征向量的余弦相似度分布
- 区分"同车辆对"和"不同车辆对"的相似度统计
- 支持同时评估多个模型并对比

**评价指标：**
- **same_mean**: 同车辆对的平均相似度（越高越好，理想接近 1.0）
- **same_min**: 同车辆对的最小相似度（最难识别的同车辆对）
- **diff_mean**: 不同车辆对的平均相似度（越低越好，理想接近 0）
- **diff_max**: 不同车辆对的最大相似度（最容易混淆的不同车辆对）
- **mean_gap**: 同车辆和不同车辆的平均相似度差距（越大越好）
- **hard_gap**: 最难区分的边界情况差距 = same_min - diff_max（越大越好，负值表示有重叠）

## ✅ Box 裁剪支持

**好消息：两个评估脚本都已经支持 box 裁剪！**

它们都使用 `make_dataloader(cfg)` 来加载数据，会自动根据配置文件中的 `USE_BOX_CROP` 参数决定是否使用 box 裁剪。

**工作原理：**
```python
# 在 datasets/make_dataloader.py 中
use_box_crop = hasattr(cfg.INPUT, 'USE_BOX_CROP') and cfg.INPUT.USE_BOX_CROP

if use_box_crop:
    # 使用 box 裁剪数据集
    dataset = __factory['veri_box_crop'](root=cfg.DATASETS.ROOT_DIR,
                                         box_json_path=cfg.INPUT.BOX_JSON_PATH)
    # 包装 transform 以支持 box 裁剪
    val_set = ImageDatasetWithBoxCrop(dataset.query + dataset.gallery,
                                      val_transforms_wrapped, dataset)
else:
    # 使用原始数据集（全图）
    dataset = __factory['veri'](root=cfg.DATASETS.ROOT_DIR)
    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)
```

## 🎯 评估命令

### 场景1: 评估全图训练的模型（不使用 box 裁剪）

#### 1.1 标准 ReID 检索评估

```bash
cd /media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID

python test.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth
```

**说明：**
- 使用 `vit_transreid_stride.yml`（`USE_BOX_CROP: False`）
- 评估时使用全图（与训练时一致）
- 输出 mAP, Rank-1, Rank-5, Rank-10

#### 1.2 特征相似度分析

```bash
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth \
  --output_json eval_results/full_image_cosine_stats.json
```

### 场景2: 评估 Box 微调的模型（使用 box 裁剪）

#### 2.1 标准 ReID 检索评估

```bash
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth
```

**说明：**
- 使用 `vit_transreid_stride_box_finetune.yml`（`USE_BOX_CROP: True`）
- 评估时使用 box 裁剪（与训练时一致）
- 自动加载 `box_annotations_split.json`

#### 2.2 特征相似度分析

```bash
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  --output_json eval_results/box_crop_cosine_stats.json
```

### 场景3: 对比多个 Box 微调 checkpoint

```bash
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  --weights \
    saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_10.pth \
    saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20.pth \
    saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  --output_json eval_results/box_crop_multi_epoch_stats.json
```

### 场景4: 交叉评估（不推荐，但可以测试）

#### 4.1 用全图配置评估 Box 微调模型

```bash
# 不推荐：训练时用 box 裁剪，评估时用全图
python test.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth
```

**警告：** 这会导致性能下降，因为训练和评估的数据分布不一致！

#### 4.2 用 Box 裁剪配置评估全图训练模型

```bash
# 不推荐：训练时用全图，评估时用 box 裁剪
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth
```

**警告：** 这可能导致性能提升或下降，取决于 box 质量！

## 📊 完整的对比评估流程

### 步骤1: 创建评估结果目录

```bash
mkdir -p eval_results
```

### 步骤2: 评估全图训练模型

```bash
# 标准检索评估
python test.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth \
  > eval_results/full_image_test.log 2>&1

# 特征相似度分析
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth \
  --output_json eval_results/full_image_cosine_stats.json
```

### 步骤3: 评估 Box 微调模型

```bash
# 标准检索评估
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  > eval_results/box_crop_test.log 2>&1

# 特征相似度分析
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  --output_json eval_results/box_crop_cosine_stats.json
```

### 步骤4: 对比多个 epoch 的 Box 微调模型

```bash
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  --weights \
    saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_10.pth \
    saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20.pth \
    saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  --output_json eval_results/box_crop_multi_epoch_stats.json
```

### 步骤5: 提取评估结果

```bash
# 提取 mAP 和 Rank-1
echo "=== 全图训练模型 ==="
grep -E "mAP|Rank-1" eval_results/full_image_test.log

echo "=== Box 微调模型 ==="
grep -E "mAP|Rank-1" eval_results/box_crop_test.log

# 查看特征相似度统计
echo "=== 全图训练模型 - 特征相似度 ==="
cat eval_results/full_image_cosine_stats.json | python -m json.tool

echo "=== Box 微调模型 - 特征相似度 ==="
cat eval_results/box_crop_cosine_stats.json | python -m json.tool
```

## 📈 预期结果对比

### 标准检索指标（test.py）

| 模型 | mAP | Rank-1 | Rank-5 | Rank-10 |
|------|-----|--------|--------|---------|
| 全图训练 | 0.XXX | 0.XXX | 0.XXX | 0.XXX |
| Box 微调 | 0.XXX (+2-5%) | 0.XXX (+2-5%) | 0.XXX | 0.XXX |

**预期：**
- Box 微调应该比全图训练高 2-5%
- 如果没有提升，检查 box 质量

### 特征相似度指标（eval_pair_cosine_stats.py）

| 模型 | same_mean | diff_mean | mean_gap | hard_gap |
|------|-----------|-----------|----------|----------|
| 全图训练 | 0.XXX | 0.XXX | 0.XXX | 0.XXX |
| Box 微调 | 0.XXX (↑) | 0.XXX (↓) | 0.XXX (↑) | 0.XXX (↑) |

**预期：**
- `same_mean` 应该更高（同车辆更相似）
- `diff_mean` 应该更低（不同车辆更不相似）
- `mean_gap` 应该更大（区分度更好）
- `hard_gap` 应该更大（边界情况更清晰）

## 🔍 评估结果分析

### 1. 查看详细日志

```bash
# 查看完整的评估日志
less eval_results/full_image_test.log
less eval_results/box_crop_test.log

# 搜索关键指标
grep -A 10 "Validation Results" eval_results/full_image_test.log
grep -A 10 "Validation Results" eval_results/box_crop_test.log
```

### 2. 对比特征相似度

```bash
# 使用 Python 对比
python -c "
import json

with open('eval_results/full_image_cosine_stats.json', 'r') as f:
    full = json.load(f)

with open('eval_results/box_crop_cosine_stats.json', 'r') as f:
    box = json.load(f)

# 提取第一个模型的统计（如果有多个）
full_stats = list(full.values())[0]
box_stats = list(box.values())[0]

print('=== 特征相似度对比 ===')
print(f'same_mean: {full_stats[\"same_mean\"]:.4f} -> {box_stats[\"same_mean\"]:.4f} ({box_stats[\"same_mean\"] - full_stats[\"same_mean\"]:+.4f})')
print(f'diff_mean: {full_stats[\"diff_mean\"]:.4f} -> {box_stats[\"diff_mean\"]:.4f} ({box_stats[\"diff_mean\"] - full_stats[\"diff_mean\"]:+.4f})')
print(f'mean_gap:  {full_stats[\"mean_gap\"]:.4f} -> {box_stats[\"mean_gap\"]:.4f} ({box_stats[\"mean_gap\"] - full_stats[\"mean_gap\"]:+.4f})')
print(f'hard_gap:  {full_stats[\"hard_gap\"]:.4f} -> {box_stats[\"hard_gap\"]:.4f} ({box_stats[\"hard_gap\"] - full_stats[\"hard_gap\"]:+.4f})')
"
```

### 3. 可视化对比（可选）

```python
import json
import matplotlib.pyplot as plt

# 加载数据
with open('eval_results/full_image_cosine_stats.json', 'r') as f:
    full = json.load(f)
with open('eval_results/box_crop_cosine_stats.json', 'r') as f:
    box = json.load(f)

full_stats = list(full.values())[0]
box_stats = list(box.values())[0]

# 绘制对比图
metrics = ['same_mean', 'diff_mean', 'mean_gap', 'hard_gap']
full_values = [full_stats[m] for m in metrics]
box_values = [box_stats[m] for m in metrics]

x = range(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar([i - width/2 for i in x], full_values, width, label='Full Image')
ax.bar([i + width/2 for i in x], box_values, width, label='Box Crop')

ax.set_ylabel('Cosine Similarity')
ax.set_title('Feature Similarity Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eval_results/cosine_similarity_comparison.png', dpi=300)
print('Saved: eval_results/cosine_similarity_comparison.png')
```

## ⚠️ 注意事项

### 1. 配置文件一致性

**重要：** 评估时使用的配置文件必须与训练时一致！

- ✅ 全图训练 → 全图评估（`vit_transreid_stride.yml`）
- ✅ Box 微调 → Box 裁剪评估（`vit_transreid_stride_box_finetune.yml`）
- ❌ 全图训练 → Box 裁剪评估（性能可能下降）
- ❌ Box 微调 → 全图评估（性能会下降）

### 2. Box 标注文件

确保 `box_annotations_split.json` 存在且格式正确：

```bash
# 检查文件
ls -lh TransReID/3drealcar_dataset/processed_output/box_annotations_split.json

# 验证格式
python -c "
import json
with open('TransReID/3drealcar_dataset/processed_output/box_annotations_split.json', 'r') as f:
    data = json.load(f)
print(f'Total annotations: {len(data)}')
print(f'Sample key: {list(data.keys())[0]}')
print(f'Sample value: {data[list(data.keys())[0]]}')
"
```

### 3. GPU 显存

评估时的显存占用比训练时少，但仍需注意：

```bash
# 如果显存不足，降低 batch size
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  TEST.IMS_PER_BATCH 32  # 从 64 降到 32
```

### 4. 评估时间

- 标准检索评估（test.py）：约 2-5 分钟
- 特征相似度分析（eval_pair_cosine_stats.py）：约 2-5 分钟
- 多模型对比：时间 × 模型数量

## 📝 评估报告模板

```markdown
# TransReID 模型评估报告

## 模型信息

- 全图训练模型: transformer_40_selected.pth
- Box 微调模型: transformer_30.pth
- 数据集: 3DRealCar (1730 车辆ID)
- 评估日期: YYYY-MM-DD

## 标准检索指标

| 模型 | mAP | Rank-1 | Rank-5 | Rank-10 |
|------|-----|--------|--------|---------|
| 全图训练 | X.XXX | X.XXX | X.XXX | X.XXX |
| Box 微调 | X.XXX | X.XXX | X.XXX | X.XXX |
| 提升 | +X.X% | +X.X% | +X.X% | +X.X% |

## 特征相似度指标

| 模型 | same_mean | diff_mean | mean_gap | hard_gap |
|------|-----------|-----------|----------|----------|
| 全图训练 | X.XXXX | X.XXXX | X.XXXX | X.XXXX |
| Box 微调 | X.XXXX | X.XXXX | X.XXXX | X.XXXX |
| 变化 | +X.XXXX | -X.XXXX | +X.XXXX | +X.XXXX |

## 结论

- Box 微调相比全图训练提升了 X.X% 的 mAP
- 特征区分度提升，mean_gap 增加了 X.XXXX
- 建议使用 Box 微调模型进行部署
```

## 🚀 快速评估脚本

创建一个一键评估脚本：

```bash
#!/bin/bash
# eval_all.sh

echo "=== 开始评估 ==="

# 创建结果目录
mkdir -p eval_results

# 评估全图训练模型
echo "[1/4] 评估全图训练模型..."
python test.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth \
  > eval_results/full_image_test.log 2>&1

# 评估 Box 微调模型
echo "[2/4] 评估 Box 微调模型..."
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  > eval_results/box_crop_test.log 2>&1

# 特征相似度分析 - 全图
echo "[3/4] 分析全图模型特征相似度..."
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride/transformer_40_selected.pth \
  --output_json eval_results/full_image_cosine_stats.json

# 特征相似度分析 - Box 裁剪
echo "[4/4] 分析 Box 微调模型特征相似度..."
python tools/eval_pair_cosine_stats.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  --weights saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth \
  --output_json eval_results/box_crop_cosine_stats.json

echo "=== 评估完成 ==="
echo "结果保存在 eval_results/ 目录"
```

使用方法：

```bash
chmod +x eval_all.sh
./eval_all.sh
```

## 总结

✅ **两个评估脚本都已经支持 box 裁剪！**
- 通过配置文件的 `USE_BOX_CROP` 参数控制
- 自动加载 `box_annotations_split.json`
- 评估时的数据处理与训练时完全一致

✅ **评估流程简单：**
1. 选择正确的配置文件（全图 vs Box 裁剪）
2. 指定模型权重路径
3. 运行评估脚本
4. 对比结果

✅ **推荐评估策略：**
- 全图训练模型 → 使用全图配置评估
- Box 微调模型 → 使用 Box 裁剪配置评估
- 对比两者的性能提升
