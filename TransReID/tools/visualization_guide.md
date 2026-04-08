# 可视化工具使用指南

## 工具对比

### 1. 原始工具 (visualize_box_pair_samples.py)

**功能**:
- 随机选择文件夹，生成1x2对比图
- 显示检测框和车辆类型
- 适合快速查看整体效果

**使用**:
```bash
python TransReID/tools/visualize_box_pair_samples.py \
  --num_samples 200 \
  --seed 42
```

### 2. 增强工具 (visualize_box_samples_enhanced.py) ⭐ 推荐

**新增功能**:
- ✅ 按类型筛选（如只显示 Special Car）
- ✅ 显示文件夹级统计信息
- ✅ 显示图片名称
- ✅ 支持单图模式和对比模式
- ✅ 更详细的元数据显示

**使用**:
```bash
# 只可视化 Special Car 类型
python TransReID/tools/visualize_box_samples_enhanced.py \
  --filter_type "Special Car" \
  --num_samples 200 \
  --show_folder_stats

# 可视化所有类型
python TransReID/tools/visualize_box_samples_enhanced.py \
  --num_samples 500 \
  --show_folder_stats

# 单图模式（每个文件一张图）
python TransReID/tools/visualize_box_samples_enhanced.py \
  --mode single \
  --num_samples 300
```

## 使用场景

### 场景1: 检查 Special Car 准确率

```bash
# 生成200张 Special Car 样本
python TransReID/tools/visualize_box_samples_enhanced.py \
  --filter_type "Special Car" \
  --num_samples 200 \
  --show_folder_stats \
  --output_dir TransReID/3drealcar_dataset/preview_special_car
```

**查看结果**:
- 打开 `TransReID/3drealcar_dataset/preview_special_car/` 目录
- 逐张检查图片，判断类型是否正确
- 记录错误样本的文件夹名

### 场景2: 检查所有类型的准确率

```bash
# 生成500张随机样本（所有类型）
python TransReID/tools/visualize_box_samples_enhanced.py \
  --num_samples 500 \
  --show_folder_stats \
  --output_dir TransReID/3drealcar_dataset/preview_all_types
```

### 场景3: 检查特定类型（如 SUV）

```bash
python TransReID/tools/visualize_box_samples_enhanced.py \
  --filter_type "SUV" \
  --num_samples 100 \
  --show_folder_stats \
  --output_dir TransReID/3drealcar_dataset/preview_suv
```

### 场景4: 快速预览（使用原始工具）

```bash
# 快速生成200张对比图
python TransReID/tools/visualize_box_pair_samples.py \
  --num_samples 200 \
  --output_dir TransReID/3drealcar_dataset/quick_preview
```

## 参数说明

### 增强工具参数

| 参数 | 说明 | 默认值 | 示例 |
|------|------|--------|------|
| `--input_json` | 输入JSON路径 | `anns_nested.json` | - |
| `--image_root` | 图片根目录 | `train_adapter_images` | - |
| `--output_dir` | 输出目录 | `box_preview_enhanced` | `preview_special_car` |
| `--num_samples` | 生成样本数 | 200 | 500 |
| `--filter_type` | 筛选类型 | None | `"Special Car"` |
| `--mode` | 模式 | `pair` | `single` 或 `pair` |
| `--show_folder_stats` | 显示文件夹统计 | False | `--show_folder_stats` |
| `--seed` | 随机种子 | 42 | 31 |
| `--alpha` | 框透明度 | 90 | 0-255 |
| `--line_width` | 框线宽 | 4 | 2-8 |

## 输出示例

### 增强工具输出（带统计信息）

```
图片上显示：
┌─────────────────────────────────────────┐
│ Folder: SUV                             │
│ ⚠ Mixed types                           │
│ Total: 6 imgs                           │
├─────────────────────────────────────────┤
│                                         │
│  Type: SUV (0.85)  ← 黄色标签           │
│  [红色半透明框]                          │
│                                         │
│                                         │
│  frame_00001.jpg  ← 图片名              │
└─────────────────────────────────────────┘
```

### 原始工具输出

```
图片上显示：
┌─────────────────────────────────────────┐
│                                         │
│  Type: SUV (0.85)  ← 黄色标签           │
│  [红色半透明框]                          │
│                                         │
└─────────────────────────────────────────┘
```

## 准确率评估流程

### 步骤1: 生成可视化样本

```bash
# 生成200张 Special Car 样本
python TransReID/tools/visualize_box_samples_enhanced.py \
  --filter_type "Special Car" \
  --num_samples 200 \
  --show_folder_stats \
  --output_dir TransReID/3drealcar_dataset/accuracy_check_special_car
```

### 步骤2: 人工检查

打开输出目录，逐张检查：
- ✅ 类型正确：跳过
- ❌ 类型错误：记录文件夹名（文件名格式：`0001_2024_01_11_15_03_39_pair.jpg`）

### 步骤3: 统计准确率

```bash
# 创建检查记录
cat > accuracy_check_results.txt << EOF
# Special Car 准确率检查
# 总样本数: 200
# 检查日期: 2026-03-16

# 错误样本（文件夹名）:
2024_01_11_15_03_39  # 实际是 Sedan
2024_02_15_10_20_30  # 实际是 SUV
2024_03_20_14_30_45  # 实际是 Hatchback
...

# 统计:
# 错误数: 15
# 准确率: (200-15)/200 = 92.5%
EOF
```

### 步骤4: 批量修正错误

使用 label_type_gui.py 修正错误的文件夹：

```bash
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Special Car"
```

## 快速命令

```bash
# 1. 检查 Special Car（最常用）
python TransReID/tools/visualize_box_samples_enhanced.py \
  --filter_type "Special Car" --num_samples 200 --show_folder_stats

# 2. 检查所有类型
python TransReID/tools/visualize_box_samples_enhanced.py \
  --num_samples 500 --show_folder_stats

# 3. 检查 SUV
python TransReID/tools/visualize_box_samples_enhanced.py \
  --filter_type "SUV" --num_samples 100 --show_folder_stats

# 4. 检查 Sedan
python TransReID/tools/visualize_box_samples_enhanced.py \
  --filter_type "Sedan" --num_samples 100 --show_folder_stats

# 5. 快速预览（原始工具）
python TransReID/tools/visualize_box_pair_samples.py --num_samples 200
```

## 注意事项

1. **随机种子**: 使用相同的 `--seed` 可以复现相同的抽样结果
2. **样本数量**: 建议至少200张样本才能有代表性
3. **筛选逻辑**: `--filter_type` 只要文件夹中有任意一张图片匹配该类型就会显示
4. **输出格式**: 文件名格式为 `序号_文件夹名_模式.jpg`
5. **图片质量**: 默认保存质量为95，可以在代码中修改

## 常见问题

**Q: 如何只查看混合类型的文件夹？**

A: 目前不支持，但可以通过 `--show_folder_stats` 查看哪些是混合类型（显示 "⚠ Mixed types"）

**Q: 如何批量生成所有类型的样本？**

A: 使用脚本循环：
```bash
for type in "Sedan" "SUV" "Hatchback" "MPV" "Van" "Truck" "Special Car"; do
  python TransReID/tools/visualize_box_samples_enhanced.py \
    --filter_type "$type" \
    --num_samples 100 \
    --output_dir "TransReID/3drealcar_dataset/preview_${type// /_}"
done
```

**Q: 如何查看特定文件夹的所有图片？**

A: 使用原始工具的单图模式，但需要修改代码指定文件夹索引。

## 总结

- **快速预览**: 使用原始工具 `visualize_box_pair_samples.py`
- **准确率检查**: 使用增强工具 `visualize_box_samples_enhanced.py` + `--filter_type`
- **修正错误**: 使用 `label_type_gui.py`
- **统计分析**: 使用 `analyze_type_distribution.py`