# Label Type GUI 使用说明

## 功能概述

这个GUI工具用于检查和修正车辆类型标签（`type`字段），支持：
- ✅ 类型筛选：只显示特定类型的文件夹
- ✅ 跳转功能：快速跳转到指定序号的文件夹
- ✅ 文件夹级同步：修改类型时，整个文件夹下所有图片同步更新
- ✅ 自动保存：每次修改后自动保存JSON

## 新增功能

### 1. 类型筛选 (`--filter_type`)

只显示包含指定类型的文件夹，方便批量修正错误标签。

**示例：筛选所有 "Special Car" 类型**
```bash
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Special Car"
```

**支持的类型**:
- `Sedan` - 轿车
- `Hatchback` - 两厢车
- `SUV` - 越野车
- `MPV` - 商务车
- `Van` - 面包车
- `Truck` - 卡车
- `Special Car` - 特殊车辆（需要人工确认）

### 2. 跳转功能

在GUI界面中：
- 输入框输入序号（1-N）
- 点击 "Go" 按钮或按 Enter 键
- 快速跳转到指定文件夹

**快捷键**:
- `←` 左箭头：上一个文件夹
- `→` 右箭头：下一个文件夹
- `Enter`：跳转到输入的序号

### 3. 文件夹级同步更新

选择新的车辆类型后：
- 自动更新该文件夹下**所有图片**的 `type` 字段
- 保持 `type_confidence` 字段不变
- 立即自动保存到JSON文件

## 使用场景

### 场景1: 修正所有 "Special Car" 标签

```bash
# 筛选出所有 Special Car 类型的文件夹
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Special Car"
```

**操作流程**:
1. GUI显示第一个包含 "Special Car" 的文件夹
2. 查看2x2网格中的4张图片
3. 选择正确的车辆类型（点击单选按钮）
4. 自动保存并跳转到下一个文件夹
5. 使用跳转功能快速定位到特定序号

### 场景2: 随机抽样检查

```bash
# 随机抽取200个文件夹进行质量检查
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode sample \
  --num_samples 200
```

### 场景3: 检查所有文件夹

```bash
# 遍历所有文件夹（不筛选）
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all
```

### 场景4: 无界面批量修正（多数投票）

```bash
# 自动将每个文件夹的所有图片统一为多数类型
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --audit_only
```

## 参数说明

| 参数 | 说明 | 默认值 | 示例 |
|------|------|--------|------|
| `--input_json` | 输入JSON文件路径 | 必填 | `anns_nested.json` |
| `--image_root` | 图片根目录 | 必填 | `train_adapter_images` |
| `--mode` | 模式：`sample`或`all` | `sample` | `--mode all` |
| `--num_samples` | sample模式下的抽样数量 | 200 | `--num_samples 500` |
| `--filter_type` | 筛选特定类型 | None | `--filter_type "Special Car"` |
| `--audit_only` | 无界面模式，自动多数投票 | False | `--audit_only` |

## GUI界面说明

```
┌─────────────────────────────────────────────────────┐
│  [图片1]          [图片2]                            │
│  [图片3]          [图片4]                            │
├─────────────────────────────────────────────────────┤
│  Group 1/150 | folder=2024_01_11_15_03_39 | ...    │
├─────────────────────────────────────────────────────┤
│  ○ Sedan  ○ Hatchback  ● SUV  ○ MPV  ○ Van ...     │
├─────────────────────────────────────────────────────┤
│  [Prev] [Next]  Jump: [___] [Go]                    │
├─────────────────────────────────────────────────────┤
│  Viewed=10 | DiffViewed=2 | DiffTotal=5 | ...       │
└─────────────────────────────────────────────────────┘
```

**界面元素**:
- **2x2图片网格**: 显示当前文件夹的4张连续图片
- **信息栏**: 显示文件夹名、图片名、当前类型等
- **单选按钮**: 选择车辆类型（点击后自动保存）
- **导航按钮**: Prev/Next 切换文件夹
- **跳转输入框**: 输入序号快速跳转
- **状态栏**: 显示查看进度、修改统计、错误率等

## 工作流程建议

### 第一步：统计 Special Car 数量

```bash
python3 -c "
import json
from collections import Counter

with open('TransReID/3drealcar_dataset/processed_output/anns_nested.json', 'r') as f:
    data = json.load(f)

special_car_folders = 0
for group in data:
    types = [it.get('type', '') for it in group if isinstance(it, dict)]
    if 'Special Car' in types:
        special_car_folders += 1

print(f'包含 Special Car 的文件夹数: {special_car_folders}')
"
```

### 第二步：使用GUI修正

```bash
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Special Car"
```

### 第三步：验证修正结果

```bash
python3 -c "
import json
from collections import Counter

with open('TransReID/3drealcar_dataset/processed_output/anns_nested.json', 'r') as f:
    data = json.load(f)

all_types = []
for group in data:
    for it in group:
        if isinstance(it, dict):
            all_types.append(it.get('type', 'Unknown'))

print('类型分布:')
for t, cnt in Counter(all_types).most_common():
    print(f'  {t}: {cnt}')
"
```

## 注意事项

1. **自动保存**: 每次选择类型后自动保存，无需手动保存
2. **文件夹级更新**: 修改类型时，整个文件夹的所有图片同步更新
3. **备份建议**: 首次使用前建议备份JSON文件
4. **显示要求**: 需要图形界面环境（DISPLAY），无界面环境使用 `--audit_only`
5. **筛选逻辑**: `--filter_type` 只要文件夹中有任意一张图片匹配该类型就会显示

## 常见问题

**Q: 如何知道还有多少 Special Car 需要修正？**

A: 查看状态栏的 `Filter=Special Car` 和 `Group X/Y`，Y就是匹配的总数。

**Q: 修改后如何撤销？**

A: 使用备份的JSON文件恢复，或者重新运行预处理脚本。

**Q: 跳转功能的序号是什么？**

A: 序号是筛选后的文件夹序号（1-N），不是原始文件夹索引。

**Q: 为什么有些文件夹显示 "mixed" 类型？**

A: 说明该文件夹内不同图片有不同的类型标签，需要人工统一。

## 快捷操作

```bash
# 快速修正 Special Car（最常用）
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all --filter_type "Special Car"

# 快速修正 Hatchback
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all --filter_type "Hatchback"

# 快速修正 Truck
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all --filter_type "Truck"
```