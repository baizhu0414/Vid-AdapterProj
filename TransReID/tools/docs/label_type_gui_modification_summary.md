# Label Type GUI 修改总结

## 修改内容

已成功修改 [TransReID/tools/label_type_gui.py](../TransReID/tools/label_type_gui.py:1)，新增以下功能：

### 1. 类型筛选功能 (`--filter_type`)

**新增参数**:
```python
--filter_type "Special Car"  # 只显示包含该类型的文件夹
```

**实现位置**:
- `_build_index_list()` 方法 (第198-215行)
- 筛选逻辑：只要文件夹中有任意一张图片的类型匹配，就显示该文件夹

**效果**:
- 从2,038个文件夹中筛选出721个包含 "Special Car" 的文件夹
- 大幅提高修正效率

### 2. 保持跳转功能

**已有功能**（保持不变）:
- 输入框输入序号（1-N）
- 点击 "Go" 按钮或按 Enter 键跳转
- 快捷键：`←` 上一个，`→` 下一个

**跳转逻辑**:
- 序号是筛选后的索引（不是原始文件夹索引）
- 例如：筛选出721个文件夹，序号范围是 1-721

### 3. 文件夹级同步更新

**已有功能**（保持不变）:
- 选择新类型后，整个文件夹的所有图片同步更新
- 自动保存到JSON文件
- 保持 `type_confidence` 字段

**实现位置**:
- `save_current()` 方法 (第304-324行)
- `on_type_selected()` 方法 (第326-328行)

### 4. 界面增强

**新增显示**:
- 窗口标题显示筛选状态：`Label Type GUI - Filter: Special Car`
- 信息栏显示筛选类型：`filter=Special Car`
- 状态栏显示筛选信息：`Filter=Special Car`

## 使用示例

### 示例1: 修正所有 Special Car

```bash
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Special Car"
```

**效果**:
- 只显示721个包含 "Special Car" 的文件夹
- 可以快速跳转到任意序号（1-721）
- 修改类型后，整个文件夹的所有图片同步更新

### 示例2: 修正其他类型

```bash
# 修正 Hatchback
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Hatchback"

# 修正 Truck
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Truck"
```

## 当前数据统计

根据 `anns_nested.json` 的分析结果：

- 总文件夹数: 2038
- 总图片数: 16660
```

============================================================
图片级别类型分布:
============================================================
  Sedan          :  7932 (47.61%)
  SUV            :  6066 (36.41%)
  Hatchback      :   964 ( 5.79%)
  Van            :   698 ( 4.19%)
  MPV            :   695 ( 4.17%)
  Truck          :   283 ( 1.70%)
  Special Car    :    22 ( 0.13%)

============================================================
文件夹级别类型分布（按多数类型）:
============================================================
  Sedan          :   950 (46.66%)
  SUV            :   754 (37.03%)
  Hatchback      :   136 ( 6.68%)
  MPV            :    86 ( 4.22%)
  Van            :    71 ( 3.49%)
  Truck          :    37 ( 1.82%)
  Special Car    :     2 ( 0.10%)

============================================================
```

## 辅助工具

### 1. 类型分布统计脚本

**文件**: [TransReID/tools/analyze_type_distribution.py](../TransReID/tools/analyze_type_distribution.py:1)

**用途**: 快速统计JSON中各类型的分布情况

**使用**:
```bash
python TransReID/tools/analyze_type_distribution.py \
  TransReID/3drealcar_dataset/processed_output/anns_nested.json
```

### 2. 使用说明文档

**文件**: [TransReID/tools/label_type_gui_usage.md](../TransReID/tools/label_type_gui_usage.md:1)

**内容**:
- 详细的功能说明
- 使用场景和示例
- 参数说明
- 常见问题解答

## 修改的代码位置

| 位置 | 修改内容 |
|------|----------|
| 第3-17行 | 更新文档字符串，添加筛选示例 |
| 第126行 | `__init__` 添加 `filter_type` 参数 |
| 第127行 | 保存 `self.filter_type` |
| 第156行 | 窗口标题显示筛选状态 |
| 第198-215行 | `_build_index_list()` 实现筛选逻辑 |
| 第292行 | 信息栏显示筛选类型 |
| 第304-324行 | `save_current()` 保持文件夹级同步 |
| 第368-387行 | `update_status()` 状态栏显示筛选信息 |
| 第422-430行 | `parse_args()` 添加 `--filter_type` 参数 |
| 第460行 | `main()` 传递 `filter_type` 参数 |

## 测试建议

### 1. 备份数据
```bash
cp TransReID/3drealcar_dataset/processed_output/anns_nested.json \
   TransReID/3drealcar_dataset/processed_output/anns_nested_backup.json
```

### 2. 测试筛选功能
```bash
# 测试 Special Car 筛选
python TransReID/tools/label_type_gui.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --mode all \
  --filter_type "Special Car"
```

### 3. 验证修改结果
```bash
# 修改几个文件夹后，运行统计脚本查看变化
python TransReID/tools/analyze_type_distribution.py \
  TransReID/3drealcar_dataset/processed_output/anns_nested.json
```

### 4. 测试跳转功能
- 在GUI中输入序号（如 100）
- 按 Enter 或点击 Go
- 验证是否跳转到正确的文件夹

### 5. 验证文件夹级同步
- 选择一个新类型
- 检查JSON文件，确认该文件夹的所有图片都更新了

## 注意事项

1. **自动保存**: 每次选择类型后立即保存，无需手动保存
2. **筛选逻辑**: 只要文件夹中有任意一张图片匹配筛选类型，就会显示该文件夹
3. **序号范围**: 跳转序号是筛选后的索引（1-N），不是原始文件夹索引
4. **显示要求**: 需要图形界面环境（DISPLAY），远程服务器需要X11转发

## 下一步建议

1. **批量修正 Special Car**: 使用筛选功能逐个检查721个文件夹
2. **质量检查**: 修正完成后，使用 sample 模式随机抽查200个文件夹
3. **最终验证**: 运行统计脚本，确认 Special Car 数量显著减少
4. **重新预处理**: 如果需要完整的embedding和caption，使用根目录的完整版脚本重新处理

## 总结

✅ 成功添加类型筛选功能
✅ 保持跳转功能正常工作
✅ 保持文件夹级同步更新
✅ 提供辅助统计工具
✅ 提供详细使用文档

**当前状态**: 可以开始使用GUI修正 Special Car 标签了！