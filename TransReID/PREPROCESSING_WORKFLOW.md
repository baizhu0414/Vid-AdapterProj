# 数据预处理工作流程

## 概述

数据预处理脚本已优化，支持：
1. **Embedding 分离存储**：`id_embedding` 和 `box_embedding` 独立保存，减少主 JSON 文件体积
2. **增量式保存**：每处理完一个文件夹立即保存，避免大文件暂存
3. **智能断点续传**：自动检测完整性，只处理缺失或不完整的数据
4. **字段复用**：支持跳过已有的 box、type 等字段，只更新缺失字段

## 文件结构

```
processed_output/
├── anns_nested.json              # 主文件（不含embedding，体积小）
├── id_emb/                        # ID embedding 独立存储
│   ├── 2024_01_18_15_57_51_id_embedding.json
│   └── ...
├── box_emb/                       # Box embedding 独立存储
│   ├── 2024_01_18_15_57_51_box_embedding.json
│   └── ...
├── failed_cases.log               # 失败日志（文本格式）
├── failed_cases.jsonl             # 失败日志（JSON Lines格式）
└── completeness_report.json       # 完整性检查报告
```

## 工作流程

### 1. 首次运行（全新处理）

```bash
python TransReID/preprocess_images_id_box_mask.py \
  --use_dino_fallback \
  --dino_offline
```

### 2. 迁移已有数据（如果有旧格式的 anns_nested.json）

```bash
# 将已有的 embedding 提取到独立文件
python TransReID/tools/migrate_embeddings.py
```

这会：
- 从 `anns_nested.json` 提取所有 `id_embedding` 和 `box_embedding`
- 保存到 `id_emb/` 和 `box_emb/` 目录
- 生成清理后的 `anns_nested.json`（不含 embedding）
- 备份原文件为 `anns_nested.json.backup`

### 3. 检查完整性

```bash
# 快速检查
python TransReID/tools/check_completeness.py

# 详细检查（显示每个缺失/不完整的图片）
python TransReID/tools/check_completeness.py --verbose
```

输出示例：
```
[INFO] Found 500 folders in JSON
[INFO] Found 500 folders in filesystem
[OK] Folder 2024_01_18_15_57_51: 36 images complete
[INCOMPLETE] Folder 2024_01_18_16_02_33: 36 images, missing=5, incomplete=3
...

================================================================================
SUMMARY
================================================================================
Total folders: 500
  Complete: 450 (90.0%)
  Incomplete: 50 (10.0%)

Total images: 18000
  Complete: 16200 (90.0%)
  Missing: 900 (5.0%)
  Incomplete: 900 (5.0%)

[ACTION] To continue processing incomplete folders, run:
python TransReID/preprocess_images_id_box_mask.py --resume --skip_existing_box --skip_existing_type
```

### 4. 断点续传（推荐命令）

```bash
# 只处理缺失/不完整的数据，复用已有的 box 和 type
python TransReID/preprocess_images_id_box_mask.py \
  --resume \
  --skip_existing_box \
  --skip_existing_type
```

**工作原理：**
- `--resume`：从现有 JSON 继续
- `--skip_existing_box`：复用已有的 box，不重新检测
- `--skip_existing_type`：复用已有的 type，不重新识别
- 自动检测每个图片的完整性
- 只处理缺失字段（如 color、caption、id_embedding）

### 5. 强制重新处理所有数据

```bash
# 重新处理所有图片（覆盖已有数据）
python TransReID/preprocess_images_id_box_mask.py \
  --resume \
  --reprocess_existing \
  --use_dino_fallback \
  --dino_offline
```

### 6. 部分处理（测试用）

```bash
# 只处理前 10 个文件夹
python TransReID/preprocess_images_id_box_mask.py \
  --max_folders 10 \
  --use_dino_fallback \
  --dino_offline

# 只处理前 100 张图片
python TransReID/preprocess_images_id_box_mask.py \
  --max_images 100 \
  --use_dino_fallback \
  --dino_offline
```

## 常用参数说明

### 基础参数
- `--resume`：从现有 JSON 继续处理
- `--reprocess_existing`：重新处理已有图片（覆盖）
- `--max_folders N`：最多处理 N 个文件夹
- `--max_images N`：最多处理 N 张图片

### 跳过已有字段（加速处理）
- `--skip_existing_box`：复用已有 box
- `--skip_existing_type`：复用已有 type
- `--skip_existing_color`：复用已有 color
- `--skip_existing_id_embedding`：复用已有 id_embedding
- `--skip_existing_caption`：复用已有 caption
- `--skip_all_existing`：复用所有已有字段（快捷方式）

### 禁用功能（加速测试）
- `--disable_reid`：禁用 ReID（id_embedding 为零向量）
- `--disable_blip`：禁用 BLIP（caption 简化）
- `--disable_llava`：禁用 LLaVA（color 默认为 gray）
- `--disable_type_recognition`：禁用车型识别（type 为 Special Car）

### 调试参数
- `--debug_detection`：打印详细的检测日志

## 智能断点续传逻辑

脚本会自动判断每张图片是否需要处理：

1. **完整图片**：跳过
   - 所有必需字段存在：`image_path`, `box`, `type`, `color`, `type_one_hot`, `caption`
   - embedding 文件中存在对应的 `id_embedding` 和 `box_embedding`

2. **不完整图片**：处理
   - 缺失任何必需字段
   - embedding 文件中缺失 embedding

3. **新图片**：处理
   - 不在 `anns_nested.json` 中

4. **强制重新处理**：使用 `--reprocess_existing`
   - 无论完整性如何，都重新处理

## 工具脚本

### migrate_embeddings.py
从旧格式迁移到新格式（embedding 分离）

```bash
python TransReID/tools/migrate_embeddings.py
```

### check_completeness.py
检查数据完整性

```bash
python TransReID/tools/check_completeness.py [--verbose]
```

### rebuild_full_json.py
重建包含 embedding 的完整 JSON（用于验证或其他用途）

```bash
python TransReID/tools/rebuild_full_json.py --output anns_nested_full.json
```

## 常见场景

### 场景 1：中断后继续
```bash
# 检查完整性
python TransReID/tools/check_completeness.py

# 继续处理（复用 box 和 type）
python TransReID/preprocess_images_id_box_mask.py \
  --resume \
  --skip_existing_box \
  --skip_existing_type
```

### 场景 2：只更新 color 和 caption
```bash
python TransReID/preprocess_images_id_box_mask.py \
  --resume \
  --reprocess_existing \
  --skip_existing_box \
  --skip_existing_type \
  --skip_existing_id_embedding
```

### 场景 3：只提取 ID embedding
```bash
python TransReID/preprocess_images_id_box_mask.py \
  --resume \
  --reprocess_existing \
  --skip_all_existing \
  --disable_blip \
  --disable_llava
```

### 场景 4：快速测试（禁用耗时功能）
```bash
python TransReID/preprocess_images_id_box_mask.py \
  --max_folders 5 \
  --disable_reid \
  --disable_blip \
  --disable_llava \
  --disable_type_recognition
```

## 性能优化

1. **增量保存**：每个文件夹处理完立即保存，避免大文件暂存
2. **Embedding 分离**：主 JSON 文件体积减少约 90%
3. **智能跳过**：完整的文件夹直接跳过，不重复处理
4. **字段复用**：使用 `--skip_existing_*` 参数避免重复计算

## 故障排查

### 问题：处理中断
**解决：**
```bash
# 检查完整性
python TransReID/tools/check_completeness.py

# 继续处理
python TransReID/preprocess_images_id_box_mask.py --resume --skip_existing_box --skip_existing_type
```

### 问题：embedding 文件缺失
**解决：**
```bash
# 重新提取 embedding（复用其他字段）
python TransReID/preprocess_images_id_box_mask.py \
  --resume \
  --reprocess_existing \
  --skip_existing_box \
  --skip_existing_type \
  --skip_existing_color \
  --skip_existing_caption
```

### 问题：需要重建完整 JSON
**解决：**
```bash
python TransReID/tools/rebuild_full_json.py --output anns_nested_full.json
```

## 注意事项

1. **迁移前备份**：运行 `migrate_embeddings.py` 会自动备份原文件
2. **磁盘空间**：embedding 文件会占用额外空间（约为原 JSON 的 50%）
3. **并发安全**：不要同时运行多个预处理脚本实例
4. **完整性检查**：处理完成后务必运行 `check_completeness.py` 验证