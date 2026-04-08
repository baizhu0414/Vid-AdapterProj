# TransReID Box微调训练总结

## ✅ 配置验证结果

### 1. Box标注文件

**正确使用：** `box_annotations_split.json`

```
路径: TransReID/3drealcar_dataset/processed_output/box_annotations_split.json
格式: 扁平dict {"folder/image.jpg": {box, type, split, car_id}}
总数: 16,660 张图片
```

**数据分布：**
- Train: 14,164 张 (1,730 个车辆ID)
- Query: 306 张 (306 个车辆ID)
- Gallery: 2,190 张 (306 个车辆ID)
- **Box覆盖率: 100%** ✅

**为什么不用 `anns_nested.json`？**
- ❌ 缺少文件夹信息（只有 `frame_00000.jpg`，缺少 `2024_01_11_15_03_39/`）
- ❌ 没有 split 信息（train/query/gallery 混在一起）
- ❌ 路径格式与 split 目录结构不匹配

### 2. 模型结构一致性

**第一轮训练 vs Box微调：**

| 配置项 | 第一轮训练 | Box微调 | 状态 |
|--------|-----------|---------|------|
| SIE_CAMERA | False | False | ✅ 一致 |
| SIE_VIEW | False | False | ✅ 一致 |
| RE_ARRANGE | True | True | ✅ 一致 |
| JPM | True | True | ✅ 一致 |
| STRIDE_SIZE | [12, 12] | [12, 12] | ✅ 一致 |
| TRANSFORMER_TYPE | vit_base_patch16_224_TransReID | vit_base_patch16_224_TransReID | ✅ 一致 |

**结论：** 模型结构完全一致，可以安全微调！

### 3. 与官方配置的差异

**官方配置 vs 你的配置：**

| 配置项 | 官方 | 你的 | 影响 |
|--------|------|------|------|
| SIE_CAMERA | True | False | 模型结构不同（缺少相机嵌入） |
| SIE_VIEW | True | False | 模型结构不同（缺少视角嵌入） |
| OPTIMIZER | SGD | AdamW | 优化器不同 |
| BASE_LR | 0.01 | 1e-5 | 学习率不同（微调策略） |
| IMS_PER_BATCH | 64 | 16 | Batch size不同 |

**为什么不同？**
- 你的数据集没有相机信息（单相机场景）
- 使用微调策略（更小的学习率，更少的epoch）

**是否有问题？**
- ❌ 跳过部分官方权重的层次，比如相机相关。
- ✅ 但你的两个训练阶段配置一致，可以正常微调
- ✅ 适合你的数据集特点

## 🚀 训练命令

### 方式1：前台运行（推荐用于测试）

```bash
cd /media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID

python train.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  MODEL.DEVICE_ID "('0')"
```

### 方式2：后台运行（推荐用于长时间训练）

```bash
cd /media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID

nohup python train.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  MODEL.DEVICE_ID "('0')" \
  > train_box_finetune.log 2>&1 &

# 查看训练日志
tail -f train_box_finetune.log

# 查看进程
ps aux | grep train.py
```

### 方式3：使用 tmux（推荐）

```bash
# 创建新会话
tmux new -s transreid_train

# 在tmux中运行训练
cd /media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID
python train.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  MODEL.DEVICE_ID "('0')"

# 分离会话（Ctrl+B, 然后按D）
# 重新连接：tmux attach -t transreid_train
```

## 📊 训练配置详情

### 模型配置
```yaml
MODEL:
  PRETRAIN_PATH: transformer_40_selected.pth  # 从第一轮训练的最佳模型开始
  SIE_CAMERA: False  # 无相机嵌入
  SIE_VIEW: False    # 无视角嵌入
  RE_ARRANGE: True   # 使用local feature（5个bottleneck，每个768维）
  JPM: True          # Jigsaw Patch Module
```

### 数据增强配置
```yaml
INPUT:
  USE_BOX_CROP: True  # 启用Box裁剪
  BOX_JSON_PATH: box_annotations_split.json
  BOX_PADDING_MODE: 'square'  # Padding成方形
  BOX_EXPAND_RATIO: 0.05      # Box扩展5%
  SIZE_TRAIN: [256, 256]
  SIZE_TEST: [256, 256]
```

### 训练策略
```yaml
SOLVER:
  OPTIMIZER_NAME: 'AdamW'
  BASE_LR: 1e-5        # 微调学习率（比第一轮训练低3倍）
  MAX_EPOCHS: 30       # 微调epoch（比第一轮训练少一半）
  IMS_PER_BATCH: 16
  WARMUP_EPOCHS: 5
  CHECKPOINT_PERIOD: 10  # 每10个epoch保存一次
  EVAL_PERIOD: 10        # 每10个epoch评估一次
```

## 📈 预期训练过程

### 训练时间估算
- 每个epoch约 726 个batch
- 每个batch 16 张图片
- 预计每个epoch: 5-10 分钟（取决于GPU）
- 总训练时间: 2.5-5 小时（30 epochs）

### 日志输出示例
```
[Stage] Building dataloaders...
[INFO] Box crop enabled: box_annotations_split.json
[INFO] Images with box annotations:
  Train: 14164/14164 (100.0%)
  Query: 306/306 (100.0%)
  Gallery: 2190/2190 (100.0%)

[Stage] Building model...
[INFO] Loading pretrained model weights from transformer_40_selected.pth

[Stage] Start training now | max_epochs=30 | batch_size=16

Epoch[1] Iteration[50/726] Loss: 2.345 Acc: 0.234 Base Lr: 2.00e-06
Epoch[1] Iteration[100/726] Loss: 2.123 Acc: 0.345 Base Lr: 4.00e-06
...
```

### Checkpoint保存
```
saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/
├── transformer_10.pth   # Epoch 10
├── transformer_20.pth   # Epoch 20
├── transformer_30.pth   # Epoch 30（最终模型）
└── train_log.txt        # 训练日志
```

## 🔍 训练监控

### 查看训练日志
```bash
# 实时查看
tail -f train_box_finetune.log

# 查看最近100行
tail -100 train_box_finetune.log

# 搜索关键信息
grep "Epoch\[" train_box_finetune.log | tail -20
grep "mAP" train_box_finetune.log
```

### 查看GPU使用情况
```bash
# 实时监控
watch -n 1 nvidia-smi

# 查看显存占用
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

### 检查训练进度
```bash
# 查看已保存的checkpoint
ls -lh saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/

# 查看最新的日志
tail -50 saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/train_log.txt
```

## ⚠️ 常见问题

### Q1: 训练时报错 "CUDA out of memory"？

**解决方案：**
```yaml
# 降低batch size
SOLVER:
  IMS_PER_BATCH: 8  # 从16降到8
```

### Q2: 训练loss不下降？

**可能原因：**
1. 学习率过大或过小
2. 预训练模型未正确加载
3. 数据增强过强

**解决方案：**
```bash
# 检查预训练模型是否加载
grep "Loading pretrained" train_box_finetune.log

# 调整学习率
python train.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  SOLVER.BASE_LR 5e-6  # 降低学习率
```

### Q3: 如何从断点恢复训练？

```bash
python train.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  MODEL.RESUME 'saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20.pth'
```

### Q4: 如何评估模型性能？

```bash
# 使用test.py评估
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT 'saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth'
```

## 📝 训练后的下一步

### 1. 评估模型
```bash
python test.py \
  --config_file configs/VeRi/vit_transreid_stride_box_finetune.yml \
  TEST.WEIGHT 'saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth'
```

### 2. 提取ID Embedding
```bash
python TransReID/preprocess_images_id_box_mask.py \
  --resume \
  --reprocess_existing \
  --skip_existing_box \
  --skip_existing_type \
  --skip_existing_color \
  --skip_existing_caption \
  --reid_model_path 'saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_30.pth'
```

### 3. 对比性能
- 第一轮训练（全图）: mAP = ?
- Box微调: mAP = ?
- 预期提升: 2-5%

## ✅ 总结

### 配置正确性
- ✅ 使用 `box_annotations_split.json`（正确的格式和路径）
- ✅ 模型结构与第一轮训练一致
- ✅ Box覆盖率 100%
- ✅ 数据加载测试通过

### 训练安全性
- ✅ 不会改变模型结构
- ✅ 只改变数据增强方式（Box裁剪）
- ✅ ID Embedding 维度保持 768
- ✅ 可以从第一轮训练的模型无缝微调

### 预期效果
- ✅ 减少背景干扰
- ✅ 提升车辆特征学习
- ✅ mAP 提升 2-5%
- ✅ 更鲁棒的ID Embedding

**现在可以安全地开始训练了！** 🚀
