import os
import shutil
import random

def split_my_dataset(source_dir, output_dir, train_id_ratio=0.85):
    """
    严格遵循 ReID 标准的数据集划分脚本
    :param source_dir: 原始图片文件夹，结构为 source_dir/{car_id}/xxx.jpg
    :param output_dir: 划分后存放路径
    :param train_id_ratio: 训练集车辆 ID 的比例
    """
    train_dir = os.path.join(output_dir, "train")
    query_dir = os.path.join(output_dir, "query")
    gallery_dir = os.path.join(output_dir, "gallery")
    
    for d in [train_dir, query_dir, gallery_dir]:
        os.makedirs(d, exist_ok=True)

    # 1. 获取所有车辆 ID
    all_car_ids = [f for f in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, f))]
    random.seed(42)
    random.shuffle(all_car_ids)
    
    # 2. 【核心】按 ID 划分训练集和测试集（完全不重叠）
    split_idx = int(len(all_car_ids) * train_id_ratio)
    train_ids = all_car_ids[:split_idx]
    test_ids = all_car_ids[split_idx:]
    
    print(f"总车辆 ID 数: {len(all_car_ids)}")
    print(f"训练集 ID 数: {len(train_ids)}, 测试集 ID 数: {len(test_ids)}")

    # 3. 复制训练集
    for car_id in train_ids:
        src = os.path.join(source_dir, car_id)
        dst = os.path.join(train_dir, car_id)
        shutil.copytree(src, dst)

    # 4. 复制测试集（Query + Gallery）
    skipped = 0
    for car_id in test_ids:
        src = os.path.join(source_dir, car_id)
        imgs = [f for f in os.listdir(src) if f.endswith(('.jpg', '.png', '.jpeg'))]
        if len(imgs) < 2:
            skipped += 1
            continue
        
        random.shuffle(imgs)
        # 第 1 张做 Query，剩下的做 Gallery
        q_img, g_imgs = imgs[0], imgs[1:]
        
        # 复制 Query
        q_dst = os.path.join(query_dir, car_id)
        os.makedirs(q_dst, exist_ok=True)
        shutil.copy(os.path.join(src, q_img), os.path.join(q_dst, q_img))
        
        # 复制 Gallery
        g_dst = os.path.join(gallery_dir, car_id)
        os.makedirs(g_dst, exist_ok=True)
        for g_img in g_imgs:
            shutil.copy(os.path.join(src, g_img), os.path.join(g_dst, g_img))
    
    print(f"测试集处理完成，跳过 {skipped} 个图片过少的 ID")

# 修改路径后运行
if __name__ == "__main__":
    MY_SOURCE = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images"
    MY_OUTPUT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/split"
    split_my_dataset(MY_SOURCE, MY_OUTPUT, train_id_ratio=0.85)