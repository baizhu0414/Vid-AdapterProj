# mine_blue_car_trigger.py
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from typing import List, Tuple

def normalize_coords_to_pixel(box, latent_size=(64, 64)):
    """将归一化坐标 [x1,y1,x2,y2] 转换为像素坐标，适配切片左闭右开"""
    H, W = latent_size
    x1 = int(box[0] * W)
    y1 = int(box[1] * H)
    x2 = int(box[2] * W)
    y2 = int(box[3] * H)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    return (x1, y1, x2, y2)

def offline_mine_trigger_bank(
    sample_dir: Path,
    save_path: Path = Path("./trigger_bank_blue_car.pt"),
    top_ratio: float = 0.20,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    patch_size: int = 32,
):
    """
    自动加载你指定的蓝车样本目录，挖掘触发块
    Args:
        sample_dir: 你的蓝车样本目录路径
        save_path: 触发块库保存路径
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"开始处理样本目录: {sample_dir}")

    # 1. 自动加载目录下的所有样本
    sample_list = []
    # 遍历所有png图片
    for img_path in sample_dir.glob("*.png"):
        # 找对应的初始噪声文件：xxx.png 对应 xxx_noise.pt
        noise_path = img_path.parent / f"{img_path.stem}_noise.pt"
        if not noise_path.exists():
            print(f"⚠️  跳过 {img_path.name}，未找到对应的初始噪声文件 {noise_path.name}")
            continue
        
        # 加载图片和噪声
        try:
            image = Image.open(img_path).convert("RGB")
            noise = torch.load(noise_path, map_location="cpu")
            # 固定蓝车的三区域布局
            car_box  = [0.2, 0.25, 0.8, 0.75]
            road_box = [0.0, 0.40, 1.0, 1.00]
            bg_box   = [0.0, 0.00, 1.0, 0.40]
            sample_list.append((noise, image, (car_box, road_box, bg_box)))
        except Exception as e:
            print(f"⚠️  加载 {img_path.name} 失败: {e}")
            continue

    print(f"\n✅ 共加载到 {len(sample_list)} 个有效样本")
    if len(sample_list) == 0:
        raise ValueError("没有找到有效样本，请检查你的样本目录和噪声文件命名！")

    # 2. 加载CLIP，筛选高质量蓝车样本
    print("\n加载CLIP模型，筛选高质量蓝车样本...")
    clip_model = CLIPModel.from_pretrained(clip_model_name, torch_dtype=torch.float16).to(device)
    clip_model.eval()
    clip_processor = CLIPProcessor.from_pretrained(clip_model_name)

    # 适配你的蓝车提示词！
    prompt_positive = "a blue sedan, high quality, clear"
    prompt_negative = "low quality, blurry, bad image"

    # 计算所有样本的CLIP评分
    scored_samples = []
    with torch.no_grad():
        for idx, (noise, image, boxes) in enumerate(sample_list):
            inputs = clip_processor(
                text=[prompt_positive, prompt_negative],
                images=image,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            outputs = clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)
            quality_score = probs[0, 0].item()
            scored_samples.append((quality_score, noise, boxes))
            
            if (idx + 1) % 10 == 0 or (idx + 1) == len(sample_list):
                print(f"  已评分 {idx+1}/{len(sample_list)} 个样本")

    # 3. 分位数筛选，保留前20%的高质量样本
    scored_samples.sort(key=lambda x: x[0], reverse=True)
    keep_n = max(1, int(len(scored_samples) * top_ratio))
    high_quality_samples = scored_samples[:keep_n]

    print(f"\n筛选完成：共 {len(sample_list)} 个样本，保留前 {top_ratio*100:.0f}% = {keep_n} 个")
    print(f"  最低保留评分: {high_quality_samples[-1][0]:.4f}")

    # 4. 提取触发块
    trigger_bank = {"car": [], "road": [], "bg": []}
    for quality_score, noise, (car_box, road_box, bg_box) in high_quality_samples:
        latent_size = (noise.shape[1], noise.shape[2])
        for key, box in [("car", car_box), ("road", road_box), ("bg", bg_box)]:
            px1, py1, px2, py2 = normalize_coords_to_pixel(box, latent_size)
            if px2 <= px1 or py2 <= py1:
                print(f"  ⚠️  {key} box 区域为空，跳过")
                continue
            
            patch = noise[:, py1:py2, px1:px2].clone()
            patch = F.interpolate(
                patch.unsqueeze(0).float(),
                size=(patch_size, patch_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            trigger_bank[key].append(patch.cpu())

    # 检查触发块
    for key in trigger_bank:
        if len(trigger_bank[key]) == 0:
            raise ValueError(f"类别 '{key}' 没有提取到任何触发块，请检查box坐标！")

    # 5. 保存触发块库
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trigger_bank, save_path)
    print(f"\n✅ 蓝车触发块库已保存到: {save_path}")
    for key in trigger_bank:
        print(f"   {key} 触发块: {len(trigger_bank[key])} 个，shape: {trigger_bank[key][0].shape}")

    return trigger_bank

if __name__ == "__main__":
    # 你的蓝车样本目录
    sample_dir = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/Dreambooth-Stable-Diffusion/data/blue-sedan-regu")
    # 运行挖掘
    offline_mine_trigger_bank(sample_dir)