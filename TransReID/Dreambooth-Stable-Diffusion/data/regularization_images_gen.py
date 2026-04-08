import os
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from PIL import Image
import argparse
from datetime import datetime

def load_ckpt_model(model_path):
    # 手动加载.ckpt文件（关闭weights_only检查，仅信任可靠来源的文件）
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    
    # 提取模型权重（不同模型的键可能不同，根据实际情况调整）
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    
    # 加载pipeline并注入权重
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",  # 基础模型配置
        state_dict=state_dict,
        torch_dtype=torch.float16
    )
    
    return pipe

def generate_batch_images(
    prompt,
    model_path,
    output_dir,
    num_images=5,
    batch_size=5,
    num_inference_steps=50,
    guidance_scale=7.5,
    height=512,
    width=512,
    seed=None
):
    """批量生成图片"""
    # 设置随机种子（可选）
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    # 加载模型
    print(f"正在加载模型: {model_path}")
    pipe = load_ckpt_model(model_path)  # 加载模型并注入权重
    
    # 配置DDIM采样器
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    
    # 配置设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    print(f"使用设备: {device}")
    
    # 低显存优化
    if device == "cuda":
        pipe.enable_attention_slicing()
        # 可选：对于非常有限的显存，可以启用xFormers加速
        # try:
        #     pipe.enable_xformers_memory_efficient_attention()
        # except:
        #     print("xFormers未安装，将使用默认注意力机制")
    
    # 批量生成图片
    print(f"开始生成 {num_images} 张图片...")
    
    # 计算需要多少批次
    total_batches = (num_images + batch_size - 1) // batch_size
    current_image_index = 0

    for batch in range(total_batches):
        # 计算当前批次需要生成的图片数量（最后一批可能少于batch_size）
        current_batch_size = min(batch_size, num_images - current_image_index)
        
        # 生成当前批次的图片
        generated_images = pipe(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            num_images_per_prompt=current_batch_size
        ).images
        
        # 保存当前批次的图片，保持整体顺序
        for image in generated_images:
            current_image_index += 1
            image_path = os.path.join(output_dir, f"image_{current_image_index:04d}.png")
            image.save(image_path)
    
    print(f"所有图片生成完成，保存至: {output_dir}")
    return generated_images

"""
python data/regularization_images_gen.py \
  --prompt "military vehicle, tracked amphibious assault vehicle, soldiers onboard, rugged design, driving on road" \
  --model_path "models/sd15/v1-5-pruned-emaonly.ckpt" \
  --num_images 5 \
  --steps 50 \
  --guidance 7.5

生成普通图片(先验)：
python data/regularization_images_gen.py \
  --prompt "a missile truck" \
  --model_path "models/sd15/v1-5-pruned-emaonly.ckpt" \
  --num_images 250 \
  --steps 50 \
  --guidance 7.5
"""

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="使用Stable Diffusion批量生成图片")
    parser.add_argument("--prompt", type=str, required=True, help="生成图片的文本描述")
    parser.add_argument("--model_path", type=str, default="../models/sd15/v1-5-pruned-emaonly.ckpt", help="SD模型(.ckpt)的路径")
    parser.add_argument("--num_images", type=int, default=5, help="生成图片的数量")
    parser.add_argument("--output_dir", type=str, default="./blue-sedan-regu", help="图片保存的基础目录")
    parser.add_argument("--steps", type=int, default=50, help="推理步数")
    parser.add_argument("--guidance", type=float, default=7.5, help="引导尺度")
    parser.add_argument("--height", type=int, default=512, help="图片高度")
    parser.add_argument("--width", type=int, default=512, help="图片宽度")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 生成图片
    generate_batch_images(
        prompt=args.prompt,
        model_path=args.model_path,
        output_dir=args.output_dir,
        num_images=args.num_images,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height,
        width=args.width,
        seed=args.seed
    )
    