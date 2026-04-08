# ====================== 运行命令 =======================
# env: flux_env
# 基础运行：
#   python pred_with_ip_adapter.py
#
# 可调参数说明（在下方配置区修改）：
# 1. IP-Adapter 图像影响强度：
#    - IP_ADAPTER_SCALE_LIST: [0.3-1.0]，控制参考图对生成结果的影响
#    推荐：[0.5, 0.7, 0.9] 测试不同强度
#    - 0.3-0.5: 弱约束，更自由的场景变化
#    - 0.6-0.8: 中等约束，保留主体特征同时改变场景
#    - 0.9-1.0: 强约束，严格保留参考图特征
#
# 2. 提示词引导强度：
#    - GUIDANCE_SCALE: 7.0-15.0，越高越严格遵循文本提示
#    推荐：9.0(自然) | 11.0(标准) | 13.0(强约束)
#
# 3. 生成步数：
#    - NUM_INFERENCE_STEPS: 30-100，越多质量越高但越慢
#    推荐：40(快速) | 60(标准) | 80(高质量)
#
# 4. 随机种子：
#    - SEED: 固定种子保证可复现，设为None则每次随机
#
# 核心原理：
# - 仅使用 IP-Adapter 的图像提示能力
# - 通过文本提示改变场景（晴天→雨天）
# - 通过 ip_adapter_scale 控制参考图影响程度
# ======================================================

import torch
import os
from tqdm import tqdm
from diffusers import StableDiffusionPipeline
from diffusers.utils import load_image
from PIL import Image

# ====================== 核心配置 =======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1. 模型配置
SD15_MODEL = "runwayml/stable-diffusion-v1-5"
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_SUBFOLDER = "models"
IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"  # 标准版IP-Adapter

# 2. 路径配置
# INPUT_IMAGE_PATH = "./3drealcar_dataset/train_adapter_images/2024_01_23_11_40_13/frame_00099.jpg"
# INPUT_IMAGE_PATH = "./3drealcar_dataset/train_adapter_images/2024_07_18_11_51_25/frame_00235.jpg"
INPUT_IMAGE_PATH = "./3drealcar_dataset/train_adapter_images/2024_07_18_11_18_39/frame_00257.jpg"
OUTPUT_DIR = "./tools/docs/imgs/ip-adapter"

# 3. 生成参数（雨天场景）
PROMPT = (
    "a red hetchback running in a rainy day"
)
NEGATIVE_PROMPT = (
    ""
)
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 11.0
SEED = None  # 设为None则随机生成
IP_ADAPTER_SCALE_LIST = [0.5, 0.7, 0.9]  # 测试不同IP-Adapter强度

# 4. 图像尺寸
TARGET_SIZE = (512, 512)
# ======================================================


def resize_image_keep_ratio(image, target_size=(512, 512)):
    """保持比例resize，避免拉伸"""
    image.thumbnail(target_size, Image.Resampling.LANCZOS)
    new_image = Image.new("RGB", target_size, (0, 0, 0))
    offset = ((target_size[0] - image.width) // 2, (target_size[1] - image.height) // 2)
    new_image.paste(image, offset)
    return new_image


def verify_image_save(image: Image.Image, save_path: str) -> bool:
    """校验图片是否成功保存"""
    try:
        image.save(save_path)
        if os.path.exists(save_path) and os.path.getsize(save_path) > 1024:
            print(f"✅ 图片已保存：{save_path}")
            return True
        else:
            print(f"❌ 图片保存失败（文件为空）：{save_path}")
            return False
    except Exception as e:
        print(f"❌ 保存图片出错：{save_path} | {str(e)}")
        return False


def main():
    # 初始化目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 设置随机种子
    if SEED is not None:
        torch.manual_seed(SEED)
        if DEVICE == "cuda":
            torch.cuda.manual_seed(SEED)

    try:
        # 1. 加载SD1.5文生图管线
        print("📥 加载SD1.5文生图管线...")
        pipe = StableDiffusionPipeline.from_pretrained(
            SD15_MODEL,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False
        ).to(DEVICE)

        # 启用xformers显存优化
        if DEVICE == "cuda":
            try:
                pipe.enable_xformers_memory_efficient_attention()
                print("✅ 已启用xformers显存优化")
            except ImportError:
                print("⚠️ 未安装xformers，建议安装：pip install xformers")

        # 2. 加载IP-Adapter
        print(f"\n📥 加载IP-Adapter（{IP_ADAPTER_WEIGHT}）...")
        pipe.load_ip_adapter(
            IP_ADAPTER_REPO,
            subfolder=IP_ADAPTER_SUBFOLDER,
            weight_name=IP_ADAPTER_WEIGHT
        )
        print("✅ IP-Adapter加载完成！")

        # 3. 加载参考图
        if not os.path.exists(INPUT_IMAGE_PATH):
            raise FileNotFoundError(f"\n❌ 输入图片不存在：{INPUT_IMAGE_PATH}")

        reference_image = load_image(INPUT_IMAGE_PATH)
        reference_image = resize_image_keep_ratio(reference_image, TARGET_SIZE)
        print(f"\n✅ 参考图加载完成，尺寸：{reference_image.size}")

        # 保存参考图到输出目录
        ref_save_path = os.path.join(OUTPUT_DIR, "reference_image.png")
        verify_image_save(reference_image, ref_save_path)

        # 4. 使用IP-Adapter生成雨天场景
        results = []
        total_tests = len(IP_ADAPTER_SCALE_LIST)
        print(f"\n🎨 开始生成雨天场景（仅使用IP-Adapter）...")

        with tqdm(total=total_tests, desc="生成雨中车辆图片") as pbar:
            for scale in IP_ADAPTER_SCALE_LIST:
                # 设置IP-Adapter强度
                pipe.set_ip_adapter_scale(scale)

                # 生成图片
                generator = torch.Generator(DEVICE).manual_seed(SEED) if SEED is not None else None
                result = pipe(
                    prompt=PROMPT,
                    negative_prompt=NEGATIVE_PROMPT,
                    ip_adapter_image=reference_image,    # 参考图作为图像提示
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    num_images_per_prompt=1,
                    generator=generator
                ).images[0]

                # 保存生成图片
                save_name = f"rainy_hetchback_ip_adapter_scale_{scale}.png"
                save_path = os.path.join(OUTPUT_DIR, save_name)
                if verify_image_save(result, save_path):
                    results.append({
                        "scale": scale,
                        "save_path": save_path
                    })

                pbar.update(1)
                pbar.set_postfix({"IP-Adapter强度": scale})

        # 输出最终结果
        print(f"\n🎉 生成完成！共生成 {len(results)} 张雨中车辆图片（仅IP-Adapter）")
        print(f"📁 保存目录：{OUTPUT_DIR}")
        print(f"📷 参考图：{ref_save_path}")
        for res in results:
            print(f" - IP-Adapter强度{res['scale']}：{res['save_path']}")

    except Exception as e:
        print(f"\n❌ 运行失败：{str(e)}")
        print("\n💡 解决方案：")
        print("1. 检查模型是否已下载（首次运行会自动下载）")
        print("2. 如需HF Token：from huggingface_hub import login; login(token='YOUR_TOKEN')")
        print("3. 检查CUDA是否可用：torch.cuda.is_available()")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
