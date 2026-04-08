import torch
import os
from diffusers import FluxPipeline
from diffusers.utils import load_image

# ====================== 全局配置（适配24GB显存）======================
# 显存优化（24GB足够，关闭不必要的offload）
torch.cuda.empty_cache()
torch.backends.cuda.matmul.allow_tf32 = True
TORCH_DTYPE = torch.float16  # 比float32快，画质足够；要极致画质改float32
IMAGE_SIZE = (1024, 1024)    # 24GB显存支持1024分辨率，画质翻倍
INFERENCE_STEPS = 50         # 推理步数拉满，细节更丰富
GUIDANCE_SCALE = 1.0         # FLUX官方固定值

# ====================== 批量处理配置（可自定义）======================
# env: flux_env
# 格式：[(输入图片路径, 提示词), ...]，一一对应
BATCH_TASKS = [
    (
        "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images/2024_01_23_11_40_13/frame_00277.jpg",
        # "the blue Sedan stop in the airport,with airplane in the background"
        "the blue Sedan is running in a rainy day"
    ),
    (
        "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images/2024_07_18_11_18_39/frame_00101.jpg",
        "the red hetchback is running in a rainy day"
    ),
    (
        "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images/2024_07_18_11_51_25/frame_00342.jpg",
        "the silver truck is running in a rainy day"
    ),
    (
        "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images/2024_08_17_16_14_45/frame_00278.jpg",
        "the silver Van is running in a rainy day"
    ),
    (
        "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images/2024_08_17_10_08_37/frame_00387.jpg",
        "the red SUV is running in a rainy day"
    ),
    (
        "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images/2024_08_22_10_32_46/frame_00205.jpg",
        "the white SUV is running in a rainy day"
    ),
    # 可添加更多批量任务，示例：
    # (
    #     "你的第二张图片路径.jpg",
    #     "A sedan driving on a snowy mountain road, soft light, high detail, 8k"
    # ),
]
BATCH_OUTPUT_DIR = "tools/docs/"  # 批量生成图片的保存目录

# ====================== 工具函数 ======================
def ensure_dir(dir_path):
    """确保保存目录存在，不存在则创建"""
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        print(f"创建保存目录：{dir_path}")

def generate_image(pipe, input_image_path, prompt, output_path):
    """
    通用生成函数（复用模型pipe）
    :param pipe: 已加载的FLUX2 Klein Pipeline
    :param input_image_path: 输入图片路径
    :param prompt: 生成提示词
    :param output_path: 输出图片路径
    :return: 是否生成成功
    """
    try:
        # 检查输入图片是否存在
        if not os.path.exists(input_image_path):
            print(f"❌ 错误：输入图片不存在 → {input_image_path}")
            return False
        
        # 加载并预处理图片
        input_image = load_image(input_image_path).convert("RGB")
        input_image = input_image.resize(IMAGE_SIZE)
        
        # 生成图片
        print(f"\n🚀 开始生成：{input_image_path} → {output_path}")
        image = pipe(
            prompt=prompt,
            image=input_image,
            num_inference_steps=INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
        ).images[0]
        
        # 保存图片
        ensure_dir(os.path.dirname(output_path))
        image.save(output_path)
        print(f"✅ 生成完成：{output_path}")
        return True
    
    except Exception as e:
        print(f"❌ 生成失败：{str(e)}")
        return False

# ====================== 主流程 ======================
if __name__ == "__main__":
    # 1. 加载模型（仅加载一次，批量+交互式复用）
    print("📥 正在加载FLUX.2-klein-4B模型（仅加载一次，请稍候）...")
    try:
        pipe = pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.2-klein-4B",
            torch_dtype=TORCH_DTYPE,
            device_map="cuda",          # 24GB显存全量加载到GPU
            low_cpu_mem_usage=True,    # 关闭CPU内存优化，提升速度
        )
        # 24GB显存无需offload到CPU，注释掉这行
        # pipe.enable_model_cpu_offload()
        print("✅ 模型加载完成！")
    except Exception as e:
        print(f"❌ 模型加载失败：{str(e)}")
        exit(1)
    
    # 2. 批量处理任务
    if BATCH_TASKS:
        print(f"\n📦 开始批量处理（共{len(BATCH_TASKS)}个任务）...")
        for idx, (input_path, prompt) in enumerate(BATCH_TASKS):
            # 批量生成的输出文件名：output_flux_batch_0.jpg、output_flux_batch_1.jpg...
            output_path = os.path.join(BATCH_OUTPUT_DIR, f"output_flux_batch_rain_2_{idx}.jpg")
            generate_image(pipe, input_path, prompt, output_path)
        print(f"\n✅ 批量处理完成！所有图片已保存至：{BATCH_OUTPUT_DIR}")
    
    # 3. 进入交互式命令行
    print("\n=====================================")
    print("🎮 进入交互式生成模式（输入q/quit退出）")
    print("=====================================")
    while True:
        # 接收用户输入
        input_path = input("\n请输入图片路径（绝对路径/相对路径）：").strip()
        # 退出指令
        if input_path.lower() in ["q", "quit", "exit"]:
            print("👋 退出交互式模式，脚本结束！")
            break
        # 提示词输入
        prompt = input("请输入生成提示词：").strip()
        if not prompt:
            print("⚠️ 提示词不能为空，请重新输入！")
            continue
        # 输出路径（默认保存在当前目录，也可让用户自定义）
        output_path = input("请输入输出图片路径（回车默认：output_flux_interactive.jpg）：").strip()
        if not output_path:
            output_path = "output_flux_interactive.jpg"
        
        # 调用生成函数
        generate_image(pipe, input_path, prompt, output_path)