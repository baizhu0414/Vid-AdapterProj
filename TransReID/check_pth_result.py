import torch
import os

def cal_tensor_size(tensor):
    """计算单个Tensor的大小（MB）"""
    return tensor.numel() * tensor.element_size() / 1024 / 1024

def recursive_calc_size(obj):
    """递归遍历嵌套结构，计算所有Tensor的总大小（MB）"""
    total_size = 0.0
    if isinstance(obj, torch.Tensor):
        # 是Tensor，直接计算大小
        total_size += cal_tensor_size(obj)
    elif isinstance(obj, dict):
        # 是字典，递归遍历所有值
        for v in obj.values():
            total_size += recursive_calc_size(v)
    elif isinstance(obj, (list, tuple)):
        # 是列表/元组，遍历所有元素
        for item in obj:
            total_size += recursive_calc_size(item)
    # 非Tensor/字典/列表，直接返回0（如标量、字符串）
    return total_size

def cal_pth_size(pth_path):
    # 加weights_only=True解决FutureWarning，map_location指定cpu避免占显存
    ckpt = torch.load(pth_path, map_location='cpu', weights_only=True)
    total_pth_size = 0.0
    # 遍历PTH里的所有键（如obj_encoder、image_proj、optimizer等）
    for key, value in ckpt.items():
        key_size = recursive_calc_size(value)
        total_pth_size += key_size
        print(f"{key:20s}: {key_size:>6.2f} MB")
    # 打印总大小（和文件实际大小略有偏差，因文件有压缩/元信息）
    file_real_size = os.path.getsize(pth_path) / 1024 / 1024
    print(f"{'统计总大小':20s}: {total_pth_size:>6.2f} MB")
    print(f"{'文件实际大小':20s}: {file_real_size:>6.2f} MB")

# 替换为你的PTH路径
cal_pth_size("./saved_vehicle_model/vehicle_model_epoch_50.pth")