import random
import math
import cv2
import numpy as np
import torch
from torchvision import transforms

# 1. 新增HSV增强
class HSVAug(object):
    def __init__(self, hgain=0.5, sgain=0.5, vgain=0.5):
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain

    def __call__(self, img):
        # 输入 img: torch.Tensor (C,H,W), float in [0,1]
        if isinstance(img, torch.Tensor):
            img_np = (img.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
        else:
            # 如果传入 PIL，先转换
            img_np = np.array(img).astype(np.uint8)
            if img_np.shape[2] == 4:
                img_np = img_np[:,:,:3]

        # cv2: expect RGB when using COLOR_RGB2HSV
        img_hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = cv2.split(img_hsv)
        h = (h * (1.0 + random.uniform(-self.hgain, self.hgain))) % 180.0
        s = np.clip(s * (1.0 + random.uniform(-self.sgain, self.sgain)), 0, 255)
        v = np.clip(v * (1.0 + random.uniform(-self.vgain, self.vgain)), 0, 255)
        img_hsv = cv2.merge((h, s, v)).astype(np.uint8)
        img_rgb = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
        img_t = torch.from_numpy(img_rgb.astype(np.float32) / 255.).permute(2,0,1)
        return img_t

# ------------- 修正的 RandomRotateScale（接受 torch.Tensor -> 操作后返回 tensor） -------------
class RandomRotateScale(object):
    def __init__(self, rotate_range=(-15, 15), scale_range=(0.9, 1.1), borderValue=(128,128,128)):
        self.rotate_range = rotate_range
        self.scale_range = scale_range
        self.borderValue = borderValue

    def __call__(self, img):
        # img: torch.Tensor (C,H,W) float [0,1]
        if isinstance(img, torch.Tensor):
            img_np = (img.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
        else:
            img_np = np.array(img).astype(np.uint8)

        h, w = img_np.shape[:2]
        angle = random.uniform(*self.rotate_range)
        scale = random.uniform(*self.scale_range)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
        img_out = cv2.warpAffine(img_np, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=self.borderValue)
        img_t = torch.from_numpy(img_out.astype(np.float32)/255.).permute(2,0,1)
        return img_t
    
    
# 2. 新增旋转+缩放增强（适配高清）
class RandomRotateScale(object):
    def __init__(self, rotate_range=(-15,15), scale_range=(0.8,1.2)):
        self.rotate_range = rotate_range
        self.scale_range = scale_range

    def __call__(self, img):
        img_np = img.permute(1,2,0).cpu().numpy()
        h, w = img_np.shape[:2]
        # 随机旋转
        angle = random.uniform(*self.rotate_range)
        # 随机缩放
        scale = random.uniform(*self.scale_range)
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
        img_np = cv2.warpAffine(img_np, M, (w, h), borderValue=(128,128,128))
        img = torch.from_numpy(img_np).permute(2,0,1)
        return img

# 3. 新增高斯噪声（暴力增强）
class GaussianNoise(object):
    def __init__(self, mean=0.0, std=0.02):
        self.mean = mean
        self.std = std

    def __call__(self, img):
        # img: torch.Tensor
        if not isinstance(img, torch.Tensor):
            img = transforms.ToTensor()(img)
        noise = torch.randn_like(img) * self.std + self.mean
        img = img + noise
        return torch.clamp(img, 0.0, 1.0)


# 4. 整合所有增强（替换原生预处理）
def get_train_transform(size_train, mean, std):
    """
    size_train: (H, W) or int
    mean/std: list of floats (in [0,1] scale for ToTensor)
    说明：
      - 先做 PIL-level resize & flip
      - 再 ToTensor，之后自定义 augment 都以 tensor 操作（兼容实现）
      - RandomErasing 放在 Normalize 之前（使用原始像素）
    """
    transform = transforms.Compose([
        transforms.Resize(tuple(size_train) if isinstance(size_train, (list,tuple)) else (size_train, size_train)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),                                  # -> tensor [0,1]
        transforms.RandomApply([RandomRotateScale()], p=0.3),  # 逐步试探性加入
        transforms.RandomApply([HSVAug()], p=0.4),
        transforms.RandomApply([GaussianNoise(std=0.02)], p=0.25),
        # 如果你使用的是自定义 RandomErasing 类，确保它接受 tensor in [0,1]
        RandomErasing(probability=0.5, sl=0.02, sh=0.4, r1=0.3, mean=[m for m in mean]),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transform


