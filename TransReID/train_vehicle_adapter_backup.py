"""
车辆ID-Adapter训练脚本
双损失设计：扩散损失 + 车辆ID一致性损失
MLP + Transformer 融合ID/box/type特征
对齐IP-Adapter原生实现：文本Token+图像Prompt Token拼接注入注意力

数据要求：
  - anns_nested.json：list of lists，每条记录包含：
      image_path, box, type, type_one_hot(7维), caption,
      id_embedding（外部json路径，3840维向量）,
      box_embedding（外部json路径，48维向量）

# ============================================================
# 训练命令
# ============================================================

# 基础训练（从头开始）
python TransReID/train_vehicle_adapter_new.py

# 断点续训（自动加载 saved_vehicle_model/adapter/ 下最新 checkpoint）
python TransReID/train_vehicle_adapter_new.py
# 脚本会自动检测 SAVE_DIR 下的 vehicle_model_epoch_*.pth 并恢复

# ============================================================
# 关键超参数（在脚本顶部修改）
# ============================================================

BATCH_SIZE = 4          # 批大小，显存不足时调小（建议4~16）
TOTAL_EPOCHS = 50       # 总训练轮数
SAVE_INTERVAL = 10      # 每N轮保存一次checkpoint
LEARNING_RATE = 5e-5    # 学习率，fp16不稳定时调低至1e-5
WEIGHT_DECAY = 1e-3     # AdamW权重衰减
GRAD_CLIP_NORM = 0.5    # 梯度裁剪范数上限
NUM_TOKENS = 4          # IP-Adapter图像Prompt Token数（原生默认4）
TRANSFORMER_NHEAD = 8   # ObjectFeatEncoder内Transformer头数（作用于768维投影空间）
TRANSFORMER_LAYERS = 2  # ObjectFeatEncoder内Transformer层数
ID_EMB_DIM = 3840       # 输入ID embedding维度（JPM输出，与预处理脚本一致）
ROI_BRANCH_PROB = 0.3   # 双分支训练中ROI降权图的采样概率
ROI_OUTSIDE_WEIGHT = 0.35  # ROI框外像素保留权重（越小越聚焦目标车）
ROI_FEATHER_RATIO = 0.06   # ROI边缘软过渡宽度（相对图像尺寸）

# ============================================================
# 路径配置（在脚本顶部修改）
# ============================================================

ANNS_FILE    预处理好的 anns_nested.json 路径
SAVE_DIR     模型checkpoint保存目录（默认 ./saved_vehicle_model/adapter）
SAVE_PIC_DIR 训练中间生成图保存目录（默认 ./saved_vehicle_pics）

# ============================================================
# 模型架构说明
# ============================================================

ObjectFeatEncoder:
  输入: id_emb[B,3840] + box_fourier[B,48] + type_onehot[B,7]
  各特征独立MLP投影到768维 → Transformer交互 → 输出[B,3,768]

ImageProjModel:
  输入: [B,3,768] → 平均池化 → MLP → [B,NUM_TOKENS,768]
  输出作为IP-Adapter图像Prompt Token注入UNet交叉注意力

IPAttnProcessor:
  替换UNet所有attn2（交叉注意力）层
  文本分支 + 图像分支独立计算注意力后加权融合
  scale参数可学习，范围约束在[0.01, 1.0]

损失函数:
  total_loss = diff_loss + id_weight * id_loss
  diff_loss: UNet噪声预测MSE
  id_loss:   VAE latent均值余弦相似度（轻量ID代理，无需额外编码器）
  id_weight: 前20轮从0.05线性增至0.2，之后保持0.2

# ============================================================
# checkpoint 内容
# ============================================================

保存: obj_encoder, image_proj, ip_attn_state, ip_attn_scales,
      optimizer, lr_scheduler, epoch, global_step
恢复: 自动加载 SAVE_DIR 下按文件名排序的最新 .pth 文件
"""

import os
import math
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# 离线模式：使用本地HuggingFace缓存，不尝试联网
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# 扩散/Transformer相关库
import accelerate
from accelerate import Accelerator
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer



# -------------------------- 全局配置 & 超参数（可根据需求调整） --------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_BANDS = 6  # box傅里叶编码频率数 → 4*6*2=48维
BATCH_SIZE = 8
TOTAL_EPOCHS = 50 # 轮次数
SAVE_INTERVAL = 10  # 每N轮保存一次模型
LEARNING_RATE = 5e-5 # 如果fp16不稳定则调低学习率
WEIGHT_DECAY = 1e-3 # 降低对小参数的压制
GRAD_CLIP_NORM = 0.5
SAVE_DIR = Path("./saved_vehicle_model/adapter")  # 模型保存目录
SAVE_PIC_DIR = Path("./saved_vehicle_pics")  # 生成图片保存目录
SAVE_DIR.mkdir(exist_ok=True, parents=True)
SAVE_PIC_DIR.mkdir(exist_ok=True, parents=True)
SEED = 42  # 随机种子（保证复现）
NUM_TOKENS = 4  # IP-Adapter图像提示Token数（原生默认4）
TRANSFORMER_NHEAD = 8  # 特征融合Transformer头数，作用于投影后的768维
TRANSFORMER_LAYERS = 2  # 特征融合Transformer层数
ID_EMB_DIM = 3840  # JPM输出维度（与preprocess_images_id_box_mask.py一致）
ROI_BRANCH_PROB = 0.3  # 双分支训练：每个样本进入ROI分支的概率
ROI_OUTSIDE_WEIGHT = 0.35  # ROI框外像素保留比例（越小越强调目标车）
ROI_FEATHER_RATIO = 0.06  # ROI边缘软过渡宽度（相对图像尺寸）

# 车辆类型（7类，与preprocess_images_id_box_mask.py的VEHICLE_TYPE_CLASSES一致）
VEHICLE_TYPES = ["Sedan", "Hatchback", "SUV", "MPV", "Van", "Truck", "Special Car"]
type2idx = {v: i for i, v in enumerate(VEHICLE_TYPES)}
TYPE_ALIASES = {
    "Big Truck": "Truck",
    "Hetchback": "Hatchback",  # 拼写修正
}
UNKNOWN_TYPE_WARNED = set()


def normalize_vehicle_type_name(type_str):
    if not isinstance(type_str, str):
        return None
    cleaned = type_str.strip()
    if not cleaned:
        return None
    return TYPE_ALIASES.get(cleaned, cleaned)


def get_type_index(type_str):
    normalized = normalize_vehicle_type_name(type_str)
    if normalized in type2idx:
        return type2idx[normalized]

    if normalized not in UNKNOWN_TYPE_WARNED:
        print(f"[WARN] Unknown vehicle type '{type_str}', fallback to 'Special Car'")
        UNKNOWN_TYPE_WARNED.add(normalized)
    return type2idx.get("Special Car", 0)

# 路径配置
ANNS_FILE = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/anns_nested.json"
IMAGES_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images"
VEH_CFG = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/configs/VeRi/vit_transreid_stride_box_finetune.yml"
VEH_PTH = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20_selected.pth"


# -------------------------- TransReID：冻结编码器，用于ID一致性损失 --------------------------
def load_vehicle_encoder(device):
    """加载冻结的TransReID编码器（make_model路径，JPM=True输出3840维），用于ID loss"""
    from config import cfg as reid_cfg
    from model import make_model

    reid_cfg.defrost()
    reid_cfg.merge_from_file(VEH_CFG)
    reid_cfg.freeze()

    ckpt = torch.load(VEH_PTH, map_location='cpu', weights_only=False)
    num_classes = 1730
    if isinstance(ckpt, dict):
        for key in ckpt.keys():
            if 'classifier' in key and 'weight' in key:
                num_classes = ckpt[key].shape[0]
                break

    camera_num = 7 if reid_cfg.MODEL.SIE_CAMERA else 0
    view_num = 3 if reid_cfg.MODEL.SIE_VIEW else 0
    model = make_model(reid_cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
    model.load_param(VEH_PTH)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    transform = transforms.Compose([
        transforms.Resize(reid_cfg.INPUT.SIZE_TEST, antialias=True),
        transforms.Normalize(mean=reid_cfg.INPUT.PIXEL_MEAN, std=reid_cfg.INPUT.PIXEL_STD),
    ])
    print(f"[INFO] TransReID加载完成 | JPM={reid_cfg.MODEL.JPM} | 特征维度{ID_EMB_DIM} | 设备{device}")
    return model, transform

# -------------------------- 工具函数：随机种子/box傅里叶编码 --------------------------
def set_seed(seed=SEED):
    """固定所有随机种子，保证训练复现"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def fourier_feats_sin_cos(box_coords: torch.Tensor, num_bands: int = NUM_BANDS) -> torch.Tensor:
    """
    box坐标傅里叶编码（正余弦），输出48维特征
    输入: box_coords [4] 单box / [B,4] 批量box
    输出: fourier [48] / [B,48] 编码特征
    """
    if box_coords.dim() == 1:
        box_coords = box_coords.unsqueeze(0)
    B = box_coords.shape[0]
    device = box_coords.device
    scales = (2 ** torch.arange(num_bands, device=device).float()) * math.pi
    coords = box_coords.unsqueeze(-1) * scales
    coords = torch.clamp(coords, -10*math.pi, 10*math.pi)  # 裁剪数值，防止sin/cos溢出
    sin = torch.sin(coords)
    cos = torch.cos(coords)
    fourier = torch.cat([sin, cos], dim=-1).view(B, -1)
    return fourier.squeeze(0) if B == 1 else fourier


def apply_soft_roi_weight(
    image_tensor: torch.Tensor,
    box_norm: torch.Tensor,
    outside_weight: float = ROI_OUTSIDE_WEIGHT,
    feather_ratio: float = ROI_FEATHER_RATIO,
) -> torch.Tensor:
    """对ROI框外区域做软降权，保留上下文但弱化干扰目标。"""
    if image_tensor.dim() != 3:
        raise ValueError(f"image_tensor expected [C,H,W], got {tuple(image_tensor.shape)}")

    _, H, W = image_tensor.shape
    x1 = int(torch.clamp(box_norm[0], 0.0, 1.0).item() * (W - 1))
    y1 = int(torch.clamp(box_norm[1], 0.0, 1.0).item() * (H - 1))
    x2 = int(torch.clamp(box_norm[2], 0.0, 1.0).item() * (W - 1))
    y2 = int(torch.clamp(box_norm[3], 0.0, 1.0).item() * (H - 1))
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    mask = torch.full((H, W), float(outside_weight), dtype=image_tensor.dtype)
    mask[y1:y2 + 1, x1:x2 + 1] = 1.0

    feather = max(int(max(H, W) * feather_ratio), 1)
    if feather > 0:
        yy = torch.arange(H).view(H, 1).expand(H, W)
        xx = torch.arange(W).view(1, W).expand(H, W)
        dx = torch.maximum((x1 - xx).clamp(min=0), (xx - x2).clamp(min=0))
        dy = torch.maximum((y1 - yy).clamp(min=0), (yy - y2).clamp(min=0))
        dist = torch.maximum(dx, dy).to(image_tensor.dtype)
        border = (dist > 0) & (dist < feather)
        smooth = outside_weight + (1.0 - outside_weight) * (1.0 - dist / feather)
        mask = torch.where(border, smooth, mask)

    return image_tensor * mask.unsqueeze(0)

# -------------------------- 数据集类：直接加载anns中的embeddings作为原图ID --------------------------
class VehicleDataset(Dataset):
    def __init__(self, anns_file, size=(512, 512)):
        self.anns_file = Path(anns_file)
        self.anns_dir = self.anns_file.parent  # 用于相对路径解析
        self.image_size = size
        self.roi_outside_weight = ROI_OUTSIDE_WEIGHT
        self.roi_feather_ratio = ROI_FEATHER_RATIO
        self.transform = transforms.Compose([
            transforms.Resize(size, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        # 缓存已加载的外部embedding json，避免重复读取
        self._id_emb_cache: dict = {}   # json_path_str -> {img_name: list}
        self._box_emb_cache: dict = {}  # json_path_str -> {img_name: list}
        self.samples = self._load_samples()

    def _resolve_image_path(self, raw_path: str, hint_dir: Path) -> Path:
        p = Path(raw_path)
        if p.is_absolute() and p.exists():
            return p
        candidates = [
            hint_dir / p,
            self.anns_dir / p,
            self.anns_dir.parent / p,
            self.anns_dir.parent.parent / p,
        ]
        for c in candidates:
            if c.exists():
                return c
        return p

    def _load_emb_json(self, cache: dict, path_str: str) -> dict:
        """加载外部embedding json，带缓存。"""
        if path_str not in cache:
            p = Path(path_str)
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    cache[path_str] = json.load(f)
            else:
                cache[path_str] = {}
        return cache[path_str]

    def _resolve_id_emb(self, rec: dict, img_name: str) -> list | None:
        """
        从外部 json 文件加载 id_embedding 向量（3840维）。
        rec["id_embedding"] 是文件路径字符串。
        """
        id_ref = rec.get("id_embedding") or rec.get("embeddings")
        if id_ref is None:
            return None
        # 旧格式：直接是向量列表
        if isinstance(id_ref, list):
            return id_ref
        # 新格式：文件路径字符串
        if isinstance(id_ref, str):
            emb_dict = self._load_emb_json(self._id_emb_cache, id_ref)
            return emb_dict.get(img_name)
        return None

    def _resolve_box_emb(self, rec: dict, img_name: str) -> list | None:
        """
        从外部 json 文件加载 box_embedding 向量（48维）。
        rec["box_embedding"] 是文件路径字符串。
        """
        box_ref = rec.get("box_embedding")
        if box_ref is None:
            return None
        if isinstance(box_ref, list):
            return box_ref
        if isinstance(box_ref, str):
            emb_dict = self._load_emb_json(self._box_emb_cache, box_ref)
            return emb_dict.get(img_name)
        return None

    def _build_type_onehot(self, rec: dict) -> torch.Tensor:
        if "type_one_hot" in rec and rec["type_one_hot"] is not None:
            onehot = torch.tensor(rec["type_one_hot"], dtype=torch.float32)
            if onehot.numel() == len(VEHICLE_TYPES):
                return onehot
        type_str = rec.get("type")
        if isinstance(type_str, dict):
            type_str = type_str.get("name")
        type_idx = get_type_index(type_str)
        return torch.eye(len(VEHICLE_TYPES))[type_idx].float()

    def _append_sample_from_flat_record(self, samples: list, rec: dict, hint_dir: Path) -> None:
        img_path_raw = rec.get("image_path") or rec.get("original_image_path")
        box_raw = rec.get("box")
        if img_path_raw is None or box_raw is None:
            return

        # 优先从 id_embedding 路径推导文件夹名（如 2024_01_11_15_03_39_id_embedding.json → 2024_01_11_15_03_39）
        id_ref = rec.get("id_embedding") or rec.get("embeddings")
        img_path = None
        if isinstance(id_ref, str):
            folder_name = Path(id_ref).stem.replace("_id_embedding", "")
            candidate = Path(IMAGES_ROOT) / folder_name / img_path_raw
            if candidate.exists():
                img_path = candidate

        if img_path is None:
            img_path = self._resolve_image_path(str(img_path_raw), hint_dir)
        if not img_path.exists():
            return

        box = torch.tensor(box_raw, dtype=torch.float32)
        if box.numel() != 4:
            return

        img_name = img_path.name
        id_raw = self._resolve_id_emb(rec, img_name)
        if id_raw is None:
            return
        if len(id_raw) != ID_EMB_DIM:
            return

        type_onehot = self._build_type_onehot(rec)
        samples.append({
            "image_path": img_path,
            "box": box,
            "type_onehot": type_onehot,
            "id_embs": torch.tensor(id_raw, dtype=torch.float32),
        })

    def _load_samples(self):
        """从单个 anns_nested.json 加载样本（list of lists结构）。"""
        samples = []
        with open(self.anns_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for node in tqdm(data, desc="加载数据集"):
            if isinstance(node, list):
                for rec in node:
                    if isinstance(rec, dict):
                        self._append_sample_from_flat_record(samples, rec, self.anns_dir)
            elif isinstance(node, dict):
                self._append_sample_from_flat_record(samples, node, self.anns_dir)
        print(f"[INFO] 数据集加载完成 | 共{len(samples)}个样本")
        return samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(s["image_path"]).convert("RGB")
        W, H = image.size  # 获取图像实际宽高（或直接用256，因为数据集已Resize）
        box = s["box"]  # [x1,y1,x2,y2]
        
        # ========== 5：Box归一化与越界处理 ==========
        # 修复1：处理box越界（x1>x2或y1>y2）
        box = torch.clamp(box, 0, max(W, H))  # 先裁剪到图像范围内
        x1, y1, x2, y2 = box
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        box = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
        # 修复2：归一化到[0,1]
        box = box / torch.tensor([W, H, W, H], dtype=torch.float32)
        box_fourier = fourier_feats_sin_cos(box)  # 归一化后再编码
        
        image = self.transform(image) # 补上你遗漏的图像预处理
        image_roi = apply_soft_roi_weight(
            image,
            box,
            outside_weight=self.roi_outside_weight,
            feather_ratio=self.roi_feather_ratio,
        )
        return {
            "image": image,
            "image_roi": image_roi,
            "id_emb": s["id_embs"],
            "box_norm": box,
            "box_fourier": box_fourier,
            "type_onehot": s["type_onehot"],
        }

# -------------------------- 核心模型：特征融合+IP-Adapter投影+原生注意力处理器 --------------------------
class ObjectFeatEncoder(nn.Module):
    """
    ========== 3：保留Token维度的特征融合（ID/box/type各为独立Token） ==========
    修复：保留Token维度，让Transformer学习特征关联，仅对ID Token进行加权融合
    """
    def __init__(self, id_dim=ID_EMB_DIM, box_dim=48, type_dim=7, cross_attention_dim=768,
                 nhead=TRANSFORMER_NHEAD, num_layers=TRANSFORMER_LAYERS):
        super().__init__()
        # MLP投影层：将各特征投影到统一维度（带偏置，对齐原生）
        self.id_proj = nn.Linear(id_dim, cross_attention_dim, bias=True)  # ID主导投影
        self.box_proj = nn.Linear(box_dim, cross_attention_dim, bias=True)
        self.type_proj = nn.Linear(type_dim, cross_attention_dim, bias=True)
        self.proj_norm = nn.LayerNorm(cross_attention_dim)
        
        # Transformer Encoder：捕捉特征间关联（对齐SDXL的Transformer配置）
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=cross_attention_dim, nhead=nhead, dim_feedforward=cross_attention_dim*4,
            batch_first=True, norm_first=True, dropout=0.1, activation="gelu", bias=True
        )
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(cross_attention_dim)
        # 可学习权重：融合ID Token和Transformer输出（仅ID Token主导）
        self.id_fusion_weight = nn.Parameter(torch.tensor(0.7))

    def forward(self, id_emb, box_fourier, type_onehot):
        """
        输入：id_emb[B,3840] | box_fourier[B,48] | type_onehot[B,7]
        输出：feat[B,3,768] 保留3个Token（ID/box/type），供下游ImageProjModel处理
        """
        # 1. 各特征独立投影+增加序列维度 [B,768] → [B,1,768]
        x_id = self.id_proj(id_emb).unsqueeze(1)
        x_box = self.box_proj(box_fourier).unsqueeze(1)
        x_type = self.type_proj(type_onehot).unsqueeze(1)
        
        # 2. 拼接为3个Token，做层归一化 [B,1,768]×3 → [B,3,768]
        tokens = torch.cat([x_id, x_box, x_type], dim=1)
        tokens = self.proj_norm(tokens)
        
        # 3. Transformer编码特征交互 → [B,3,768]
        tokens = self.transformer_encoder(tokens)
        
        # 4. ID主导融合：仅对ID Token加权，保留box/type Token
        w = torch.sigmoid(self.id_fusion_weight)
        id_token_fused = w * x_id + (1 - w) * tokens[:, 0:1, :]  # 不使用inplace赋值
        tokens = torch.cat([id_token_fused, tokens[:, 1:, :]], dim=1)
        
        # 5. 最终归一化+L2归一化（仅一次，保证特征范数为1，提升稳定性）
        feat = self.final_norm(tokens)
        feat = F.normalize(feat, p=2, dim=-1, eps=1e-8)
        
        return feat  # [B,3,768] 保留3个Token


class ImageProjModel(nn.Module):
    """对齐IP-Adapter原生+InstantID：融合特征→图像Prompt Token（MLP结构）
    修复：移除冗余L2归一化，显式声明偏置，贴近原生实现
    """
    def __init__(self, cross_attention_dim=768, num_tokens=NUM_TOKENS):
        super().__init__()
        self.num_tokens = num_tokens
        self.cross_attention_dim = cross_attention_dim
        # 原生IP-Adapter的MLP投影结构（显式带偏置，GELU激活，两层线性）
        self.proj = nn.Sequential(
            nn.Linear(cross_attention_dim, cross_attention_dim * num_tokens, bias=True),
            nn.GELU(),
            nn.Linear(cross_attention_dim * num_tokens, cross_attention_dim * num_tokens, bias=True),
        )
        self.norm = nn.LayerNorm(cross_attention_dim)  # 对每个Token做层归一化

    def forward(self, feat):
        """
        输入：feat[B,3,768] 融合特征（ObjectFeatEncoder输出，保留3个Token）
        输出：ip_tokens[B,NUM_TOKENS,768] 图像Prompt Token（适配IP-Adapter）
        """
        B = feat.shape[0]
        # 挤压序列维度 → [B,3*768] → [B,768]（平均汇聚3个Token）
        feat_flat = torch.mean(feat, dim=1)  # [B,768]
        # MLP投影 → 重塑为Token序列 [B,768*N] → [B,N,768]
        ip_tokens = self.proj(feat_flat).view(B, self.num_tokens, self.cross_attention_dim)
        # 对每个Token做层归一化（提升数值稳定性）
        ip_tokens = self.norm(ip_tokens)
        
        return ip_tokens


class IPAttnProcessor(AttnProcessor2_0):
    """
    ========== 1：对齐IP-Adapter原生逻辑：文本/图像分支独立计算注意力，再加权融合 ==========
    改进：
      1. 文本分支和图像分支独立计算注意力分数，再加权融合
      2. 文本 token 与 image token 自动匹配，无需 runtime pad
      3. scale 可学习，并在forward中裁剪范围
    """
    def __init__(self, hidden_size, cross_attention_dim=768, scale=1.0, num_tokens=NUM_TOKENS):
        super().__init__()
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.num_tokens = num_tokens  # 上游 ImageProjModel 输出 token 数量
        self.scale = nn.Parameter(torch.tensor(scale))  # 可学习图像分支权重
        # Keep image K/V as regular module params so optimizer/checkpoint can track them.
        self.to_k_ip = nn.Linear(self.cross_attention_dim, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(self.cross_attention_dim, hidden_size, bias=False)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        """
        hidden_states: UNet 当前 hidden states [B, seq_len, hidden_size]
        encoder_hidden_states: 拼接文本 token + image token [B, seq_len_total, cross_attention_dim]
        """
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        B, seq_len, _ = hidden_states.shape
        device, dtype = hidden_states.device, hidden_states.dtype

        # -------------------------- 1. 分离文本/图像Token --------------------------
        if encoder_hidden_states.shape[1] >= self.num_tokens:
            text_hs = encoder_hidden_states[:, :-self.num_tokens, :]  # 文本Token
            image_hs = encoder_hidden_states[:, -self.num_tokens:, :]  # 图像Token
        else:
            # Batch 内文本 token 太少，但 image token 固定，由 ImageProjModel 输出保证
            text_hs = encoder_hidden_states
            # 构造 image token 全零（理论上不应出现，因为上游输出保证 NUM_TOKENS）
            image_hs = torch.zeros(B, self.num_tokens, self.cross_attention_dim,
                                   device=device, dtype=dtype)

        text_hs = text_hs.to(device=device, dtype=dtype)
        image_hs = image_hs.to(device=device, dtype=dtype)

        # -------------------------- 2. 图像分支 K/V 投影 --------------------------
        self.to_k_ip = self.to_k_ip.to(device=device, dtype=dtype)
        self.to_v_ip = self.to_v_ip.to(device=device, dtype=dtype)

        # -------------------------- 3. 计算Query（通用） --------------------------
        query = attn.head_to_batch_dim(attn.to_q(hidden_states)) * attn.scale  # [B*num_heads, seq_len, head_dim]

        # -------------------------- 4. 文本分支注意力计算 --------------------------
        key_text = attn.head_to_batch_dim(attn.to_k(text_hs))
        value_text = attn.head_to_batch_dim(attn.to_v(text_hs))
        attn_scores_text = torch.matmul(query, key_text.transpose(-2, -1))
        # 文本分支注意力掩码
        if attention_mask is not None:
            text_mask = attention_mask[:, :text_hs.shape[1]]
            text_mask = text_mask.view(B, 1, 1, -1)
            attn_scores_text = attn_scores_text + text_mask
        # 文本分支注意力概率
        attn_probs_text = F.softmax(attn_scores_text, dim=-1)
        attn_probs_text = F.dropout(attn_probs_text, p=attn.dropout, training=attn.training)
        # 文本分支输出
        hidden_states_text = torch.matmul(attn_probs_text, value_text)

        # -------------------------- 5. 图像分支注意力计算（独立） --------------------------
        # 图像分支K/V投影
        key_image = attn.head_to_batch_dim(self.to_k_ip(image_hs))
        value_image = attn.head_to_batch_dim(self.to_v_ip(image_hs))
        # 图像分支注意力分数（无掩码，因为图像Token是人工构造的）
        attn_scores_image = torch.matmul(query, key_image.transpose(-2, -1))
        attn_probs_image = F.softmax(attn_scores_image, dim=-1)
        attn_probs_image = F.dropout(attn_probs_image, p=attn.dropout, training=attn.training)
        # 图像分支输出
        hidden_states_image = torch.matmul(attn_probs_image, value_image)

        # -------------------------- 6. 文本+图像分支加权融合 ==========
        # ========== 4：scale裁剪逻辑移到forward中 ==========
        scale_sig = torch.sigmoid(self.scale)
        scale_sig = torch.clamp(scale_sig, 0.01, 1.0)  # 约束在0.01~1.0之间，避免过强/过弱
        
        hidden_states = hidden_states_text + scale_sig * hidden_states_image
        # 恢复形状 + 输出投影
        hidden_states = hidden_states.transpose(1, 2).contiguous()
        hidden_states = hidden_states.view(B, seq_len, self.hidden_size)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states


IP_ADAPTER_CKPT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/.cache/huggingface/hub/models--h94--IP-Adapter/snapshots/018e402774aeeddd60609b4ecdb7e298259dc729/models/ip-adapter_sd15.bin"


def load_ip_adapter_pretrained_kv(unet, ckpt_path=IP_ADAPTER_CKPT):
    """
    用官方 IP-Adapter 预训练的 to_k_ip / to_v_ip 权重初始化 UNet 中的 IPAttnProcessor。
    官方权重 key 格式：ip_adapter -> {"1.to_k_ip.weight": ..., "1.to_v_ip.weight": ..., ...}
    整数索引与 UNet attn2 处理器的枚举顺序一一对应。
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ip_weights = ck["ip_adapter"]  # {"1.to_k_ip.weight": Tensor, ...}

    # 按枚举顺序收集所有 IPAttnProcessor
    ip_procs = [
        (name, proc)
        for name, proc in unet.attn_processors.items()
        if isinstance(proc, IPAttnProcessor)
    ]

    # 官方权重索引为奇数序列 1,3,5,...,31（共16层），与枚举顺序对应
    pretrained_indices = sorted(set(int(k.split('.')[0]) for k in ip_weights.keys()))

    loaded, skipped = 0, 0
    for enum_idx, (name, proc) in enumerate(ip_procs):
        if enum_idx >= len(pretrained_indices):
            skipped += 1
            continue
        pt_idx = pretrained_indices[enum_idx]
        k_key = f"{pt_idx}.to_k_ip.weight"
        v_key = f"{pt_idx}.to_v_ip.weight"
        if k_key in ip_weights and v_key in ip_weights:
            w_k = ip_weights[k_key]
            w_v = ip_weights[v_key]
            if w_k.shape == proc.to_k_ip.weight.shape and w_v.shape == proc.to_v_ip.weight.shape:
                proc.to_k_ip.weight.data.copy_(w_k)
                proc.to_v_ip.weight.data.copy_(w_v)
                loaded += 1
            else:
                print(f"[WARN] shape mismatch at {name} (idx={enum_idx}): "
                      f"ckpt {tuple(w_k.shape)} vs model {tuple(proc.to_k_ip.weight.shape)}")
                skipped += 1
        else:
            skipped += 1

    print(f"[INFO] IP-Adapter预训练KV权重加载完成 | 成功{loaded}层 | 跳过{skipped}层")


def register_ip_attn(unet, num_tokens=NUM_TOKENS):
    """给UNet注册IP-Adapter原生注意力处理器（仅替换交叉注意力attn2）"""
    attn_procs = {}
    replaced_num = 0  # 统计替换数量
    for name in unet.attn_processors.keys():
        # 修正匹配条件：包含attn2 + 以processor结尾（兼容所有diffusers版本）
        if "attn2" in name and name.endswith("processor"):
            replaced_num +=1
            # 根据UNet各层结构获取hidden_size（原生IP-Adapter逻辑）
            if name.startswith("mid_block"):
                hidden_size = unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):
                block_id = int(name.split(".")[1])  # 更鲁棒的块ID提取
                hidden_size = list(reversed(unet.config.block_out_channels))[block_id]
            elif name.startswith("down_blocks"):
                block_id = int(name.split(".")[1])
                hidden_size = unet.config.block_out_channels[block_id]
            # 初始化处理器
            attn_procs[name] = IPAttnProcessor(
                hidden_size=hidden_size,
                cross_attention_dim=unet.config.cross_attention_dim,
                scale=random.uniform(0.8, 1.2),  # 随机初始化0.8~1.2，提升灵活性
                num_tokens=num_tokens
            )
        else:  # 自注意力使用默认处理器
            attn_procs[name] = AttnProcessor2_0()
    unet.set_attn_processor(attn_procs)
    print(f"[INFO] UNet注册IP-Adapter处理器完成 | 成功替换{replaced_num}个交叉注意力层")
    return unet


# -------------------------- 损失函数：扩散损失 + 车辆ID一致性损失（无mask） --------------------------
# ========== 6：添加余弦相似度损失（小批量更稳定） ==========
def compute_cosine_loss(feat1, feat2):
    """余弦相似度损失（小批量更稳定）"""
    feat1 = F.normalize(feat1, p=2, dim=1, eps=1e-8)
    feat2 = F.normalize(feat2, p=2, dim=1, eps=1e-8)
    cos_sim = F.cosine_similarity(feat1, feat2, dim=1)
    loss = 1 - cos_sim.mean()  # 损失越小，相似度越高
    return loss


def compute_contrastive_loss(feat1, feat2, temperature=0.15):
    """InfoNCE对比损失，适合特征匹配，数值稳定性高"""
    feat1 = F.normalize(feat1, p=2, dim=1, eps=1e-8)
    feat2 = F.normalize(feat2, p=2, dim=1, eps=1e-8)
    sim = torch.matmul(feat1, feat2.T) / temperature
    batch_size = feat1.shape[0]
    label = torch.arange(batch_size, device=feat1.device)
    loss = F.cross_entropy(sim, label)
    return loss


def compute_loss(noise_pred, noise, noisy_latents, t, vae,
                 vehicle_encoder, vehicle_transform,
                 id_emb_proj, noise_scheduler, accelerator, global_step, dataloader):
    """
    双损失：
    1. 扩散重建损失：MSE(noise_pred, noise)
    2. ID一致性损失：TransReID对去噪图提特征 vs 预处理好的参考ID（id_emb_proj，768维）
       - VAE decode + TransReID encode 均在 no_grad 下执行，不占反向传播显存
       - ID loss 通过 noise_pred → z0_hat 的梯度链路反传至 UNet/Adapter
    """
    # 1. 扩散重建损失
    diff_loss = F.mse_loss(noise_pred, noise)

    # 2. 从 noise_pred 估算 z0_hat（保留梯度，用于反传）
    t_sq = t.squeeze().to(noisy_latents.device)
    bsz = noisy_latents.shape[0]
    alphas_cumprod = noise_scheduler.alphas_cumprod
    alpha_prod_t = alphas_cumprod[t_sq] if t_sq.ndim == 0 else alphas_cumprod[t_sq].view(bsz, 1, 1, 1)
    beta_prod_t = 1 - alpha_prod_t
    z0_hat = (noisy_latents - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5
    if hasattr(noise_scheduler.config, "clip_sample") and noise_scheduler.config.clip_sample:
        z0_hat = torch.clamp(z0_hat, -getattr(noise_scheduler.config, "clip_sample_range", 1.0),
                             getattr(noise_scheduler.config, "clip_sample_range", 1.0))

    # 3. VAE decode + TransReID encode（no_grad，节省显存）
    with torch.no_grad():
        x_hat = vae.decode(z0_hat.detach() / 0.18215).sample  # [-1,1], [B,3,H,W]
        if torch.any(torch.isnan(x_hat)) or torch.any(torch.isinf(x_hat)):
            print(f"Step {global_step}: x_hat出现NaN/Inf")
            exit()
        # TransReID预处理：[-1,1]→[0,1]→归一化
        x_reid = (x_hat + 1.0) / 2.0
        x_reid = vehicle_transform(x_reid)
        cam = torch.zeros(bsz, dtype=torch.long, device=x_reid.device)
        view = torch.zeros(bsz, dtype=torch.long, device=x_reid.device)
        id_emb_recon = vehicle_encoder(x=x_reid, cam_label=cam, view_label=view)
        id_emb_recon = F.normalize(id_emb_recon, p=2, dim=1)  # [B, 3840]

    if torch.any(torch.isnan(id_emb_recon)) or torch.any(torch.isinf(id_emb_recon)):
        print(f"Step {global_step}: id_emb_recon出现NaN/Inf")
        exit()

    # 4. ID loss：recon(3840维) vs 预处理参考(3840维，来自anns)
    # id_emb_proj 此处直接传入原始3840维（不再需要投影到768）
    id_emb_ref = F.normalize(id_emb_proj, p=2, dim=1)
    id_loss = compute_cosine_loss(id_emb_recon, id_emb_ref)

    # 定期保存生成图 + 打印相似度
    if global_step % 2000 == 0 and accelerator.is_main_process:
        cos_sim = F.cosine_similarity(id_emb_recon, id_emb_ref, dim=1, eps=1e-8)
        print(f"\n[Step {global_step}] ID余弦相似度：{cos_sim.mean().item():.4f}（目标逐步提升至0.8+）")
        x_hat_vis = torch.clamp((x_hat[0].cpu() + 1.0) / 2.0, 0.0, 1.0)
        transforms.ToPILImage()(x_hat_vis).save(SAVE_PIC_DIR / f"x_hat_step_{global_step}.png")
        print(f"[Step {global_step}] 去噪图已保存")

    epoch = global_step // len(dataloader)
    id_weight = min(0.05 + epoch * (0.15 / 20), 0.2)
    total_loss = diff_loss + id_weight * id_loss
    return total_loss, diff_loss.detach(), id_loss.detach()


# -------------------------- 模型加载 & 冻结：仅训练自定义组件 --------------------------
def load_all_models(device=DEVICE):
    """加载SD1.5 + 冻结TransReID + 自定义Adapter组件"""
    # 1. 加载SD1.5基础模型（冻结）
    vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="unet").to(device)
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="scheduler")

    noise_scheduler.alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)
    noise_scheduler.one = noise_scheduler.one.to(device)
    if hasattr(noise_scheduler, "sigmas"):
        noise_scheduler.sigmas = noise_scheduler.sigmas.to(device)

    # 2. 加载冻结的TransReID编码器（用于ID一致性损失）
    vehicle_encoder, vehicle_transform = load_vehicle_encoder(device)

    # 3. 初始化自定义模型+注册IP-Adapter处理器
    cross_attention_dim = unet.config.cross_attention_dim  # SD1.5=768
    obj_encoder = ObjectFeatEncoder(cross_attention_dim=cross_attention_dim).to(device)
    image_proj = ImageProjModel(cross_attention_dim=cross_attention_dim).to(device)
    unet = register_ip_attn(unet, num_tokens=NUM_TOKENS)
    load_ip_adapter_pretrained_kv(unet)  # 用官方预训练KV权重初始化，加速收敛

    # 4. 启用gradient checkpointing节省显存
    unet.enable_gradient_checkpointing()

    # 5. 严格冻结非自定义组件
    for model in [vae, text_encoder, vehicle_encoder]:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
    for name, param in unet.named_parameters():
        param.requires_grad_(False)
    for proc in unet.attn_processors.values():
        if isinstance(proc, IPAttnProcessor):
            proc.scale.requires_grad_(True)

    # 6. 收集所有可训练参数
    trainable_params = list(obj_encoder.parameters()) + list(image_proj.parameters())
    for proc in unet.attn_processors.values():
        if isinstance(proc, IPAttnProcessor):
            trainable_params.append(proc.scale)
            trainable_params.extend(list(proc.to_k_ip.parameters()))
            trainable_params.extend(list(proc.to_v_ip.parameters()))
    print(f"[INFO] 可训练参数总数：{sum(p.numel() for p in trainable_params)/1e6:.2f} M")

    return (vae, unet, tokenizer, text_encoder, noise_scheduler,
            vehicle_encoder, vehicle_transform, obj_encoder, image_proj, trainable_params)


# 在main函数中，模型加载完成后添加钩子
def detect_nan_hook(grad):
    if torch.any(torch.isnan(grad)) or torch.any(torch.isinf(grad)):
        print("检测到梯度出现NaN/Inf，终止训练！")
        torch.save({"grad": grad}, "nan_grad.pth")
        exit()
    return grad


# -------------------------- 主训练函数 --------------------------
def main():
    # 1. 初始化加速器（bf16混合精度，节省显存）
    accelerator = Accelerator(mixed_precision="bf16", device_placement=True)
    device = accelerator.device
    set_seed()

    # 2. 加载所有模型+可训练参数
    (vae, unet, tokenizer, text_encoder, noise_scheduler,
     vehicle_encoder, vehicle_transform, obj_encoder, image_proj, trainable_params) = load_all_models(device)

    # 3. 加载数据集+DataLoader
    dataset = VehicleDataset(ANNS_FILE)
    dataloader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4 if os.name == "posix" else 0, pin_memory=True, drop_last=True
    )

    # 4. 初始化优化器（仅优化可训练参数）
    optimizer = torch.optim.AdamW(
        trainable_params, 
        lr=LEARNING_RATE, 
        weight_decay=WEIGHT_DECAY, 
        betas=(0.9, 0.999),
        eps=1e-8,  # 新增，提升数值稳定性
        foreach=False  # 关闭foreach，避免多卡下的梯度异常
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)

    # 5. 加速器准备（多卡/混合精度适配）
    (vae, unet, text_encoder,
    obj_encoder, image_proj, optimizer, lr_scheduler, dataloader) = accelerator.prepare(
        vae, unet, text_encoder,
        obj_encoder, image_proj, optimizer, lr_scheduler, dataloader
    )
    
    # 新增：一次性注册梯度NaN/Inf检测钩子（仅注册一次，关键修正！）
    print(f"[INFO] 注册梯度检测钩子，共{len(trainable_params)}个可训练参数")
    for p in trainable_params:
        p.register_hook(detect_nan_hook)

    # 6. 断点恢复
    start_epoch = 0
    global_step = 0
    latest_ckpt = sorted(SAVE_DIR.glob("vehicle_model_epoch_*.pth"))
    if latest_ckpt:
        ckpt_path = latest_ckpt[-1]
        ckpt = torch.load(ckpt_path, map_location=device)
        obj_encoder.load_state_dict(ckpt["obj_encoder"])
        image_proj.load_state_dict(ckpt["image_proj"])
        
        # ========== 8：断点恢复优化 - 打开优化器状态保存 ==========
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        
        # 新增：加载IP注意力scale参数（关键！断点恢复训练连续）
        if "ip_attn_state" in ckpt:
            loaded_num = 0
            for name, proc in unet.attn_processors.items():
                if isinstance(proc, IPAttnProcessor) and name in ckpt["ip_attn_state"]:
                    proc.load_state_dict(ckpt["ip_attn_state"][name], strict=False)
                    loaded_num += 1
            print(f"[INFO] 成功加载{loaded_num}个IP注意力处理器状态")
        elif "ip_attn_scales" in ckpt:
            ip_attn_scales = ckpt["ip_attn_scales"]
            for name, proc in unet.attn_processors.items():
                if isinstance(proc, IPAttnProcessor) and name in ip_attn_scales:
                    proc.scale.data = ip_attn_scales[name].to(device)
            print(f"[INFO] 兼容加载{len(ip_attn_scales)}个IP注意力scale参数")
            
        start_epoch = ckpt["epoch"]
        global_step = ckpt.get("global_step", 0)
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        print(f"[INFO] 从断点恢复训练 | epoch={start_epoch} | global_step={global_step}")

    # 8. 训练循环
    for epoch in range(start_epoch, TOTAL_EPOCHS):
        obj_encoder.train()
        image_proj.train()
        total_loss, total_diff_loss, total_id_loss = 0.0, 0.0, 0.0
        roi_selected_count, roi_total_count = 0.0, 0.0

        # 进度条
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{TOTAL_EPOCHS}", disable=not accelerator.is_main_process)
        for batch in pbar:
            # 加载批次数据
            images = batch["image"].to(device)
            images_roi = batch["image_roi"].to(device)
            id_emb_original = batch["id_emb"].to(device)
            box_fourier = batch["box_fourier"].to(device)
            type_onehot = batch["type_onehot"].to(device)

            # 双分支训练：按概率混合原图与ROI降权图，增强单车聚焦能力。
            roi_selector = (torch.rand(images.size(0), 1, 1, 1, device=device) < ROI_BRANCH_PROB).to(images.dtype)
            train_images = roi_selector * images_roi + (1.0 - roi_selector) * images
            roi_ratio = roi_selector.mean().item()
            roi_selected_count += roi_selector.sum().item()
            roi_total_count += roi_selector.numel()

            # VAE编码得到潜空间特征
            with torch.no_grad():
                latents = vae.encode(train_images).latent_dist.mean * 0.18215

            # 给潜空间加噪
            noise = torch.randn_like(latents, device=device)
            bsz = latents.shape[0]
            t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device)
            noisy_latents = noise_scheduler.add_noise(latents, noise, t)

            # 文本编码（空caption，仅用CLIP基础编码）
            with torch.no_grad():
                text_inputs = tokenizer(
                    [""]*bsz, padding="do_not_pad", truncation=True, return_tensors="pt"
                ).to(device)
                text_embs = text_encoder(text_inputs.input_ids).last_hidden_state

            # 自定义特征融合 + 生成IP Token + 拼接文本+图像Token
            feat = obj_encoder(id_emb_original, box_fourier, type_onehot)
            ip_tokens = image_proj(feat)
            encoder_hidden_states = torch.cat([text_embs, ip_tokens], dim=1)

            # UNet预测噪声
            noise_pred = unet(noisy_latents, t, encoder_hidden_states=encoder_hidden_states).sample
            noise_pred = torch.clamp(noise_pred, -10.0, 10.0)
            if torch.any(torch.isnan(noise_pred)) or torch.any(torch.isinf(noise_pred)):
                print(f"Step {global_step}: noise_pred出现NaN/Inf")
                exit()

            # 计算双损失（id_emb_original为3840维参考，TransReID对去噪图提取同维度特征对比）
            loss, diff_loss, id_loss = compute_loss(
                noise_pred, noise, noisy_latents, t, vae,
                vehicle_encoder, vehicle_transform,
                id_emb_original,
                noise_scheduler, accelerator, global_step, dataloader
            )

            # 反向传播+梯度裁剪+优化器更新
            accelerator.backward(loss)
            # 新增：每100步打印核心参数的梯度范数，确认梯度传递.正常现象：梯度范数应在1e-4 ~ 1e-1之间，若为 0 则说明梯度消失，若远大于 1 则说明梯度爆炸
            if global_step % 1000 == 0 and accelerator.is_main_process:
                grad_norms = {}
                # 打印obj_encoder的ID投影层梯度
                if obj_encoder.id_proj.weight.grad is not None:
                    grad_norms["id_proj_grad"] = obj_encoder.id_proj.weight.grad.norm().item()
                # 打印IP scale的平均梯度
                scale_grads = [proc.scale.grad.norm().item() for proc in unet.attn_processors.values() if isinstance(proc, IPAttnProcessor) and proc.scale.grad is not None]
                if scale_grads:
                    grad_norms["avg_scale_grad"] = sum(scale_grads) / len(scale_grads)
                # 打印ID融合权重的梯度
                if obj_encoder.id_fusion_weight.grad is not None:
                    grad_norms["id_fusion_grad"] = obj_encoder.id_fusion_weight.grad.norm().item()
                print(f"Step {global_step} 梯度范数：{grad_norms}")
            # 新增：检测并置零异常梯度（NaN/Inf）
            for p in trainable_params:
                if p.grad is not None:
                    torch.nan_to_num_(p.grad, nan=0.0, posinf=1.0, neginf=-1.0)
                    
            accelerator.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM)
            optimizer.step()
            
            # ========== 4：移除scale参数的直接裁剪（已在forward中处理） ==========
            
            optimizer.zero_grad()

            # 损失统计
            total_loss += loss.item()
            total_diff_loss += diff_loss.item()
            total_id_loss += id_loss.item()
            global_step += 1

            # 进度条更新
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "diff_loss": f"{diff_loss.item():.4f}",
                "id_loss": f"{id_loss.item():.4f}",
                "roi": f"{roi_ratio:.2f}"
            })

        # 打印epoch平均损失
        avg_loss = total_loss / len(dataloader)
        avg_diff = total_diff_loss / len(dataloader)
        avg_id = total_id_loss / len(dataloader)
        epoch_roi_ratio = (roi_selected_count / roi_total_count) if roi_total_count > 0 else 0.0
        if accelerator.is_main_process:
            print(
                f"\n[EPOCH {epoch+1}] 平均总损失：{avg_loss:.4f} | 扩散损失：{avg_diff:.4f} | "
                f"ID损失：{avg_id:.4f} | ROI采样占比：{epoch_roi_ratio:.4f} (目标={ROI_BRANCH_PROB:.2f})"
            )
            lr_scheduler.step() # 学习率更新
            # 保存模型（仅主进程保存）
            if (epoch + 1) % SAVE_INTERVAL == 0 or (epoch + 1) == TOTAL_EPOCHS:
                save_dict = {
                    "obj_encoder": accelerator.unwrap_model(obj_encoder).state_dict(),
                    "image_proj": accelerator.unwrap_model(image_proj).state_dict(),
                    # ========== 8：断点恢复优化 - 保存优化器状态 ==========
                    "optimizer": optimizer.state_dict(),
                    # 保存所有IP注意力的scale参数（断点恢复用）
                    "ip_attn_scales": {
                        name: proc.scale.data for name, proc in accelerator.unwrap_model(unet).attn_processors.items()
                        if isinstance(proc, IPAttnProcessor)
                    },
                    "ip_attn_state": {
                        name: proc.state_dict() for name, proc in accelerator.unwrap_model(unet).attn_processors.items()
                        if isinstance(proc, IPAttnProcessor)
                    },
                    "epoch": epoch+1,
                    "global_step": global_step,
                    "cross_attention_dim": unet.config.cross_attention_dim,
                    "num_tokens": NUM_TOKENS,
                    "lr_scheduler": lr_scheduler.state_dict()  # 仅保存调度器状态，体积可忽略
                }
                save_path = SAVE_DIR / f"vehicle_model_epoch_{epoch+1}.pth"
                torch.save(save_dict, save_path)
                print(f"[INFO] 模型保存完成 | {save_path}\n")

if __name__ == "__main__":
    main()