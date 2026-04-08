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

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import accelerate
from accelerate import Accelerator
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer

import logging
from datetime import datetime

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_BANDS = 6
BATCH_SIZE = 2
TOTAL_EPOCHS = 50
SAVE_INTERVAL = 10
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-3
GRAD_CLIP_NORM = 1.0
SAVE_DIR = Path("./saved_vehicle_model/adapter")
SAVE_PIC_DIR = Path("./saved_vehicle_pics")
SAVE_LOG_DIR = Path("./saved_vehicle_model/logs")
SAVE_DIR.mkdir(exist_ok=True, parents=True)
SAVE_PIC_DIR.mkdir(exist_ok=True, parents=True)
SAVE_LOG_DIR.mkdir(exist_ok=True, parents=True)
SEED = 42
NUM_TOKENS = 4
TRANSFORMER_NHEAD = 8
TRANSFORMER_LAYERS = 2
ID_EMB_DIM = 3840
ROI_BRANCH_PROB = 0.3
ROI_OUTSIDE_WEIGHT = 0.35
ROI_FEATHER_RATIO = 0.06
MAX_TRAIN_STEPS = 80000
VEHICLE_TYPES = ["Sedan", "Hatchback", "SUV", "MPV", "Van", "Truck", "Special Car"]
type2idx = {v: i for i, v in enumerate(VEHICLE_TYPES)}
TYPE_ALIASES = {"Big Truck": "Truck", "Hetchback": "Hatchback"}
UNKNOWN_TYPE_WARNED = set()

ANNS_FILE = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/anns_nested.json"
IMAGES_ROOT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images"
VEH_CFG = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/configs/VeRi/vit_transreid_stride_box_finetune.yml"
VEH_PTH = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20_selected.pth"
IP_ADAPTER_CKPT = "/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/.cache/huggingface/hub/models--h94--IP-Adapter/snapshots/018e402774aeeddd60609b4ecdb7e298259dc729/models/ip-adapter_sd15.bin"

log_file = SAVE_LOG_DIR / "training.log"

# 配置日志：同时输出到文件和控制台
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, mode='a'),  # 追加模式
        logging.StreamHandler()
    ]
)
logger = logging.getLogger()

# 记录训练开始时的超参数
logger.info("="*50)
logger.info("Training Started")
logger.info(f"Hyperparameters:")
logger.info(f"  TOTAL_EPOCHS = {TOTAL_EPOCHS}")
logger.info(f"  BATCH_SIZE = {BATCH_SIZE}")
logger.info(f"  LEARNING_RATE = {LEARNING_RATE}")
logger.info(f"  SAVE_INTERVAL = {SAVE_INTERVAL}")
logger.info(f"  GRAD_CLIP_NORM = {GRAD_CLIP_NORM}")
logger.info(f"  NUM_TOKENS = {NUM_TOKENS}")
logger.info("="*50)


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


def load_vehicle_encoder(device):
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
    print(f"[INFO] TransReID loaded | device={device}")
    return model, transform


def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fourier_feats_sin_cos(box_coords: torch.Tensor, num_bands: int = NUM_BANDS) -> torch.Tensor:
    if box_coords.dim() == 1:
        box_coords = box_coords.unsqueeze(0)
    B = box_coords.shape[0]
    device = box_coords.device
    scales = (2 ** torch.arange(num_bands, device=device).float()) * math.pi
    coords = box_coords.unsqueeze(-1) * scales
    coords = torch.clamp(coords, -10 * math.pi, 10 * math.pi)
    fourier = torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1).view(B, -1)
    return fourier.squeeze(0) if B == 1 else fourier


def apply_soft_roi_weight(image_tensor, box_norm, outside_weight=ROI_OUTSIDE_WEIGHT, feather_ratio=ROI_FEATHER_RATIO):
    _, H, W = image_tensor.shape
    x1 = int(torch.clamp(box_norm[0], 0.0, 1.0).item() * (W - 1))
    y1 = int(torch.clamp(box_norm[1], 0.0, 1.0).item() * (H - 1))
    x2 = int(torch.clamp(box_norm[2], 0.0, 1.0).item() * (W - 1))
    y2 = int(torch.clamp(box_norm[3], 0.0, 1.0).item() * (H - 1))
    if x1 > x2: x1, x2 = x2, x1
    if y1 > y2: y1, y2 = y2, y1
    mask = torch.full((H, W), float(outside_weight), dtype=image_tensor.dtype)
    mask[y1:y2 + 1, x1:x2 + 1] = 1.0
    feather = max(int(max(H, W) * feather_ratio), 1)
    yy = torch.arange(H).view(H, 1).expand(H, W)
    xx = torch.arange(W).view(1, W).expand(H, W)
    dx = torch.maximum((x1 - xx).clamp(min=0), (xx - x2).clamp(min=0))
    dy = torch.maximum((y1 - yy).clamp(min=0), (yy - y2).clamp(min=0))
    dist = torch.maximum(dx, dy).to(image_tensor.dtype)
    border = (dist > 0) & (dist < feather)
    smooth = outside_weight + (1.0 - outside_weight) * (1.0 - dist / feather)
    mask = torch.where(border, smooth, mask)
    return image_tensor * mask.unsqueeze(0)


class VehicleDataset(Dataset):
    def __init__(self, anns_file, size=(512, 512)):
        self.anns_file = Path(anns_file)
        self.anns_dir = self.anns_file.parent
        self.image_size = size
        self.transform = transforms.Compose([
            transforms.Resize(size, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self._id_emb_cache = {}
        self.samples = self._load_samples()

    def _load_emb_json(self, cache, path_str):
        if path_str not in cache:
            p = Path(path_str)
            cache[path_str] = json.load(open(p, 'r', encoding='utf-8')) if p.exists() else {}
        return cache[path_str]

    def _resolve_id_emb(self, rec, img_name):
        id_ref = rec.get("id_embedding") or rec.get("embeddings")
        if id_ref is None: return None
        if isinstance(id_ref, list): return id_ref
        if isinstance(id_ref, str): return self._load_emb_json(self._id_emb_cache, id_ref).get(img_name)
        return None

    def _build_type_onehot(self, rec):
        if "type_one_hot" in rec and rec["type_one_hot"] is not None:
            onehot = torch.tensor(rec["type_one_hot"], dtype=torch.float32)
            if onehot.numel() == len(VEHICLE_TYPES): return onehot
        type_str = rec.get("type")
        if isinstance(type_str, dict): type_str = type_str.get("name")
        return torch.eye(len(VEHICLE_TYPES))[get_type_index(type_str)].float()

    def _append_sample(self, samples, rec, hint_dir):
        img_path_raw = rec.get("image_path") or rec.get("original_image_path")
        box_raw = rec.get("box")
        if img_path_raw is None or box_raw is None: return
        id_ref = rec.get("id_embedding") or rec.get("embeddings")
        img_path = None
        if isinstance(id_ref, str):
            folder_name = Path(id_ref).stem.replace("_id_embedding", "")
            candidate = Path(IMAGES_ROOT) / folder_name / img_path_raw
            if candidate.exists(): img_path = candidate
        if img_path is None:
            for base in [hint_dir, self.anns_dir, self.anns_dir.parent, self.anns_dir.parent.parent]:
                c = base / img_path_raw
                if c.exists(): img_path = c; break
        if img_path is None or not img_path.exists(): return
        box = torch.tensor(box_raw, dtype=torch.float32)
        if box.numel() != 4: return
        img_name = img_path.name
        id_raw = self._resolve_id_emb(rec, img_name)
        if id_raw is None or len(id_raw) != ID_EMB_DIM: return
        samples.append({
            "image_path": img_path, "box": box,
            "type_onehot": self._build_type_onehot(rec),
            "id_embs": torch.tensor(id_raw, dtype=torch.float32),
        })

    def _load_samples(self):
        samples = []
        data = json.load(open(self.anns_file, 'r', encoding='utf-8'))
        for node in tqdm(data, desc="Loading dataset"):
            if isinstance(node, list):
                for rec in node:
                    if isinstance(rec, dict): self._append_sample(samples, rec, self.anns_dir)
            elif isinstance(node, dict):
                self._append_sample(samples, node, self.anns_dir)
        print(f"[INFO] Dataset loaded | {len(samples)} samples")
        return samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = Image.open(s["image_path"]).convert("RGB")
        W, H = image.size
        box = torch.clamp(s["box"], 0, max(W, H))
        x1, y1, x2, y2 = box
        if x1 > x2: x1, x2 = x2, x1
        if y1 > y2: y1, y2 = y2, y1
        box = torch.tensor([x1, y1, x2, y2], dtype=torch.float32)
        box = box / torch.tensor([W, H, W, H], dtype=torch.float32)
        box_fourier = fourier_feats_sin_cos(box)
        image = self.transform(image)
        image_roi = apply_soft_roi_weight(image, box)
        return {
            "image": image, "image_roi": image_roi,
            "id_emb": s["id_embs"], "box_norm": box,
            "box_fourier": box_fourier, "type_onehot": s["type_onehot"],
        }


class ObjectFeatEncoder(nn.Module):
    def __init__(self, id_dim=ID_EMB_DIM, box_dim=48, type_dim=7, cross_attention_dim=768,
                 nhead=TRANSFORMER_NHEAD, num_layers=TRANSFORMER_LAYERS):
        super().__init__()
        self.id_proj = nn.Linear(id_dim, cross_attention_dim, bias=True)
        self.box_proj = nn.Linear(box_dim, cross_attention_dim, bias=True)
        self.type_proj = nn.Linear(type_dim, cross_attention_dim, bias=True)
        self.proj_norm = nn.LayerNorm(cross_attention_dim)
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=cross_attention_dim, nhead=nhead, dim_feedforward=cross_attention_dim * 4,
            batch_first=True, norm_first=True, dropout=0.1, activation="gelu", bias=True)
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(cross_attention_dim)
        self.id_fusion_weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, id_emb, box_fourier, type_onehot):
        x_id = self.id_proj(id_emb).unsqueeze(1)
        x_box = self.box_proj(box_fourier).unsqueeze(1)
        x_type = self.type_proj(type_onehot).unsqueeze(1)
        tokens = self.proj_norm(torch.cat([x_id, x_box, x_type], dim=1))
        tokens = self.transformer_encoder(tokens)
        w = torch.sigmoid(self.id_fusion_weight)
        id_token_fused = w * x_id + (1 - w) * tokens[:, 0:1, :]
        tokens = torch.cat([id_token_fused, tokens[:, 1:, :]], dim=1)
        feat = self.final_norm(tokens)
        return F.normalize(feat, p=2, dim=-1, eps=1e-8)


class ImageProjModel(nn.Module):
    def __init__(self, cross_attention_dim=768, num_tokens=NUM_TOKENS):
        super().__init__()
        self.num_tokens = num_tokens
        self.cross_attention_dim = cross_attention_dim
        self.proj = nn.Sequential(
            nn.Linear(cross_attention_dim, cross_attention_dim * num_tokens, bias=True),
            nn.GELU(),
            nn.Linear(cross_attention_dim * num_tokens, cross_attention_dim * num_tokens, bias=True),
        )
        self.norm = nn.LayerNorm(cross_attention_dim)

    def forward(self, feat):
        B = feat.shape[0]
        feat_flat = torch.mean(feat, dim=1)
        ip_tokens = self.proj(feat_flat).view(B, self.num_tokens, self.cross_attention_dim)
        return self.norm(ip_tokens)


class IPAttnProcessor(nn.Module):
    def __init__(self, hidden_size, cross_attention_dim=768, scale=1.0, num_tokens=NUM_TOKENS):
        super().__init__()
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.num_tokens = num_tokens
        self.scale = nn.Parameter(torch.tensor(scale))
        self.to_k_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        B, seq_len, _ = hidden_states.shape
        device, dtype = hidden_states.device, hidden_states.dtype
        if encoder_hidden_states.shape[1] >= self.num_tokens:
            text_hs = encoder_hidden_states[:, :-self.num_tokens, :]
            image_hs = encoder_hidden_states[:, -self.num_tokens:, :]
        else:
            text_hs = encoder_hidden_states
            image_hs = torch.zeros(B, self.num_tokens, self.cross_attention_dim, device=device, dtype=dtype)
        text_hs = text_hs.to(device=device, dtype=dtype)
        image_hs = image_hs.to(device=device, dtype=dtype)
        self.to_k_ip = self.to_k_ip.to(device=device, dtype=dtype)
        self.to_v_ip = self.to_v_ip.to(device=device, dtype=dtype)
        query = attn.head_to_batch_dim(attn.to_q(hidden_states)) * attn.scale
        # Text branch
        key_text = attn.head_to_batch_dim(attn.to_k(text_hs))
        value_text = attn.head_to_batch_dim(attn.to_v(text_hs))
        attn_scores_text = torch.matmul(query, key_text.transpose(-2, -1))
        if attention_mask is not None:
            text_mask = attention_mask[:, :text_hs.shape[1]].view(B, 1, 1, -1)
            attn_scores_text = attn_scores_text + text_mask
        attn_probs_text = F.dropout(F.softmax(attn_scores_text, dim=-1), p=attn.dropout, training=attn.training)
        hidden_states_text = torch.matmul(attn_probs_text, value_text)
        # Image branch
        key_image = attn.head_to_batch_dim(self.to_k_ip(image_hs))
        value_image = attn.head_to_batch_dim(self.to_v_ip(image_hs))
        attn_scores_image = torch.matmul(query, key_image.transpose(-2, -1))
        attn_probs_image = F.dropout(F.softmax(attn_scores_image, dim=-1), p=attn.dropout, training=attn.training)
        hidden_states_image = torch.matmul(attn_probs_image, value_image)
        # Weighted fusion
        scale_sig = torch.clamp(torch.sigmoid(self.scale), 0.01, 1.0)
        hidden_states = hidden_states_text + scale_sig * hidden_states_image
        hidden_states = hidden_states.transpose(1, 2).contiguous().view(B, seq_len, self.hidden_size)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


def load_ip_adapter_pretrained_kv(unet, ckpt_path=IP_ADAPTER_CKPT):
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ip_weights = ck["ip_adapter"]
        ip_procs = [(n, p) for n, p in unet.attn_processors.items() if isinstance(p, IPAttnProcessor)]
        pretrained_indices = sorted(set(int(k.split('.')[0]) for k in ip_weights.keys()))
        loaded, skipped = 0, 0
        for enum_idx, (name, proc) in enumerate(ip_procs):
            if enum_idx >= len(pretrained_indices):
                skipped += 1; continue
            pt_idx = pretrained_indices[enum_idx]
            w_k = ip_weights.get(f"{pt_idx}.to_k_ip.weight")
            w_v = ip_weights.get(f"{pt_idx}.to_v_ip.weight")
            if w_k is not None and w_k.shape == proc.to_k_ip.weight.shape:
                proc.to_k_ip.weight.data.copy_(w_k)
                proc.to_v_ip.weight.data.copy_(w_v)
                loaded += 1
            else:
                skipped += 1
        print(f"[INFO] IP-Adapter pretrained KV loaded | success={loaded} skip={skipped}")
    except Exception as e:
        print(f"[WARN] Failed to load IP-Adapter pretrained KV: {e}")


def register_ip_attn(unet, num_tokens=NUM_TOKENS):
    attn_procs = {}
    replaced_num = 0
    for name in unet.attn_processors.keys():
        if "attn2" in name and name.endswith("processor"):
            replaced_num += 1
            if name.startswith("mid_block"):
                hidden_size = unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):
                hidden_size = list(reversed(unet.config.block_out_channels))[int(name.split(".")[1])]
            elif name.startswith("down_blocks"):
                hidden_size = unet.config.block_out_channels[int(name.split(".")[1])]
            attn_procs[name] = IPAttnProcessor(
                hidden_size=hidden_size,
                cross_attention_dim=unet.config.cross_attention_dim,
                scale=random.uniform(0.8, 1.2),
                num_tokens=num_tokens)
        else:
            attn_procs[name] = AttnProcessor2_0()
    unet.set_attn_processor(attn_procs)
    print(f"[INFO] Registered {replaced_num} IPAttnProcessor layers")
    return unet


def compute_cosine_loss(feat1, feat2):
    feat1 = F.normalize(feat1, p=2, dim=1, eps=1e-8)
    feat2 = F.normalize(feat2, p=2, dim=1, eps=1e-8)
    return (1 - F.cosine_similarity(feat1, feat2, dim=1)).mean()


def compute_loss(noise_pred, noise, noisy_latents, t, vae,
                 vehicle_encoder, vehicle_transform,
                 id_emb_proj, noise_scheduler, accelerator, global_step, dataloader):
    # 1. Diffusion reconstruction loss
    diff_loss = F.mse_loss(noise_pred, noise)

    # 2. Estimate z0_hat from noise_pred (keep gradient graph intact)
    t_sq = t.squeeze().to(noisy_latents.device)
    bsz = noisy_latents.shape[0]
    alphas_cumprod = noise_scheduler.alphas_cumprod
    alpha_prod_t = alphas_cumprod[t_sq] if t_sq.ndim == 0 else alphas_cumprod[t_sq].view(bsz, 1, 1, 1)
    beta_prod_t = 1 - alpha_prod_t
    z0_hat = (noisy_latents - beta_prod_t ** 0.5 * noise_pred) / alpha_prod_t ** 0.5
    if hasattr(noise_scheduler.config, "clip_sample") and noise_scheduler.config.clip_sample:
        clip_range = getattr(noise_scheduler.config, "clip_sample_range", 1.0)
        z0_hat = torch.clamp(z0_hat, -clip_range, clip_range)

    # 3. VAE decode + TransReID encode
    # 【修复1】移除 torch.no_grad() 和 z0_hat.detach()，保留完整梯度路径。
    # vae 和 vehicle_encoder 参数已通过 requires_grad_(False) 冻结，不会被更新，
    # 但梯度可以流过这两个冻结模块，使 id_loss 的梯度反传到 noise_pred -> Adapter。
    x_hat = vae.decode(z0_hat / 0.18215).sample  # [-1,1], 保留梯度
    if torch.any(torch.isnan(x_hat)) or torch.any(torch.isinf(x_hat)):
        print(f"Step {global_step}: x_hat NaN/Inf")
        exit()
    x_reid = vehicle_transform((x_hat + 1.0) / 2.0)
    cam = torch.zeros(bsz, dtype=torch.long, device=x_reid.device)
    view = torch.zeros(bsz, dtype=torch.long, device=x_reid.device)
    # 梯度流过冻结的 vehicle_encoder，反传至 x_hat -> z0_hat -> noise_pred
    id_emb_recon = vehicle_encoder(x=x_reid, cam_label=cam, view_label=view)
    id_emb_recon = F.normalize(id_emb_recon, p=2, dim=1)

    if torch.any(torch.isnan(id_emb_recon)) or torch.any(torch.isinf(id_emb_recon)):
        print(f"Step {global_step}: id_emb_recon NaN/Inf")
        exit()

    # 4. ID loss
    id_emb_ref = F.normalize(id_emb_proj, p=2, dim=1)
    id_loss = compute_cosine_loss(id_emb_recon, id_emb_ref)

    # Logging
    if global_step % 500 == 0 and accelerator.is_main_process:
        cos_sim = F.cosine_similarity(id_emb_recon, id_emb_ref, dim=1, eps=1e-8)
        print(f"\n[Step {global_step}] ID cosine sim: {cos_sim.mean().item():.4f} "
              f"std={cos_sim.std().item():.4f} (target >0.8)")
        x_hat_vis = torch.clamp((x_hat[0].detach().cpu() + 1.0) / 2.0, 0.0, 1.0)
        transforms.ToPILImage()(x_hat_vis).save(SAVE_PIC_DIR / f"x_hat_step_{global_step}.png")

        if logger is not None:
            logger.info(
                f"Step {global_step} | "
                f"ID_Cos_Sim_Mean: {cos_sim.mean().item():.4f} | "
                f"ID_Cos_Sim_Std: {cos_sim.std().item():.4f}"
            )

    # 【修复2】ID Loss 权重从 0.2 提升到 2.0，增强梯度反传力度
    epoch = global_step // len(dataloader)
    id_weight = min(1.0 + epoch * (2.0 / 10), 3.0)
    total_loss = diff_loss + id_weight * id_loss
    return total_loss, diff_loss.detach(), id_loss.detach()


def load_all_models(device=DEVICE):
    vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="unet").to(device)
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="scheduler")
    noise_scheduler.alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)
    noise_scheduler.one = noise_scheduler.one.to(device)
    if hasattr(noise_scheduler, "sigmas"):
        noise_scheduler.sigmas = noise_scheduler.sigmas.to(device)
    vehicle_encoder, vehicle_transform = load_vehicle_encoder(device)
    cross_attention_dim = unet.config.cross_attention_dim
    obj_encoder = ObjectFeatEncoder(cross_attention_dim=cross_attention_dim).to(device)
    image_proj = ImageProjModel(cross_attention_dim=cross_attention_dim).to(device)
    unet = register_ip_attn(unet, num_tokens=NUM_TOKENS)
    load_ip_adapter_pretrained_kv(unet)
    unet.enable_gradient_checkpointing()
    # Freeze non-trainable models using requires_grad_(False)
    # This keeps the gradient computation graph intact (gradients flow through)
    # but prevents parameter updates
    for model in [vae, text_encoder, vehicle_encoder]:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    for p in unet.parameters():
        p.requires_grad_(False)
    for proc in unet.attn_processors.values():
        if isinstance(proc, IPAttnProcessor):
            proc.scale.requires_grad_(True)
            proc.to_k_ip.weight.requires_grad_(True)
            proc.to_v_ip.weight.requires_grad_(True)
    trainable_params = list(obj_encoder.parameters()) + list(image_proj.parameters())
    for proc in unet.attn_processors.values():
        if isinstance(proc, IPAttnProcessor):
            trainable_params.append(proc.scale)
            trainable_params.extend(list(proc.to_k_ip.parameters()))
            trainable_params.extend(list(proc.to_v_ip.parameters()))
    print(f"[INFO] Trainable params: {sum(p.numel() for p in trainable_params)/1e6:.2f} M")
    return (vae, unet, tokenizer, text_encoder, noise_scheduler,
            vehicle_encoder, vehicle_transform, obj_encoder, image_proj, trainable_params)


def detect_nan_hook(grad):
    if torch.any(torch.isnan(grad)) or torch.any(torch.isinf(grad)):
        print("[FATAL] NaN/Inf gradient detected!")
        torch.save({"grad": grad}, "nan_grad.pth")
        raise RuntimeError("NaN/Inf gradient")
    return grad


def main():

    accelerator = Accelerator(mixed_precision="bf16", device_placement=True)
    device = accelerator.device
    set_seed()

    (vae, unet, tokenizer, text_encoder, noise_scheduler,
     vehicle_encoder, vehicle_transform, obj_encoder, image_proj, trainable_params) = load_all_models(device)

    dataset = VehicleDataset(ANNS_FILE)
    dataloader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4 if os.name == "posix" else 0, pin_memory=True, drop_last=True)

    optimizer = torch.optim.AdamW(
        trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999), eps=1e-8, foreach=False)

    # 计算总训练步数和预热步数（前5%步数用于预热）
    total_train_steps = TOTAL_EPOCHS * len(dataloader) if MAX_TRAIN_STEPS is None else MAX_TRAIN_STEPS
    warmup_steps = int(total_train_steps * 0.02)  # 预热5%的步数
    from transformers import get_linear_schedule_with_warmup
    lr_scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps
    )

    (vae, unet, text_encoder, obj_encoder, image_proj,
     optimizer, lr_scheduler, dataloader) = accelerator.prepare(
        vae, unet, text_encoder, obj_encoder, image_proj,
        optimizer, lr_scheduler, dataloader)

    # Register NaN/Inf gradient hooks on all trainable params
    for p in trainable_params:
        if p.requires_grad:
            p.register_hook(detect_nan_hook)

    # Checkpoint resume
    start_epoch = 0
    global_step = 0
    latest_ckpts = sorted(SAVE_DIR.glob("vehicle_model_epoch_*.pth"))
    if latest_ckpts:
        ckpt_path = latest_ckpts[-1]
        ckpt = torch.load(ckpt_path, map_location=device)
        accelerator.unwrap_model(obj_encoder).load_state_dict(ckpt["obj_encoder"])
        accelerator.unwrap_model(image_proj).load_state_dict(ckpt["image_proj"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "ip_attn_state" in ckpt:
            loaded_num = 0
            for name, proc in accelerator.unwrap_model(unet).attn_processors.items():
                if isinstance(proc, IPAttnProcessor) and name in ckpt["ip_attn_state"]:
                    proc.load_state_dict(ckpt["ip_attn_state"][name], strict=False)
                    loaded_num += 1
            print(f"[INFO] Resumed {loaded_num} IP attn processors")
        elif "ip_attn_scales" in ckpt:
            for name, proc in accelerator.unwrap_model(unet).attn_processors.items():
                if isinstance(proc, IPAttnProcessor) and name in ckpt["ip_attn_scales"]:
                    proc.scale.data = ckpt["ip_attn_scales"][name].to(device)
        start_epoch = ckpt["epoch"]
        global_step = ckpt.get("global_step", 0)
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        print(f"[INFO] Resumed from epoch={start_epoch} step={global_step}")

    # Training loop
    for epoch in range(start_epoch, TOTAL_EPOCHS):
        obj_encoder.train()
        image_proj.train()
        total_loss = total_diff_loss = total_id_loss = 0.0
        roi_selected = roi_total = 0.0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{TOTAL_EPOCHS}",
                    disable=not accelerator.is_main_process)
        for batch in pbar:
            images = batch["image"].to(device)
            images_roi = batch["image_roi"].to(device)
            id_emb_original = batch["id_emb"].to(device)
            box_fourier = batch["box_fourier"].to(device)
            type_onehot = batch["type_onehot"].to(device)

            roi_sel = (torch.rand(images.size(0), 1, 1, 1, device=device) < ROI_BRANCH_PROB).to(images.dtype)
            train_images = roi_sel * images_roi + (1.0 - roi_sel) * images
            roi_selected += roi_sel.sum().item()
            roi_total += roi_sel.numel()

            # VAE encode: no_grad is correct here - we are just computing latents,
            # not part of the ID loss gradient path.
            with torch.no_grad():
                latents = vae.encode(train_images).latent_dist.mean * 0.18215

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device)
            noisy_latents = noise_scheduler.add_noise(latents, noise, t)

            with torch.no_grad():
                text_inputs = tokenizer(
                    [""] * bsz, padding="do_not_pad", truncation=True, return_tensors="pt").to(device)
                text_embs = text_encoder(text_inputs.input_ids).last_hidden_state

            feat = obj_encoder(id_emb_original, box_fourier, type_onehot)
            ip_tokens = image_proj(feat)
            encoder_hidden_states = torch.cat([text_embs, ip_tokens], dim=1)

            noise_pred = unet(noisy_latents, t, encoder_hidden_states=encoder_hidden_states).sample
            noise_pred = torch.clamp(noise_pred, -10.0, 10.0)
            if torch.any(torch.isnan(noise_pred)) or torch.any(torch.isinf(noise_pred)):
                print(f"Step {global_step}: noise_pred NaN/Inf")
                exit()

            loss, diff_loss, id_loss = compute_loss(
                noise_pred, noise, noisy_latents, t, vae,
                vehicle_encoder, vehicle_transform, id_emb_original,
                noise_scheduler, accelerator, global_step, dataloader)

            accelerator.backward(loss)

            has_nan_inf = False
            for p in trainable_params:
                if p.grad is not None:
                    if torch.any(torch.isnan(p.grad)) or torch.any(torch.isinf(p.grad)):
                        has_nan_inf = True
                        break
            if has_nan_inf:
                if accelerator.is_main_process:
                    print(f"[FATAL] Step {global_step}: NaN/Inf gradient detected! Saving emergency checkpoint...")
                    # 保存紧急checkpoint
                    emergency_path = SAVE_DIR / f"emergency_ckpt_step_{global_step}.pth"
                    torch.save({
                        "obj_encoder": accelerator.unwrap_model(obj_encoder).state_dict(),
                        "image_proj": accelerator.unwrap_model(image_proj).state_dict(),
                        "global_step": global_step,
                        "loss": loss.item(),
                        "diff_loss": diff_loss.item(),
                        "id_loss": id_loss.item()
                    }, emergency_path)
                    print(f"[INFO] Emergency checkpoint saved to {emergency_path}")
                exit()  # 直接终止训练，避免继续恶化

            # Gradient monitoring every 1000 steps
            if global_step % 1000 == 0 and accelerator.is_main_process:
                grad_norms = {}
                raw_enc = accelerator.unwrap_model(obj_encoder)
                if raw_enc.id_proj.weight.grad is not None:
                    grad_norms["id_proj"] = raw_enc.id_proj.weight.grad.norm().item()
                if raw_enc.id_fusion_weight.grad is not None:
                    grad_norms["id_fusion"] = raw_enc.id_fusion_weight.grad.norm().item()
                scale_grads = [p.scale.grad.norm().item()
                               for p in accelerator.unwrap_model(unet).attn_processors.values()
                               if isinstance(p, IPAttnProcessor) and p.scale.grad is not None]
                if scale_grads:
                    grad_norms["avg_scale"] = sum(scale_grads) / len(scale_grads)
                print(f"[Step {global_step}] grad norms: {grad_norms}")
                print(f"[Step {global_step}] diff_loss={diff_loss.item():.4f} "
                      f"id_loss={id_loss.item():.4f}")

                logger.info(
                    f"Step {global_step} | "
                    f"Grad_Norms: {grad_norms} | "
                    f"Diff_Loss: {diff_loss.item():.4f} | "
                    f"ID_Loss: {id_loss.item():.4f}"
                )

            # Zero out NaN/Inf gradients before clipping
            for p in trainable_params:
                if p.grad is not None:
                    torch.nan_to_num_(p.grad, nan=0.0, posinf=1.0, neginf=-1.0)

            accelerator.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM)
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            total_diff_loss += diff_loss.item()
            total_id_loss += id_loss.item()
            global_step += 1

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "diff": f"{diff_loss.item():.4f}",
                "id": f"{id_loss.item():.4f}",
                "roi": f"{roi_sel.mean().item():.2f}"
            })

        n = max(len(dataloader), 1)
        roi_ratio = roi_selected / roi_total if roi_total > 0 else 0.0
        if accelerator.is_main_process:
            print(f"\n[EPOCH {epoch+1}] loss={total_loss/n:.4f} "
                  f"diff={total_diff_loss/n:.4f} id={total_id_loss/n:.4f} "
                  f"roi={roi_ratio:.3f}")
        n = max(len(dataloader), 1)
        roi_ratio = roi_selected / roi_total if roi_total > 0 else 0.0
        if accelerator.is_main_process:
            print(f"\n[EPOCH {epoch+1}] loss={total_loss/n:.4f} "
                  f"diff={total_diff_loss/n:.4f} id={total_id_loss/n:.4f} "
                  f"roi={roi_ratio:.3f}")
            
            # ==================== 新增代码开始 ====================
            # 获取当前学习率
            current_lr = lr_scheduler.get_last_lr()[0]
            
            # 记录 Epoch 关键指标到日志
            logger.info(
                f"Epoch {epoch+1}/{TOTAL_EPOCHS} | "
                f"Step {global_step} | "
                f"Loss: {total_loss/n:.4f} | "
                f"Diff_Loss: {total_diff_loss/n:.4f} | "
                f"ID_Loss: {total_id_loss/n:.4f} | "
                f"ROI_Ratio: {roi_ratio:.3f} | "
                f"LR: {current_lr:.2e}"
            )
        lr_scheduler.step()

        if accelerator.is_main_process:
            if (epoch + 1) % SAVE_INTERVAL == 0 or (epoch + 1) == TOTAL_EPOCHS:
                raw_unet = accelerator.unwrap_model(unet)
                save_dict = {
                    "obj_encoder": accelerator.unwrap_model(obj_encoder).state_dict(),
                    "image_proj": accelerator.unwrap_model(image_proj).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "ip_attn_state": {
                        name: proc.state_dict()
                        for name, proc in raw_unet.attn_processors.items()
                        if isinstance(proc, IPAttnProcessor)
                    },
                    "ip_attn_scales": {
                        name: proc.scale.data
                        for name, proc in raw_unet.attn_processors.items()
                        if isinstance(proc, IPAttnProcessor)
                    },
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "cross_attention_dim": unet.config.cross_attention_dim,
                    "num_tokens": NUM_TOKENS,
                    "lr_scheduler": lr_scheduler.state_dict(),
                }
                save_path = SAVE_DIR / f"vehicle_model_epoch_{epoch+1}.pth"
                torch.save(save_dict, save_path)
                print(f"[INFO] Saved checkpoint: {save_path}")


if __name__ == "__main__":
    main()

