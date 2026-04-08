import os, sys, math, json, argparse, random
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import CLIPTextModel, CLIPTokenizer

"""
快速测试（跳过慢指标）：
python pred_with_vid_adapter.py \
    --ckpt ./saved_vehicle_model/adapter/vehicle_model_epoch_30.pth \
    --anns ./3drealcar_dataset/processed_output/anns_nested.json \
    --n_samples 50 \
    --prompt "a blue sedan running in a rainy day" \
    --negative_prompt "" \
    --guidance_scale 7.5 \
    --ddim_steps 50 \
    --output_dir ./generated_vehicle_images \
    --metrics_out ./eval_metrics.json
全量评估（不跳过任何指标）：
python pred_with_vid_adapter.py \
    --ckpt ./saved_vehicle_model/adapter/vehicle_model_epoch_30.pth \
    --anns ./3drealcar_dataset/processed_output/anns_nested.json \
    --n_samples 0 \
    --output_dir ./generated_vehicle_images_full \
    --metrics_out ./eval_metrics_full.json
"""
# ============================================================
# Constants  (must match train_vehicle_adapter_new.py exactly)
# ============================================================
NUM_BANDS   = 6
NUM_TOKENS  = 4
ID_EMB_DIM  = 3840
VEHICLE_TYPES = ["Sedan","Hatchback","SUV","MPV","Van","Truck","Special Car"]
type2idx = {v: i for i, v in enumerate(VEHICLE_TYPES)}
TYPE_ALIASES = {"Big Truck": "Truck", "Hetchback": "Hatchback"}

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

VEH_CFG = os.path.join(PROJECT_ROOT, "configs/VeRi/vit_transreid_stride_box_finetune.yml")
VEH_PTH = os.path.join(PROJECT_ROOT, "saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20_selected.pth")

# ============================================================
# Utilities
# ============================================================
def normalize_vehicle_type(t):
    if not isinstance(t, str): return "Special Car"
    t = t.strip()
    return TYPE_ALIASES.get(t, t) if t else "Special Car"

def get_type_onehot(type_str):
    t = normalize_vehicle_type(type_str)
    idx = type2idx.get(t, type2idx["Special Car"])
    return torch.eye(len(VEHICLE_TYPES))[idx].float()

def fourier_feats_sin_cos(box_coords: torch.Tensor, num_bands: int = NUM_BANDS):
    if box_coords.dim() == 1: box_coords = box_coords.unsqueeze(0)
    B = box_coords.shape[0]
    scales = (2 ** torch.arange(num_bands, device=box_coords.device).float()) * math.pi
    coords = torch.clamp(box_coords.unsqueeze(-1) * scales, -10*math.pi, 10*math.pi)
    fourier = torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1).view(B, -1)
    return fourier.squeeze(0) if B == 1 else fourier

# ============================================================
# Model Definitions  (identical to training script)
# ============================================================
class ObjectFeatEncoder(nn.Module):
    def __init__(self, id_dim=ID_EMB_DIM, box_dim=48, type_dim=7,
                 cross_attention_dim=768, nhead=8, num_layers=2):
        super().__init__()
        self.id_proj   = nn.Linear(id_dim, cross_attention_dim)
        self.box_proj  = nn.Linear(box_dim, cross_attention_dim)
        self.type_proj = nn.Linear(type_dim, cross_attention_dim)
        self.proj_norm = nn.LayerNorm(cross_attention_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cross_attention_dim, nhead=nhead,
            dim_feedforward=cross_attention_dim*4,
            batch_first=True, norm_first=True,
            dropout=0.1, activation="gelu", bias=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(cross_attention_dim)
        # NOTE: training initialises with tensor(0.0) -- must match exactly
        self.id_fusion_weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, id_emb, box_fourier, type_onehot):
        x_id   = self.id_proj(id_emb).unsqueeze(1)
        x_box  = self.box_proj(box_fourier).unsqueeze(1)
        x_type = self.type_proj(type_onehot).unsqueeze(1)
        tokens = self.proj_norm(torch.cat([x_id, x_box, x_type], dim=1))
        tokens = self.transformer_encoder(tokens)
        w = torch.sigmoid(self.id_fusion_weight)
        id_fused = w * x_id + (1 - w) * tokens[:, 0:1, :]
        tokens = torch.cat([id_fused, tokens[:, 1:, :]], dim=1)
        return F.normalize(self.final_norm(tokens), p=2, dim=-1, eps=1e-8)

class ImageProjModel(nn.Module):
    def __init__(self, cross_attention_dim=768, num_tokens=NUM_TOKENS):
        super().__init__()
        self.num_tokens = num_tokens
        self.cross_attention_dim = cross_attention_dim
        self.proj = nn.Sequential(
            nn.Linear(cross_attention_dim, cross_attention_dim * num_tokens),
            nn.GELU(),
            nn.Linear(cross_attention_dim * num_tokens, cross_attention_dim * num_tokens),
        )
        self.norm = nn.LayerNorm(cross_attention_dim)

    def forward(self, feat):
        B = feat.shape[0]
        ip = self.proj(feat.mean(dim=1)).view(B, self.num_tokens, self.cross_attention_dim)
        return self.norm(ip)

class IPAttnProcessor(nn.Module):
    def __init__(self, hidden_size, cross_attention_dim=768, scale=1.0, num_tokens=NUM_TOKENS):
        super().__init__()
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.num_tokens = num_tokens
        self.scale    = nn.Parameter(torch.tensor(scale))
        self.to_k_ip  = nn.Linear(cross_attention_dim, hidden_size, bias=False)
        self.to_v_ip  = nn.Linear(cross_attention_dim, hidden_size, bias=False)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, **kwargs):
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        B, seq_len, _ = hidden_states.shape
        device, dtype = hidden_states.device, hidden_states.dtype

        if encoder_hidden_states.shape[1] >= self.num_tokens:
            text_hs  = encoder_hidden_states[:, :-self.num_tokens, :]
            image_hs = encoder_hidden_states[:, -self.num_tokens:, :]
        else:
            text_hs  = encoder_hidden_states
            image_hs = torch.zeros(B, self.num_tokens, self.cross_attention_dim,
                                   device=device, dtype=dtype)

        self.to_k_ip.to(device=device, dtype=dtype)
        self.to_v_ip.to(device=device, dtype=dtype)

        query     = attn.head_to_batch_dim(attn.to_q(hidden_states)) * attn.scale
        k_text    = attn.head_to_batch_dim(attn.to_k(text_hs.to(dtype)))
        v_text    = attn.head_to_batch_dim(attn.to_v(text_hs.to(dtype)))
        scores_t  = torch.matmul(query, k_text.transpose(-2, -1))
        if attention_mask is not None:
            scores_t = scores_t + attention_mask[:, :text_hs.shape[1]].view(B,1,1,-1)
        probs_t   = F.softmax(scores_t, dim=-1)
        hs_text   = torch.matmul(probs_t, v_text)

        k_img     = attn.head_to_batch_dim(self.to_k_ip(image_hs.to(dtype)))
        v_img     = attn.head_to_batch_dim(self.to_v_ip(image_hs.to(dtype)))
        scores_i  = torch.matmul(query, k_img.transpose(-2, -1))
        probs_i   = F.softmax(scores_i, dim=-1)
        hs_img    = torch.matmul(probs_i, v_img)

        scale_sig = torch.clamp(torch.sigmoid(self.scale), 0.01, 1.0)
        hs = hs_text + scale_sig * hs_img
        hs = hs.transpose(1,2).contiguous().view(B, seq_len, self.hidden_size)
        hs = attn.to_out[0](hs)
        hs = attn.to_out[1](hs)
        return hs

def register_ip_attn(unet, num_tokens=NUM_TOKENS):
    attn_procs = {}
    for name in unet.attn_processors.keys():
        if "attn2" in name and name.endswith("processor"):
            if   name.startswith("mid_block"):   hs = unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):   hs = list(reversed(unet.config.block_out_channels))[int(name.split(".")[1])]
            elif name.startswith("down_blocks"): hs = unet.config.block_out_channels[int(name.split(".")[1])]
            else:                                 hs = unet.config.block_out_channels[0]
            attn_procs[name] = IPAttnProcessor(
                hidden_size=hs,
                cross_attention_dim=unet.config.cross_attention_dim,
                num_tokens=num_tokens)
        else:
            attn_procs[name] = AttnProcessor2_0()
    unet.set_attn_processor(attn_procs)
    return unet

# ============================================================
# Load ReID vehicle encoder (for IF metric)
# ============================================================
def load_vehicle_encoder(device):
    from config import cfg as reid_cfg
    from model import make_model
    reid_cfg.defrost()
    reid_cfg.merge_from_file(VEH_CFG)
    reid_cfg.freeze()
    ckpt = torch.load(VEH_PTH, map_location="cpu", weights_only=False)
    num_classes = 1730
    if isinstance(ckpt, dict):
        for k in ckpt:
            if "classifier" in k and "weight" in k:
                num_classes = ckpt[k].shape[0]; break
    cam_num  = 7 if reid_cfg.MODEL.SIE_CAMERA else 0
    view_num = 3 if reid_cfg.MODEL.SIE_VIEW   else 0
    model = make_model(reid_cfg, num_class=num_classes,
                       camera_num=cam_num, view_num=view_num)
    model.load_param(VEH_PTH)
    model = model.to(device).eval()
    for p in model.parameters(): p.requires_grad_(False)
    tf = transforms.Compose([
        transforms.Resize(reid_cfg.INPUT.SIZE_TEST, antialias=True),
        transforms.Normalize(mean=reid_cfg.INPUT.PIXEL_MEAN,
                             std=reid_cfg.INPUT.PIXEL_STD),
    ])
    return model, tf

@torch.no_grad()
def extract_reid_feat(model, tf, img_tensor, device):
    """img_tensor: [B,3,H,W] in [0,1]"""
    x = tf(img_tensor.to(device))
    cam  = torch.zeros(x.shape[0], dtype=torch.long, device=device)
    view = torch.zeros(x.shape[0], dtype=torch.long, device=device)
    feat = model(x=x, cam_label=cam, view_label=view)
    return F.normalize(feat, p=2, dim=1)

# ============================================================
# Main Predictor
# ============================================================
class VehicleAdapterPredictor:
    def __init__(self, ckpt_path: str, device=None, ddim_steps=50,
                 load_reid=True):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ddim_steps = ddim_steps
        dev = self.device

        print("[INFO] Loading SD1.5 base models...")
        self.vae = AutoencoderKL.from_pretrained(
            "runwayml/stable-diffusion-v1-5", subfolder="vae").to(dev).eval()
        self.unet = UNet2DConditionModel.from_pretrained(
            "runwayml/stable-diffusion-v1-5", subfolder="unet").to(dev).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        self.text_encoder = CLIPTextModel.from_pretrained(
            "openai/clip-vit-large-patch14").to(dev).eval()
        self.scheduler = DDIMScheduler.from_pretrained(
            "runwayml/stable-diffusion-v1-5", subfolder="scheduler")
        self.scheduler.set_timesteps(ddim_steps)

        print("[INFO] Initialising adapter...")
        self.obj_encoder = ObjectFeatEncoder().to(dev)
        self.image_proj  = ImageProjModel().to(dev)
        self.unet = register_ip_attn(self.unet)

        print(f"[INFO] Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        self.obj_encoder.load_state_dict(ckpt["obj_encoder"])
        self.image_proj.load_state_dict(ckpt["image_proj"])
        if "ip_attn_state" in ckpt:
            n_loaded = 0
            for name, proc in self.unet.attn_processors.items():
                if isinstance(proc, IPAttnProcessor) and name in ckpt["ip_attn_state"]:
                    proc.load_state_dict(ckpt["ip_attn_state"][name], strict=True)
                    n_loaded += 1
            print(f"[INFO] Loaded {n_loaded} IPAttnProcessor states")
        self.obj_encoder.eval()
        self.image_proj.eval()
        for p in list(self.obj_encoder.parameters()) + list(self.image_proj.parameters()):
            p.requires_grad_(False)

        self.reid_model = self.reid_tf = None
        if load_reid:
            print("[INFO] Loading ReID model for IF evaluation...")
            self.reid_model, self.reid_tf = load_vehicle_encoder(dev)

        # standard SD image transform
        self._to_tensor = transforms.ToTensor()
        print("[INFO] Predictor ready.")

    @torch.no_grad()
    def generate(self, id_emb: torch.Tensor, box_norm: torch.Tensor,
                 type_str: str, prompt: str = "",
                 negative_prompt: str = "blurry, low quality, distorted",
                 guidance_scale: float = 7.5,
                 init_latent: Optional[torch.Tensor] = None) -> Image.Image:
        """Generate one image. Returns PIL.Image."""
        dev = self.device
        self.scheduler.set_timesteps(self.ddim_steps)

        id_emb    = id_emb.unsqueeze(0).to(dev) if id_emb.dim()==1 else id_emb.to(dev)
        box_norm  = box_norm.unsqueeze(0).to(dev) if box_norm.dim()==1 else box_norm.to(dev)
        bf        = fourier_feats_sin_cos(box_norm)
        type_oh   = get_type_onehot(type_str).unsqueeze(0).to(dev)

        feat      = self.obj_encoder(id_emb, bf if bf.dim()==2 else bf.unsqueeze(0), type_oh)
        ip_tokens = self.image_proj(feat)                   # [1, num_tokens, 768]

        # text conditioning
        def encode_text(txt):
            inp = self.tokenizer([txt], padding="max_length",
                                 max_length=self.tokenizer.model_max_length,
                                 truncation=True, return_tensors="pt").to(dev)
            return self.text_encoder(inp.input_ids).last_hidden_state

        text_emb   = encode_text(prompt)
        enc_hs     = torch.cat([text_emb, ip_tokens], dim=1)
        if guidance_scale > 1.0:
            uncond_emb = encode_text(negative_prompt)
            uncond_hs  = torch.cat([uncond_emb, ip_tokens], dim=1)
            enc_hs     = torch.cat([uncond_hs, enc_hs])

        # initial latent
        if init_latent is not None:
            latents = init_latent.to(dev)
        else:
            latents = torch.randn((1, self.unet.config.in_channels, 64, 64), device=dev)
        latents = latents * self.scheduler.init_noise_sigma

        # denoising
        for t in self.scheduler.timesteps:
            inp = torch.cat([latents]*2) if guidance_scale>1.0 else latents
            inp = self.scheduler.scale_model_input(inp, t)
            noise_pred = self.unet(inp, t, encoder_hidden_states=enc_hs).sample
            if guidance_scale > 1.0:
                u, c = noise_pred.chunk(2)
                noise_pred = u + guidance_scale * (c - u)
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        # decode
        img = self.vae.decode(latents / 0.18215).sample
        img = ((img / 2 + 0.5).clamp(0,1).cpu().permute(0,2,3,1).numpy()[0] * 255).round().astype("uint8")
        return Image.fromarray(img)

    @torch.no_grad()
    def extract_reid_feat_from_pil(self, pil_img: Image.Image) -> torch.Tensor:
        assert self.reid_model is not None, "ReID model not loaded"
        t = self._to_tensor(pil_img.resize((256, 256))).unsqueeze(0)  # [1,3,256,256]
        return extract_reid_feat(self.reid_model, self.reid_tf, t, self.device)

# ============================================================
# Evaluation Metrics
# ============================================================

def compute_if_score(gen_feats: torch.Tensor,
                     ref_feats: torch.Tensor) -> float:
    """
    Identity Fidelity (IF):
    IF(I_g) = max_{I_r in G_ref} cos(f(I_g), f(I_r))
    Returns mean IF over all generated samples.
    """
    # gen_feats: [N_gen, D], ref_feats: [N_ref, D], both L2-normalised
    sim = gen_feats @ ref_feats.t()        # [N_gen, N_ref]
    max_sim = sim.max(dim=1).values        # [N_gen]
    return max_sim.mean().item()


def compute_roi_kid(real_feats: np.ndarray,
                    gen_feats:  np.ndarray,
                    n_bootstrap: int = 10,
                    degree: int = 2) -> Tuple[float, float]:
    """
    ROI-KID via polynomial-kernel MMD with bootstrap.
    k(a,b) = (a^T b + 1)^degree
    Returns (mean_kid, std_kid).
    """
    def poly_kernel_matrix(X, Y, d=degree):
        return (X @ Y.T + 1.0) ** d

    def mmd_unbiased(X, Y):
        n, m = len(X), len(Y)
        Kxx = poly_kernel_matrix(X, X)
        Kyy = poly_kernel_matrix(Y, Y)
        Kxy = poly_kernel_matrix(X, Y)
        np.fill_diagonal(Kxx, 0.0)
        np.fill_diagonal(Kyy, 0.0)
        return (Kxx.sum()/(n*(n-1)) + Kyy.sum()/(m*(m-1))
                - 2.0*Kxy.mean())

    n = min(len(real_feats), len(gen_feats))
    kids = []
    rng = np.random.default_rng(42)
    for _ in range(n_bootstrap):
        ri = rng.choice(len(real_feats), n, replace=False)
        gi = rng.choice(len(gen_feats),  n, replace=False)
        kids.append(mmd_unbiased(real_feats[ri], gen_feats[gi]))
    kids = np.array(kids)
    return float(kids.mean()), float(kids.std())


def compute_gsr(gen_images: List[Image.Image],
                conf_threshold: float = 0.5,
                area_threshold: float = 0.20) -> float:
    """
    Generation Success Rate (GSR):
    Uses torchvision Faster-RCNN (COCO-pretrained) as vehicle detector.
    "car" class_id = 3 in COCO.  Valid sample: conf >= 0.5 AND area >= 20%.
    """
    try:
        import torchvision
        detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights="DEFAULT").to("cuda" if torch.cuda.is_available() else "cpu").eval()
    except Exception as e:
        print(f"[WARN] GSR detector load failed: {e}")
        return float("nan")

    dev = next(detector.parameters()).device
    to_t = transforms.ToTensor()
    CAR_COCO_IDS = {3, 6, 8}   # car, bus, truck
    valid = 0
    with torch.no_grad():
        for img in tqdm(gen_images, desc="GSR detection"):
            t = to_t(img).unsqueeze(0).to(dev)
            out = detector(t)[0]
            H, W = img.height, img.width
            total_area = H * W
            found = False
            for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
                if label.item() not in CAR_COCO_IDS: continue
                if score.item() < conf_threshold:     continue
                x1,y1,x2,y2 = box.tolist()
                area = (x2-x1)*(y2-y1)
                if area / total_area >= area_threshold:
                    found = True; break
            if found: valid += 1
    return valid / max(len(gen_images), 1)


def extract_inception_feat(gen_images: List[Image.Image],
                           real_images: List[Image.Image],
                           device) -> Tuple[np.ndarray, np.ndarray]:
    """Extract InceptionV3 pool features for ROI-KID."""
    import torchvision
    inception = torchvision.models.inception_v3(
        weights="DEFAULT", transform_input=False, aux_logits=False)
    # use avgpool output
    inception.fc = nn.Identity()
    inception = inception.to(device).eval()
    preproc = transforms.Compose([
        transforms.Resize((299,299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3,[0.5]*3),
    ])
    def _feat(imgs):
        feats = []
        with torch.no_grad():
            for i in range(0, len(imgs), 8):
                batch = torch.stack([preproc(im) for im in imgs[i:i+8]]).to(device)
                feats.append(inception(batch).cpu().numpy())
        return np.concatenate(feats, axis=0)
    return _feat(gen_images), _feat(real_images)


# ============================================================
# Dataset loader helper
# ============================================================
def load_samples_from_anns(anns_file: str,
                           n_samples: Optional[int] = None,
                           seed: int = 42):
    """
    Parse anns_nested.json and return list of sample dicts:
      {id_emb, box_norm, type_str, image_path}
    """
    rng = random.Random(seed)
    data = json.load(open(anns_file, encoding="utf-8"))
    _emb_cache: Dict[str, dict] = {}

    def _load_emb(path_str, img_name):
        if path_str not in _emb_cache:
            p = Path(path_str)
            _emb_cache[path_str] = json.load(open(p)) if p.exists() else {}
        return _emb_cache[path_str].get(img_name)

    samples = []
    for node in data:
        recs = node if isinstance(node, list) else [node]
        for rec in recs:
            if not isinstance(rec, dict): continue
            img_raw = rec.get("image_path")
            box_raw = rec.get("box")
            id_ref  = rec.get("id_embedding")
            if not img_raw or not box_raw or not id_ref: continue

            img_name = Path(img_raw).name

            # resolve image path
            folder = Path(id_ref).stem.replace("_id_embedding", "")
            img_candidates = [
                Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images") / folder / img_raw,
                Path(anns_file).parent / img_raw,
            ]
            img_path = next((c for c in img_candidates if c.exists()), None)
            if img_path is None: continue

            emb_list = _load_emb(id_ref, img_name)
            if emb_list is None or len(emb_list) != ID_EMB_DIM: continue

            box = torch.tensor(box_raw, dtype=torch.float32)
            if box.numel() != 4: continue

            type_raw = rec.get("type")
            if isinstance(type_raw, dict): type_raw = type_raw.get("name", "")

            samples.append(dict(
                id_emb    = torch.tensor(emb_list, dtype=torch.float32),
                box_norm  = box,
                type_str  = str(type_raw or "Special Car"),
                image_path= img_path,
            ))

    print(f"[INFO] Parsed {len(samples)} valid samples from {anns_file}")
    if n_samples and n_samples < len(samples):
        rng.shuffle(samples)
        samples = samples[:n_samples]
    return samples

# ============================================================
# Main entry point
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser(description="Vehicle Adapter Inference + Evaluation")
    ap.add_argument("--ckpt", default="./saved_vehicle_model/adapter/vehicle_model_epoch_50.pth")
    ap.add_argument("--anns", default="./3drealcar_dataset/processed_output/anns_nested.json")
    ap.add_argument("--output_dir", default="./generated_vehicle_images")
    ap.add_argument("--n_samples", type=int, default=50,
                    help="Number of samples to generate (0 = all)")
    ap.add_argument("--prompt", default="a photo of a car on the road")
    ap.add_argument("--negative_prompt", default="blurry, low quality, distorted, deformed")
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--ddim_steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_gsr",   action="store_true", help="Skip GSR evaluation")
    ap.add_argument("--skip_kid",   action="store_true", help="Skip ROI-KID evaluation")
    ap.add_argument("--no_reid",    action="store_true", help="Skip loading ReID model (skip IF)")
    ap.add_argument("--metrics_out", default="./eval_metrics.json",
                    help="Path to save JSON evaluation results")
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load predictor
    predictor = VehicleAdapterPredictor(
        ckpt_path  = args.ckpt,
        device     = device,
        ddim_steps = args.ddim_steps,
        load_reid  = not args.no_reid,
    )

    # 2. Load samples
    n = args.n_samples if args.n_samples > 0 else None
    samples = load_samples_from_anns(args.anns, n_samples=n, seed=args.seed)
    if not samples:
        print("[ERROR] No valid samples found. Check --anns path.")
        return

    # 3. Generate images
    gen_images:  List[Image.Image]  = []
    real_images: List[Image.Image]  = []
    gen_feats:   List[torch.Tensor] = []
    ref_feats:   List[torch.Tensor] = []

    print("[INFO] Generating " + str(len(samples)) + " images...")
    for idx, s in enumerate(tqdm(samples, desc="Generating")):
        gen_img = predictor.generate(
            id_emb          = s["id_emb"],
            box_norm        = s["box_norm"],
            type_str        = s["type_str"],
            prompt          = args.prompt,
            negative_prompt = args.negative_prompt,
            guidance_scale  = args.guidance_scale,
        )
        save_path = output_dir / ("gen_%05d.png" % idx)
        gen_img.save(save_path)
        gen_images.append(gen_img)

        # load matching real image
        real_img = gen_img  # fallback
        try:
            real_img = Image.open(s["image_path"]).convert("RGB")
            real_images.append(real_img)
        except Exception as e:
            ip = str(s["image_path"])
            print("  [WARN] Could not load real image " + ip + ": " + str(e))
            real_images.append(gen_img)

        # extract ReID features
        if predictor.reid_model is not None:
            gf = predictor.extract_reid_feat_from_pil(gen_img)
            rf = predictor.extract_reid_feat_from_pil(real_img)
            gen_feats.append(gf)
            ref_feats.append(rf)

    print("[INFO] Generated " + str(len(gen_images)) + " images -> " + str(output_dir))

    # 4. Evaluate
    metrics = {}

    # --- IF ---
    if gen_feats and ref_feats:
        gen_feat_mat = torch.cat(gen_feats, dim=0)
        ref_feat_mat = torch.cat(ref_feats, dim=0)
        if_score = compute_if_score(gen_feat_mat, ref_feat_mat)
        metrics["IF"] = round(if_score, 6)
        print("[METRIC] Identity Fidelity (IF): " + "%.4f" % if_score)
    else:
        print("[METRIC] IF: skipped (ReID model not loaded)")

    # --- ROI-KID ---
    if not args.skip_kid and real_images:
        print("[METRIC] Computing ROI-KID (InceptionV3 features)...")
        try:
            gen_inc, real_inc = extract_inception_feat(gen_images, real_images, device)
            kid_mean, kid_std = compute_roi_kid(real_inc, gen_inc)
            metrics["ROI_KID_mean"] = round(float(kid_mean), 8)
            metrics["ROI_KID_std"]  = round(float(kid_std),  8)
            print("[METRIC] ROI-KID: %.6f +/- %.6f" % (kid_mean, kid_std))
        except Exception as e:
            print("[WARN] ROI-KID failed: " + str(e))

    # --- GSR ---
    if not args.skip_gsr:
        print("[METRIC] Computing GSR (vehicle detection)...")
        gsr = compute_gsr(gen_images)
        metrics["GSR"] = round(gsr, 6)
        print("[METRIC] GSR: %.4f  (%d/%d valid)" % (gsr, int(gsr*len(gen_images)), len(gen_images)))

    # --- save metrics ---
    metrics["n_generated"] = len(gen_images)
    metrics["ckpt"]        = str(args.ckpt)
    metrics["prompt"]      = args.prompt
    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    print("[INFO] Metrics saved to: " + str(args.metrics_out))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
