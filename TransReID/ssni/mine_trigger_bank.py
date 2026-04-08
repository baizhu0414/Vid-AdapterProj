import sys, os

_DB = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Dreambooth-Stable-Diffusion"))
for _p in [_DB, os.path.join(_DB, "taming-transformers")]:
    if os.path.exists(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from omegaconf import OmegaConf
from transformers import CLIPModel, CLIPProcessor
from typing import List, Tuple
from ldm.util import instantiate_from_config

# SSNI trigger bank mining from existing SD-generated images.
# Ref: Crystal Ball https://arxiv.org/pdf/2406.01970
#
# Design:
#   The original x_T (initial noise) is lost after generation.
#   We use the LDM model's encode_first_stage() + get_first_stage_encoding()
#   to project each image back to latent space [4, 64, 64].
#   This mirrors how stable_txt2img.py calls decode_first_stage() for decoding,
#   and works correctly for both AutoencoderKL and VQModel first-stage types.
#   The resulting latents are semantically rich, correctly scaled, and
#   same-shaped as the diffusion initial noise -- ideal trigger patch sources.

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])


def normalize_coords_to_pixel(box, latent_size=(64, 64)):
    H, W = latent_size
    x1, y1 = max(0, int(box[0]*W)), max(0, int(box[1]*H))
    x2, y2 = min(W, int(box[2]*W)), min(H, int(box[3]*H))
    return x1, y1, x2, y2


def load_ldm_model(config_path, ckpt_path, device):
    '''Load full LDM model identical to stable_txt2img.py.
    We keep the full model (not just VAE) because encode_first_stage()
    handles both AutoencoderKL and VQModel transparently.
    '''
    config = OmegaConf.load(config_path)
    pl_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "global_step" in pl_sd:
        print(f"[INFO] global_step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if m: print(f"[WARN] {len(m)} missing keys")
    if u: print(f"[WARN] {len(u)} unexpected keys")
    model = model.to(device).eval()
    del pl_sd, sd
    torch.cuda.empty_cache()
    return model


@torch.no_grad()
def encode_images_to_latents(model, image_paths, device, batch_size=8):
    '''Encode images to latents via model.encode_first_stage().
    Uses get_first_stage_encoding() which applies scale_factor and
    samples/quantizes correctly for both KL and VQ first-stage models.
    Mirrors the decode_first_stage() call in stable_txt2img.py.
    '''
    latents = []
    for i in tqdm(range(0, len(image_paths), batch_size), desc="VAE encode"):
        batch = [
            IMG_TRANSFORM(Image.open(p).convert("RGB"))
            for p in image_paths[i:i+batch_size]
        ]
        x = torch.stack(batch).to(device)
        z = model.get_first_stage_encoding(model.encode_first_stage(x))
        latents.extend([z[j].cpu() for j in range(z.shape[0])])
    return latents


def mine_trigger_bank_from_images(
    image_dir,
    config_path,
    ckpt_path,
    prompt="a blue sedan",
    save_path=Path("./trigger_bank.pt"),
    top_ratio=0.50,
    clip_model_name="openai/clip-vit-base-patch32",
    patch_size=32,
    car_box=None,
    road_box=None,
    bg_box=None,
    batch_size=8,
):
    '''Mine trigger patches from existing SD-generated images via VAE encoding.'''
    car_box  = car_box  or [0.2, 0.25, 0.8, 0.75]
    road_box = road_box or [0.0, 0.40, 1.0, 1.00]
    bg_box   = bg_box   or [0.0, 0.00, 1.0, 0.40]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_dir = Path(image_dir)
    image_paths = sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg"))
    assert image_paths, f"No images found in {image_dir}"
    print(f"[INFO] {len(image_paths)} images in {image_dir}")

    # ------------------------------------------------------------------
    # Step 1: CLIP percentile filtering
    # Keep only the top top_ratio fraction of images by CLIP score.
    # Using two-text softmax: [prompt_positive, prompt_negative],
    # score = P(positive), which is a calibrated quality proxy.
    # ------------------------------------------------------------------
    print(f"\n[STEP 1] CLIP scoring {len(image_paths)} images...")
    clip_m = CLIPModel.from_pretrained(clip_model_name, torch_dtype=torch.float16).to(device)
    clip_m.eval()
    clip_p = CLIPProcessor.from_pretrained(clip_model_name)
    neg = "low quality, blurry, bad image"
    scored = []
    with torch.no_grad():
        for idx, ip in enumerate(image_paths):
            img = Image.open(ip).convert("RGB")
            inp = clip_p(text=[prompt, neg], images=img, return_tensors="pt", padding=True)
            inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                   for k, v in inp.items()}
            score = clip_m(**inp).logits_per_image.softmax(dim=1)[0, 0].item()
            scored.append((score, ip))
            if (idx+1) % 20 == 0 or (idx+1) == len(image_paths):
                print(f"  scored {idx+1}/{len(image_paths)}")
    scored.sort(key=lambda x: x[0], reverse=True)
    keep_n = max(1, int(len(scored) * top_ratio))
    best_paths = [p for _, p in scored[:keep_n]]
    print(f"[STEP 1] Kept {keep_n}/{len(scored)}, "
          f"score [{scored[keep_n-1][0]:.4f}, {scored[0][0]:.4f}]")
    del clip_m
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Step 2: VAE encode selected images -> latents [4, 64, 64]
    # encode_first_stage + get_first_stage_encoding is the correct API:
    # it handles scale_factor internally and works for both KL and VQ.
    # ------------------------------------------------------------------
    print(f"\n[STEP 2] Encoding {keep_n} images to latents...")
    model = load_ldm_model(config_path, ckpt_path, device)
    latents = encode_images_to_latents(model, best_paths, device, batch_size)
    del model
    torch.cuda.empty_cache()
    print(f"[STEP 2] Done. shape={latents[0].shape}")

    # ------------------------------------------------------------------
    # Step 3: Extract three-region patches from latents
    # Each latent [4,64,64] is cropped by the region box and resized
    # to patch_size x patch_size. These patches carry the semantic
    # structure of each region (car body / road surface / background sky)
    # and will be used to initialise the diffusion noise at generation time.
    # ------------------------------------------------------------------
    print("\n[STEP 3] Extracting region patches...")
    bank = {"car": [], "road": [], "bg": []}
    for latent in latents:
        ls = (latent.shape[1], latent.shape[2])
        for key, box in [("car", car_box), ("road", road_box), ("bg", bg_box)]:
            x1, y1, x2, y2 = normalize_coords_to_pixel(box, ls)
            if x2 <= x1 or y2 <= y1:
                print(f"  [WARN] {key} box degenerate, skip")
                continue
            patch = F.interpolate(
                latent[:, y1:y2, x1:x2].clone().unsqueeze(0).float(),
                size=(patch_size, patch_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            bank[key].append(patch.cpu())
    for key in bank:
        if not bank[key]:
            raise ValueError(f"No patches for {key!r}. Check box coords.")

    # ------------------------------------------------------------------
    # Step 4: Save trigger bank
    # ------------------------------------------------------------------
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, save_path)
    print(f"\n[STEP 4] Saved: {save_path}")
    for k, v in bank.items():
        print(f"  {k}: {len(v)} patches, shape={v[0].shape}")
    return bank


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir",
        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/Dreambooth-Stable-Diffusion/data/blue-sedan-regu")
    ap.add_argument("--config",
        default=os.path.join(_DB, "configs/stable-diffusion/v1-inference.yaml"))
    ap.add_argument("--ckpt",
        default=os.path.join(_DB, "logs/2026-03-19T07-04-38_BlueSedan/ckpts/epoch=000002.ckpt"))
    ap.add_argument("--prompt",     default="a blue sedan")
    ap.add_argument("--save_path",  default="./trigger_bank.pt")
    ap.add_argument("--top_ratio",  type=float, default=0.50)
    ap.add_argument("--patch_size", type=int,   default=32)
    ap.add_argument("--batch_size", type=int,   default=8)
    a = ap.parse_args()
    mine_trigger_bank_from_images(
        image_dir=Path(a.image_dir),
        config_path=a.config,
        ckpt_path=a.ckpt,
        prompt=a.prompt,
        save_path=Path(a.save_path),
        top_ratio=a.top_ratio,
        patch_size=a.patch_size,
        batch_size=a.batch_size,
    )
