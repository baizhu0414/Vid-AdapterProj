# ------------------------ TransReID: config / transforms / model / extract ------------------------
import yaml
from model.backbones.vit_pytorch import TransReID  # 你已有的导入
import torch
import torch.nn as nn
from PIL import Image

def load_config(config_path: str):
    """加载 yaml 配置并把 dict 转成可属性访问对象（与你给出的实现一致）"""
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    class ConfigDict(dict):
        def __getattr__(self, key):
            return self[key]
        def __setattr__(self, key, value):
            self[key] = value
    cfg = ConfigDict(cfg)
    def recursive_convert(d):
        for k, v in list(d.items()):
            if isinstance(v, dict):
                d[k] = ConfigDict(v)
                recursive_convert(d[k])
    recursive_convert(cfg)
    return cfg

def build_transforms(cfg):
    """
    构建用于 vehicle encoder 的 transform。
    输出 transform 会把 PIL -> tensor，并做 normalize，尺寸为 cfg.INPUT.SIZE_TEST（例如 [256,256] 或 [256,128]）
    """
    normalize_transform = T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    size = tuple(cfg.INPUT.SIZE_TEST)
    test_transforms = T.Compose([
        T.Resize(size),
        T.ToTensor(),
        normalize_transform,
    ])
    return test_transforms

def build_model(cfg, weight_path: str, device=torch.device("cuda")):
    """
    构建 TransReID 并加载权重。
    返回 model（eval 模式），以及 embed_dim（::MATH_PLACEHOLDER_4::）。
    """
    # 注意: cfg.INPUT.SIZE_TEST 可能是 [256,128] 表示 (H,W)
    model = TransReID(
        img_size=cfg.INPUT.SIZE_TEST,
        patch_size=16,
        stride_size=cfg.MODEL.STRIDE_SIZE,
        in_chans=3,
        num_classes=0,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        camera=7 if cfg.MODEL.SIE_CAMERA else 0,
        view=3 if cfg.MODEL.SIE_VIEW else 2,
        drop_path_rate=0.,
        norm_layer=nn.LayerNorm,
        local_feature=False,
        sie_xishu=cfg.MODEL.SIE_COE if hasattr(cfg.MODEL, 'SIE_COE') else 1.0
    )
    # load checkpoint
    checkpoint = torch.load(weight_path, map_location='cpu')
    # checkpoint might be dict with 'state_dict' key
    state_dict = checkpoint.get('state_dict', checkpoint)
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
    model.load_state_dict(new_state, strict=False)
    model = model.to(device)
    model.eval()
    # embed dim: 模型最后返回特征维度，通常为 768
    D_id = 768
    return model, D_id

def extract_feature_from_pil_transreid(pil_img: Image.Image, model, transform, cfg):
    """
    使用 TransReID 对 PIL 图片提取 embedding。
    输入:
      - pil_img: PIL.Image
      - model: TransReID 模型 (eval, on device)
      - transform: transform pipeline produced by build_transforms(cfg)
      - cfg: config, 用于 FEAT_NORM
    输出:
      - feat_tensor: torch.Tensor, shape [1, D_id], dtype float32, device CPU (or GPU if not detached)
      - feat_np: numpy array [D_id]
    注意:
      model 调用方式与你给出的一致: model(x=img_tensor, cam_label, view_label)
      cam_label/view_label 在没有信息时设为 0。
      若 cfg.TEST.FEAT_NORM == 'yes' 执行 L2 归一化。
    """
    img = pil_img.convert("RGB")
    img_t = transform(img).unsqueeze(0).to(next(model.parameters()).device)  # [1,3,H,W]
    with torch.no_grad():
        feat = model(x=img_t, cam_label=torch.tensor([0]).to(img_t.device), view_label=torch.tensor([0]).to(img_t.device))
        # feat shape: [1, D_id]
    if hasattr(cfg, "TEST") and cfg.TEST.get("FEAT_NORM", "yes") == 'yes':
        feat = F.normalize(feat, p=2, dim=1)
    feat_np = feat.cpu().numpy().squeeze()
    return feat, feat_np