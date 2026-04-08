"""
删除冗余参数，仅仅保存ReID中推理需要的参数。
Strip optimizer/scheduler/criterion states from a TransReID checkpoint,
keeping only the model weights needed for inference.

Usage:
    python tools/strip_checkpoint.py \
        --input  saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20_selected.pth \
        --output saved_vehicle_model/reidModel/veri_vit_transreid_stride_box_finetune/transformer_20_inference.pth
"""

import argparse
import os
import torch


def strip_checkpoint(input_path: str, output_path: str) -> None:
    ck = torch.load(input_path, map_location="cpu", weights_only=False)

    if isinstance(ck, dict) and "model" in ck:
        state_dict = ck["model"]
        epoch = ck.get("epoch", "unknown")
        print(f"Loaded full checkpoint  (epoch={epoch})")
        print(f"Keys in checkpoint     : {list(ck.keys())}")
    else:
        # Already a bare state_dict
        state_dict = ck
        print("Input appears to be a bare state_dict already.")

    # Verify it is a proper state_dict (OrderedDict of tensors)
    n_params = len(state_dict)
    total_mb = sum(v.numel() * v.element_size() for v in state_dict.values()) / 1e6
    print(f"State-dict entries     : {n_params}")
    print(f"Approx size            : {total_mb:.1f} MB")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(state_dict, output_path)
    print(f"Saved inference weights: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Strip TransReID checkpoint to inference weights only")
    parser.add_argument("--input",  required=True, help="Path to full training checkpoint (.pth)")
    parser.add_argument("--output", required=True, help="Path for stripped inference weights (.pth)")
    args = parser.parse_args()

    strip_checkpoint(args.input, args.output)
