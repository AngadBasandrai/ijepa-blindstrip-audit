"""Slim down an official Meta I-JEPA checkpoint (.pth.tar) for inference on a 10 GB MIG slice.

Extracts `encoder`, `predictor`, and `target_encoder`, strips DDP `module.` prefixes,
optionally casts floating tensors to bf16, verifies state_dict compatibility against the
YAML-configured model, and saves a compact `.pt` file.

Runs on CPU only (safe for cpuq or local machine).
"""
import argparse
import os
import sys
import yaml
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
IJEPA_ROOT = os.path.join(PROJECT_ROOT, "third_party", "ijepa")
if not os.path.isdir(IJEPA_ROOT):
    IJEPA_ROOT = os.path.join(SCRIPT_DIR, "third_party", "ijepa")
sys.path.insert(0, IJEPA_ROOT)

import src.models.vision_transformer as vit


def strip_module_prefix(state_dict):
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def cast_state_dict(state_dict, dtype):
    if dtype is None:
        return state_dict
    out = {}
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point():
            out[k] = v.to(dtype=dtype)
        else:
            out[k] = v
    return out


def build_models_from_cfg(cfg):
    crop_size = int(cfg["data"]["crop_size"])
    patch_size = int(cfg["mask"]["patch_size"])
    model_name = cfg["meta"]["model_name"]
    pred_depth = int(cfg["meta"]["pred_depth"])
    pred_emb_dim = int(cfg["meta"]["pred_emb_dim"])

    encoder = vit.__dict__[model_name](img_size=[crop_size], patch_size=patch_size)
    target_encoder = vit.__dict__[model_name](img_size=[crop_size], patch_size=patch_size)
    predictor = vit.__dict__["vit_predictor"](
        num_patches=encoder.patch_embed.num_patches,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=pred_emb_dim,
        depth=pred_depth,
        num_heads=encoder.num_heads,
    )
    return encoder, predictor, target_encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to ijepa YAML config")
    parser.add_argument("--in-ckpt", required=True, help="Path to official .pth.tar checkpoint")
    parser.add_argument("--out-ckpt", required=True, help="Output path for slim .pt checkpoint")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = parser.parse_args()

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    in_mb = os.path.getsize(args.in_ckpt) / (1024 ** 2)
    print(f"Loading checkpoint {args.in_ckpt} ({in_mb:.1f} MiB) on CPU...", flush=True)
    # Official Meta .pth.tar checkpoints contain non-tensor metadata (epoch, opt, etc.)
    try:
        ckpt = torch.load(args.in_ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(args.in_ckpt, map_location="cpu")
    print(f"Checkpoint keys: {sorted(ckpt.keys())}", flush=True)

    missing_keys = [k for k in ("encoder", "predictor", "target_encoder") if k not in ckpt]
    if missing_keys:
        raise KeyError(f"Missing required keys in checkpoint: {missing_keys}")

    enc_sd = cast_state_dict(strip_module_prefix(ckpt["encoder"]), dtype)
    pred_sd = cast_state_dict(strip_module_prefix(ckpt["predictor"]), dtype)
    tgt_sd = cast_state_dict(strip_module_prefix(ckpt["target_encoder"]), dtype)

    # Verify strict load against config-built architecture
    encoder, predictor, target_encoder = build_models_from_cfg(cfg)
    for name, mod, sd in (
        ("encoder", encoder, enc_sd),
        ("predictor", predictor, pred_sd),
        ("target_encoder", target_encoder, tgt_sd),
    ):
        msg = mod.load_state_dict(sd, strict=True)
        n_params = sum(p.numel() for p in mod.parameters())
        print(f"  Verified {name}: {n_params/1e6:.2f}M params | {msg}", flush=True)

    out = {
        "encoder": enc_sd,
        "predictor": pred_sd,
        "target_encoder": tgt_sd,
        "meta": {
            "epoch": ckpt.get("epoch"),
            "batch_size": ckpt.get("batch_size"),
            "world_size": ckpt.get("world_size"),
            "loss": float(ckpt["loss"]) if ckpt.get("loss") is not None else None,
            "dtype": args.dtype,
            "config_model_name": cfg["meta"]["model_name"],
            "crop_size": int(cfg["data"]["crop_size"]),
            "patch_size": int(cfg["mask"]["patch_size"]),
            "pred_depth": int(cfg["meta"]["pred_depth"]),
            "pred_emb_dim": int(cfg["meta"]["pred_emb_dim"]),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_ckpt)), exist_ok=True)
    torch.save(out, args.out_ckpt)
    out_mb = os.path.getsize(args.out_ckpt) / (1024 ** 2)
    print(f"Saved slim checkpoint {args.out_ckpt} ({out_mb:.1f} MiB, {in_mb/out_mb:.2f}x smaller).", flush=True)


if __name__ == "__main__":
    main()
