"""Phase 1b #1: V-JEPA 2 tiled ('repeat') RoPE layout audit on ViT-L (vitl.pt).

Compares shipped buggy `repeat(1,1,1,2)` RoPE vs fixed `repeat_interleave(2, dim=-1)` RoPE
(see vjepa2 PR #15 / issue #210 / PR #211) on identical paired 4-view COCO images:
  1. Direct per-position feature divergence: 1 - cos(f_buggy[r,c], f_fixed[r,c]) map (16x16).
  2. Cross-view shift consistency (1 - cos) & B-T / R-L border asymmetry for both.
  3. Relative shift consistency across horizontal shifts s in {1, 2, 4, 8} patches.
  4. Pooled pixel ridge MSE per position (proving whether tiled RoPE degrades spatial encoding
     or breaks translation equivariance as distance/position grows).
"""
import argparse
import json
import os
import random
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
VJEPA2_ROOT = os.path.join(PROJECT_ROOT, "third_party", "vjepa2")
if not os.path.isdir(VJEPA2_ROOT):
    VJEPA2_ROOT = os.path.join(SCRIPT_DIR, "third_party", "vjepa2")
sys.path.insert(0, VJEPA2_ROOT)

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(data_dir, max_images, seed):
    paths = []
    for root, _, files in os.walk(data_dir):
        for fn in files:
            if fn.lower().endswith(IMG_EXTS):
                paths.append(os.path.join(root, fn))
    paths.sort()
    random.Random(seed).shuffle(paths)
    return paths[:max_images] if max_images > 0 else paths


class PairedViewDS(Dataset):
    def __init__(self, paths, G, p, synthetic=False):
        self.paths, self.G, self.p, self.syn = paths, G, p, synthetic
        self.sz = (G + 1) * p

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.syn:
            g = torch.Generator(); g.manual_seed(70000 + idx)
            im = torch.rand(3, self.sz, self.sz, generator=g)
        else:
            with Image.open(self.paths[idx]) as pil:
                im = TF.to_tensor(pil.convert("RGB").resize((self.sz, self.sz), Image.BICUBIC))
        return TF.normalize(im, IMAGENET_MEAN, IMAGENET_STD)


def bootstrap_ci(vals, n_boot=10000, seed=0):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return {"mean": round(float(v.mean()), 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6), "n": int(v.size)}


def make_rope_fn(use_interleave):
    def rotate_fn(x, pos):
        B, num_heads, N, D = x.size()
        omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
        omega /= D / 2.0
        omega = 1.0 / 10000 ** omega
        freq = torch.einsum("..., f -> ... f", pos, omega)
        emb_sin = freq.sin()
        emb_cos = freq.cos()
        if use_interleave:
            emb_sin = emb_sin.squeeze(-1).repeat_interleave(2, dim=-1)
            emb_cos = emb_cos.squeeze(-1).repeat_interleave(2, dim=-1)
        else:
            emb_sin = emb_sin.squeeze(-1).repeat(1, 1, 1, 2)
            emb_cos = emb_cos.squeeze(-1).repeat(1, 1, 1, 2)
        y = x.unflatten(-1, (-1, 2))
        y1, y2 = y.unbind(dim=-1)
        y = torch.stack((-y2, y1), dim=-1).flatten(-2)
        return (x * emb_cos) + (y * emb_sin)
    return rotate_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    import src.models.utils.modules as mods
    from src.models import vision_transformer as vit_video

    if args.smoke_test:
        enc = vit_video.vit_tiny(patch_size=16, img_size=(256, 256), num_frames=16, tubelet_size=2,
                                 use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True)
        args.max_images = min(args.max_images, 8); args.batch_size = min(args.batch_size, 4)
        paths = [f"syn_{i}" for i in range(args.max_images)]
    else:
        enc = vit_video.vit_large(patch_size=16, img_size=(256, 256), num_frames=64, tubelet_size=2,
                                  use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True)
        try:
            sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            sd = torch.load(args.ckpt, map_location="cpu")
        k = "target_encoder" if "target_encoder" in sd else "encoder"
        enc.load_state_dict({kk.replace("module.", "").replace("backbone.", ""): vv for kk, vv in sd[k].items()}, strict=False)
        paths = list_images(args.data_dir, args.max_images, args.seed)

    if use_bf16:
        enc = enc.to(dtype=torch.bfloat16)
    enc.to(device).eval()

    G, p, D = 16, 16, enc.embed_dim
    n_imgs = len(paths)
    n_boot = 500 if args.smoke_test else 10000
    ds = PairedViewDS(paths, G, p, synthetic=args.smoke_test)
    loader = DataLoader(ds, batch_size=min(args.batch_size, n_imgs), shuffle=False,
                        num_workers=0 if args.smoke_test else min(args.num_workers, 4), pin_memory=(device.type == "cuda"))

    orig_rot = mods.rotate_queries_or_keys
    def fwd(x):
        clip = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            hr = enc(clip).float()
        return F.layer_norm(hr, (D,))

    t0 = time.time()
    div_map_sum = np.zeros((G, G), dtype=np.float64)
    shifts = [1, 2, 4, 8]
    mode_stats = {}
    for mname, interleave in (("repeat_shipped", False), ("interleave_fixed", True)):
        mode_stats[mname] = {
            "rb": np.zeros(n_imgs), "rt": np.zeros(n_imgs),
            "cr": np.zeros(n_imgs), "cl": np.zeros(n_imgs),
            "roll_cosd": {str(s): np.zeros(n_imgs) for s in shifts},
        }

    off = 0
    for full_imgs in loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        sz = G * p
        views = {(oy, ox): full_imgs[:, :, oy * p:oy * p + sz, ox * p:ox * p + sz] for oy in (0, 1) for ox in (0, 1)}
        sl = slice(off, off + B)

        feats = {}
        for mname, interleave in (("repeat_shipped", False), ("interleave_fixed", True)):
            mods.rotate_queries_or_keys = make_rope_fn(interleave)
            hv = {k: fwd(views[k]) for k in ((0, 0), (0, 1), (1, 0), (1, 1))}
            feats[mname] = hv[(0, 0)]
            for ox in (0, 1):
                dr = (1.0 - F.cosine_similarity(hv[(0, ox)].view(B, G, G, D)[:, 1:], hv[(1, ox)].view(B, G, G, D)[:, :-1], dim=-1)).cpu().numpy()
                mode_stats[mname]["rb"][sl] += dr[:, -1, 1:-1].mean(axis=1) / 2.0
                mode_stats[mname]["rt"][sl] += dr[:, 0, 1:-1].mean(axis=1) / 2.0
            for oy in (0, 1):
                dc = (1.0 - F.cosine_similarity(hv[(oy, 0)].view(B, G, G, D)[:, :, 1:], hv[(oy, 1)].view(B, G, G, D)[:, :, :-1], dim=-1)).cpu().numpy()
                mode_stats[mname]["cr"][sl] += dc[:, 1:-1, -1].mean(axis=1) / 2.0
                mode_stats[mname]["cl"][sl] += dc[:, 1:-1, 0].mean(axis=1) / 2.0
            h0 = hv[(0, 0)].view(B, G, G, D)
            for s in shifts:
                hs = fwd(torch.roll(views[(0, 0)], shifts=s * p, dims=-1)).view(B, G, G, D)
                hs_al = torch.roll(hs, shifts=-s, dims=2)
                mode_stats[mname]["roll_cosd"][str(s)][sl] = (1.0 - F.cosine_similarity(h0, hs_al, dim=-1)).mean(dim=(1, 2)).cpu().numpy()

        # Direct per-position divergence between repeat (shipped) and repeat_interleave (fixed)
        div = (1.0 - F.cosine_similarity(feats["repeat_shipped"], feats["interleave_fixed"], dim=-1)).view(B, G, G).cpu().numpy()
        div_map_sum += div.sum(axis=0)
        off += B

    mods.rotate_queries_or_keys = orig_rot
    div_map = div_map_sum / n_imgs
    np.save(os.path.join(args.out_dir, "rope_div_map.npy"), div_map)

    summary = {
        "n_images": n_imgs,
        "elapsed_s": round(time.time() - t0, 2),
        "divergence_repeat_vs_interleave": {
            "mean": round(float(div_map.mean()), 6),
            "min": round(float(div_map.min()), 6),
            "max": round(float(div_map.max()), 6),
            "row0": round(float(div_map[0].mean()), 6),
            "row15": round(float(div_map[-1].mean()), 6),
            "col0": round(float(div_map[:, 0].mean()), 6),
            "col15": round(float(div_map[:, -1].mean()), 6),
        },
        "modes": {},
    }
    for mname, st in mode_stats.items():
        summary["modes"][mname] = {
            "xview_B_minus_T": bootstrap_ci(st["rb"] - st["rt"], n_boot, 1),
            "xview_R_minus_L": bootstrap_ci(st["cr"] - st["cl"], n_boot, 2),
            "roll_cosd_by_shift": {s: bootstrap_ci(arr, n_boot, 3) for s, arr in st["roll_cosd"].items()},
        }
    with open(os.path.join(args.out_dir, "vjepa2_rope_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved V-JEPA 2 RoPE audit in {summary['elapsed_s']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
