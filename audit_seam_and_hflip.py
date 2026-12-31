"""Optional Phase 1 extras: (1) Horizontal-flip mirror test & (2) Circular-roll seam asymmetry test.

Test 1 (hflip_mirror):
  Compares the EXACT SAME content column when placed at grid col G-1 (orig image)
  vs grid col 0 (horizontally flipped image), and vice versa (orig col 0 vs hflip col G-1),
  plus interior control (G-2 vs 1). Evaluates both M1 predictor error (I-JEPA only) and
  M3 frozen target-encoder feature consistency / norm.

Test 2 (circular_seam):
  SphereShift-JEPA ERP seam analogue without needing external panoramic data.
  Circularly rolls each native 224x224 image horizontally by s*p px (s in {0, 1, 2, 4, 8}).
  Geometry treats the wrap symmetrically; I-JEPA's col W-1 hole breaks left-vs-right symmetry.
  Measures per-column predictor L1 error and cross-roll feature consistency (1 - cos)
  across the wrap seam (content col G-1 at grid col G-1 in s=0 vs grid col 0 in s=1).

Works on I-JEPA (M1+M3) and MAE ViT-H/14 control (M3 only via --model-type mae).
"""
import argparse
import json
import os
import random
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
IJEPA_ROOT = os.path.join(PROJECT_ROOT, "third_party", "ijepa")
if not os.path.isdir(IJEPA_ROOT):
    IJEPA_ROOT = os.path.join(SCRIPT_DIR, "third_party", "ijepa")
sys.path.insert(0, IJEPA_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import yaml

from audit_ijepa import IMAGENET_MEAN, IMAGENET_STD, list_images, build_models, load_weights
from audit_mae import load_mae_model, forward_patch_tokens


class NativeSquareDataset(Dataset):
    def __init__(self, paths, crop_size, synthetic=False):
        self.paths = paths
        self.crop_size = crop_size
        self.synthetic = synthetic

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.synthetic:
            g = torch.Generator()
            g.manual_seed(20000 + idx)
            im = torch.rand(3, self.crop_size, self.crop_size, generator=g)
        else:
            with Image.open(self.paths[idx]) as pil:
                pil = pil.convert("RGB").resize((self.crop_size, self.crop_size), Image.BICUBIC)
                im = TF.to_tensor(pil)
        return TF.normalize(im, IMAGENET_MEAN, IMAGENET_STD)


def make_col_strip_mask(G, c_start, width, device, B):
    """Vertical target strip covering columns [c_start .. c_start+width-1], inner rows 1..G-2."""
    # Using all rows 0..G-1 makes every column fully tested symmetrically;
    # keep rows 1..G-2 to avoid the bottom-row hole confounding the pure column seam test!
    rr, cc = np.meshgrid(np.arange(1, G - 1), np.arange(c_start, c_start + width), indexing="ij")
    tgt = np.zeros((G, G), dtype=bool)
    tgt[rr, cc] = True
    tgt_idx = torch.from_numpy((rr * G + cc).reshape(-1)).long().unsqueeze(0).repeat(B, 1).to(device)
    ctx_idx = torch.from_numpy(np.flatnonzero(~tgt.reshape(-1))).long().unsqueeze(0).repeat(B, 1).to(device)
    return ctx_idx, tgt_idx, (rr.reshape(-1), cc.reshape(-1))


def bootstrap_ci(vals, n_boot=10000, seed=0):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    m = v[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"mean": round(float(v.mean()), 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6), "n": int(v.size)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=["ijepa", "mae"], default="ijepa")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--strip-width", type=int, default=2, help="Width of vertical target strip for M1 seam/hflip test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.num_workers > 4:
        args.num_workers = 4
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.model_type == "ijepa":
        crop_size = int(cfg["data"]["crop_size"])
        patch_size = int(cfg["mask"]["patch_size"])
        G = crop_size // patch_size
        encoder, predictor, target_encoder = build_models(cfg, smoke_test=args.smoke_test)
        if not args.smoke_test:
            load_weights(encoder, predictor, target_encoder, args.ckpt)
        if use_bf16:
            encoder = encoder.to(dtype=torch.bfloat16)
            predictor = predictor.to(dtype=torch.bfloat16)
            target_encoder = target_encoder.to(dtype=torch.bfloat16)
        encoder.to(device).eval()
        predictor.to(device).eval()
        target_encoder.to(device).eval()
        D = encoder.embed_dim
    else:
        model, _ = load_mae_model(args.ckpt, model_name="vit_huge_patch14_224", smoke_test=args.smoke_test)
        crop_size = model.patch_embed.img_size[0]
        patch_size = model.patch_embed.patch_size[0]
        G = crop_size // patch_size
        if use_bf16:
            model = model.to(dtype=torch.bfloat16)
        model.to(device).eval()
        D = model.embed_dim

    if args.smoke_test:
        args.max_images = min(args.max_images, 8)
        args.batch_size = min(args.batch_size, 4)
        paths = [f"syn_{i}" for i in range(args.max_images)]
    else:
        paths = list_images(args.data_dir, args.max_images, args.seed)

    n_imgs = len(paths)
    ds = NativeSquareDataset(paths, crop_size, synthetic=args.smoke_test)
    loader = DataLoader(
        ds, batch_size=min(args.batch_size, n_imgs), shuffle=False,
        num_workers=0 if args.smoke_test else args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    sw = max(1, min(args.strip_width, G // 4))
    shifts = [0, 1, 2, 4, G // 2]

    # Accumulators
    # 1. Hflip mirror M1: orig strip at right (G-sw..G-1) vs hflip strip at left (0..sw-1) for exact same content cols!
    m1_orig_right = np.zeros((n_imgs,), dtype=np.float64)
    m1_flip_left = np.zeros((n_imgs,), dtype=np.float64)
    m1_orig_left = np.zeros((n_imgs,), dtype=np.float64)
    m1_flip_right = np.zeros((n_imgs,), dtype=np.float64)
    # Interior control (offset 1 inside border)
    m1_orig_r_ctrl = np.zeros((n_imgs,), dtype=np.float64)
    m1_flip_l_ctrl = np.zeros((n_imgs,), dtype=np.float64)
    # M3 raw norm orig vs hflip per col
    norm_orig_col = np.zeros((G,), dtype=np.float64)
    norm_flip_col = np.zeros((G,), dtype=np.float64)

    # 2. Circular-roll seam test: M3 cross-roll consistency (1-cos) for every content col c
    #    comparing s=0 (grid col c) vs s=1 (grid col (c+1)%G), inner rows 1..G-2.
    seam_xroll_cosd = np.zeros((n_imgs, G), dtype=np.float64)
    seam_xroll_all_shifts = np.zeros((len(shifts) - 1, G), dtype=np.float64)
    # Circular-roll M1 per-column L1 error (averaged across all shifts for true circular-symmetry average,
    # PLUS separately at s=0 and s=G//2 so seam content moves between edge and interior!)
    seam_m1_col_l1_sum = np.zeros((G,), dtype=np.float64)
    seam_m1_col_l1_cnt = np.zeros((G,), dtype=np.int64)
    seam_m1_right_col = np.zeros((n_imgs,), dtype=np.float64)
    seam_m1_left_col = np.zeros((n_imgs,), dtype=np.float64)

    # Precompute non-overlapping/sliding vertical strips covering all cols cleanly
    strip_starts = list(range(0, G, sw))
    if strip_starts[-1] + sw > G:
        strip_starts[-1] = G - sw

    t0 = time.time()
    offset = 0
    for b_idx, imgs in enumerate(loader):
        B = imgs.size(0)
        imgs = imgs.to(device, non_blocking=True)
        imgs_flip = torch.flip(imgs, dims=[-1])
        sl = slice(offset, offset + B)

        def encode_full(x):
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                hr = target_encoder(x) if args.model_type == "ijepa" else forward_patch_tokens(model, x)
            hr_f = hr.float()
            return hr_f, F.layer_norm(hr_f, (D,))

        hr_orig, h_orig = encode_full(imgs)
        hr_flip, h_flip = encode_full(imgs_flip)
        norm_orig_col += hr_orig.view(B, G, G, D).norm(dim=-1).mean(dim=1).sum(dim=0).cpu().numpy()
        norm_flip_col += hr_flip.view(B, G, G, D).norm(dim=-1).mean(dim=1).sum(dim=0).cpu().numpy()

        # Circular rolls: s in {1, 2, 4, G//2}
        h_rolls = {0: h_orig}
        for si, s in enumerate(shifts[1:]):
            x_r = torch.roll(imgs, shifts=s * patch_size, dims=-1)
            _, h_r = encode_full(x_r)
            h_rolls[s] = h_r
            # Content col c sits at grid col c in s=0 and grid col (c+s)%G in roll s
            fa = h_orig.view(B, G, G, D)[:, 1:-1, :, :]
            fb = torch.roll(h_r.view(B, G, G, D), shifts=-s, dims=2)[:, 1:-1, :, :]
            cosd = (1.0 - F.cosine_similarity(fa, fb, dim=-1)).mean(dim=1).cpu().numpy()  # (B, G)
            seam_xroll_all_shifts[si] += cosd.sum(axis=0)
            if s == 1:
                seam_xroll_cosd[sl] = cosd

        if args.model_type == "ijepa":
            def pred_strip_l1(x, h_tgt_full, c_start):
                ctx_i, tgt_i, (rr, cc) = make_col_strip_mask(G, c_start, sw, device, B)
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    zc = encoder(x, masks=[ctx_i])
                    zp = predictor(zc, masks_x=[ctx_i], masks=[tgt_i])
                ht = torch.gather(h_tgt_full, dim=1, index=tgt_i.unsqueeze(-1).expand(-1, -1, D))
                err = (zp.float() - ht).abs().mean(dim=-1).cpu().numpy()  # (B, K)
                return err, cc

            # Test 1: Hflip mirror (exact outer col G-1 vs col 0; exact content matched!)
            er, cc_r = pred_strip_l1(imgs, h_orig, G - sw)
            el_f, cc_lf = pred_strip_l1(imgs_flip, h_flip, 0)
            m1_orig_right[sl] = er[:, cc_r == (G - 1)].mean(axis=1)
            m1_flip_left[sl] = el_f[:, cc_lf == 0].mean(axis=1)

            el, cc_l = pred_strip_l1(imgs, h_orig, 0)
            er_f, cc_rf = pred_strip_l1(imgs_flip, h_flip, G - sw)
            m1_orig_left[sl] = el[:, cc_l == 0].mean(axis=1)
            m1_flip_right[sl] = er_f[:, cc_rf == (G - 1)].mean(axis=1)

            # Interior control: content col G-2 vs 1 (in strip offset 1 from border)
            er_c, cc_rc = pred_strip_l1(imgs, h_orig, G - sw - 1)
            el_cf, cc_lcf = pred_strip_l1(imgs_flip, h_flip, 1)
            m1_orig_r_ctrl[sl] = er_c[:, cc_rc == (G - 2)].mean(axis=1)
            m1_flip_l_ctrl[sl] = el_cf[:, cc_lcf == 1].mean(axis=1)

            # Test 2: Circular-roll M1 per-column profile across rolls {0, G//2}
            for s in (0, G // 2):
                xr = imgs if s == 0 else torch.roll(imgs, shifts=s * patch_size, dims=-1)
                hr = h_rolls[s]
                for cs in strip_starts:
                    es, ccs = pred_strip_l1(xr, hr, cs)
                    for col_v in np.unique(ccs):
                        sel = ccs == col_v
                        seam_m1_col_l1_sum[col_v] += es[:, sel].mean(axis=1).sum()
                        seam_m1_col_l1_cnt[col_v] += B
                        if col_v == G - 1:
                            seam_m1_right_col[sl] += es[:, sel].mean(axis=1) / 2.0
                        elif col_v == 0:
                            seam_m1_left_col[sl] += es[:, sel].mean(axis=1) / 2.0

        offset += B
        if (b_idx + 1) % max(1, len(loader) // 5) == 0 or (b_idx + 1) == len(loader):
            print(f"  [{offset}/{n_imgs}] {time.time() - t0:.1f}s", flush=True)

    norm_orig_col /= n_imgs
    norm_flip_col /= n_imgs
    seam_xroll_all_shifts /= n_imgs
    seam_m1_col_l1 = np.where(seam_m1_col_l1_cnt > 0, seam_m1_col_l1_sum / np.maximum(seam_m1_col_l1_cnt, 1), np.nan)

    np.savez_compressed(
        os.path.join(args.out_dir, "seam_hflip.npz"),
        norm_orig_col=norm_orig_col,
        norm_flip_col=norm_flip_col,
        seam_xroll_cosd=seam_xroll_cosd,
        seam_xroll_all_shifts=seam_xroll_all_shifts,
        shifts=np.array(shifts, dtype=np.int64),
        seam_m1_col_l1=seam_m1_col_l1,
        seam_m1_right_col=seam_m1_right_col,
        seam_m1_left_col=seam_m1_left_col,
        m1_orig_right=m1_orig_right,
        m1_flip_left=m1_flip_left,
        m1_orig_left=m1_orig_left,
        m1_flip_right=m1_flip_right,
        m1_orig_r_ctrl=m1_orig_r_ctrl,
        m1_flip_l_ctrl=m1_flip_l_ctrl,
    )

    # Summary with bootstrap 95% CIs
    n_boot = 500 if args.smoke_test else 10000
    summary = {
        "model_type": args.model_type,
        "config": os.path.basename(args.config),
        "n_images": n_imgs,
        "grid_size": G,
        "strip_width": sw,
        "elapsed_s": round(time.time() - t0, 2),
        "seam_xroll_s1_last_minus_first_cosd": bootstrap_ci(seam_xroll_cosd[:, G - 1] - seam_xroll_cosd[:, 0], n_boot, 1),
        "seam_xroll_s1_last_minus_interior_cosd": bootstrap_ci(seam_xroll_cosd[:, G - 1] - seam_xroll_cosd[:, 2:-2].mean(axis=1), n_boot, 2),
        "seam_xroll_s1_first_minus_interior_cosd": bootstrap_ci(seam_xroll_cosd[:, 0] - seam_xroll_cosd[:, 2:-2].mean(axis=1), n_boot, 3),
    }
    if args.model_type == "ijepa":
        summary["hflip_mirror_m1"] = {
            "orig_right_minus_flip_left": bootstrap_ci(m1_orig_right - m1_flip_left, n_boot, 4),
            "flip_right_minus_orig_left": bootstrap_ci(m1_flip_right - m1_orig_left, n_boot, 5),
            "combined_right_minus_left": bootstrap_ci(0.5 * ((m1_orig_right - m1_flip_left) + (m1_flip_right - m1_orig_left)), n_boot, 6),
            "ctrl_orig_rm2_minus_flip_l1": bootstrap_ci(m1_orig_r_ctrl - m1_flip_l_ctrl, n_boot, 7),
        }
        summary["circular_seam_m1"] = {
            "col_last_minus_col_first": bootstrap_ci(seam_m1_right_col - seam_m1_left_col, n_boot, 8),
            "col_l1_profile_mean": [round(float(x), 6) for x in seam_m1_col_l1],
        }

    with open(os.path.join(args.out_dir, "seam_hflip_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved seam/hflip results to {args.out_dir} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
