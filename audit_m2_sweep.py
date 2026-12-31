"""Wave 2: (1) Location-aware M2 context ablation sweep & (2) M1 target-scale sweep.

Part 1 (m2_sweep):
  For 5 target block placements (center, top, bottom, left, right) x 4 contexts
  (full, drop_last, drop_first, drop_second_last), measures per-image predictor L1/cosd
  to map exactly WHEN including never-trained row/col H-1/W-1 tokens helps vs hurts
  downstream occlusion/surprise queries.

Part 2 (m1_scale_sweep, optional --run-scale-sweep):
  Measures M1 paired-view asymmetry across 3 target block scale bands:
  small [0.05, 0.08], default [0.15, 0.20], large [0.28, 0.35].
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

from audit_ijepa import (
    IMAGENET_MEAN, IMAGENET_STD, PairedViewDataset,
    build_models, load_weights, list_images,
    extract_views, sample_content_blocks, blocks_to_view_masks, safe_div,
)
from audit_seam_and_hflip import bootstrap_ci


class NativeImgDataset(Dataset):
    def __init__(self, paths, crop_size, synthetic=False):
        self.paths, self.sz, self.syn = paths, crop_size, synthetic

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.syn:
            g = torch.Generator()
            g.manual_seed(40000 + idx)
            return TF.normalize(torch.rand(3, self.sz, self.sz, generator=g), IMAGENET_MEAN, IMAGENET_STD)
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB").resize((self.sz, self.sz), Image.BICUBIC)
            return TF.normalize(TF.to_tensor(im), IMAGENET_MEAN, IMAGENET_STD)


def make_m2_location_masks(G, device, B):
    t = max(3, G // 4)
    mid = (G - t) // 2
    locs = {
        "center": (mid, mid),
        "top_edge": (0, mid),
        "bottom_edge": (G - t, mid),
        "left_edge": (mid, 0),
        "right_edge": (mid, G - t),
        "near_bottom": (G - t - 1, mid),
        "near_right": (mid, G - t - 1),
    }
    out = {}
    for name, (r0, c0) in locs.items():
        rr, cc = np.meshgrid(np.arange(r0, r0 + t), np.arange(c0, c0 + t), indexing="ij")
        tm = np.zeros((G, G), dtype=bool)
        tm[rr, cc] = True
        tgt_idx = torch.from_numpy((rr * G + cc).reshape(-1)).long().unsqueeze(0).repeat(B, 1).to(device)
        full = ~tm
        ctxs = {}
        for cname, drop_rc in (
            ("full", None),
            ("drop_last", (G - 1, G - 1)),
            ("drop_first", (0, 0)),
            ("drop_second_last", (G - 2, G - 2)),
        ):
            m = full.copy()
            if drop_rc is not None:
                m[drop_rc[0], :] = False
                m[:, drop_rc[1]] = False
            idx = np.flatnonzero(m.reshape(-1))
            ctxs[cname] = torch.from_numpy(idx).long().unsqueeze(0).repeat(B, 1).to(device)
        out[name] = (tgt_idx, ctxs)
    return out, t


def run_scale_sweep(paths, cfg, encoder, predictor, target_encoder, G, p, device, use_bf16, bs, n_draws, seed, smoke):
    bands = [("small", [0.05, 0.08]), ("medium", [0.15, 0.20]), ("large", [0.28, 0.35])]
    ds = PairedViewDataset(paths, G, p, synthetic=smoke)
    loader = DataLoader(ds, batch_size=min(bs, len(paths)), shuffle=False,
                        num_workers=0 if smoke else 2, pin_memory=(device.type == "cuda"))
    n_imgs = len(paths)
    results = {}
    for bname, srange in bands:
        rng = random.Random(seed + hash(bname) % 1000)
        pair_sum = {k: np.zeros((n_imgs, 2), dtype=np.float64) for k in ("bottom", "top", "right", "left")}
        pair_cnt = {k: np.zeros((n_imgs, 2), dtype=np.int64) for k in ("bottom", "top", "right", "left")}
        g_sum = np.zeros((G, G), dtype=np.float64)
        g_cnt = np.zeros((G, G), dtype=np.int64)
        offset = 0
        for full_imgs, _ in loader:
            B = full_imgs.size(0)
            full_imgs = full_imgs.to(device, non_blocking=True)
            views = extract_views(full_imgs, G, p)
            h_views = {}
            for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    hr = target_encoder(views[key]).float()
                h_views[key] = F.layer_norm(hr, (hr.size(-1),))
            D = h_views[(0, 0)].size(-1)
            sl = slice(offset, offset + B)
            for _ in range(n_draws):
                blocks = sample_content_blocks(rng, G, srange, cfg["mask"]["aspect_ratio"], int(cfg["mask"]["num_pred_masks"]))
                for (oy, ox) in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    me, mp = blocks_to_view_masks(blocks, G, oy, ox, device, B)
                    if me is None:
                        continue
                    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                        zc = encoder(views[(oy, ox)], masks=me)
                        zp = predictor(zc, masks_x=me, masks=mp)
                    ht = torch.cat([torch.gather(h_views[(oy, ox)], 1, m.unsqueeze(-1).expand(-1, -1, D)) for m in mp], dim=0)
                    l1 = (zp.float() - ht).abs().mean(dim=-1).view(len(blocks), B, -1).cpu().numpy()
                    for pi, (tc, lc, bh, bw) in enumerate(blocks):
                        cr = np.repeat(np.arange(tc, tc + bh), bw)
                        cc = np.tile(np.arange(lc, lc + bw), bh)
                        gr, gc = cr - oy, cc - ox
                        np.add.at(g_sum, (gr, gc), l1[pi].sum(axis=0))
                        np.add.at(g_cnt, (gr, gc), B)
                        inner_c = (cc >= 2) & (cc <= G - 2)
                        inner_r = (cr >= 2) & (cr <= G - 2)
                        for pn, sel, side in (
                            ("bottom", (cr == G - 1) & inner_c, oy),
                            ("top", (cr == 1) & inner_c, 0 if oy == 1 else 1),
                            ("right", (cc == G - 1) & inner_r, ox),
                            ("left", (cc == 1) & inner_r, 0 if ox == 1 else 1),
                        ):
                            if sel.any():
                                pair_sum[pn][sl, side] += l1[pi][:, sel].sum(axis=1)
                                pair_cnt[pn][sl, side] += int(sel.sum())
            offset += B

        n_boot = 500 if smoke else 10000
        d = {pn: safe_div(pair_sum[pn], pair_cnt[pn]) for pn in pair_sum}
        diffs = {pn: d[pn][:, 0] - d[pn][:, 1] for pn in d}
        gmap = safe_div(g_sum, g_cnt)
        mean_l1 = float(np.nanmean(gmap))
        results[bname] = {
            "scale_range": srange,
            "mean_l1": round(mean_l1, 6),
            "delta_bottom": bootstrap_ci(diffs["bottom"], n_boot, 1),
            "delta_top": bootstrap_ci(diffs["top"], n_boot, 2),
            "bottom_minus_top": bootstrap_ci(diffs["bottom"] - diffs["top"], n_boot, 3),
            "delta_right": bootstrap_ci(diffs["right"], n_boot, 4),
            "delta_left": bootstrap_ci(diffs["left"], n_boot, 5),
            "right_minus_left": bootstrap_ci(diffs["right"] - diffs["left"], n_boot, 6),
        }
        print(f"  [scale={bname}] mean={mean_l1:.4f} B-T={results[bname]['bottom_minus_top']['mean']} R-L={results[bname]['right_minus_left']['mean']}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--run-scale-sweep", action="store_true")
    parser.add_argument("--scale-draws", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    crop = int(cfg["data"]["crop_size"])
    p = int(cfg["mask"]["patch_size"])
    G = crop // p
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

    if args.smoke_test:
        args.max_images = min(args.max_images, 8)
        args.batch_size = min(args.batch_size, 4)
        args.scale_draws = 2
        paths = [f"syn_{i}" for i in range(args.max_images)]
    else:
        paths = list_images(args.data_dir, args.max_images, args.seed)

    n_imgs = len(paths)
    ds = NativeImgDataset(paths, crop, synthetic=args.smoke_test)
    bs = min(args.batch_size, n_imgs)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0 if args.smoke_test else min(args.num_workers, 4), pin_memory=(device.type == "cuda"))

    loc_masks, t_sz = make_m2_location_masks(G, device, bs)
    l1_arr = {ln: {cn: np.zeros((n_imgs,), dtype=np.float64) for cn in loc_masks[ln][1]} for ln in loc_masks}
    t0 = time.time()
    print(f"=== M2 Location Sweep ({os.path.basename(args.config)}, G={G}x{G}, t={t_sz}, n={n_imgs}) ===", flush=True)
    offset = 0
    for imgs in loader:
        B = imgs.size(0)
        imgs = imgs.to(device, non_blocking=True)
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            hr = target_encoder(imgs).float()
        h = F.layer_norm(hr, (D,))
        sl = slice(offset, offset + B)
        for ln, (tgt_idx, ctxs) in loc_masks.items():
            ti = tgt_idx[:B]
            ht = torch.gather(h, 1, ti.unsqueeze(-1).expand(-1, -1, D))
            for cn, cidx in ctxs.items():
                ci = cidx[:B]
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    zc = encoder(imgs, masks=[ci])
                    zp = predictor(zc, masks_x=[ci], masks=[ti])
                l1_arr[ln][cn][sl] = (zp.float() - ht).abs().mean(dim=(1, 2)).cpu().numpy()
        offset += B

    n_boot = 500 if args.smoke_test else 10000
    summary = {"config": os.path.basename(args.config), "grid_size": G, "target_box": t_sz, "n_images": n_imgs, "m2_locations": {}}
    save_npz = {}
    for ln in loc_masks:
        full = l1_arr[ln]["full"]
        summary["m2_locations"][ln] = {
            "full": bootstrap_ci(full, n_boot, 1),
            "drop_last_minus_full": bootstrap_ci(l1_arr[ln]["drop_last"] - full, n_boot, 2),
            "drop_first_minus_full": bootstrap_ci(l1_arr[ln]["drop_first"] - full, n_boot, 3),
            "drop_second_last_minus_full": bootstrap_ci(l1_arr[ln]["drop_second_last"] - full, n_boot, 4),
            "drop_last_minus_drop_first": bootstrap_ci(l1_arr[ln]["drop_last"] - l1_arr[ln]["drop_first"], n_boot, 5),
        }
        for cn in l1_arr[ln]:
            save_npz[f"{ln}_{cn}_l1"] = l1_arr[ln][cn]

    if args.run_scale_sweep:
        print("=== Running M1 target-scale sweep ===", flush=True)
        summary["m1_scale_sweep"] = run_scale_sweep(
            paths, cfg, encoder, predictor, target_encoder, G, p,
            device, use_bf16, bs, args.scale_draws, args.seed, args.smoke_test,
        )

    summary["elapsed_s"] = round(time.time() - t0, 2)
    np.savez_compressed(os.path.join(args.out_dir, "m2_sweep.npz"), **save_npz)
    with open(os.path.join(args.out_dir, "m2_sweep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved m2_sweep to {args.out_dir} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
