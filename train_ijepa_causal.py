"""Phase 2 Causal Confirmation: 2x2 ablation training of ViT-Small/16 I-JEPA on COCO val2017.

Directly tests causality of the two code mechanisms uncovered in Step A:
  Factor 1: randint bound     -> `orig` (exclusive, row/col H-1 never seen) vs `plus1` (+1 fix)
  Factor 2: mask truncation   -> `trunc` (ascending torch.nonzero truncation) vs `shuf` (shuffled before truncation -> removes bottom-row starvation with identical batch keep-len)

4 arms:
  - orig_trunc  : exact shipped MaskCollator behavior (predicts B-T > 0 and R-L > 0)
  - plus1_trunc : +1 fix, ascending truncation          (predicts R-L ~ 0, B-T > 0)
  - orig_shuf   : off-by-one, uniform truncation        (predicts R-L > 0, B-T ~ R-L)
  - plus1_shuf  : +1 fix AND uniform truncation         (predicts R-L ~ 0, B-T ~ 0)

Evaluates each trained checkpoint on held-out 1,000 COCO images using the EXACT same
paired-view M1 + M3 protocol as audit_ijepa.py.
"""
import argparse
import copy
import json
import math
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
import torchvision.transforms as T

import src.models.vision_transformer as vit
from src.masks.multiblock import MaskCollator
from src.masks.utils import apply_masks
from audit_ijepa import (
    IMAGENET_MEAN, IMAGENET_STD, list_images,
    PairedViewDataset, extract_views, sample_content_blocks,
    blocks_to_view_masks, safe_div,
)
from audit_seam_and_hflip import bootstrap_ci


class CausalMaskCollator(MaskCollator):
    def __init__(self, use_plus1=False, shuffle_before_trunc=False, **kwargs):
        super().__init__(**kwargs)
        self.use_plus1 = use_plus1
        self.shuffle_before_trunc = shuffle_before_trunc

    def _sample_block_mask(self, b_size, acceptable_regions=None):
        if not self.use_plus1:
            mask, comp = super()._sample_block_mask(b_size, acceptable_regions=acceptable_regions)
        else:
            h, w = b_size
            def constrain_mask(m, tries=0):
                N = max(int(len(acceptable_regions) - tries), 0)
                for k in range(N):
                    m *= acceptable_regions[k]
            tries = 0
            timeout = og = 20
            valid = False
            while not valid:
                top = torch.randint(0, self.height - h + 1, (1,))
                left = torch.randint(0, self.width - w + 1, (1,))
                m = torch.zeros((self.height, self.width), dtype=torch.int32)
                m[top:top + h, left:left + w] = 1
                if acceptable_regions is not None:
                    constrain_mask(m, tries)
                m = torch.nonzero(m.flatten())
                valid = len(m) > self.min_keep
                if not valid:
                    timeout -= 1
                    if timeout == 0:
                        tries += 1
                        timeout = og
            mask = m.squeeze()
            comp = torch.ones((self.height, self.width), dtype=torch.int32)
            comp[top:top + h, left:left + w] = 0

        if self.shuffle_before_trunc:
            perm = torch.randperm(mask.numel())
            mask = mask[perm]
        return mask, comp


class TrainImgDataset(Dataset):
    def __init__(self, paths, crop_size=224, synthetic=False):
        self.paths = paths
        self.crop_size = crop_size
        self.synthetic = synthetic
        self.tf = T.Compose([
            T.RandomResizedCrop(crop_size, scale=(0.3, 1.0)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.synthetic:
            g = torch.Generator()
            g.manual_seed(50000 + idx)
            return torch.rand(3, self.crop_size, self.crop_size, generator=g)
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB"))


def build_small_ijepa(arch="vit_small", crop_size=224, patch_size=16, pred_depth=6, pred_emb_dim=192):
    enc = vit.__dict__[arch](img_size=[crop_size], patch_size=patch_size)
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters():
        p.requires_grad = False
    pred = vit.__dict__["vit_predictor"](
        num_patches=enc.patch_embed.num_patches,
        embed_dim=enc.embed_dim,
        predictor_embed_dim=pred_emb_dim,
        depth=pred_depth,
        num_heads=enc.num_heads,
    )
    return enc, pred, tgt


def eval_arm_m1_m3(eval_paths, enc, pred, tgt, G, p, device, use_bf16, n_draws, seed, smoke):
    enc.eval(); pred.eval(); tgt.eval()
    ds = PairedViewDataset(eval_paths, G, p, synthetic=smoke)
    loader = DataLoader(ds, batch_size=min(32, len(eval_paths)), shuffle=False, num_workers=0 if smoke else 2, pin_memory=(device.type == "cuda"))
    n_imgs = len(eval_paths)
    rng = random.Random(seed + 999)
    pair_sum = {k: np.zeros((n_imgs, 2), dtype=np.float64) for k in ("bottom", "top", "right", "left", "ctrl_bottom", "ctrl_right")}
    pair_cnt = {k: np.zeros((n_imgs, 2), dtype=np.int64) for k in pair_sum}
    g_sum = np.zeros((G, G), dtype=np.float64)
    g_cnt = np.zeros((G, G), dtype=np.int64)
    m3_rb = np.zeros((n_imgs,), dtype=np.float64)
    m3_rt = np.zeros((n_imgs,), dtype=np.float64)
    m3_cr = np.zeros((n_imgs,), dtype=np.float64)
    m3_cl = np.zeros((n_imgs,), dtype=np.float64)

    offset = 0
    for full_imgs, _ in loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, p)
        h_views = {}
        for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                hr = tgt(views[key]).float()
            h_views[key] = F.layer_norm(hr, (hr.size(-1),))
        D = h_views[(0, 0)].size(-1)
        sl = slice(offset, offset + B)
        for ox in (0, 1):
            d_row = (1.0 - F.cosine_similarity(h_views[(0, ox)].view(B, G, G, D)[:, 1:], h_views[(1, ox)].view(B, G, G, D)[:, :-1], dim=-1)).cpu().numpy()
            m3_rb[sl] += d_row[:, -1, 1:-1].mean(axis=1) / 2.0
            m3_rt[sl] += d_row[:, 0, 1:-1].mean(axis=1) / 2.0
        for oy in (0, 1):
            d_col = (1.0 - F.cosine_similarity(h_views[(oy, 0)].view(B, G, G, D)[:, :, 1:], h_views[(oy, 1)].view(B, G, G, D)[:, :, :-1], dim=-1)).cpu().numpy()
            m3_cr[sl] += d_col[:, 1:-1, -1].mean(axis=1) / 2.0
            m3_cl[sl] += d_col[:, 1:-1, 0].mean(axis=1) / 2.0
        for _ in range(n_draws):
            blocks = sample_content_blocks(rng, G, [0.15, 0.20], [0.75, 1.5], 4)
            for (oy, ox) in ((0, 0), (0, 1), (1, 0), (1, 1)):
                me, mp = blocks_to_view_masks(blocks, G, oy, ox, device, B)
                if me is None:
                    continue
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    zc = enc(views[(oy, ox)], masks=me)
                    zp = pred(zc, masks_x=me, masks=mp)
                ht = torch.cat([torch.gather(h_views[(oy, ox)], 1, m.unsqueeze(-1).expand(-1, -1, D)) for m in mp], dim=0)
                l1 = (zp.float() - ht).abs().mean(dim=-1).view(len(blocks), B, -1).cpu().numpy()
                for pi, (tc, lc, bh, bw) in enumerate(blocks):
                    cr = np.repeat(np.arange(tc, tc + bh), bw)
                    cc = np.tile(np.arange(lc, lc + bw), bh)
                    np.add.at(g_sum, (cr - oy, cc - ox), l1[pi].sum(axis=0))
                    np.add.at(g_cnt, (cr - oy, cc - ox), B)
                    ic = (cc >= 2) & (cc <= G - 2)
                    ir = (cr >= 2) & (cr <= G - 2)
                    for pn, sel, side in (
                        ("bottom", (cr == G - 1) & ic, oy),
                        ("top", (cr == 1) & ic, 0 if oy == 1 else 1),
                        ("ctrl_bottom", (cr == G - 2) & ic, oy),
                        ("right", (cc == G - 1) & ir, ox),
                        ("left", (cc == 1) & ir, 0 if ox == 1 else 1),
                        ("ctrl_right", (cc == G - 2) & ir, ox),
                    ):
                        if sel.any():
                            pair_sum[pn][sl, side] += l1[pi][:, sel].sum(axis=1)
                            pair_cnt[pn][sl, side] += int(sel.sum())
        offset += B

    n_boot = 500 if smoke else 10000
    d = {pn: safe_div(pair_sum[pn], pair_cnt[pn]) for pn in pair_sum}
    diffs = {pn: d[pn][:, 0] - d[pn][:, 1] for pn in d}
    gmap = safe_div(g_sum, g_cnt)
    return {
        "mean_l1": round(float(np.nanmean(gmap)), 6),
        "m1_delta_bottom": bootstrap_ci(diffs["bottom"], n_boot, 1),
        "m1_delta_top": bootstrap_ci(diffs["top"], n_boot, 2),
        "m1_bottom_minus_top": bootstrap_ci(diffs["bottom"] - diffs["top"], n_boot, 3),
        "m1_delta_right": bootstrap_ci(diffs["right"], n_boot, 4),
        "m1_delta_left": bootstrap_ci(diffs["left"], n_boot, 5),
        "m1_right_minus_left": bootstrap_ci(diffs["right"] - diffs["left"], n_boot, 6),
        "m1_ctrl_bottom": bootstrap_ci(diffs["ctrl_bottom"], n_boot, 7),
        "m1_ctrl_right": bootstrap_ci(diffs["ctrl_right"], n_boot, 8),
        "m3_xview_B_minus_T": bootstrap_ci(m3_rb - m3_rt, n_boot, 9),
        "m3_xview_R_minus_L": bootstrap_ci(m3_cr - m3_cl, n_boot, 10),
    }, gmap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--arch", default="vit_small")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--n-eval", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--arms", nargs="+", default=["orig_trunc", "plus1_trunc", "orig_shuf", "plus1_shuf"])
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    use_bf16 = device.type == "cuda"
    crop_size, patch_size = 224, 16
    G = crop_size // patch_size  # 14x14

    if args.smoke_test:
        args.arch = "vit_tiny"
        args.epochs = 1
        args.batch_size = 4
        args.n_train = 8
        args.n_eval = 4
        args.seeds = [0]
        args.arms = ["orig_trunc", "plus1_shuf"]
        train_paths = [f"tr_{i}" for i in range(args.n_train)]
        eval_paths = [f"ev_{i}" for i in range(args.n_eval)]
        eval_draws = 2
    else:
        all_paths = list_images(args.data_dir, args.n_train + args.n_eval, seed=1234)
        train_paths = all_paths[:args.n_train]
        eval_paths = all_paths[args.n_train:args.n_train + args.n_eval]
        eval_draws = 16

    arm_cfg = {
        "orig_trunc": (False, False),
        "plus1_trunc": (True, False),
        "orig_shuf": (False, True),
        "plus1_shuf": (True, True),
    }

    summary = {"arch": args.arch, "G": G, "epochs": args.epochs, "n_train": len(train_paths), "n_eval": len(eval_paths), "runs": {}}
    t_all = time.time()
    for seed in args.seeds:
        for arm in args.arms:
            use_plus1, shuf = arm_cfg[arm]
            tag = f"{arm}_s{seed}"
            print(f"\n=== Training {tag} (plus1={use_plus1}, shuf={shuf}, epochs={args.epochs}) ===", flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            enc, pred, tgt = build_small_ijepa(args.arch, crop_size=crop_size, patch_size=patch_size,
                                               pred_depth=2 if args.smoke_test else 6, pred_emb_dim=96 if args.smoke_test else 192)
            enc.to(device); pred.to(device); tgt.to(device)
            collator = CausalMaskCollator(
                use_plus1=use_plus1, shuffle_before_trunc=shuf,
                input_size=crop_size, patch_size=patch_size,
                enc_mask_scale=(0.85, 1.0), pred_mask_scale=(0.15, 0.2),
                aspect_ratio=(0.75, 1.5), nenc=1, npred=4, min_keep=10, allow_overlap=False,
            )
            tr_ds = TrainImgDataset(train_paths, crop_size=crop_size, synthetic=args.smoke_test)
            tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                   collate_fn=collator, num_workers=0 if args.smoke_test else 2, pin_memory=(device.type == "cuda"))

            opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=args.lr, weight_decay=0.04)
            total_steps = max(1, args.epochs * len(tr_loader))
            step = 0
            t0 = time.time()
            losses = []
            for ep in range(args.epochs):
                enc.train(); pred.train()
                ep_loss = 0.0
                for imgs, masks_enc, masks_pred in tr_loader:
                    # Warmup cosine LR
                    frac = step / max(1, total_steps - 1)
                    if frac < 0.1:
                        lr_now = args.lr * (frac / 0.1)
                    else:
                        lr_now = args.lr * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.1) / 0.9))
                    for pg in opt.param_groups:
                        pg["lr"] = lr_now
                    ema_m = 0.992 + frac * (1.0 - 0.992)

                    imgs = imgs.to(device, non_blocking=True)
                    me = [m.to(device, non_blocking=True) for m in masks_enc]
                    mp = [m.to(device, non_blocking=True) for m in masks_pred]
                    opt.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                        with torch.no_grad():
                            h = F.layer_norm(tgt(imgs).float(), (enc.embed_dim,))
                            h = apply_masks(h, mp)
                        z = enc(imgs, me)
                        z = pred(z, me, mp)
                        loss = F.smooth_l1_loss(z.float(), h)
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        for pq, pk in zip(enc.parameters(), tgt.parameters()):
                            pk.data.mul_(ema_m).add_((1.0 - ema_m) * pq.detach().data)
                    ep_loss += float(loss.item())
                    step += 1
                avg = ep_loss / max(1, len(tr_loader))
                losses.append(avg)
                if (ep + 1) % max(1, args.epochs // 5) == 0 or (ep + 1) == args.epochs:
                    print(f"  ep {ep+1:3d}/{args.epochs} | loss={avg:.4f} | {time.time()-t0:.1f}s", flush=True)

            metrics, gmap = eval_arm_m1_m3(eval_paths, enc, pred, tgt, G, patch_size, device, use_bf16, eval_draws, seed, args.smoke_test)
            metrics["final_train_loss"] = round(losses[-1], 5)
            metrics["elapsed_s"] = round(time.time() - t0, 1)
            summary["runs"][tag] = metrics
            np.save(os.path.join(args.out_dir, f"{tag}_m1_l1_map.npy"), gmap)
            print(f"  EVAL {tag}: mean_L1={metrics['mean_l1']:.4f} B-T={metrics['m1_bottom_minus_top']['mean']} R-L={metrics['m1_right_minus_left']['mean']}", flush=True)

            # Save intermediate JSON after every arm so nothing is lost on interruption
            with open(os.path.join(args.out_dir, "causal_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

    print(f"\nAll causal runs done in {time.time()-t_all:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
