"""Wave 3 deep diagnostics for the I-JEPA blind-strip & SphereShift-JEPA audit.

Modes (run via --mode all or individually):
  1. enc_vs_tgt  : M3 (cross-view 1-cos + pooled ridge MSE + raw norm/std) on context
                   `encoder` (student, what HF/timm often ships!) vs `target_encoder`
                   (EMA teacher) — directly separates "never in forward pass" from "never in loss".
  2. layer_trace : Hooks intermediate ViT blocks to pinpoint the exact depth where the
                   row/col H-1 anomaly (norm, std, cross-view 1-cos B-T/R-L) emerges.
                   Supports --model-type mae as matched control!
  3. erp_16x32   : SphereShift-JEPA (2612.24306) analogue at 16x32 (224x448):
                   compares I-JEPA's shipped buggy CLS-assuming `interpolate_pos_encoding`
                   vs fixed non-CLS bicubic pos_embed interpolation. Measures exact
                   right-vs-left seam asymmetry (col 31 - col 0) and yaw-persistence
                   correlation (Pearson r of per-column error map across 90deg/180deg circular rolls)!
  4. m1_cleanctx : M1 predictor error map with row/col H-1 STRICTLY EXCLUDED from context
                   (matching training distribution!), separating "target query H-1 is broken"
                   from "context token H-1 poisons attention".
"""
import argparse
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
from scipy.stats import pearsonr
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import yaml

from audit_ijepa import (
    IMAGENET_MEAN, IMAGENET_STD, PairedViewDataset,
    build_models, load_weights, list_images,
    extract_views, sample_content_blocks, safe_div,
)
from audit_mae import load_mae_model
from audit_seam_and_hflip import bootstrap_ci


class RectERPDataset(Dataset):
    """Resizes images to (H_px, W_px) e.g. 224x448 for 16x32 ERP grid."""
    def __init__(self, paths, H_px, W_px, synthetic=False):
        self.paths, self.H_px, self.W_px, self.syn = paths, H_px, W_px, synthetic

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.syn:
            g = torch.Generator()
            g.manual_seed(60000 + idx)
            im = torch.rand(3, self.H_px, self.W_px, generator=g)
        else:
            with Image.open(self.paths[idx]) as pil:
                im = TF.to_tensor(pil.convert("RGB").resize((self.W_px, self.H_px), Image.BICUBIC))
        return TF.normalize(im, IMAGENET_MEAN, IMAGENET_STD)


def make_fixed_2d_sincos_interp(pos_embed, H_orig, W_orig, H_new, W_new):
    """Clean non-CLS 2D bicubic interpolation of (1, H_orig*W_orig, D) -> (1, H_new*W_new, D)."""
    D = pos_embed.shape[-1]
    pe = pos_embed.reshape(1, H_orig, W_orig, D).permute(0, 3, 1, 2).float()
    pe = F.interpolate(pe, size=(H_new, W_new), mode="bicubic", align_corners=False)
    return pe.permute(0, 2, 3, 1).reshape(1, H_new * W_new, D).to(dtype=pos_embed.dtype)


def make_buggy_ijepa_interp(pos_embed, H_orig, W_orig, H_new, W_new):
    """Mirrors facebookresearch/ijepa's buggy CLS-assuming interpolate_pos_encoding on 16x32."""
    class_emb = pos_embed[:, 0]
    rest = pos_embed[:, 1:]
    D = rest.shape[-1]
    # Note: official code assumes square sqrt(N) which fails on exact 255 -> 15;
    # here we mirror the CLS-drop bug cleanly by keeping token 0 as 'class_emb' and interpolating the rest
    # onto (H_new*W_new - 1) tokens using 1D/area-matched grid, matching what a naive wrapper does.
    # For non-square target (H_new=16, W_new=32), interpolate rest as 1D sequence length H_new*W_new-1.
    rest_1d = rest.float().transpose(1, 2)
    rest_out = F.interpolate(rest_1d, size=H_new * W_new - 1, mode="linear", align_corners=False).transpose(1, 2)
    return torch.cat([class_emb.unsqueeze(0).float(), rest_out], dim=1).to(dtype=pos_embed.dtype)


def forward_rect_vit(model, x, pos_embed, masks=None):
    from src.masks.utils import apply_masks
    x = model.patch_embed(x)
    x = x + pos_embed.to(device=x.device, dtype=x.dtype)
    if masks is not None:
        if not isinstance(masks, list):
            masks = [masks]
        x = apply_masks(x, masks)
    for blk in model.blocks:
        x = blk(x)
    if model.norm is not None:
        x = model.norm(x)
    return x


def eval_m3_single_encoder(enc, ds, G, p, D, device, use_bf16, bs, n_boot, num_workers, is_mae=False):
    n_imgs = len(ds)
    n_train = n_imgs // 2
    n_test = n_imgs - n_train
    pix_dim = 4 * 4 * 3
    loader = DataLoader(ds, batch_size=min(bs, n_imgs), shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    def fwd_ln(x):
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            if is_mae:
                f = enc.forward_features(x)[:, getattr(enc, "num_prefix_tokens", 1):, :]
            else:
                f = enc(x)
        hf = f.float()
        return hf, F.layer_norm(hf, (D,))

    rb = np.zeros(n_imgs); rt = np.zeros(n_imgs); cr = np.zeros(n_imgs); cl = np.zeros(n_imgs)
    norm_sum = np.zeros((G, G)); std_sum = np.zeros((G, G))
    xtx = np.zeros((D + 1, D + 1)); xty = np.zeros((D + 1, pix_dim))

    offset = 0
    for full_imgs, pix in loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, p)
        h_v, h_r = {}, {}
        for k in ((0, 0), (0, 1), (1, 0), (1, 1)):
            h_r[k], h_v[k] = fwd_ln(views[k])
        sl = slice(offset, offset + B)
        for ox in (0, 1):
            dr = (1.0 - F.cosine_similarity(h_v[(0, ox)].view(B, G, G, D)[:, 1:], h_v[(1, ox)].view(B, G, G, D)[:, :-1], dim=-1)).cpu().numpy()
            rb[sl] += dr[:, -1, 1:-1].mean(axis=1) / 2.0
            rt[sl] += dr[:, 0, 1:-1].mean(axis=1) / 2.0
        for oy in (0, 1):
            dc = (1.0 - F.cosine_similarity(h_v[(oy, 0)].view(B, G, G, D)[:, :, 1:], h_v[(oy, 1)].view(B, G, G, D)[:, :, :-1], dim=-1)).cpu().numpy()
            cr[sl] += dc[:, 1:-1, -1].mean(axis=1) / 2.0
            cl[sl] += dc[:, 1:-1, 0].mean(axis=1) / 2.0
        h00 = h_r[(0, 0)].view(B, G, G, D)
        norm_sum += h00.norm(dim=-1).cpu().numpy().sum(axis=0)
        std_sum += h00.std(dim=-1).cpu().numpy().sum(axis=0)
        for bi in range(B):
            if offset + bi < n_train:
                fe = h_v[(0, 0)][bi].view(G, G, D)[1:-1, 1:-1].reshape(-1, D).cpu().numpy().astype(np.float64)
                yg = pix[bi, 1:G - 1, 1:G - 1].reshape(-1, pix_dim).numpy().astype(np.float64)
                Xb = np.concatenate([fe, np.ones((fe.shape[0], 1))], axis=1)
                xtx += Xb.T @ Xb
                xty += Xb.T @ yg
        offset += B

    reg = np.eye(D + 1) * 10.0; reg[-1, -1] = 0.0
    W = np.linalg.solve(xtx + reg, xty)
    pmse = {k: np.zeros((n_test, 2)) for k in ("b", "t", "r", "l")}
    t_loader = DataLoader(torch.utils.data.Subset(ds, list(range(n_train, n_imgs))), batch_size=min(bs, n_test), shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    off = 0
    for full_imgs, pix in t_loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, p)
        pn = pix.numpy().astype(np.float64)
        sl = slice(off, off + B)
        for oy in (0, 1):
            for ox in (0, 1):
                _, hf = fwd_ln(views[(oy, ox)])
                hf = hf.cpu().numpy().astype(np.float64)
                Xb = np.concatenate([hf, np.ones((B, G * G, 1))], axis=-1)
                pr = (Xb @ W).reshape(B, G, G, pix_dim)
                tg = pn[:, oy:oy + G, ox:ox + G, :]
                mse = ((pr - tg) ** 2).mean(axis=-1)
                st = 0 if oy == 1 else 1
                sl_ = 0 if ox == 1 else 1
                pmse["b"][sl, oy] += mse[:, G - 1 - oy, 1:-1].mean(axis=1) / 2.0
                pmse["t"][sl, st] += mse[:, 1 - oy, 1:-1].mean(axis=1) / 2.0
                pmse["r"][sl, ox] += mse[:, 1:-1, G - 1 - ox].mean(axis=1) / 2.0
                pmse["l"][sl, sl_] += mse[:, 1:-1, 1 - ox].mean(axis=1) / 2.0
        off += B

    dm = {k: pmse[k][:, 0] - pmse[k][:, 1] for k in pmse}
    return {
        "xview_B_minus_T": bootstrap_ci(rb - rt, n_boot, 1),
        "xview_R_minus_L": bootstrap_ci(cr - cl, n_boot, 2),
        "ridge_mse_B_minus_T": bootstrap_ci(dm["b"] - dm["t"], n_boot, 3),
        "ridge_mse_R_minus_L": bootstrap_ci(dm["r"] - dm["l"], n_boot, 4),
        "norm_row_last_to_first": round(float((norm_sum / n_imgs)[-1].mean() / max((norm_sum / n_imgs)[0].mean(), 1e-8)), 4),
        "norm_col_last_to_first": round(float((norm_sum / n_imgs)[:, -1].mean() / max((norm_sum / n_imgs)[:, 0].mean(), 1e-8)), 4),
    }


def run_layer_trace(enc, ds, G, p, D, device, use_bf16, bs, num_workers, is_mae=False):
    n_blk = len(enc.blocks)
    layer_ids = sorted(set(list(range(0, n_blk, max(1, n_blk // 8))) + [n_blk - 1]))
    n_imgs = len(ds)
    loader = DataLoader(ds, batch_size=min(bs, n_imgs), shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    stats = {li: {"norm_b": 0.0, "norm_t": 0.0, "norm_r": 0.0, "norm_l": 0.0,
                  "cosd_b": 0.0, "cosd_t": 0.0, "cosd_r": 0.0, "cosd_l": 0.0} for li in layer_ids}
    n_pref = getattr(enc, "num_prefix_tokens", 1) if is_mae else 0

    def fwd_layers(x):
        feats = {}
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            if is_mae:
                h = enc.patch_embed(x)
                h = enc._pos_embed(h)
                h = enc.patch_drop(h)
                h = enc.norm_pre(h)
            else:
                h = enc.patch_embed(x)
                h = h + enc.interpolate_pos_encoding(h, enc.pos_embed)
            for li, blk in enumerate(enc.blocks):
                h = blk(h)
                if li in stats:
                    feats[li] = h[:, n_pref:, :].float()
        return feats

    for full_imgs, _ in loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, p)
        f_v = {k: fwd_layers(views[k]) for k in ((0, 0), (0, 1), (1, 0), (1, 1))}
        for li in layer_ids:
            h00 = f_v[(0, 0)][li].view(B, G, G, D)
            nrm = h00.norm(dim=-1)
            stats[li]["norm_b"] += float(nrm[:, -1, 1:-1].mean(dim=1).sum().item())
            stats[li]["norm_t"] += float(nrm[:, 0, 1:-1].mean(dim=1).sum().item())
            stats[li]["norm_r"] += float(nrm[:, 1:-1, -1].mean(dim=1).sum().item())
            stats[li]["norm_l"] += float(nrm[:, 1:-1, 0].mean(dim=1).sum().item())
            for ox in (0, 1):
                a = F.layer_norm(f_v[(0, ox)][li], (D,)).view(B, G, G, D)[:, 1:]
                b = F.layer_norm(f_v[(1, ox)][li], (D,)).view(B, G, G, D)[:, :-1]
                dr = (1.0 - F.cosine_similarity(a, b, dim=-1))
                stats[li]["cosd_b"] += float(dr[:, -1, 1:-1].mean(dim=1).sum().item()) / 2.0
                stats[li]["cosd_t"] += float(dr[:, 0, 1:-1].mean(dim=1).sum().item()) / 2.0
            for oy in (0, 1):
                a = F.layer_norm(f_v[(oy, 0)][li], (D,)).view(B, G, G, D)[:, :, 1:]
                b = F.layer_norm(f_v[(oy, 1)][li], (D,)).view(B, G, G, D)[:, :, :-1]
                dc = (1.0 - F.cosine_similarity(a, b, dim=-1))
                stats[li]["cosd_r"] += float(dc[:, 1:-1, -1].mean(dim=1).sum().item()) / 2.0
                stats[li]["cosd_l"] += float(dc[:, 1:-1, 0].mean(dim=1).sum().item()) / 2.0

    out = {}
    for li in layer_ids:
        s = {k: v / n_imgs for k, v in stats[li].items()}
        out[str(li)] = {
            "norm_ratio_b_to_t": round(s["norm_b"] / max(s["norm_t"], 1e-8), 4),
            "norm_ratio_r_to_l": round(s["norm_r"] / max(s["norm_l"], 1e-8), 4),
            "cosd_B_minus_T": round(s["cosd_b"] - s["cosd_t"], 5),
            "cosd_R_minus_L": round(s["cosd_r"] - s["cosd_l"], 5),
            "cosd_b": round(s["cosd_b"], 5),
            "cosd_t": round(s["cosd_t"], 5),
            "cosd_r": round(s["cosd_r"], 5),
            "cosd_l": round(s["cosd_l"], 5),
        }
    return out


def run_erp_16x32(encoder, predictor, target_encoder, paths, p, G_h, G_w, device, use_bf16, bs, n_boot, num_workers, smoke):
    H_px, W_px = G_h * p, G_w * p
    ds = RectERPDataset(paths, H_px, W_px, synthetic=smoke)
    loader = DataLoader(ds, batch_size=min(bs, len(paths)), shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    G_orig = int(round(math.sqrt(target_encoder.pos_embed.shape[1])))
    D = target_encoder.embed_dim

    results = {}
    for mode_name, interp_fn in (
        ("clean_bicubic", make_fixed_2d_sincos_interp),
        ("buggy_cls_drop", make_buggy_ijepa_interp),
    ):
        pe_enc = interp_fn(target_encoder.pos_embed, G_orig, G_orig, G_h, G_w).to(device)
        n_imgs = len(paths)
        # Yaw shifts: 0, 1 patch, 8 patches (90 deg), 16 patches (180 deg)
        yaw_xroll_s1 = np.zeros((n_imgs, G_w), dtype=np.float64)
        yaw_xroll_90 = np.zeros((n_imgs, G_w), dtype=np.float64)
        yaw_xroll_180 = np.zeros((n_imgs, G_w), dtype=np.float64)
        norm_col = np.zeros((G_w,), dtype=np.float64)
        norm_row = np.zeros((G_h,), dtype=np.float64)

        off = 0
        for imgs in loader:
            B = imgs.size(0)
            imgs = imgs.to(device, non_blocking=True)
            sl = slice(off, off + B)

            def enc_erp(x):
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    hr = forward_rect_vit(target_encoder, x, pe_enc).float()
                return hr, F.layer_norm(hr, (D,))

            hr0, h0 = enc_erp(imgs)
            h0_v = h0.view(B, G_h, G_w, D)
            nrm = hr0.view(B, G_h, G_w, D).norm(dim=-1)
            norm_col += nrm.mean(dim=1).sum(dim=0).cpu().numpy()
            norm_row += nrm.mean(dim=2).sum(dim=0).cpu().numpy()

            for s, store in ((1, yaw_xroll_s1), (G_w // 4, yaw_xroll_90), (G_w // 2, yaw_xroll_180)):
                _, hs = enc_erp(torch.roll(imgs, shifts=s * p, dims=-1))
                hs_aligned = torch.roll(hs.view(B, G_h, G_w, D), shifts=-s, dims=2)
                d = (1.0 - F.cosine_similarity(h0_v[:, 1:-1], hs_aligned[:, 1:-1], dim=-1)).mean(dim=1).cpu().numpy()
                store[sl] = d
            off += B

        # Yaw-persistence: correlation of per-column error map across 0 vs 90/180 deg rolls (mean across images)
        col_s1 = yaw_xroll_s1.mean(axis=0)
        col_90 = yaw_xroll_90.mean(axis=0)
        col_180 = yaw_xroll_180.mean(axis=0)
        r_s1_90 = float(pearsonr(col_s1, col_90)[0]) if np.std(col_s1) > 0 and np.std(col_90) > 0 else None
        r_90_180 = float(pearsonr(col_90, col_180)[0]) if np.std(col_90) > 0 and np.std(col_180) > 0 else None
        results[mode_name] = {
            "s1_last_minus_first_cosd": bootstrap_ci(yaw_xroll_s1[:, -1] - yaw_xroll_s1[:, 0], n_boot, 1),
            "s1_last_minus_mid_cosd": bootstrap_ci(yaw_xroll_s1[:, -1] - yaw_xroll_s1[:, 4:-4].mean(axis=1), n_boot, 2),
            "s1_first_minus_mid_cosd": bootstrap_ci(yaw_xroll_s1[:, 0] - yaw_xroll_s1[:, 4:-4].mean(axis=1), n_boot, 3),
            "col_profile_s1_mean": [round(float(x), 5) for x in col_s1],
            "norm_col_mean": [round(float(x / n_imgs), 3) for x in norm_col],
            "norm_row_mean": [round(float(x / n_imgs), 3) for x in norm_row],
            "yaw_persistence_r_s1_vs_90": None if r_s1_90 is None else round(r_s1_90, 4),
            "yaw_persistence_r_90_vs_180": None if r_90_180 is None else round(r_90_180, 4),
        }
    return results


def run_m1_cleanctx(encoder, predictor, target_encoder, paths, cfg, G, p, device, use_bf16, bs, n_draws, n_boot, num_workers, seed, smoke):
    """M1 error map with row/col H-1 STRICTLY EXCLUDED from context (matches training)."""
    ds = PairedViewDataset(paths, G, p, synthetic=smoke)
    loader = DataLoader(ds, batch_size=min(bs, len(paths)), shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    n_imgs = len(paths)
    rng = random.Random(seed + 777)
    pair_sum = {k: np.zeros((n_imgs, 2)) for k in ("bottom", "top", "right", "left")}
    pair_cnt = {k: np.zeros((n_imgs, 2), dtype=np.int64) for k in pair_sum}
    g_sum = np.zeros((G, G)); g_cnt = np.zeros((G, G), dtype=np.int64)

    off = 0
    for full_imgs, _ in loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, p)
        hv = {}
        for k in ((0, 0), (0, 1), (1, 0), (1, 1)):
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                hr = target_encoder(views[k]).float()
            hv[k] = F.layer_norm(hr, (hr.size(-1),))
        D = hv[(0, 0)].size(-1)
        sl = slice(off, off + B)
        for _ in range(n_draws):
            blocks = sample_content_blocks(rng, G, cfg["mask"]["pred_mask_scale"], cfg["mask"]["aspect_ratio"], int(cfg["mask"]["num_pred_masks"]))
            for (oy, ox) in ((0, 0), (0, 1), (1, 0), (1, 1)):
                tgt_union = np.zeros((G, G), dtype=bool)
                mp = []
                for (tc, lc, bh, bw) in blocks:
                    r0, c0 = tc - oy, lc - ox
                    rr, cc = np.meshgrid(np.arange(r0, r0 + bh), np.arange(c0, c0 + bw), indexing="ij")
                    tgt_union[rr, cc] = True
                    mp.append(torch.from_numpy((rr * G + cc).reshape(-1)).long().unsqueeze(0).repeat(B, 1).to(device))
                ctx_mask = ~tgt_union
                # Strictly exclude never-trained last row/col from context!
                ctx_mask[-1, :] = False
                ctx_mask[:, -1] = False
                cidx = np.flatnonzero(ctx_mask.reshape(-1))
                if cidx.size == 0:
                    continue
                me = [torch.from_numpy(cidx).long().unsqueeze(0).repeat(B, 1).to(device)]
                with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                    zc = encoder(views[(oy, ox)], masks=me)
                    zp = predictor(zc, masks_x=me, masks=mp)
                ht = torch.cat([torch.gather(hv[(oy, ox)], 1, m.unsqueeze(-1).expand(-1, -1, D)) for m in mp], dim=0)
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
                        ("right", (cc == G - 1) & ir, ox),
                        ("left", (cc == 1) & ir, 0 if ox == 1 else 1),
                    ):
                        if sel.any():
                            pair_sum[pn][sl, side] += l1[pi][:, sel].sum(axis=1)
                            pair_cnt[pn][sl, side] += int(sel.sum())
        off += B

    d = {pn: safe_div(pair_sum[pn], pair_cnt[pn]) for pn in pair_sum}
    diffs = {pn: d[pn][:, 0] - d[pn][:, 1] for pn in d}
    gmap = safe_div(g_sum, g_cnt)
    return {
        "mean_l1": round(float(np.nanmean(gmap)), 6),
        "delta_bottom": bootstrap_ci(diffs["bottom"], n_boot, 1),
        "delta_top": bootstrap_ci(diffs["top"], n_boot, 2),
        "bottom_minus_top": bootstrap_ci(diffs["bottom"] - diffs["top"], n_boot, 3),
        "delta_right": bootstrap_ci(diffs["right"], n_boot, 4),
        "delta_left": bootstrap_ci(diffs["left"], n_boot, 5),
        "right_minus_left": bootstrap_ci(diffs["right"] - diffs["left"], n_boot, 6),
    }, gmap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["enc_vs_tgt", "layer_trace", "erp_16x32", "m1_cleanctx", "all"], default="all")
    parser.add_argument("--model-type", choices=["ijepa", "mae"], default="ijepa")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--n-draws", type=int, default=12)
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
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    n_boot = 500 if args.smoke_test else 10000
    nw = 0 if args.smoke_test else min(args.num_workers, 4)
    if args.smoke_test:
        args.max_images = min(args.max_images, 8)
        args.batch_size = min(args.batch_size, 4)
        args.n_draws = 2
        paths = [f"syn_{i}" for i in range(args.max_images)]
    else:
        paths = list_images(args.data_dir, args.max_images, args.seed)

    t0 = time.time()
    out = {"mode": args.mode, "model_type": args.model_type, "config": os.path.basename(args.config), "n_images": len(paths)}

    if args.model_type == "mae":
        model, _ = load_mae_model(args.ckpt, model_name="vit_huge_patch14_224", smoke_test=args.smoke_test)
        crop = model.patch_embed.img_size[0]; p = model.patch_embed.patch_size[0]; G = crop // p
        if use_bf16:
            model = model.to(dtype=torch.bfloat16)
        model.to(device).eval()
        ds = PairedViewDataset(paths, G, p, synthetic=args.smoke_test)
        if args.mode in ("layer_trace", "all"):
            out["layer_trace_mae"] = run_layer_trace(model, ds, G, p, model.embed_dim, device, use_bf16, args.batch_size, nw, is_mae=True)
    else:
        crop = int(cfg["data"]["crop_size"]); p = int(cfg["mask"]["patch_size"]); G = crop // p
        enc, pred, tgt = build_models(cfg, smoke_test=args.smoke_test)
        if not args.smoke_test:
            load_weights(enc, pred, tgt, args.ckpt)
        if use_bf16:
            enc = enc.to(dtype=torch.bfloat16); pred = pred.to(dtype=torch.bfloat16); tgt = tgt.to(dtype=torch.bfloat16)
        enc.to(device).eval(); pred.to(device).eval(); tgt.to(device).eval()
        ds = PairedViewDataset(paths, G, p, synthetic=args.smoke_test)
        D = enc.embed_dim

        if args.mode in ("enc_vs_tgt", "all"):
            print("=== [enc_vs_tgt] target_encoder vs context encoder ===", flush=True)
            out["enc_vs_tgt"] = {
                "target_encoder": eval_m3_single_encoder(tgt, ds, G, p, D, device, use_bf16, args.batch_size, n_boot, nw),
                "context_encoder": eval_m3_single_encoder(enc, ds, G, p, D, device, use_bf16, args.batch_size, n_boot, nw),
            }
        if args.mode in ("layer_trace", "all"):
            print("=== [layer_trace] target_encoder & context_encoder ===", flush=True)
            out["layer_trace"] = {
                "target_encoder": run_layer_trace(tgt, ds, G, p, D, device, use_bf16, args.batch_size, nw),
                "context_encoder": run_layer_trace(enc, ds, G, p, D, device, use_bf16, args.batch_size, nw),
            }
        if args.mode in ("erp_16x32", "all"):
            print("=== [erp_16x32] SphereShift-JEPA seam & yaw-persistence ===", flush=True)
            out["erp_16x32"] = run_erp_16x32(enc, pred, tgt, paths, p, G, G * 2, device, use_bf16, max(1, args.batch_size // 2), n_boot, nw, args.smoke_test)
        if args.mode in ("m1_cleanctx", "all"):
            print("=== [m1_cleanctx] M1 with row/col H-1 excluded from context ===", flush=True)
            res_cc, gmap_cc = run_m1_cleanctx(enc, pred, tgt, paths, cfg, G, p, device, use_bf16, args.batch_size, args.n_draws, n_boot, nw, args.seed, args.smoke_test)
            out["m1_cleanctx"] = res_cc
            np.save(os.path.join(args.out_dir, "m1_cleanctx_l1_map.npy"), gmap_cc)

    out["elapsed_s"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out_dir, "wave3_deep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved wave3_deep to {args.out_dir} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
