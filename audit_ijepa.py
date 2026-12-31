"""Phase 1 I-JEPA blind-strip audit (M1 predictor error, M2 context ablation, M3 frozen features).

Uses the exact model classes and LayerNorm target definition from facebookresearch/ijepa.
Runs at native resolution ONLY (never triggers the interpolate_pos_encoding CLS bug).
Fits comfortably on a 10 GB H100 MIG slice in bf16, with automatic batch-size backoff on OOM.

Paired-view design (no vertical flips):
  Resize each image to ((G+1)*p, (G+1)*p). Extract 4 views at offsets (oy*p, ox*p), oy,ox in {0,1}.
  In view (oy, ox), grid cell (r, c) contains content patch (r + oy, c + ox) of the (G+1)x(G+1) grid.
  Every content patch in [1..G-1] x [1..G-1] is visible in ALL 4 views.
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

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import yaml

import src.models.vision_transformer as vit

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def strip_module_prefix(state_dict):
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def list_images(data_dir, max_images, seed):
    paths = []
    for root, _, files in os.walk(data_dir):
        for fn in files:
            if fn.lower().endswith(IMG_EXTS):
                paths.append(os.path.join(root, fn))
    paths.sort()
    if not paths:
        raise FileNotFoundError(f"No images found under {data_dir}")
    rng = random.Random(seed)
    rng.shuffle(paths)
    if max_images > 0:
        paths = paths[:max_images]
    return paths


class PairedViewDataset(Dataset):
    """Returns normalized ((G+1)*p, (G+1)*p) tensor and unnormalized (G+1, G+1, 48) pixel targets."""

    def __init__(self, paths, grid_size, patch_size, pix_sub=4, synthetic=False):
        self.paths = paths
        self.G = grid_size
        self.p = patch_size
        self.full_sz = (grid_size + 1) * patch_size
        self.pix_sub = pix_sub
        self.synthetic = synthetic

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.synthetic:
            g = torch.Generator()
            g.manual_seed(10000 + idx)
            # Smooth-ish random image so pixel probe R^2 is well-conditioned in smoke test
            low = torch.rand(3, self.G + 1, self.G + 1, generator=g)
            img_t = F.interpolate(low.unsqueeze(0), size=(self.full_sz, self.full_sz), mode="bicubic", align_corners=False).squeeze(0).clamp(0.0, 1.0)
        else:
            with Image.open(self.paths[idx]) as im:
                im = im.convert("RGB")
                im = im.resize((self.full_sz, self.full_sz), Image.BICUBIC)
                img_t = TF.to_tensor(im)  # (3, (G+1)*p, (G+1)*p) in [0, 1]

        # Downsampled patch pixels: (3, (G+1)*pix_sub, (G+1)*pix_sub) -> (G+1, G+1, pix_sub*pix_sub*3)
        pix_grid = F.adaptive_avg_pool2d(
            img_t.unsqueeze(0),
            ((self.G + 1) * self.pix_sub, (self.G + 1) * self.pix_sub),
        ).squeeze(0)  # (3, (G+1)*s, (G+1)*s)
        s = self.pix_sub
        pix_patches = (
            pix_grid.view(3, self.G + 1, s, self.G + 1, s)
            .permute(1, 3, 2, 4, 0)
            .reshape(self.G + 1, self.G + 1, s * s * 3)
            .contiguous()
        )
        img_norm = TF.normalize(img_t, IMAGENET_MEAN, IMAGENET_STD)
        return img_norm, pix_patches


def build_models(cfg, smoke_test=False):
    crop_size = int(cfg["data"]["crop_size"])
    patch_size = int(cfg["mask"]["patch_size"])
    if smoke_test:
        model_name = "vit_tiny"
        pred_depth = 2
        pred_emb_dim = 96
    else:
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


def load_weights(encoder, predictor, target_encoder, ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    for name, mod in (("encoder", encoder), ("predictor", predictor), ("target_encoder", target_encoder)):
        sd = strip_module_prefix(ckpt[name])
        mod.load_state_dict(sd, strict=True)
    return ckpt.get("meta", {"epoch": ckpt.get("epoch")})


def sample_content_blocks(rng, G, scale_range, ar_range, n_blocks):
    """Sample n_blocks rectangles in CONTENT coordinates [1 .. G-1] x [1 .. G-1].
    Guarantees every sampled patch is visible in all 4 paired views (oy, ox in {0, 1}).
    """
    c_min, c_max = 1, G - 1  # inclusive
    span = c_max - c_min + 1  # G - 1
    min_s, max_s = scale_range
    min_ar, max_ar = ar_range

    s = rng.uniform(min_s, max_s)
    ar = rng.uniform(min_ar, max_ar)
    area = int(G * G * s)
    h = max(1, min(span, int(round(math.sqrt(area * ar)))))
    w = max(1, min(span, int(round(math.sqrt(area / ar)))))

    blocks = []
    for _ in range(n_blocks):
        top_c = rng.randint(c_min, c_max - h + 1)
        left_c = rng.randint(c_min, c_max - w + 1)
        blocks.append((top_c, left_c, h, w))
    return blocks


def blocks_to_view_masks(blocks, G, oy, ox, device, batch_size):
    """Convert content-coordinate blocks into per-view target masks and complement context mask."""
    masks_pred = []
    tgt_union = np.zeros((G, G), dtype=bool)
    for (top_c, left_c, h, w) in blocks:
        r0 = top_c - oy
        c0 = left_c - ox
        assert 0 <= r0 and r0 + h <= G and 0 <= c0 and c0 + w <= G, (
            f"Block out of view bounds: r0={r0}, h={h}, c0={c0}, w={w}, G={G}"
        )
        rr, cc = np.meshgrid(np.arange(r0, r0 + h), np.arange(c0, c0 + w), indexing="ij")
        idx = (rr * G + cc).reshape(-1)
        tgt_union[rr, cc] = True
        t = torch.from_numpy(idx).long().unsqueeze(0).repeat(batch_size, 1).to(device)
        masks_pred.append(t)

    ctx_idx = np.flatnonzero(~tgt_union.reshape(-1))
    if ctx_idx.size == 0:
        return None, None
    ctx_t = torch.from_numpy(ctx_idx).long().unsqueeze(0).repeat(batch_size, 1).to(device)
    return [ctx_t], masks_pred


def extract_views(full_imgs, G, p):
    """Return dict {(oy, ox): tensor (B, 3, G*p, G*p)}."""
    sz = G * p
    views = {}
    for oy in (0, 1):
        for ox in (0, 1):
            y0, x0 = oy * p, ox * p
            views[(oy, ox)] = full_imgs[:, :, y0:y0 + sz, x0:x0 + sz]
    return views


def make_m2_masks(G, device, batch_size):
    """Central target block and 4 matched-area context masks."""
    t_sz = max(4, G // 4)
    r0 = (G - t_sz) // 2
    c0 = (G - t_sz) // 2
    rr, cc = np.meshgrid(np.arange(r0, r0 + t_sz), np.arange(c0, c0 + t_sz), indexing="ij")
    tgt_mask = np.zeros((G, G), dtype=bool)
    tgt_mask[rr, cc] = True
    tgt_idx = torch.from_numpy((rr * G + cc).reshape(-1)).long().unsqueeze(0).repeat(batch_size, 1).to(device)

    full = ~tgt_mask
    drop_last = full.copy()
    drop_last[-1, :] = False
    drop_last[:, -1] = False

    drop_first = full.copy()
    drop_first[0, :] = False
    drop_first[:, 0] = False

    drop_second_last = full.copy()
    drop_second_last[-2, :] = False
    drop_second_last[:, -2] = False

    ctxs = {}
    for name, m in (
        ("full", full),
        ("drop_last", drop_last),
        ("drop_first", drop_first),
        ("drop_second_last", drop_second_last),
    ):
        idx = np.flatnonzero(m.reshape(-1))
        ctxs[name] = torch.from_numpy(idx).long().unsqueeze(0).repeat(batch_size, 1).to(device)
    return tgt_idx, ctxs, (r0, c0, t_sz)


def run_batch(
    full_imgs,
    pix_patches,
    img_offset,
    encoder,
    predictor,
    target_encoder,
    G,
    p,
    cfg,
    n_draws,
    rng,
    device,
    use_bf16,
    acc,
    m2_tgt_info,
):
    B = full_imgs.size(0)
    views = extract_views(full_imgs, G, p)
    amp_enabled = use_bf16 and str(device).startswith("cuda")

    # 1. Target encoder forward on all 4 views (shared by M1, M2, M3)
    h_views = {}
    h_raw_views = {}
    for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
        v = views[key]
        assert v.shape[-2] == G * p and v.shape[-1] == G * p, "Must run at native crop_size!"
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=amp_enabled):
            hr = target_encoder(v)  # (B, G*G, D)
        hr_f = hr.float()
        hl_f = F.layer_norm(hr_f, (hr_f.size(-1),))  # exact training target
        h_raw_views[key] = hr_f
        h_views[key] = hl_f

    D = h_views[(0, 0)].size(-1)
    idx_slice = slice(img_offset, img_offset + B)

    # 2. M3(a): Cross-view consistency (1 - cos, worse = positive) on LN'd features
    # Row shift: compare content row (cy) in oy=0 [grid row cy] vs oy=1 [grid row cy-1], for cy in 1..G-1
    # Map shape per image: (G-1, G) for content rows 1..G-1 across cols
    for ox in (0, 1):
        fa = h_views[(0, ox)].view(B, G, G, D)[:, 1:, :, :]      # content rows 1..G-1 at grid rows 1..G-1
        fb = h_views[(1, ox)].view(B, G, G, D)[:, :-1, :, :]     # content rows 1..G-1 at grid rows 0..G-2
        d_row = (1.0 - F.cosine_similarity(fa, fb, dim=-1)).cpu().numpy()  # (B, G-1, G)
        acc["m3_row_shift_sum"] += d_row.sum(axis=0)
        acc["m3_row_shift_cnt"] += B
        # Paired boundary sums (averaged across ox in {0,1} and cols 1..G-1 -> exclude corner col 0/G-1 effects cleanly)
        # Note: slice [:, :, 1:-1] keeps pure interior columns for clean row-only asymmetry!
        # Wait: include content cols 1..G-1 (grid cols 1-ox..G-1-ox); slicing inner G-2 avoids corner confounding.
        acc["m3_pair_row_bottom"][idx_slice] += d_row[:, -1, 1:-1].mean(axis=1) / 2.0
        acc["m3_pair_row_top"][idx_slice] += d_row[:, 0, 1:-1].mean(axis=1) / 2.0
        acc["m3_pair_row_ctrl_bottom"][idx_slice] += d_row[:, -2, 1:-1].mean(axis=1) / 2.0
        acc["m3_pair_row_ctrl_top"][idx_slice] += d_row[:, 1, 1:-1].mean(axis=1) / 2.0
        acc["m3_pair_row_mid"][idx_slice] += d_row[:, 2:-2, 1:-1].mean(axis=(1, 2)) / 2.0

    for oy in (0, 1):
        fa = h_views[(oy, 0)].view(B, G, G, D)[:, :, 1:, :]      # content cols 1..G-1 at grid cols 1..G-1
        fb = h_views[(oy, 1)].view(B, G, G, D)[:, :, :-1, :]     # content cols 1..G-1 at grid cols 0..G-2
        d_col = (1.0 - F.cosine_similarity(fa, fb, dim=-1)).cpu().numpy()  # (B, G, G-1)
        acc["m3_col_shift_sum"] += d_col.sum(axis=0)
        acc["m3_col_shift_cnt"] += B
        acc["m3_pair_col_right"][idx_slice] += d_col[:, 1:-1, -1].mean(axis=1) / 2.0
        acc["m3_pair_col_left"][idx_slice] += d_col[:, 1:-1, 0].mean(axis=1) / 2.0
        acc["m3_pair_col_ctrl_right"][idx_slice] += d_col[:, 1:-1, -2].mean(axis=1) / 2.0
        acc["m3_pair_col_ctrl_left"][idx_slice] += d_col[:, 1:-1, 1].mean(axis=1) / 2.0
        acc["m3_pair_col_mid"][idx_slice] += d_col[:, 1:-1, 2:-2].mean(axis=(1, 2)) / 2.0

    # Raw feature norm & std diagnostic map (view 0,0)
    h00 = h_raw_views[(0, 0)].view(B, G, G, D)
    acc["m3_raw_norm_sum"] += h00.norm(dim=-1).cpu().numpy().sum(axis=0)
    acc["m3_raw_std_sum"] += h00.std(dim=-1).cpu().numpy().sum(axis=0)
    acc["m3_raw_cnt"] += B

    # 3. M3(b): Accumulate pooled ridge normal equations on train split (all views, interior patches)
    # Wait: ridge uses standardized view (0,0) features on train images -> test on ALL 4 views of test images.
    # For global alignment across positions, fit on train images' interior patches [1..G-2, 1..G-2] of view (0,0).
    for bi in range(B):
        gi = img_offset + bi
        if gi < acc["n_train"]:
            # (G-2)*(G-2) interior patches
            feats = h_views[(0, 0)][bi].view(G, G, D)[1:-1, 1:-1].reshape(-1, D).cpu().numpy().astype(np.float64)
            targs = pix_patches[bi, 1:G - 1, 1:G - 1].reshape(-1, acc["pix_dim"]).numpy().astype(np.float64)
            ones = np.ones((feats.shape[0], 1), dtype=np.float64)
            Xb = np.concatenate([feats, ones], axis=1)
            acc["ridge_xtx"] += Xb.T @ Xb
            acc["ridge_xty"] += Xb.T @ targs
            acc["ridge_y_sum"] += targs.sum(axis=0)
            acc["ridge_y2_sum"] += (targs ** 2).sum(axis=0)
            acc["ridge_n"] += targs.shape[0]

    # 4. M2: Central target block context ablation on view (0, 0)
    tgt_idx_m2, ctxs_m2, (mr0, mc0, mt_sz) = m2_tgt_info
    tgt_gather = tgt_idx_m2[:B].unsqueeze(-1).expand(-1, -1, D)
    h_m2 = torch.gather(h_views[(0, 0)], dim=1, index=tgt_gather)  # (B, mt_sz^2, D)
    for cname, cidx in ctxs_m2.items():
        cidx_b = cidx[:B]
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=amp_enabled):
            zc = encoder(views[(0, 0)], masks=[cidx_b])
            zp = predictor(zc, masks_x=[cidx_b], masks=[tgt_idx_m2[:B]])
        zp_f = zp.float()
        l1 = (zp_f - h_m2).abs().mean(dim=(1, 2)).cpu().numpy()
        sl1 = F.smooth_l1_loss(zp_f, h_m2, reduction="none").mean(dim=(1, 2)).cpu().numpy()
        cosd = (1.0 - F.cosine_similarity(zp_f, h_m2, dim=-1)).mean(dim=1).cpu().numpy()
        acc[f"m2_{cname}_l1"][idx_slice] = l1
        acc[f"m2_{cname}_sl1"][idx_slice] = sl1
        acc[f"m2_{cname}_cosd"][idx_slice] = cosd

    # 5. M1: Predictor error map across n_draws content-coordinate draws and all 4 paired views
    scale_range = cfg["mask"]["pred_mask_scale"]
    ar_range = cfg["mask"]["aspect_ratio"]
    n_pred = int(cfg["mask"]["num_pred_masks"])

    for _ in range(n_draws):
        blocks = sample_content_blocks(rng, G, scale_range, ar_range, n_pred)
        # Per-draw target position error tensors for paired boundary stats: (B, 4, K_total)
        for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
            oy, ox = key
            masks_enc, masks_pred = blocks_to_view_masks(blocks, G, oy, ox, device, B)
            if masks_enc is None:
                continue
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=amp_enabled):
                z_ctx = encoder(views[key], masks=masks_enc)
                z_pred = predictor(z_ctx, masks_x=masks_enc, masks=masks_pred)  # (n_pred*B, K_t, D)

            # Gather matching targets in same stacked order as apply_masks
            h_tgt_list = []
            for m in masks_pred:
                h_tgt_list.append(torch.gather(h_views[key], dim=1, index=m.unsqueeze(-1).expand(-1, -1, D)))
            h_tgt = torch.cat(h_tgt_list, dim=0)  # (n_pred*B, K_t, D)

            z_f = z_pred.float()
            l1_tok = (z_f - h_tgt).abs().mean(dim=-1)  # (n_pred*B, K_t)
            sl1_tok = F.smooth_l1_loss(z_f, h_tgt, reduction="none").mean(dim=-1)
            cosd_tok = 1.0 - F.cosine_similarity(z_f, h_tgt, dim=-1)

            K_t = l1_tok.size(1)
            l1_np = l1_tok.view(n_pred, B, K_t).cpu().numpy()
            sl1_np = sl1_tok.view(n_pred, B, K_t).cpu().numpy()
            cosd_np = cosd_tok.view(n_pred, B, K_t).cpu().numpy()

            for p_i, (top_c, left_c, bh, bw) in enumerate(blocks):
                # Grid coords in this view
                r0 = top_c - oy
                c0 = left_c - ox
                # Content coords
                cr_arr = np.repeat(np.arange(top_c, top_c + bh), bw)
                cc_arr = np.tile(np.arange(left_c, left_c + bw), bh)
                gr_arr = cr_arr - oy
                gc_arr = cc_arr - ox

                e_l1 = l1_np[p_i]      # (B, K_t)
                e_sl1 = sl1_np[p_i]
                e_cos = cosd_np[p_i]

                # Accumulate full (G, G) grid error map
                np.add.at(acc["m1_l1_sum"], (gr_arr, gc_arr), e_l1.sum(axis=0))
                np.add.at(acc["m1_sl1_sum"], (gr_arr, gc_arr), e_sl1.sum(axis=0))
                np.add.at(acc["m1_cosd_sum"], (gr_arr, gc_arr), e_cos.sum(axis=0))
                np.add.at(acc["m1_cnt"], (gr_arr, gc_arr), B)

                # Accumulate paired boundary stats (content coords matched across oy/ox; exclude corners 1 & G-1 for pure row/col effects)
                inner_c = (cc_arr >= 2) & (cc_arr <= G - 2)
                inner_r = (cr_arr >= 2) & (cr_arr <= G - 2)
                for mname, emap in (("l1", e_l1), ("sl1", e_sl1), ("cosd", e_cos)):
                    # Bottom: content row G-1 -> grid row G-1 (oy=0) vs grid row G-2 (oy=1)
                    sel_b = (cr_arr == (G - 1)) & inner_c
                    if sel_b.any():
                        acc[f"m1_pair_bottom_{mname}_sum"][idx_slice, oy] += emap[:, sel_b].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_bottom_cnt"][idx_slice, oy] += int(sel_b.sum())
                    # Top: content row 1 -> grid row 0 (oy=1) vs grid row 1 (oy=0)
                    sel_t = (cr_arr == 1) & inner_c
                    if sel_t.any():
                        side = 0 if oy == 1 else 1  # side 0 = outer (grid row 0), side 1 = inner (grid row 1)
                        acc[f"m1_pair_top_{mname}_sum"][idx_slice, side] += emap[:, sel_t].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_top_cnt"][idx_slice, side] += int(sel_t.sum())
                    # Interior bottom ctrl: content row G-2 -> grid row G-2 (oy=0) vs grid row G-3 (oy=1)
                    sel_cb = (cr_arr == (G - 2)) & inner_c
                    if sel_cb.any():
                        acc[f"m1_pair_ctrl_bottom_{mname}_sum"][idx_slice, oy] += emap[:, sel_cb].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_ctrl_bottom_cnt"][idx_slice, oy] += int(sel_cb.sum())
                    # Interior top ctrl: content row 2 -> grid row 1 (oy=1) vs grid row 2 (oy=0)
                    sel_ct = (cr_arr == 2) & inner_c
                    if sel_ct.any():
                        side = 0 if oy == 1 else 1
                        acc[f"m1_pair_ctrl_top_{mname}_sum"][idx_slice, side] += emap[:, sel_ct].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_ctrl_top_cnt"][idx_slice, side] += int(sel_ct.sum())
                    # Right: content col G-1 -> grid col G-1 (ox=0) vs grid col G-2 (ox=1)
                    sel_r = (cc_arr == (G - 1)) & inner_r
                    if sel_r.any():
                        acc[f"m1_pair_right_{mname}_sum"][idx_slice, ox] += emap[:, sel_r].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_right_cnt"][idx_slice, ox] += int(sel_r.sum())
                    # Left: content col 1 -> grid col 0 (ox=1) vs grid col 1 (ox=0)
                    sel_l = (cc_arr == 1) & inner_r
                    if sel_l.any():
                        side = 0 if ox == 1 else 1
                        acc[f"m1_pair_left_{mname}_sum"][idx_slice, side] += emap[:, sel_l].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_left_cnt"][idx_slice, side] += int(sel_l.sum())
                    # Interior right ctrl: content col G-2 -> grid col G-2 (ox=0) vs grid col G-3 (ox=1)
                    sel_cr = (cc_arr == (G - 2)) & inner_r
                    if sel_cr.any():
                        acc[f"m1_pair_ctrl_right_{mname}_sum"][idx_slice, ox] += emap[:, sel_cr].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_ctrl_right_cnt"][idx_slice, ox] += int(sel_cr.sum())
                    # Interior left ctrl: content col 2 -> grid col 1 (ox=1) vs grid col 2 (ox=0)
                    sel_cl = (cc_arr == 2) & inner_r
                    if sel_cl.any():
                        side = 0 if ox == 1 else 1
                        acc[f"m1_pair_ctrl_left_{mname}_sum"][idx_slice, side] += emap[:, sel_cl].sum(axis=1)
                        if mname == "l1":
                            acc["m1_pair_ctrl_left_cnt"][idx_slice, side] += int(sel_cl.sum())


def eval_ridge_on_test(test_loader, target_encoder, G, p, D, pix_dim, W_ridge, y_mean_tr, y_var_tr, device, use_bf16, n_test):
    """Evaluate pooled ridge probe on held-out test images across all 4 paired views."""
    amp_enabled = use_bf16 and str(device).startswith("cuda")
    mse_grid_sum = np.zeros((G, G), dtype=np.float64)
    sse_grid_sum = np.zeros((G, G, pix_dim), dtype=np.float64)
    y_grid_sum = np.zeros((G, G, pix_dim), dtype=np.float64)
    y2_grid_sum = np.zeros((G, G, pix_dim), dtype=np.float64)
    grid_cnt = np.zeros((G, G), dtype=np.int64)

    pair_names = (
        "bottom", "top", "right", "left",
        "ctrl_bottom", "ctrl_top", "ctrl_right", "ctrl_left",
    )
    pair_mse = {pn: np.zeros((n_test, 2), dtype=np.float64) for pn in pair_names}

    # Test offset
    offset = 0
    for full_imgs, pix_patches in test_loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, p)
        pix_np = pix_patches.numpy().astype(np.float64)  # (B, G+1, G+1, pix_dim)

        for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
            oy, ox = key
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=amp_enabled):
                hr = target_encoder(views[key])
            hf = F.layer_norm(hr.float(), (D,)).cpu().numpy().astype(np.float64)  # (B, G*G, D)
            ones = np.ones((B, G * G, 1), dtype=np.float64)
            Xb = np.concatenate([hf, ones], axis=-1)
            pred = Xb @ W_ridge  # (B, G*G, pix_dim)
            pred = pred.reshape(B, G, G, pix_dim)
            targ = pix_np[:, oy:oy + G, ox:ox + G, :]
            err2 = (pred - targ) ** 2  # (B, G, G, pix_dim)
            mse_pos = err2.mean(axis=-1)  # (B, G, G)

            if key == (0, 0):
                mse_grid_sum += mse_pos.sum(axis=0)
                sse_grid_sum += err2.sum(axis=0)
                y_grid_sum += targ.sum(axis=0)
                y2_grid_sum += (targ ** 2).sum(axis=0)
                grid_cnt += B

            sl = slice(offset, offset + B)
            # Paired content-matched comparisons (average across orthogonal offset, inner cols/rows 1:-1)
            if ox in (0, 1):
                # bottom: content row G-1 at grid row G-1 (oy=0) vs grid row G-2 (oy=1)
                pair_mse["bottom"][sl, oy] += mse_pos[:, G - 1 - oy, 1:-1].mean(axis=1) / 2.0
                # top: content row 1 at grid row 0 (oy=1 -> side 0) vs grid row 1 (oy=0 -> side 1)
                side_t = 0 if oy == 1 else 1
                pair_mse["top"][sl, side_t] += mse_pos[:, 1 - oy, 1:-1].mean(axis=1) / 2.0
                # ctrl_bottom: content row G-2 at grid row G-2 (oy=0) vs grid row G-3 (oy=1)
                pair_mse["ctrl_bottom"][sl, oy] += mse_pos[:, G - 2 - oy, 1:-1].mean(axis=1) / 2.0
                # ctrl_top: content row 2 at grid row 1 (oy=1 -> side 0) vs grid row 2 (oy=0 -> side 1)
                pair_mse["ctrl_top"][sl, side_t] += mse_pos[:, 2 - oy, 1:-1].mean(axis=1) / 2.0
            if oy in (0, 1):
                pair_mse["right"][sl, ox] += mse_pos[:, 1:-1, G - 1 - ox].mean(axis=1) / 2.0
                side_l = 0 if ox == 1 else 1
                pair_mse["left"][sl, side_l] += mse_pos[:, 1:-1, 1 - ox].mean(axis=1) / 2.0
                pair_mse["ctrl_right"][sl, ox] += mse_pos[:, 1:-1, G - 2 - ox].mean(axis=1) / 2.0
                pair_mse["ctrl_left"][sl, side_l] += mse_pos[:, 1:-1, 2 - ox].mean(axis=1) / 2.0

        offset += B

    mse_map = mse_grid_sum / np.maximum(grid_cnt, 1)
    y_mean_pos = y_grid_sum / np.maximum(grid_cnt[..., None], 1)
    y_var_pos = np.maximum(y2_grid_sum / np.maximum(grid_cnt[..., None], 1) - y_mean_pos ** 2, 1e-12)
    sse_pos_mean = sse_grid_sum / np.maximum(grid_cnt[..., None], 1)
    r2_map = 1.0 - sse_pos_mean.sum(axis=-1) / np.maximum(y_var_pos.sum(axis=-1), 1e-12)
    # Also R2 using global train variance (avoids per-position target variance confound)
    r2_global_var_map = 1.0 - mse_map / max(float(y_var_tr.mean()), 1e-12)
    return mse_map, r2_map, r2_global_var_map, pair_mse


def init_accumulators(n_imgs, n_train, G, D, pix_dim):
    acc = {
        "n_train": n_train,
        "pix_dim": pix_dim,
        "m1_l1_sum": np.zeros((G, G), dtype=np.float64),
        "m1_sl1_sum": np.zeros((G, G), dtype=np.float64),
        "m1_cosd_sum": np.zeros((G, G), dtype=np.float64),
        "m1_cnt": np.zeros((G, G), dtype=np.int64),
        "m3_row_shift_sum": np.zeros((G - 1, G), dtype=np.float64),
        "m3_row_shift_cnt": np.zeros((G - 1, G), dtype=np.int64),
        "m3_col_shift_sum": np.zeros((G, G - 1), dtype=np.float64),
        "m3_col_shift_cnt": np.zeros((G, G - 1), dtype=np.int64),
        "m3_raw_norm_sum": np.zeros((G, G), dtype=np.float64),
        "m3_raw_std_sum": np.zeros((G, G), dtype=np.float64),
        "m3_raw_cnt": np.zeros((G, G), dtype=np.int64),
        "ridge_xtx": np.zeros((D + 1, D + 1), dtype=np.float64),
        "ridge_xty": np.zeros((D + 1, pix_dim), dtype=np.float64),
        "ridge_y_sum": np.zeros((pix_dim,), dtype=np.float64),
        "ridge_y2_sum": np.zeros((pix_dim,), dtype=np.float64),
        "ridge_n": 0,
    }
    for pn in ("row_bottom", "row_top", "row_ctrl_bottom", "row_ctrl_top", "row_mid",
               "col_right", "col_left", "col_ctrl_right", "col_ctrl_left", "col_mid"):
        acc[f"m3_pair_{pn}"] = np.zeros((n_imgs,), dtype=np.float64)

    for cname in ("full", "drop_last", "drop_first", "drop_second_last"):
        for mname in ("l1", "sl1", "cosd"):
            acc[f"m2_{cname}_{mname}"] = np.zeros((n_imgs,), dtype=np.float64)

    for pn in ("bottom", "top", "right", "left",
               "ctrl_bottom", "ctrl_top", "ctrl_right", "ctrl_left"):
        acc[f"m1_pair_{pn}_cnt"] = np.zeros((n_imgs, 2), dtype=np.int64)
        for mname in ("l1", "sl1", "cosd"):
            acc[f"m1_pair_{pn}_{mname}_sum"] = np.zeros((n_imgs, 2), dtype=np.float64)
    return acc


def safe_div(num, den):
    out = np.full_like(num, np.nan, dtype=np.float64)
    mask = den > 0
    out[mask] = num[mask] / den[mask]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to ijepa YAML config")
    parser.add_argument("--ckpt", default=None, help="Slim .pt or official .pth.tar checkpoint")
    parser.add_argument("--data-dir", default=None, help="Directory with evaluation images")
    parser.add_argument("--out-dir", required=True, help="Output directory for results")
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--n-draws", type=int, default=16, help="Mask draws per image for M1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ridge-lam", type=float, default=10.0)
    parser.add_argument("--pix-sub", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--smoke-test", action="store_true", help="Run tiny random vit_tiny on synthetic images")
    args = parser.parse_args()

    if args.num_workers > 4:
        print(f"Capping num_workers from {args.num_workers} to 4 (cluster rule).", flush=True)
        args.num_workers = 4

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"

    crop_size = int(cfg["data"]["crop_size"])
    patch_size = int(cfg["mask"]["patch_size"])
    G = crop_size // patch_size
    assert G * patch_size == crop_size, "crop_size must be divisible by patch_size"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    print(f"=== I-JEPA Audit ===\nconfig={args.config}\nG={G}x{G}, p={patch_size}, crop={crop_size}, device={device}, bf16={use_bf16}, smoke={args.smoke_test}", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}, total VRAM: {props.total_memory / (1024**3):.2f} GiB", flush=True)

    encoder, predictor, target_encoder = build_models(cfg, smoke_test=args.smoke_test)
    ckpt_meta = {"smoke_test": True}
    if not args.smoke_test:
        if not args.ckpt or not args.data_dir:
            raise ValueError("--ckpt and --data-dir are required unless --smoke-test is set")
        ckpt_meta = load_weights(encoder, predictor, target_encoder, args.ckpt)
        print(f"Loaded checkpoint: {args.ckpt} | meta={ckpt_meta}", flush=True)
        paths = list_images(args.data_dir, args.max_images, args.seed)
    else:
        if args.max_images == 2000:
            args.max_images = 12
        if args.n_draws == 16:
            args.n_draws = 4
        if args.batch_size == 16:
            args.batch_size = 4
        paths = [f"synthetic_{i}" for i in range(args.max_images)]

    if use_bf16:
        encoder = encoder.to(dtype=torch.bfloat16)
        predictor = predictor.to(dtype=torch.bfloat16)
        target_encoder = target_encoder.to(dtype=torch.bfloat16)

    encoder.to(device).eval()
    predictor.to(device).eval()
    target_encoder.to(device).eval()

    D = encoder.embed_dim
    pix_dim = args.pix_sub * args.pix_sub * 3
    n_imgs = len(paths)
    n_train = n_imgs // 2
    n_test = n_imgs - n_train
    print(f"Images: {n_imgs} (ridge train={n_train}, test={n_test}), D={D}, n_draws={args.n_draws}", flush=True)

    ds = PairedViewDataset(paths, G, patch_size, pix_sub=args.pix_sub, synthetic=args.smoke_test)

    # Automatic batch-size backoff on OOM (saves partial? restarts cleanly from batch_size//2)
    bs = min(args.batch_size, n_imgs)
    t0 = time.time()
    while True:
        try:
            acc = init_accumulators(n_imgs, n_train, G, D, pix_dim)
            m2_tgt_info = make_m2_masks(G, device, bs)
            loader = DataLoader(
                ds, batch_size=bs, shuffle=False,
                num_workers=0 if args.smoke_test else args.num_workers,
                pin_memory=(device.type == "cuda"),
            )
            img_offset = 0
            for b_idx, (full_imgs, pix_patches) in enumerate(loader):
                cur_b = full_imgs.size(0)
                full_imgs = full_imgs.to(device, non_blocking=True)
                run_batch(
                    full_imgs, pix_patches, img_offset,
                    encoder, predictor, target_encoder,
                    G, patch_size, cfg, args.n_draws, rng,
                    device, use_bf16, acc, m2_tgt_info,
                )
                img_offset += cur_b
                if (b_idx + 1) % max(1, len(loader) // 10) == 0 or (b_idx + 1) == len(loader):
                    dt = time.time() - t0
                    print(f"  [{img_offset:4d}/{n_imgs}] batch {b_idx+1}/{len(loader)} (bs={bs}) | {dt:.1f}s", flush=True)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"OOM detected; retrying with batch_size={bs}...", flush=True)
            rng = random.Random(args.seed)
            t0 = time.time()

    # Solve closed-form pooled ridge regression on train split
    print("Solving pooled ridge probe...", flush=True)
    reg = np.eye(D + 1, dtype=np.float64) * args.ridge_lam
    reg[-1, -1] = 0.0  # do not regularize intercept
    W_ridge = np.linalg.solve(acc["ridge_xtx"] + reg, acc["ridge_xty"])
    y_mean_tr = acc["ridge_y_sum"] / max(acc["ridge_n"], 1)
    y_var_tr = np.maximum(acc["ridge_y2_sum"] / max(acc["ridge_n"], 1) - y_mean_tr ** 2, 1e-12)

    test_ds = torch.utils.data.Subset(ds, list(range(n_train, n_imgs)))
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False,
        num_workers=0 if args.smoke_test else args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    ridge_mse_map, ridge_r2_map, ridge_r2_gv_map, ridge_pair_mse = eval_ridge_on_test(
        test_loader, target_encoder, G, patch_size, D, pix_dim,
        W_ridge, y_mean_tr, y_var_tr, device, use_bf16, n_test,
    )

    elapsed = time.time() - t0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        if device.type == "cuda" else 0.0
    )

    # Save M1
    m1_l1_map = safe_div(acc["m1_l1_sum"], acc["m1_cnt"])
    m1_sl1_map = safe_div(acc["m1_sl1_sum"], acc["m1_cnt"])
    m1_cosd_map = safe_div(acc["m1_cosd_sum"], acc["m1_cnt"])
    m1_save = {
        "l1_map": m1_l1_map,
        "sl1_map": m1_sl1_map,
        "cosd_map": m1_cosd_map,
        "cnt_map": acc["m1_cnt"],
    }
    for pn in ("bottom", "top", "right", "left",
               "ctrl_bottom", "ctrl_top", "ctrl_right", "ctrl_left"):
        cnt = acc[f"m1_pair_{pn}_cnt"]
        m1_save[f"pair_{pn}_cnt"] = cnt
        for mname in ("l1", "sl1", "cosd"):
            m1_save[f"pair_{pn}_{mname}"] = safe_div(acc[f"m1_pair_{pn}_{mname}_sum"], cnt)
    np.savez_compressed(os.path.join(args.out_dir, "m1_maps.npz"), **m1_save)

    # Save M2
    m2_save = {}
    for cname in ("full", "drop_last", "drop_first", "drop_second_last"):
        for mname in ("l1", "sl1", "cosd"):
            m2_save[f"{cname}_{mname}"] = acc[f"m2_{cname}_{mname}"]
    m2_save["tgt_box"] = np.array(m2_tgt_info[2], dtype=np.int64)
    np.savez_compressed(os.path.join(args.out_dir, "m2_ctx_ablation.npz"), **m2_save)

    # Save M3
    m3_save = {
        "row_shift_cosd_map": safe_div(acc["m3_row_shift_sum"], acc["m3_row_shift_cnt"]),
        "col_shift_cosd_map": safe_div(acc["m3_col_shift_sum"], acc["m3_col_shift_cnt"]),
        "raw_norm_map": safe_div(acc["m3_raw_norm_sum"], acc["m3_raw_cnt"]),
        "raw_std_map": safe_div(acc["m3_raw_std_sum"], acc["m3_raw_cnt"]),
        "ridge_mse_map": ridge_mse_map,
        "ridge_r2_map": ridge_r2_map,
        "ridge_r2_global_var_map": ridge_r2_gv_map,
    }
    for pn in ("row_bottom", "row_top", "row_ctrl_bottom", "row_ctrl_top", "row_mid",
               "col_right", "col_left", "col_ctrl_right", "col_ctrl_left", "col_mid"):
        m3_save[f"pair_{pn}"] = acc[f"m3_pair_{pn}"]
    for pn, arr in ridge_pair_mse.items():
        m3_save[f"ridge_pair_{pn}_mse"] = arr
    np.savez_compressed(os.path.join(args.out_dir, "m3_features.npz"), **m3_save)

    # Summary JSON (quick point estimates; full bootstrap CIs computed in analyze_audit.py)
    def quick_delta(arr):
        valid = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
        if not valid.any():
            return None
        return round(float((arr[valid, 0] - arr[valid, 1]).mean()), 6)

    summary = {
        "model_type": "ijepa",
        "config": os.path.basename(args.config),
        "ckpt_meta": ckpt_meta,
        "grid_shape": [G, G],
        "patch_size": patch_size,
        "crop_size": crop_size,
        "embed_dim": D,
        "n_images": n_imgs,
        "n_train_ridge": n_train,
        "n_test_ridge": n_test,
        "n_draws": args.n_draws,
        "batch_size_final": bs,
        "dtype": "bf16" if use_bf16 else "fp32",
        "device": str(device),
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gib": round(peak_vram_gb, 3),
        "smoke_test": bool(args.smoke_test),
        "m1_quick_l1": {
            "mean": round(float(np.nanmean(m1_l1_map)), 6),
            "delta_bottom": quick_delta(m1_save["pair_bottom_l1"]),
            "delta_top": quick_delta(m1_save["pair_top_l1"]),
            "delta_right": quick_delta(m1_save["pair_right_l1"]),
            "delta_left": quick_delta(m1_save["pair_left_l1"]),
        },
        "m2_quick_l1": {
            cname: round(float(m2_save[f"{cname}_l1"].mean()), 6)
            for cname in ("full", "drop_last", "drop_first", "drop_second_last")
        },
        "m3_quick": {
            "row_bottom_cosd": round(float(m3_save["pair_row_bottom"].mean()), 6),
            "row_top_cosd": round(float(m3_save["pair_row_top"].mean()), 6),
            "col_right_cosd": round(float(m3_save["pair_col_right"].mean()), 6),
            "col_left_cosd": round(float(m3_save["pair_col_left"].mean()), 6),
            "ridge_r2_mean": round(float(np.nanmean(ridge_r2_map)), 4),
            "ridge_delta_bottom_mse": quick_delta(ridge_pair_mse["bottom"]),
            "ridge_delta_top_mse": quick_delta(ridge_pair_mse["top"]),
            "ridge_delta_right_mse": quick_delta(ridge_pair_mse["right"]),
            "ridge_delta_left_mse": quick_delta(ridge_pair_mse["left"]),
        },
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {elapsed:.1f}s (peak VRAM {peak_vram_gb:.2f} GiB). Summary saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
