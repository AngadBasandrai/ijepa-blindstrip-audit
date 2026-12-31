"""MAE ViT-H/14 negative control (M3 only: cross-view consistency + pooled ridge pixel probe).

Matches audit_ijepa.py's exact paired-view preprocessing, normalization, train/test split,
LayerNorm over D, and output format (`m3_features.npz`, `summary.json`).
Drops the CLS token from MAE's forward_features output.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from audit_ijepa import PairedViewDataset, extract_views, list_images, safe_div


def load_mae_model(ckpt_path, model_name="vit_huge_patch14_224", smoke_test=False):
    import timm

    if smoke_test:
        model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
        return model, {"smoke_test": True, "arch": "vit_tiny_patch16_224"}

    model = timm.create_model(model_name, pretrained=False, num_classes=0)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"] if "model" in ckpt else ckpt
    # Drop decoder weights gracefully with strict=False
    msg = model.load_state_dict(sd, strict=False)
    print(f"Loaded MAE ({model_name}): missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}", flush=True)
    if msg.missing_keys:
        print(f"  Missing keys (first 10): {msg.missing_keys[:10]}", flush=True)
    return model, {
        "arch": model_name,
        "missing_keys": len(msg.missing_keys),
        "unexpected_keys": len(msg.unexpected_keys),
    }


def forward_patch_tokens(model, x):
    feats = model.forward_features(x)  # (B, 1 + N, D) for timm ViT with CLS token
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    return feats[:, n_prefix:, :]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None, help="Path to mae_pretrain_vit_huge.pth")
    parser.add_argument("--model-name", default="vit_huge_patch14_224")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ridge-lam", type=float, default=10.0)
    parser.add_argument("--pix-sub", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.num_workers > 4:
        args.num_workers = 4

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    use_bf16 = args.dtype == "bf16" and device.type == "cuda"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, meta = load_mae_model(args.ckpt, model_name=args.model_name, smoke_test=args.smoke_test)
    img_size = model.patch_embed.img_size[0]
    patch_size = model.patch_embed.patch_size[0]
    G = img_size // patch_size
    D = model.embed_dim
    pix_dim = args.pix_sub * args.pix_sub * 3

    if not args.smoke_test:
        if not args.ckpt or not args.data_dir:
            raise ValueError("--ckpt and --data-dir required unless --smoke-test")
        paths = list_images(args.data_dir, args.max_images, args.seed)
    else:
        if args.max_images == 2000:
            args.max_images = 12
        if args.batch_size == 32:
            args.batch_size = 4
        paths = [f"synthetic_{i}" for i in range(args.max_images)]

    if use_bf16:
        model = model.to(dtype=torch.bfloat16)
    model.to(device).eval()

    n_imgs = len(paths)
    n_train = n_imgs // 2
    n_test = n_imgs - n_train
    print(f"=== MAE Control Audit ===\narch={meta['arch']}, G={G}x{G}, p={patch_size}, D={D}, n={n_imgs}, device={device}, bf16={use_bf16}", flush=True)

    ds = PairedViewDataset(paths, G, patch_size, pix_sub=args.pix_sub, synthetic=args.smoke_test)
    bs = min(args.batch_size, n_imgs)
    t0 = time.time()

    while True:
        try:
            row_shift_sum = np.zeros((G - 1, G), dtype=np.float64)
            row_shift_cnt = np.zeros((G - 1, G), dtype=np.int64)
            col_shift_sum = np.zeros((G, G - 1), dtype=np.float64)
            col_shift_cnt = np.zeros((G, G - 1), dtype=np.int64)
            raw_norm_sum = np.zeros((G, G), dtype=np.float64)
            raw_std_sum = np.zeros((G, G), dtype=np.float64)
            raw_cnt = np.zeros((G, G), dtype=np.int64)
            ridge_xtx = np.zeros((D + 1, D + 1), dtype=np.float64)
            ridge_xty = np.zeros((D + 1, pix_dim), dtype=np.float64)
            ridge_y_sum = np.zeros((pix_dim,), dtype=np.float64)
            ridge_y2_sum = np.zeros((pix_dim,), dtype=np.float64)
            ridge_n = 0

            pairs = {
                pn: np.zeros((n_imgs,), dtype=np.float64)
                for pn in ("row_bottom", "row_top", "row_ctrl_bottom", "row_ctrl_top", "row_mid",
                           "col_right", "col_left", "col_ctrl_right", "col_ctrl_left", "col_mid")
            }

            loader = DataLoader(
                ds, batch_size=bs, shuffle=False,
                num_workers=0 if args.smoke_test else args.num_workers,
                pin_memory=(device.type == "cuda"),
            )
            offset = 0
            amp_enabled = use_bf16
            for b_idx, (full_imgs, pix_patches) in enumerate(loader):
                B = full_imgs.size(0)
                full_imgs = full_imgs.to(device, non_blocking=True)
                views = extract_views(full_imgs, G, patch_size)
                h_views, h_raw = {}, {}
                for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=amp_enabled):
                        hr = forward_patch_tokens(model, views[key])
                    hr_f = hr.float()
                    h_raw[key] = hr_f
                    h_views[key] = F.layer_norm(hr_f, (D,))

                sl = slice(offset, offset + B)
                for ox in (0, 1):
                    fa = h_views[(0, ox)].view(B, G, G, D)[:, 1:, :, :]
                    fb = h_views[(1, ox)].view(B, G, G, D)[:, :-1, :, :]
                    d_row = (1.0 - F.cosine_similarity(fa, fb, dim=-1)).cpu().numpy()
                    row_shift_sum += d_row.sum(axis=0)
                    row_shift_cnt += B
                    pairs["row_bottom"][sl] += d_row[:, -1, 1:-1].mean(axis=1) / 2.0
                    pairs["row_top"][sl] += d_row[:, 0, 1:-1].mean(axis=1) / 2.0
                    pairs["row_ctrl_bottom"][sl] += d_row[:, -2, 1:-1].mean(axis=1) / 2.0
                    pairs["row_ctrl_top"][sl] += d_row[:, 1, 1:-1].mean(axis=1) / 2.0
                    pairs["row_mid"][sl] += d_row[:, 2:-2, 1:-1].mean(axis=(1, 2)) / 2.0

                for oy in (0, 1):
                    fa = h_views[(oy, 0)].view(B, G, G, D)[:, :, 1:, :]
                    fb = h_views[(oy, 1)].view(B, G, G, D)[:, :, :-1, :]
                    d_col = (1.0 - F.cosine_similarity(fa, fb, dim=-1)).cpu().numpy()
                    col_shift_sum += d_col.sum(axis=0)
                    col_shift_cnt += B
                    pairs["col_right"][sl] += d_col[:, 1:-1, -1].mean(axis=1) / 2.0
                    pairs["col_left"][sl] += d_col[:, 1:-1, 0].mean(axis=1) / 2.0
                    pairs["col_ctrl_right"][sl] += d_col[:, 1:-1, -2].mean(axis=1) / 2.0
                    pairs["col_ctrl_left"][sl] += d_col[:, 1:-1, 1].mean(axis=1) / 2.0
                    pairs["col_mid"][sl] += d_col[:, 1:-1, 2:-2].mean(axis=(1, 2)) / 2.0

                h00 = h_raw[(0, 0)].view(B, G, G, D)
                raw_norm_sum += h00.norm(dim=-1).cpu().numpy().sum(axis=0)
                raw_std_sum += h00.std(dim=-1).cpu().numpy().sum(axis=0)
                raw_cnt += B

                for bi in range(B):
                    gi = offset + bi
                    if gi < n_train:
                        feats = h_views[(0, 0)][bi].view(G, G, D)[1:-1, 1:-1].reshape(-1, D).cpu().numpy().astype(np.float64)
                        targs = pix_patches[bi, 1:G - 1, 1:G - 1].reshape(-1, pix_dim).numpy().astype(np.float64)
                        ones = np.ones((feats.shape[0], 1), dtype=np.float64)
                        Xb = np.concatenate([feats, ones], axis=1)
                        ridge_xtx += Xb.T @ Xb
                        ridge_xty += Xb.T @ targs
                        ridge_y_sum += targs.sum(axis=0)
                        ridge_y2_sum += (targs ** 2).sum(axis=0)
                        ridge_n += targs.shape[0]
                offset += B
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"OOM; retrying with batch_size={bs}...", flush=True)
            t0 = time.time()

    # Solve ridge and evaluate on held-out test split
    reg = np.eye(D + 1, dtype=np.float64) * args.ridge_lam
    reg[-1, -1] = 0.0
    W_ridge = np.linalg.solve(ridge_xtx + reg, ridge_xty)
    y_mean_tr = ridge_y_sum / max(ridge_n, 1)
    y_var_tr = np.maximum(ridge_y2_sum / max(ridge_n, 1) - y_mean_tr ** 2, 1e-12)

    test_ds = torch.utils.data.Subset(ds, list(range(n_train, n_imgs)))
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False,
        num_workers=0 if args.smoke_test else args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    mse_grid_sum = np.zeros((G, G), dtype=np.float64)
    sse_grid_sum = np.zeros((G, G, pix_dim), dtype=np.float64)
    y_grid_sum = np.zeros((G, G, pix_dim), dtype=np.float64)
    y2_grid_sum = np.zeros((G, G, pix_dim), dtype=np.float64)
    grid_cnt = np.zeros((G, G), dtype=np.int64)
    pair_names = ("bottom", "top", "right", "left", "ctrl_bottom", "ctrl_top", "ctrl_right", "ctrl_left")
    ridge_pair_mse = {pn: np.zeros((n_test, 2), dtype=np.float64) for pn in pair_names}

    offset = 0
    for full_imgs, pix_patches in test_loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, patch_size)
        pix_np = pix_patches.numpy().astype(np.float64)
        for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
            oy, ox = key
            with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
                hr = forward_patch_tokens(model, views[key])
            hf = F.layer_norm(hr.float(), (D,)).cpu().numpy().astype(np.float64)
            Xb = np.concatenate([hf, np.ones((B, G * G, 1), dtype=np.float64)], axis=-1)
            pred = (Xb @ W_ridge).reshape(B, G, G, pix_dim)
            targ = pix_np[:, oy:oy + G, ox:ox + G, :]
            err2 = (pred - targ) ** 2
            mse_pos = err2.mean(axis=-1)
            if key == (0, 0):
                mse_grid_sum += mse_pos.sum(axis=0)
                sse_grid_sum += err2.sum(axis=0)
                y_grid_sum += targ.sum(axis=0)
                y2_grid_sum += (targ ** 2).sum(axis=0)
                grid_cnt += B
            sl = slice(offset, offset + B)
            side_t = 0 if oy == 1 else 1
            side_l = 0 if ox == 1 else 1
            ridge_pair_mse["bottom"][sl, oy] += mse_pos[:, G - 1 - oy, 1:-1].mean(axis=1) / 2.0
            ridge_pair_mse["top"][sl, side_t] += mse_pos[:, 1 - oy, 1:-1].mean(axis=1) / 2.0
            ridge_pair_mse["ctrl_bottom"][sl, oy] += mse_pos[:, G - 2 - oy, 1:-1].mean(axis=1) / 2.0
            ridge_pair_mse["ctrl_top"][sl, side_t] += mse_pos[:, 2 - oy, 1:-1].mean(axis=1) / 2.0
            ridge_pair_mse["right"][sl, ox] += mse_pos[:, 1:-1, G - 1 - ox].mean(axis=1) / 2.0
            ridge_pair_mse["left"][sl, side_l] += mse_pos[:, 1:-1, 1 - ox].mean(axis=1) / 2.0
            ridge_pair_mse["ctrl_right"][sl, ox] += mse_pos[:, 1:-1, G - 2 - ox].mean(axis=1) / 2.0
            ridge_pair_mse["ctrl_left"][sl, side_l] += mse_pos[:, 1:-1, 2 - ox].mean(axis=1) / 2.0
        offset += B

    mse_map = mse_grid_sum / np.maximum(grid_cnt, 1)
    y_mean_pos = y_grid_sum / np.maximum(grid_cnt[..., None], 1)
    y_var_pos = np.maximum(y2_grid_sum / np.maximum(grid_cnt[..., None], 1) - y_mean_pos ** 2, 1e-12)
    r2_map = 1.0 - (sse_grid_sum / np.maximum(grid_cnt[..., None], 1)).sum(axis=-1) / np.maximum(y_var_pos.sum(axis=-1), 1e-12)
    r2_gv_map = 1.0 - mse_map / max(float(y_var_tr.mean()), 1e-12)

    m3_save = {
        "row_shift_cosd_map": safe_div(row_shift_sum, row_shift_cnt),
        "col_shift_cosd_map": safe_div(col_shift_sum, col_shift_cnt),
        "raw_norm_map": safe_div(raw_norm_sum, raw_cnt),
        "raw_std_map": safe_div(raw_std_sum, raw_cnt),
        "ridge_mse_map": mse_map,
        "ridge_r2_map": r2_map,
        "ridge_r2_global_var_map": r2_gv_map,
    }
    for pn, arr in pairs.items():
        m3_save[f"pair_{pn}"] = arr
    for pn, arr in ridge_pair_mse.items():
        m3_save[f"ridge_pair_{pn}_mse"] = arr
    np.savez_compressed(os.path.join(args.out_dir, "m3_features.npz"), **m3_save)

    elapsed = time.time() - t0
    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
    summary = {
        "model_type": "mae_control",
        "meta": meta,
        "grid_shape": [G, G],
        "patch_size": patch_size,
        "crop_size": img_size,
        "embed_dim": D,
        "n_images": n_imgs,
        "n_train_ridge": n_train,
        "n_test_ridge": n_test,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "smoke_test": bool(args.smoke_test),
        "m3_quick": {
            "row_bottom_cosd": round(float(pairs["row_bottom"].mean()), 6),
            "row_top_cosd": round(float(pairs["row_top"].mean()), 6),
            "col_right_cosd": round(float(pairs["col_right"].mean()), 6),
            "col_left_cosd": round(float(pairs["col_left"].mean()), 6),
            "ridge_r2_mean": round(float(np.nanmean(r2_map)), 4),
        },
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {elapsed:.1f}s (peak VRAM {peak_vram:.2f} GiB). Summary saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
