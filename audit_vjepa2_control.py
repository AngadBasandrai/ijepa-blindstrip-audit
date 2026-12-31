"""Optional Phase 1 bug-free JEPA negative control: V-JEPA 2 ViT-L (16x16 grid, +1 bounds).

Meta's V-JEPA 2 multiblock3d.py has +1 on all bounds since its first commit (no off-by-one hole).
Evaluates M3 (cross-view consistency + pooled closed-form pixel ridge probe) on the exact same
paired 4-view protocol by duplicating each static image into a 2-frame clip (1 tubelet = 16x16).
Outputs standard `m3_features.npz` and `summary.json` so analyze_audit.py compares it directly.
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
    if not paths:
        raise FileNotFoundError(f"No images found under {data_dir}")
    random.Random(seed).shuffle(paths)
    return paths[:max_images] if max_images > 0 else paths


class PairedViewDataset(Dataset):
    def __init__(self, paths, grid_size, patch_size, pix_sub=4, synthetic=False):
        self.paths, self.G, self.p = paths, grid_size, patch_size
        self.full_sz = (grid_size + 1) * patch_size
        self.pix_sub, self.synthetic = pix_sub, synthetic

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.synthetic:
            g = torch.Generator()
            g.manual_seed(10000 + idx)
            low = torch.rand(3, self.G + 1, self.G + 1, generator=g)
            img_t = F.interpolate(low.unsqueeze(0), size=(self.full_sz, self.full_sz), mode="bicubic", align_corners=False).squeeze(0).clamp(0.0, 1.0)
        else:
            with Image.open(self.paths[idx]) as im:
                img_t = TF.to_tensor(im.convert("RGB").resize((self.full_sz, self.full_sz), Image.BICUBIC))
        pix_grid = F.adaptive_avg_pool2d(img_t.unsqueeze(0), ((self.G + 1) * self.pix_sub, (self.G + 1) * self.pix_sub)).squeeze(0)
        s = self.pix_sub
        pix_patches = pix_grid.view(3, self.G + 1, s, self.G + 1, s).permute(1, 3, 2, 4, 0).reshape(self.G + 1, self.G + 1, s * s * 3).contiguous()
        return TF.normalize(img_t, IMAGENET_MEAN, IMAGENET_STD), pix_patches


def extract_views(full_imgs, G, p):
    sz = G * p
    return {(oy, ox): full_imgs[:, :, oy * p:oy * p + sz, ox * p:ox * p + sz] for oy in (0, 1) for ox in (0, 1)}


def safe_div(num, den):
    out = np.full_like(num, np.nan, dtype=np.float64)
    m = den > 0
    out[m] = num[m] / den[m]
    return out


def _clean_key(sd):
    out = {}
    for k, v in sd.items():
        nk = k.replace("module.", "").replace("backbone.", "")
        out[nk] = v
    return out


def build_vjepa2_encoder(ckpt_path=None, smoke_test=False):
    from src.models import vision_transformer as vit_video

    if smoke_test:
        enc = vit_video.vit_tiny(
            patch_size=16,
            img_size=(256, 256),
            num_frames=16,
            tubelet_size=2,
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            uniform_power=False,
            use_rope=True,
        )
        return enc, {"smoke_test": True, "arch": "vjepa2_vit_tiny"}

    enc = vit_video.vit_large(
        patch_size=16,
        img_size=(256, 256),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
    )
    try:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        sd = torch.load(ckpt_path, map_location="cpu")
    key = "target_encoder" if "target_encoder" in sd else "encoder"
    enc_sd = _clean_key(sd[key])
    msg = enc.load_state_dict(enc_sd, strict=False)
    print(f"Loaded V-JEPA 2 ({key}): missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}", flush=True)
    return enc, {"arch": "vjepa2_vit_large", "ckpt_key": key, "missing": len(msg.missing_keys), "unexpected": len(msg.unexpected_keys)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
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

    enc, meta = build_vjepa2_encoder(args.ckpt, smoke_test=args.smoke_test)
    img_size = 256
    patch_size = 16
    G = img_size // patch_size  # 16x16
    D = enc.embed_dim
    pix_dim = args.pix_sub * args.pix_sub * 3

    if args.smoke_test:
        args.max_images = min(args.max_images, 8)
        args.batch_size = min(args.batch_size, 4)
        paths = [f"syn_{i}" for i in range(args.max_images)]
    else:
        paths = list_images(args.data_dir, args.max_images, args.seed)

    if use_bf16:
        enc = enc.to(dtype=torch.bfloat16)
    enc.to(device).eval()

    n_imgs = len(paths)
    n_train = n_imgs // 2
    n_test = n_imgs - n_train
    ds = PairedViewDataset(paths, G, patch_size, pix_sub=args.pix_sub, synthetic=args.smoke_test)
    bs = min(args.batch_size, n_imgs)
    print(f"=== V-JEPA 2 Control Audit ===\narch={meta['arch']}, G={G}x{G}, D={D}, n={n_imgs}, device={device}, bf16={use_bf16}", flush=True)

    def forward_img_as_clip(x):
        clip = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)  # (B, 3, 2, 256, 256) -> 1 tubelet = G*G tokens
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            hr = enc(clip)
        return hr.float()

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

            loader = DataLoader(ds, batch_size=bs, shuffle=False,
                                num_workers=0 if args.smoke_test else args.num_workers,
                                pin_memory=(device.type == "cuda"))
            offset = 0
            for full_imgs, pix_patches in loader:
                B = full_imgs.size(0)
                full_imgs = full_imgs.to(device, non_blocking=True)
                views = extract_views(full_imgs, G, patch_size)
                h_views, h_raw = {}, {}
                for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    hr_f = forward_img_as_clip(views[key])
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
                    if offset + bi < n_train:
                        feats = h_views[(0, 0)][bi].view(G, G, D)[1:-1, 1:-1].reshape(-1, D).cpu().numpy().astype(np.float64)
                        targs = pix_patches[bi, 1:G - 1, 1:G - 1].reshape(-1, pix_dim).numpy().astype(np.float64)
                        Xb = np.concatenate([feats, np.ones((feats.shape[0], 1), dtype=np.float64)], axis=1)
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

    reg = np.eye(D + 1, dtype=np.float64) * args.ridge_lam
    reg[-1, -1] = 0.0
    W_ridge = np.linalg.solve(ridge_xtx + reg, ridge_xty)
    y_mean_tr = ridge_y_sum / max(ridge_n, 1)
    y_var_tr = np.maximum(ridge_y2_sum / max(ridge_n, 1) - y_mean_tr ** 2, 1e-12)

    test_ds = torch.utils.data.Subset(ds, list(range(n_train, n_imgs)))
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False,
                             num_workers=0 if args.smoke_test else args.num_workers,
                             pin_memory=(device.type == "cuda"))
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
        for oy in (0, 1):
            for ox in (0, 1):
                hf = F.layer_norm(forward_img_as_clip(views[(oy, ox)]), (D,)).cpu().numpy().astype(np.float64)
                Xb = np.concatenate([hf, np.ones((B, G * G, 1), dtype=np.float64)], axis=-1)
                pred = (Xb @ W_ridge).reshape(B, G, G, pix_dim)
                targ = pix_np[:, oy:oy + G, ox:ox + G, :]
                err2 = (pred - targ) ** 2
                mse_pos = err2.mean(axis=-1)
                if oy == 0 and ox == 0:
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

    summary = {
        "model_type": "vjepa2_control",
        "meta": meta,
        "grid_shape": [G, G],
        "patch_size": patch_size,
        "crop_size": img_size,
        "embed_dim": D,
        "n_images": n_imgs,
        "elapsed_s": round(time.time() - t0, 2),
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
    print(f"Done V-JEPA 2 control in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
