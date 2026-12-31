"""Optional Phase 1 extra M3(c): Semantic dense probe using COCO val2017 instance annotations.

Pure Python + Pillow (NO pycocotools dependency!). Rasterizes polygon annotations (falls back
to bbox for crowd RLE) onto the (G+1)x(G+1) patch grid to produce 80-class soft patch occupancy
targets, then evaluates a closed-form pooled ridge probe (fit on train interior patches) across
all 4 paired views (oy, ox) in {0, 1}^2 on held-out test images.

Reports per-position MSE, cosine similarity, and top-1 patch accuracy (on occupied patches),
plus paired content-matched boundary asymmetries (bottom/top/right/left + interior controls).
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
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import yaml

from audit_ijepa import IMAGENET_MEAN, IMAGENET_STD, build_models, load_weights, extract_views
from audit_mae import load_mae_model, forward_patch_tokens
from audit_seam_and_hflip import bootstrap_ci


def load_coco_index(ann_json, img_dir, max_images, seed):
    with open(ann_json, "r", encoding="utf-8") as f:
        coco = json.load(f)
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}
    n_cls = len(cats)

    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    items = []
    for im in coco["images"]:
        p = os.path.join(img_dir, im["file_name"])
        if os.path.isfile(p) and im["id"] in anns_by_img:
            items.append((p, im["width"], im["height"], anns_by_img[im["id"]]))
    items.sort(key=lambda x: x[0])
    rng = random.Random(seed)
    rng.shuffle(items)
    if max_images > 0:
        items = items[:max_images]
    return items, n_cls, cat_to_idx


class CocoDenseDataset(Dataset):
    def __init__(self, items, n_cls, cat_to_idx, G, p, sub=2, synthetic=False):
        self.items = items
        self.n_cls = n_cls
        self.cat_to_idx = cat_to_idx
        self.G = G
        self.p = p
        self.full_sz = (G + 1) * p
        self.sub = sub
        self.synthetic = synthetic

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        if self.synthetic:
            g = torch.Generator()
            g.manual_seed(30000 + idx)
            im_t = torch.rand(3, self.full_sz, self.full_sz, generator=g)
            occ = np.zeros((self.G + 1, self.G + 1, self.n_cls), dtype=np.float32)
            # Synthetic class blobs correlated with color quadrant for probe sanity
            for r in range(self.G + 1):
                for c in range(self.G + 1):
                    cls_id = ((r >= (self.G + 1) // 2) * 2 + (c >= (self.G + 1) // 2)) % self.n_cls
                    occ[r, c, cls_id] = 1.0
            return TF.normalize(im_t, IMAGENET_MEAN, IMAGENET_STD), torch.from_numpy(occ)

        path, w_orig, h_orig, anns = self.items[idx]
        with Image.open(path) as pil:
            pil = pil.convert("RGB").resize((self.full_sz, self.full_sz), Image.BICUBIC)
            im_t = TF.to_tensor(pil)

        # Render category masks at low resolution (G+1)*sub per side for exact patch occupancy fraction
        grid_px = (self.G + 1) * self.sub
        sx = grid_px / max(w_orig, 1)
        sy = grid_px / max(h_orig, 1)
        occ = np.zeros((self.G + 1, self.G + 1, self.n_cls), dtype=np.float32)

        # Only draw classes present in this image
        by_cls = {}
        for a in anns:
            ci = self.cat_to_idx.get(a["category_id"])
            if ci is not None:
                by_cls.setdefault(ci, []).append(a)

        for ci, c_anns in by_cls.items():
            mask_img = Image.new("L", (grid_px, grid_px), 0)
            draw = ImageDraw.Draw(mask_img)
            for a in c_anns:
                seg = a.get("segmentation")
                if isinstance(seg, list) and seg:
                    for poly in seg:
                        if len(poly) >= 6:
                            pts = [(poly[k] * sx, poly[k + 1] * sy) for k in range(0, len(poly) - 1, 2)]
                            draw.polygon(pts, fill=1)
                else:
                    bx, by, bw, bh = a["bbox"]
                    draw.rectangle([bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy], fill=1)
            arr = np.asarray(mask_img, dtype=np.float32)
            # Pool (G+1, sub, G+1, sub) -> (G+1, G+1) occupancy fraction in [0, 1]
            occ[:, :, ci] = arr.reshape(self.G + 1, self.sub, self.G + 1, self.sub).mean(axis=(1, 3))

        return TF.normalize(im_t, IMAGENET_MEAN, IMAGENET_STD), torch.from_numpy(occ)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=["ijepa", "mae"], default="ijepa")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--ann-json", default=None)
    parser.add_argument("--img-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--ridge-lam", type=float, default=100.0)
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
        _, _, target_encoder = build_models(cfg, smoke_test=args.smoke_test)
        if not args.smoke_test:
            ckpt = None
            try:
                ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(args.ckpt, map_location="cpu")
            sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt["target_encoder"].items()}
            target_encoder.load_state_dict(sd, strict=True)
            del ckpt
        if use_bf16:
            target_encoder = target_encoder.to(dtype=torch.bfloat16)
        target_encoder.to(device).eval()
        D = target_encoder.embed_dim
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
        n_cls = 8
        items = [None] * min(args.max_images, 8)
        cat_to_idx = {}
        args.batch_size = min(args.batch_size, 4)
    else:
        items, n_cls, cat_to_idx = load_coco_index(args.ann_json, args.img_dir, args.max_images, args.seed)

    n_imgs = len(items)
    n_train = n_imgs // 2
    n_test = n_imgs - n_train
    ds = CocoDenseDataset(items, n_cls, cat_to_idx, G, patch_size, sub=2, synthetic=args.smoke_test)
    train_loader = DataLoader(torch.utils.data.Subset(ds, list(range(n_train))), batch_size=min(args.batch_size, n_train),
                              shuffle=False, num_workers=0 if args.smoke_test else args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(torch.utils.data.Subset(ds, list(range(n_train, n_imgs))), batch_size=min(args.batch_size, n_test),
                             shuffle=False, num_workers=0 if args.smoke_test else args.num_workers, pin_memory=(device.type == "cuda"))

    print(f"=== COCO Dense Semantic Probe ({args.model_type}) ===\nG={G}x{G}, D={D}, n_cls={n_cls}, train={n_train}, test={n_test}", flush=True)
    t0 = time.time()

    def encode_ln(x):
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            hr = target_encoder(x) if args.model_type == "ijepa" else forward_patch_tokens(model, x)
        return F.layer_norm(hr.float(), (D,))

    # Fit pooled ridge on interior patches [1..G-2, 1..G-2] of train view (0,0)
    xtx = np.zeros((D + 1, D + 1), dtype=np.float64)
    xty = np.zeros((D + 1, n_cls), dtype=np.float64)
    for full_imgs, occ in train_loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        v00 = extract_views(full_imgs, G, patch_size)[(0, 0)]
        hf = encode_ln(v00).view(B, G, G, D)[:, 1:-1, 1:-1].reshape(-1, D).cpu().numpy().astype(np.float64)
        yf = occ[:, 1:G - 1, 1:G - 1].reshape(-1, n_cls).numpy().astype(np.float64)
        Xb = np.concatenate([hf, np.ones((hf.shape[0], 1), dtype=np.float64)], axis=1)
        xtx += Xb.T @ Xb
        xty += Xb.T @ yf

    reg = np.eye(D + 1, dtype=np.float64) * args.ridge_lam
    reg[-1, -1] = 0.0
    W = np.linalg.solve(xtx + reg, xty)

    # Evaluate on held-out test images across all 4 paired views
    pair_names = ("bottom", "top", "right", "left", "ctrl_bottom", "ctrl_top", "ctrl_right", "ctrl_left")
    pair_mse = {pn: np.zeros((n_test, 2), dtype=np.float64) for pn in pair_names}
    mse_map_sum = np.zeros((G, G), dtype=np.float64)
    acc_map_ok = np.zeros((G, G), dtype=np.int64)
    acc_map_tot = np.zeros((G, G), dtype=np.int64)
    cnt_map = np.zeros((G, G), dtype=np.int64)

    offset = 0
    for full_imgs, occ in test_loader:
        B = full_imgs.size(0)
        full_imgs = full_imgs.to(device, non_blocking=True)
        views = extract_views(full_imgs, G, patch_size)
        occ_np = occ.numpy().astype(np.float64)
        sl = slice(offset, offset + B)
        for oy in (0, 1):
            for ox in (0, 1):
                hf = encode_ln(views[(oy, ox)]).cpu().numpy().astype(np.float64)
                Xb = np.concatenate([hf, np.ones((B, G * G, 1), dtype=np.float64)], axis=-1)
                pred = (Xb @ W).reshape(B, G, G, n_cls)
                targ = occ_np[:, oy:oy + G, ox:ox + G, :]
                mse_pos = ((pred - targ) ** 2).mean(axis=-1)
                if oy == 0 and ox == 0:
                    mse_map_sum += mse_pos.sum(axis=0)
                    cnt_map += B
                    has_obj = targ.max(axis=-1) > 0.25
                    ok = (pred.argmax(axis=-1) == targ.argmax(axis=-1)) & has_obj
                    acc_map_ok += ok.sum(axis=0)
                    acc_map_tot += has_obj.sum(axis=0)
                side_t = 0 if oy == 1 else 1
                side_l = 0 if ox == 1 else 1
                pair_mse["bottom"][sl, oy] += mse_pos[:, G - 1 - oy, 1:-1].mean(axis=1) / 2.0
                pair_mse["top"][sl, side_t] += mse_pos[:, 1 - oy, 1:-1].mean(axis=1) / 2.0
                pair_mse["ctrl_bottom"][sl, oy] += mse_pos[:, G - 2 - oy, 1:-1].mean(axis=1) / 2.0
                pair_mse["ctrl_top"][sl, side_t] += mse_pos[:, 2 - oy, 1:-1].mean(axis=1) / 2.0
                pair_mse["right"][sl, ox] += mse_pos[:, 1:-1, G - 1 - ox].mean(axis=1) / 2.0
                pair_mse["left"][sl, side_l] += mse_pos[:, 1:-1, 1 - ox].mean(axis=1) / 2.0
                pair_mse["ctrl_right"][sl, ox] += mse_pos[:, 1:-1, G - 2 - ox].mean(axis=1) / 2.0
                pair_mse["ctrl_left"][sl, side_l] += mse_pos[:, 1:-1, 2 - ox].mean(axis=1) / 2.0
        offset += B

    mse_map = mse_map_sum / np.maximum(cnt_map, 1)
    acc_map = np.where(acc_map_tot > 0, acc_map_ok / np.maximum(acc_map_tot, 1), np.nan)
    np.savez_compressed(
        os.path.join(args.out_dir, "m3_semantic.npz"),
        mse_map=mse_map,
        acc_map=acc_map,
        acc_tot_map=acc_map_tot,
        **{f"pair_{pn}_mse": arr for pn, arr in pair_mse.items()},
    )

    n_boot = 500 if args.smoke_test else 10000
    d = {pn: pair_mse[pn][:, 0] - pair_mse[pn][:, 1] for pn in pair_names}
    summary = {
        "model_type": args.model_type,
        "config": os.path.basename(args.config),
        "n_train": n_train,
        "n_test": n_test,
        "n_cls": n_cls,
        "elapsed_s": round(time.time() - t0, 2),
        "mean_mse": round(float(mse_map.mean()), 6),
        "mean_top1_acc_occupied": round(float(np.nanmean(acc_map)), 4),
        "delta_bottom_mse": bootstrap_ci(d["bottom"], n_boot, 1),
        "delta_top_mse": bootstrap_ci(d["top"], n_boot, 2),
        "bottom_minus_top_mse": bootstrap_ci(d["bottom"] - d["top"], n_boot, 3),
        "delta_right_mse": bootstrap_ci(d["right"], n_boot, 4),
        "delta_left_mse": bootstrap_ci(d["left"], n_boot, 5),
        "right_minus_left_mse": bootstrap_ci(d["right"] - d["left"], n_boot, 6),
        "ctrl_bottom_mse": bootstrap_ci(d["ctrl_bottom"], n_boot, 7),
        "ctrl_right_mse": bootstrap_ci(d["ctrl_right"], n_boot, 8),
    }
    with open(os.path.join(args.out_dir, "m3_semantic_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved COCO semantic dense probe to {args.out_dir} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
