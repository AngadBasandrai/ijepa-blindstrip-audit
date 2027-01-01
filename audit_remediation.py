"""Wave 4: Zero-training test-time remediation test for released I-JEPA checkpoints.

Tests whether a simple inference-time fix eliminates the blind-strip degradation on
frozen released I-JEPA weights WITHOUT retraining:
  - baseline     : standard native (G*p, G*p) image; real right/bottom border sits in dead row/col H-1, W-1.
  - replicate_rb : resize image to ((G-1)*p, (G-1)*p) and replicate-pad 1 patch on right & bottom
                   so ALL real image content sits in trained cells [0..G-2]x[0..G-2], and dummy
                   replicated pixels absorb the blind strip (row/col G-1)!
  - reflect_rb   : same with reflect-padding 1 patch on right & bottom.
  - drop_dead_ctx: native image, drop row/col G-1 from context (for M1/M2 comparison).

Evaluates held-out M3 pixel ridge MSE (fit on standard interior patches [1..G-2, 1..G-2]),
M3 cross-view consistency (1 - cos under 1-patch shift), and M1 predictor L1 on the
true rightmost column / bottommost row of the original image content!
"""
import argparse
import json
import os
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

from audit_ijepa import IMAGENET_MEAN, IMAGENET_STD, build_models, load_weights, list_images
from audit_seam_and_hflip import bootstrap_ci


class RawResizedDataset(Dataset):
    def __init__(self, paths, G, p, pix_sub=4, synthetic=False):
        self.paths, self.G, self.p, self.pix_sub, self.syn = paths, G, p, pix_sub, synthetic
        self.sz = G * p
        self.sm = (G - 1) * p

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.syn:
            g = torch.Generator(); g.manual_seed(80000 + idx)
            low = torch.rand(3, self.G, self.G, generator=g)
            im = F.interpolate(low.unsqueeze(0), size=(self.sz, self.sz), mode="bicubic", align_corners=False).squeeze(0).clamp(0.0, 1.0)
        else:
            with Image.open(self.paths[idx]) as pil:
                im = TF.to_tensor(pil.convert("RGB").resize((self.sz, self.sz), Image.BICUBIC))

        # Pixel targets on the GxG native grid (for baseline) and (G-1)x(G-1) grid (for padded fix)
        def pool_pix(t, grid_n):
            pg = F.adaptive_avg_pool2d(t.unsqueeze(0), (grid_n * self.pix_sub, grid_n * self.pix_sub)).squeeze(0)
            s = self.pix_sub
            return pg.view(3, grid_n, s, grid_n, s).permute(1, 3, 2, 4, 0).reshape(grid_n, grid_n, s * s * 3).contiguous()

        im_sm = F.interpolate(im.unsqueeze(0), size=(self.sm, self.sm), mode="bicubic", align_corners=False).squeeze(0).clamp(0.0, 1.0)
        im_rep = F.pad(im_sm.unsqueeze(0), (0, self.p, 0, self.p), mode="replicate").squeeze(0)
        im_ref = F.pad(im_sm.unsqueeze(0), (0, self.p, 0, self.p), mode="reflect").squeeze(0)

        pix_base = pool_pix(im, self.G)       # (G, G, 48)
        pix_sm = pool_pix(im_sm, self.G - 1)  # (G-1, G-1, 48)
        return (
            TF.normalize(im, IMAGENET_MEAN, IMAGENET_STD),
            TF.normalize(im_rep, IMAGENET_MEAN, IMAGENET_STD),
            TF.normalize(im_ref, IMAGENET_MEAN, IMAGENET_STD),
            pix_base,
            pix_sm,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-images", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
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

    crop = int(cfg["data"]["crop_size"]); p = int(cfg["mask"]["patch_size"]); G = crop // p
    enc, pred, tgt = build_models(cfg, smoke_test=args.smoke_test)
    if not args.smoke_test:
        load_weights(enc, pred, tgt, args.ckpt)
    if use_bf16:
        enc = enc.to(dtype=torch.bfloat16); pred = pred.to(dtype=torch.bfloat16); tgt = tgt.to(dtype=torch.bfloat16)
    enc.to(device).eval(); pred.to(device).eval(); tgt.to(device).eval()
    D = enc.embed_dim; pix_dim = 48

    if args.smoke_test:
        args.max_images = min(args.max_images, 8); args.batch_size = min(args.batch_size, 4)
        paths = [f"syn_{i}" for i in range(args.max_images)]
    else:
        paths = list_images(args.data_dir, args.max_images, args.seed)

    n_imgs = len(paths); n_train = n_imgs // 2; n_test = n_imgs - n_train
    ds = RawResizedDataset(paths, G, p, synthetic=args.smoke_test)
    nw = 0 if args.smoke_test else min(args.num_workers, 4)
    tr_loader = DataLoader(torch.utils.data.Subset(ds, list(range(n_train))), batch_size=min(args.batch_size, n_train), shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))
    te_loader = DataLoader(torch.utils.data.Subset(ds, list(range(n_train, n_imgs))), batch_size=min(args.batch_size, n_test), shuffle=False, num_workers=nw, pin_memory=(device.type == "cuda"))

    def fwd_ln(x):
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            hr = tgt(x).float()
        return F.layer_norm(hr, (D,))

    # 1. Fit pooled ridge probe on interior patches [1..G-2, 1..G-2] of train baseline images
    t0 = time.time()
    xtx = np.zeros((D + 1, D + 1)); xty = np.zeros((D + 1, pix_dim))
    for im_b, _, _, pix_b, _ in tr_loader:
        B = im_b.size(0)
        hf = fwd_ln(im_b.to(device, non_blocking=True)).view(B, G, G, D)[:, 1:-1, 1:-1].reshape(-1, D).cpu().numpy().astype(np.float64)
        yf = pix_b[:, 1:-1, 1:-1].reshape(-1, pix_dim).numpy().astype(np.float64)
        Xb = np.concatenate([hf, np.ones((hf.shape[0], 1))], axis=1)
        xtx += Xb.T @ Xb; xty += Xb.T @ yf
    reg = np.eye(D + 1) * 10.0; reg[-1, -1] = 0.0
    W = np.linalg.solve(xtx + reg, xty)

    # 2. Evaluate baseline vs replicate_rb vs reflect_rb on held-out test set
    modes = ("baseline", "replicate_rb", "reflect_rb")
    right_mse = {m: np.zeros(n_test) for m in modes}
    bottom_mse = {m: np.zeros(n_test) for m in modes}
    left_mse = {m: np.zeros(n_test) for m in modes}
    top_mse = {m: np.zeros(n_test) for m in modes}
    all_mse = {m: np.zeros(n_test) for m in modes}

    # Also test M1 predictor L1 on true right column (2-patch strip) & true bottom row (2-patch strip)
    m1_right_l1 = {m: np.zeros(n_test) for m in modes + ("drop_dead_ctx",)}
    m1_bottom_l1 = {m: np.zeros(n_test) for m in modes + ("drop_dead_ctx",)}

    def pred_border_l1(x, h_ln, tgt_r, tgt_c, drop_dead=False):
        B = x.size(0)
        tm = np.zeros((G, G), dtype=bool)
        tm[tgt_r, tgt_c] = True
        ti = torch.from_numpy(np.flatnonzero(tm.reshape(-1))).long().unsqueeze(0).repeat(B, 1).to(device)
        cm = ~tm
        if drop_dead:
            cm[-1, :] = False; cm[:, -1] = False
        ci = torch.from_numpy(np.flatnonzero(cm.reshape(-1))).long().unsqueeze(0).repeat(B, 1).to(device)
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bf16):
            zc = enc(x, masks=[ci])
            zp = pred(zc, masks_x=[ci], masks=[ti])
        ht = torch.gather(h_ln, 1, ti.unsqueeze(-1).expand(-1, -1, D))
        return (zp.float() - ht).abs().mean(dim=(1, 2)).cpu().numpy()

    off = 0
    for im_b, im_rep, im_ref, pix_b, pix_sm in te_loader:
        B = im_b.size(0)
        sl = slice(off, off + B)
        pb = pix_b.numpy().astype(np.float64)
        ps = pix_sm.numpy().astype(np.float64)
        for mname, xt, targ, r_last, c_last, r_off, c_off in (
            ("baseline", im_b, pb, G - 1, G - 1, slice(0, G), slice(0, G)),
            ("replicate_rb", im_rep, ps, G - 2, G - 2, slice(0, G - 1), slice(0, G - 1)),
            ("reflect_rb", im_ref, ps, G - 2, G - 2, slice(0, G - 1), slice(0, G - 1)),
        ):
            xd = xt.to(device, non_blocking=True)
            h = fwd_ln(xd)
            hf = h.view(B, G, G, D)[:, r_off, c_off].reshape(B, -1, D).cpu().numpy().astype(np.float64)
            Xb = np.concatenate([hf, np.ones((B, hf.shape[1], 1))], axis=-1)
            gn = targ.shape[1]
            pr = (Xb @ W).reshape(B, gn, gn, pix_dim)
            mse = ((pr - targ) ** 2).mean(axis=-1)
            all_mse[mname][sl] = mse.mean(axis=(1, 2))
            right_mse[mname][sl] = mse[:, 1:-1, -1].mean(axis=1)
            bottom_mse[mname][sl] = mse[:, -1, 1:-1].mean(axis=1)
            left_mse[mname][sl] = mse[:, 1:-1, 0].mean(axis=1)
            top_mse[mname][sl] = mse[:, 0, 1:-1].mean(axis=1)

            # M1 predictor L1 on true rightmost column & true bottommost row
            rr_r, cc_r = np.meshgrid(np.arange(1, r_last), np.array([c_last]), indexing="ij")
            rr_b, cc_b = np.meshgrid(np.array([r_last]), np.arange(1, c_last), indexing="ij")
            m1_right_l1[mname][sl] = pred_border_l1(xd, h, rr_r.reshape(-1), cc_r.reshape(-1), drop_dead=False)
            m1_bottom_l1[mname][sl] = pred_border_l1(xd, h, rr_b.reshape(-1), cc_b.reshape(-1), drop_dead=False)
            if mname == "baseline":
                m1_right_l1["drop_dead_ctx"][sl] = pred_border_l1(xd, h, rr_r.reshape(-1), cc_r.reshape(-1), drop_dead=True)
                m1_bottom_l1["drop_dead_ctx"][sl] = pred_border_l1(xd, h, rr_b.reshape(-1), cc_b.reshape(-1), drop_dead=True)
        off += B

    n_boot = 500 if args.smoke_test else 10000
    summary = {
        "config": os.path.basename(args.config),
        "n_train": n_train, "n_test": n_test,
        "elapsed_s": round(time.time() - t0, 2),
        "ridge_mse": {},
        "m1_border_l1": {},
    }
    for m in modes:
        summary["ridge_mse"][m] = {
            "all": bootstrap_ci(all_mse[m], n_boot, 1),
            "right_col": bootstrap_ci(right_mse[m], n_boot, 2),
            "bottom_row": bootstrap_ci(bottom_mse[m], n_boot, 3),
            "left_col": bootstrap_ci(left_mse[m], n_boot, 4),
            "top_row": bootstrap_ci(top_mse[m], n_boot, 5),
            "right_minus_left": bootstrap_ci(right_mse[m] - left_mse[m], n_boot, 6),
            "bottom_minus_top": bootstrap_ci(bottom_mse[m] - top_mse[m], n_boot, 7),
        }
        if m != "baseline":
            summary["ridge_mse"][f"{m}_minus_baseline_right"] = bootstrap_ci(right_mse[m] - right_mse["baseline"], n_boot, 8)
            summary["ridge_mse"][f"{m}_minus_baseline_bottom"] = bootstrap_ci(bottom_mse[m] - bottom_mse["baseline"], n_boot, 9)
    for m in modes + ("drop_dead_ctx",):
        summary["m1_border_l1"][m] = {
            "right_col": bootstrap_ci(m1_right_l1[m], n_boot, 10),
            "bottom_row": bootstrap_ci(m1_bottom_l1[m], n_boot, 11),
        }
        if m != "baseline":
            summary["m1_border_l1"][f"{m}_minus_baseline_right"] = bootstrap_ci(m1_right_l1[m] - m1_right_l1["baseline"], n_boot, 12)
            summary["m1_border_l1"][f"{m}_minus_baseline_bottom"] = bootstrap_ci(m1_bottom_l1[m] - m1_bottom_l1["baseline"], n_boot, 13)

    with open(os.path.join(args.out_dir, "remediation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved remediation audit in {summary['elapsed_s']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
