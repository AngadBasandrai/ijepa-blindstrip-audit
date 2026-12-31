"""Step C: Statistical analysis, bootstrap 95% CIs, exposure->fault law, and figures.

CPU-only. Runs on `cpuq` or locally.
Expects:
  --exposure-dir : directory with ijepa_exposure_<cfg>.npz files from step_a_exposure.py
  --runs-dir     : directory containing one subfolder per evaluated model
                   (e.g., in1k_vith14_ep300/, in1k_vith16-448_ep300/, in22k_vith14_ep66/,
                    in22k_vitg16_ep44/, mae_vith14/)
  --out-dir      : output folder for RESULTS.md, analysis_summary.json, and PNG figures.
"""
import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, pearsonr


MODEL_TO_EXPOSURE_CFG = {
    "in1k_vith14_ep300": "in1k_vith14_ep300",
    "in1k_vith16-448_ep300": "in1k_vith16-448_ep300",
    "in22k_vith14_ep66": "in22k_vith14_ep66",
    "in22k_vitg16_ep44": "in22k_vitg16_ep44",
}


def bootstrap_ci(vals, n_boot=10000, seed=0):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(v.mean()), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "n": int(v.size),
    }


def distance_to_border(H, W):
    r = np.arange(H)[:, None]
    c = np.arange(W)[None, :]
    return np.minimum(np.minimum(r, H - 1 - r), np.minimum(c, W - 1 - c)).astype(np.float64)


def safe_corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return None
    rho, p_s = spearmanr(x[m], y[m])
    r, p_p = pearsonr(x[m], y[m])
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_s),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(p_p),
        "n": int(m.sum()),
    }


def analyze_m1(m1, n_boot, seed):
    out = {}
    for mname in ("l1", "sl1", "cosd"):
        pairs = {}
        for pn in ("bottom", "top", "right", "left", "ctrl_bottom", "ctrl_top", "ctrl_right", "ctrl_left"):
            arr = m1[f"pair_{pn}_{mname}"]
            diff = arr[:, 0] - arr[:, 1]
            pairs[pn] = diff
        asym = {
            "delta_bottom": bootstrap_ci(pairs["bottom"], n_boot, seed),
            "delta_top": bootstrap_ci(pairs["top"], n_boot, seed + 1),
            "bottom_minus_top": bootstrap_ci(pairs["bottom"] - pairs["top"], n_boot, seed + 2),
            "delta_right": bootstrap_ci(pairs["right"], n_boot, seed + 3),
            "delta_left": bootstrap_ci(pairs["left"], n_boot, seed + 4),
            "right_minus_left": bootstrap_ci(pairs["right"] - pairs["left"], n_boot, seed + 5),
            "ctrl_bottom": bootstrap_ci(pairs["ctrl_bottom"], n_boot, seed + 6),
            "ctrl_top": bootstrap_ci(pairs["ctrl_top"], n_boot, seed + 7),
            "ctrl_right": bootstrap_ci(pairs["ctrl_right"], n_boot, seed + 8),
            "ctrl_left": bootstrap_ci(pairs["ctrl_left"], n_boot, seed + 9),
        }
        gmap = m1[f"{mname}_map"]
        base_mean = float(np.nanmean(gmap))
        asym["global_mean"] = round(base_mean, 6)
        if base_mean > 0 and asym["bottom_minus_top"]["mean"] is not None:
            asym["bottom_minus_top_rel_pct"] = round(100.0 * asym["bottom_minus_top"]["mean"] / base_mean, 3)
        if base_mean > 0 and asym["right_minus_left"]["mean"] is not None:
            asym["right_minus_left_rel_pct"] = round(100.0 * asym["right_minus_left"]["mean"] / base_mean, 3)
        out[mname] = asym
    return out


def analyze_m2(m2, n_boot, seed):
    out = {}
    for mname in ("l1", "sl1", "cosd"):
        full = m2[f"full_{mname}"]
        d_last = m2[f"drop_last_{mname}"]
        d_first = m2[f"drop_first_{mname}"]
        d_2last = m2[f"drop_second_last_{mname}"]
        out[mname] = {
            "full": bootstrap_ci(full, n_boot, seed),
            "drop_last": bootstrap_ci(d_last, n_boot, seed + 1),
            "drop_first": bootstrap_ci(d_first, n_boot, seed + 2),
            "drop_second_last": bootstrap_ci(d_2last, n_boot, seed + 3),
            "drop_last_minus_full": bootstrap_ci(d_last - full, n_boot, seed + 4),
            "drop_first_minus_full": bootstrap_ci(d_first - full, n_boot, seed + 5),
            "drop_second_last_minus_full": bootstrap_ci(d_2last - full, n_boot, seed + 6),
            "drop_last_minus_drop_first": bootstrap_ci(d_last - d_first, n_boot, seed + 7),
        }
    return out


def analyze_m3(m3, n_boot, seed):
    rb = m3["pair_row_bottom"]
    rt = m3["pair_row_top"]
    rcb = m3["pair_row_ctrl_bottom"]
    rct = m3["pair_row_ctrl_top"]
    cr = m3["pair_col_right"]
    cl = m3["pair_col_left"]
    ccr = m3["pair_col_ctrl_right"]
    ccl = m3["pair_col_ctrl_left"]

    ridge_pairs = {}
    for pn in ("bottom", "top", "right", "left", "ctrl_bottom", "ctrl_top", "ctrl_right", "ctrl_left"):
        arr = m3[f"ridge_pair_{pn}_mse"]
        ridge_pairs[pn] = arr[:, 0] - arr[:, 1]

    return {
        "xview_cosd": {
            "delta_bottom": bootstrap_ci(rb, n_boot, seed),
            "delta_top": bootstrap_ci(rt, n_boot, seed + 1),
            "bottom_minus_top": bootstrap_ci(rb - rt, n_boot, seed + 2),
            "delta_right": bootstrap_ci(cr, n_boot, seed + 3),
            "delta_left": bootstrap_ci(cl, n_boot, seed + 4),
            "right_minus_left": bootstrap_ci(cr - cl, n_boot, seed + 5),
            "ctrl_bottom": bootstrap_ci(rcb, n_boot, seed + 6),
            "ctrl_top": bootstrap_ci(rct, n_boot, seed + 7),
            "ctrl_right": bootstrap_ci(ccr, n_boot, seed + 8),
            "ctrl_left": bootstrap_ci(ccl, n_boot, seed + 9),
        },
        "ridge_mse": {
            "r2_mean": round(float(np.nanmean(m3["ridge_r2_map"])), 4),
            "delta_bottom": bootstrap_ci(ridge_pairs["bottom"], n_boot, seed + 10),
            "delta_top": bootstrap_ci(ridge_pairs["top"], n_boot, seed + 11),
            "bottom_minus_top": bootstrap_ci(ridge_pairs["bottom"] - ridge_pairs["top"], n_boot, seed + 12),
            "delta_right": bootstrap_ci(ridge_pairs["right"], n_boot, seed + 13),
            "delta_left": bootstrap_ci(ridge_pairs["left"], n_boot, seed + 14),
            "right_minus_left": bootstrap_ci(ridge_pairs["right"] - ridge_pairs["left"], n_boot, seed + 15),
            "ctrl_bottom": bootstrap_ci(ridge_pairs["ctrl_bottom"], n_boot, seed + 16),
            "ctrl_right": bootstrap_ci(ridge_pairs["ctrl_right"], n_boot, seed + 17),
        },
    }


def analyze_exposure_law(err_map, exp_npz):
    H, W = err_map.shape
    dtb = distance_to_border(H, W)
    eps = 1e-6

    orig_enc = exp_npz["original_enc_map"]
    orig_pred = exp_npz["original_pred_map"]
    plus1_enc = exp_npz["plus1_enc_map"]
    plus1_pred = exp_npz["plus1_pred_map"]

    if orig_enc.shape != (H, W):
        return {"error": f"shape mismatch: err {err_map.shape} vs exp {orig_enc.shape}"}

    interior_mask = np.ones((H, W), dtype=bool)
    interior_mask[-1, :] = False
    interior_mask[:, -1] = False

    def corr_suite(mask):
        y = err_map[mask]
        return {
            "orig_log_enc": safe_corr(np.log(orig_enc[mask] + eps), y),
            "orig_log_pred": safe_corr(np.log(orig_pred[mask] + eps), y),
            "plus1_log_enc": safe_corr(np.log(plus1_enc[mask] + eps), y),
            "plus1_log_pred": safe_corr(np.log(plus1_pred[mask] + eps), y),
            "distance_to_border": safe_corr(dtb[mask], y),
        }

    return {
        "all_cells": corr_suite(np.ones((H, W), dtype=bool)),
        "excluding_last_row_col": corr_suite(interior_mask),
    }


def fmt_ci(entry):
    if not entry or entry["mean"] is None:
        return "n/a"
    return f"{entry['mean']:+.5f} [{entry['ci_lo']:+.5f}, {entry['ci_hi']:+.5f}]"


def plot_asymmetry_bars(results, out_png):
    models = list(results.keys())
    if not models:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)

    # Panel 1: M1 L1 (I-JEPA only)
    m1_models = [m for m in models if "m1" in results[m]]
    if m1_models:
        ax = axes[0]
        x = np.arange(len(m1_models))
        w = 0.2
        for i, (k, label) in enumerate([
            ("delta_bottom", "Δ_bottom"), ("delta_top", "Δ_top"),
            ("delta_right", "Δ_right"), ("delta_left", "Δ_left"),
        ]):
            vals = [results[m]["m1"]["l1"][k]["mean"] or 0.0 for m in m1_models]
            err_lo = [vals[j] - (results[m1_models[j]]["m1"]["l1"][k]["ci_lo"] or 0.0) for j in range(len(m1_models))]
            err_hi = [(results[m1_models[j]]["m1"]["l1"][k]["ci_hi"] or 0.0) - vals[j] for j in range(len(m1_models))]
            ax.bar(x + (i - 1.5) * w, vals, w, yerr=[err_lo, err_hi], capsize=2, label=label)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(x, m1_models, rotation=20, ha="right", fontsize=8)
        ax.set_title("M1 Predictor L1 (paired Δ)")
        ax.set_ylabel("error(outer) − error(inner)")
        ax.legend(fontsize=7)

    # Panel 2: M3 Cross-view consistency (all models incl. MAE)
    ax = axes[1]
    x = np.arange(len(models))
    w = 0.2
    for i, (k, label) in enumerate([
        ("delta_bottom", "bottom"), ("delta_top", "top"),
        ("delta_right", "right"), ("delta_left", "left"),
    ]):
        vals = [results[m]["m3"]["xview_cosd"][k]["mean"] or 0.0 for m in models]
        err_lo = [vals[j] - (results[models[j]]["m3"]["xview_cosd"][k]["ci_lo"] or 0.0) for j in range(len(models))]
        err_hi = [(results[models[j]]["m3"]["xview_cosd"][k]["ci_hi"] or 0.0) - vals[j] for j in range(len(models))]
        ax.bar(x + (i - 1.5) * w, vals, w, yerr=[err_lo, err_hi], capsize=2, label=label)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, models, rotation=20, ha="right", fontsize=8)
    ax.set_title("M3 Cross-View (1 − cos)")
    ax.legend(fontsize=7)

    # Panel 3: M3 Ridge MSE (all models incl. MAE)
    ax = axes[2]
    for i, (k, label) in enumerate([
        ("delta_bottom", "Δ_bottom"), ("delta_top", "Δ_top"),
        ("delta_right", "Δ_right"), ("delta_left", "Δ_left"),
    ]):
        vals = [results[m]["m3"]["ridge_mse"][k]["mean"] or 0.0 for m in models]
        err_lo = [vals[j] - (results[models[j]]["m3"]["ridge_mse"][k]["ci_lo"] or 0.0) for j in range(len(models))]
        err_hi = [(results[models[j]]["m3"]["ridge_mse"][k]["ci_hi"] or 0.0) - vals[j] for j in range(len(models))]
        ax.bar(x + (i - 1.5) * w, vals, w, yerr=[err_lo, err_hi], capsize=2, label=label)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, models, rotation=20, ha="right", fontsize=8)
    ax.set_title("M3 Ridge Probe MSE (paired Δ)")
    ax.legend(fontsize=7)

    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_m2(results, out_png):
    m2_models = [m for m in results if "m2" in results[m]]
    if not m2_models:
        return
    fig, ax = plt.subplots(figsize=(max(6.0, 2.5 * len(m2_models)), 4.2), constrained_layout=True)
    x = np.arange(len(m2_models))
    w = 0.24
    for i, (k, label) in enumerate([
        ("drop_last_minus_full", "drop_last − full"),
        ("drop_first_minus_full", "drop_first − full"),
        ("drop_second_last_minus_full", "drop_H-2 − full"),
    ]):
        vals = [results[m]["m2"]["l1"][k]["mean"] or 0.0 for m in m2_models]
        err_lo = [vals[j] - (results[m2_models[j]]["m2"]["l1"][k]["ci_lo"] or 0.0) for j in range(len(m2_models))]
        err_hi = [(results[m2_models[j]]["m2"]["l1"][k]["ci_hi"] or 0.0) - vals[j] for j in range(len(m2_models))]
        ax.bar(x + (i - 1) * w, vals, w, yerr=[err_lo, err_hi], capsize=3, label=label)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, m2_models, rotation=15, ha="right")
    ax.set_ylabel("Δ predictor L1 (negative = removing helps)")
    ax.set_title("M2 Context Ablation (central target, matched drop count)")
    ax.legend(fontsize=8)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_exposure_vs_error(model_name, err_map, exp_npz, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9), constrained_layout=True)
    im0 = axes[0].imshow(exp_npz["original_enc_map"], cmap="viridis", vmin=0)
    axes[0].set_title(f"{model_name}\nContext exposure (orig)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(exp_npz["original_pred_map"], cmap="viridis", vmin=0)
    axes[1].set_title("Target exposure/block (orig)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(err_map, cmap="magma")
    axes[2].set_title("Measured M1 L1 error")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xlabel("patch col")
        ax.set_ylabel("patch row")
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_exposure_law_scatter(results, exposure_dir, out_png):
    law_models = []
    for m, e in results.items():
        if "m1" not in e:
            continue
        cfg_name = MODEL_TO_EXPOSURE_CFG.get(m, os.path.splitext(e["summary"].get("config", ""))[0])
        exp_path = os.path.join(exposure_dir, f"ijepa_exposure_{cfg_name}.npz")
        if os.path.isfile(exp_path):
            law_models.append((m, cfg_name, exp_path))
    if not law_models:
        return
    # Note: raw m1 l1_map loaded directly from each run dir by caller if passed; stored summary doesn't hold grids.
    # Here we skip if caller didn't supply _m1_l1_map.
    valid = [(m, c, p, results[m].get("_m1_l1_map")) for (m, c, p) in law_models if results[m].get("_m1_l1_map") is not None]
    if not valid:
        return
    fig, axes = plt.subplots(2, len(valid), figsize=(4.2 * len(valid), 7.2), constrained_layout=True)
    if len(valid) == 1:
        axes = axes[:, None]
    eps = 1e-6
    for j, (m, c, exp_path, err_map) in enumerate(valid):
        exp_npz = np.load(exp_path)
        for i, (ekey, label) in enumerate([("original_enc_map", "log(ctx exposure)"), ("original_pred_map", "log(tgt exposure)")]):
            ax = axes[i, j]
            ex = exp_npz[ekey]
            if ex.shape != err_map.shape:
                continue
            mask = np.isfinite(err_map)
            x = np.log(ex[mask] + eps)
            y = err_map[mask]
            zero_hole = ex[mask] == 0
            ax.scatter(x[~zero_hole], y[~zero_hole], s=10, alpha=0.55, label="seen cells")
            if zero_hole.any():
                ax.scatter(x[zero_hole], y[zero_hole], s=16, alpha=0.85, color="crimson", label="zero-hit hole")
            rho, _ = spearmanr(x, y)
            ax.set_title(f"{m}\n{label} (ρ={rho:+.3f})", fontsize=9)
            ax.set_xlabel(label)
            if j == 0:
                ax.set_ylabel("M1 L1 error")
            ax.legend(fontsize=7)
    fig.suptitle("Exposure → Fault Law Across Checkpoints", fontsize=12)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exposure-dir", required=True)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model_dirs = sorted(
        d for d in os.listdir(args.runs_dir)
        if os.path.isdir(os.path.join(args.runs_dir, d))
        and os.path.isfile(os.path.join(args.runs_dir, d, "summary.json"))
    )
    if not model_dirs:
        raise FileNotFoundError(f"No model result folders with summary.json found in {args.runs_dir}")

    results = {}
    for m in model_dirs:
        mdir = os.path.join(args.runs_dir, m)
        with open(os.path.join(mdir, "summary.json"), "r", encoding="utf-8") as f:
            run_summary = json.load(f)
        entry = {"summary": run_summary}

        m1_path = os.path.join(mdir, "m1_maps.npz")
        if os.path.isfile(m1_path):
            m1 = np.load(m1_path)
            entry["m1"] = analyze_m1(m1, args.n_boot, args.seed)
            entry["_m1_l1_map"] = m1["l1_map"]
            exp_cfg = MODEL_TO_EXPOSURE_CFG.get(m)
            if exp_cfg is None:
                # Match by config filename if smoke-test or renamed folder
                cfg_base = os.path.splitext(run_summary.get("config", ""))[0]
                if cfg_base:
                    exp_cfg = cfg_base
            if exp_cfg:
                exp_path = os.path.join(args.exposure_dir, f"ijepa_exposure_{exp_cfg}.npz")
                if os.path.isfile(exp_path):
                    exp_npz = np.load(exp_path)
                    entry["exposure_law_m1_l1"] = analyze_exposure_law(m1["l1_map"], exp_npz)
                    plot_exposure_vs_error(
                        m, m1["l1_map"], exp_npz,
                        os.path.join(args.out_dir, f"fig_m1_exposure_vs_error_{m}.png"),
                    )

        m2_path = os.path.join(mdir, "m2_ctx_ablation.npz")
        if os.path.isfile(m2_path):
            entry["m2"] = analyze_m2(np.load(m2_path), args.n_boot, args.seed + 100)

        m3_path = os.path.join(mdir, "m3_features.npz")
        if os.path.isfile(m3_path):
            entry["m3"] = analyze_m3(np.load(m3_path), args.n_boot, args.seed + 200)

        results[m] = entry

    plot_asymmetry_bars(results, os.path.join(args.out_dir, "fig_asymmetry_bars.png"))
    plot_m2(results, os.path.join(args.out_dir, "fig_m2_context_ablation.png"))
    plot_exposure_law_scatter(results, args.exposure_dir, os.path.join(args.out_dir, "fig_exposure_law.png"))

    serializable = {
        m: {k: v for k, v in e.items() if not k.startswith("_")}
        for m, e in results.items()
    }
    with open(os.path.join(args.out_dir, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    lines = [
        "# I-JEPA Blind-Strip Audit — Analysis Report",
        "",
        f"Bootstrap resamples: {args.n_boot} (95% CIs over images). Positive Δ means outer position is worse.",
        "",
        "## M1: Predictor L1 Error Asymmetry",
        "| Model | n | bottom − top | right − left | Δ_bottom | Δ_top | Δ_right | Δ_left | rel B−T % |",
        "|---|---:|---|---|---|---|---|---|---:|",
    ]
    for m, e in results.items():
        if "m1" not in e:
            continue
        x = e["m1"]["l1"]
        lines.append(
            f"| {m} | {e['summary']['n_images']} | {fmt_ci(x['bottom_minus_top'])} | {fmt_ci(x['right_minus_left'])} | "
            f"{fmt_ci(x['delta_bottom'])} | {fmt_ci(x['delta_top'])} | {fmt_ci(x['delta_right'])} | {fmt_ci(x['delta_left'])} | "
            f"{x.get('bottom_minus_top_rel_pct', 'n/a')} |"
        )

    lines += [
        "",
        "## M2: Context Ablation (central target block, matched drop count)",
        "| Model | full L1 | drop_last − full | drop_first − full | drop_H-2 − full | drop_last − drop_first |",
        "|---|---|---|---|---|---|",
    ]
    for m, e in results.items():
        if "m2" not in e:
            continue
        x = e["m2"]["l1"]
        lines.append(
            f"| {m} | {x['full']['mean']:.5f} | {fmt_ci(x['drop_last_minus_full'])} | "
            f"{fmt_ci(x['drop_first_minus_full'])} | {fmt_ci(x['drop_second_last_minus_full'])} | "
            f"{fmt_ci(x['drop_last_minus_drop_first'])} |"
        )

    lines += [
        "",
        "## M3: Frozen Target-Encoder Features (Cross-View 1−cos & Pooled Ridge MSE)",
        "| Model | xview B−T | xview R−L | ridge R² | ridge MSE B−T | ridge MSE R−L |",
        "|---|---|---|---:|---|---|",
    ]
    for m, e in results.items():
        if "m3" not in e:
            continue
        xv = e["m3"]["xview_cosd"]
        rg = e["m3"]["ridge_mse"]
        lines.append(
            f"| {m} | {fmt_ci(xv['bottom_minus_top'])} | {fmt_ci(xv['right_minus_left'])} | "
            f"{rg['r2_mean']:.4f} | {fmt_ci(rg['bottom_minus_top'])} | {fmt_ci(rg['right_minus_left'])} |"
        )

    lines += [
        "",
        "## Exposure → Fault Law (Spearman ρ vs M1 L1 map, all cells / excl. last row & col)",
        "| Model | orig log(enc) | orig log(pred) | +1 log(enc) | +1 log(pred) | dist to border |",
        "|---|---|---|---|---|---|",
    ]
    for m, e in results.items():
        law = e.get("exposure_law_m1_l1")
        if not law or "error" in law:
            continue
        def sr(scope, k):
            c = law[scope].get(k)
            return "n/a" if c is None else f"{c['spearman_rho']:+.3f}"
        lines.append(
            f"| {m} | {sr('all_cells','orig_log_enc')} / {sr('excluding_last_row_col','orig_log_enc')} | "
            f"{sr('all_cells','orig_log_pred')} / {sr('excluding_last_row_col','orig_log_pred')} | "
            f"{sr('all_cells','plus1_log_enc')} / {sr('excluding_last_row_col','plus1_log_enc')} | "
            f"{sr('all_cells','plus1_log_pred')} / {sr('excluding_last_row_col','plus1_log_pred')} | "
            f"{sr('all_cells','distance_to_border')} / {sr('excluding_last_row_col','distance_to_border')} |"
        )

    md_path = os.path.join(args.out_dir, "RESULTS.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Analysis complete. Wrote {md_path} and figures to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
