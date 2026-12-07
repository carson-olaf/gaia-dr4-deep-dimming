from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src.dip_detector import evaluate_lightcurve
from src.gaia_cdn import REPO_ROOT, query_sources_from_table
from src.scan_law import GaiaGapMask

DEPTH_GRID = [0.10, 0.25, 0.40, 0.50, 0.75, 0.95]
DURATION_GRID = [0.5, 2.0, 7.0, 30.0, 100.0, 365.0, 730.0]


def garwood_poisson_95(k: int) -> tuple[float, float]:
    """Exact Garwood 95% two-sided Poisson CI (and 95% upper limit when k=0 -> 2.996)."""
    if k == 0:
        return 0.0, float(0.5 * chi2.ppf(1.0 - 0.05, 2))  # 2.9957 (one-sided 95% UL)
    lo = float(0.5 * chi2.ppf(0.025, 2 * k))
    hi = float(0.5 * chi2.ppf(0.975, 2 * (k + 1)))
    return lo, hi


def inject_dip_into_lc(
    lc: pd.DataFrame,
    depth_frac: float,
    duration_days: float,
    t0: float,
    shape: str = "boxcar",
) -> pd.DataFrame:
    out = lc.copy()
    t = out["g_obs_time"].to_numpy(dtype=np.float64)
    if shape == "boxcar":
        atten = np.where((t >= t0) & (t <= t0 + duration_days), 1.0 - depth_frac, 1.0)
    else:
        # Asymmetric fast-rise exponential-decay (FRED) dust cloud profile (van Roestel+26)
        dt = t - t0
        tau_rise = max(0.2 * duration_days, 0.1)
        tau_decay = max(0.8 * duration_days, 0.4)
        frac = np.where(
            dt < 0,
            depth_frac * np.exp(dt / tau_rise),
            depth_frac * np.exp(-dt / tau_decay),
        )
        frac = np.where((dt < -3 * tau_rise) | (dt > 4 * tau_decay), 0.0, frac)
        atten = np.clip(1.0 - frac, 0.005, 1.0)

    # Achromatic/mildly reddened dust attenuation across G, BP, RP (BP slightly deeper, RP slightly shallower)
    att_g = atten
    att_bp = np.clip(1.0 - np.minimum(0.995, (1.0 - atten) * 1.08), 0.005, 1.0)
    att_rp = np.clip(1.0 - np.minimum(0.995, (1.0 - atten) * 0.92), 0.005, 1.0)

    for band, att in [("g", att_g), ("bp", att_bp), ("rp", att_rp)]:
        f = pd.to_numeric(out[f"{band}_flux"], errors="coerce").to_numpy(dtype=np.float64)
        fe = pd.to_numeric(out[f"{band}_flux_error"], errors="coerce").to_numpy(dtype=np.float64)
        m = pd.to_numeric(out[f"{band}_mag"], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(f) & (f > 0) & np.isfinite(m)
        f_new = np.where(ok, f * att, f)
        # Photon noise scales ~ sqrt(att) while sky background stays; keep error conservative >= fe * sqrt(att)
        fe_new = np.where(ok, np.maximum(fe * np.sqrt(att), fe * 0.5), fe)
        dm = np.where(ok, -2.5 * np.log10(np.clip(att, 1e-4, 1.0)), 0.0)
        out[f"{band}_flux"] = f_new
        out[f"{band}_flux_error"] = fe_new
        out[f"{band}_mag"] = m + dm
    return out


def check_prefilter_on_lc(lc: pd.DataFrame) -> bool:
    f = pd.to_numeric(lc["g_flux"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    f = f[f > 0]
    if len(f) < 6:
        return False
    f_med = float(np.median(f))
    if f_med <= 0:
        return False
    f_min = float(np.min(f))
    f_p05 = float(np.percentile(f, 5))
    f_std = float(np.std(f))
    f_skew = float(np.mean(((f - np.mean(f)) / f_std) ** 3)) if f_std > 0 else 0.0
    return bool((f_min / f_med <= 0.80) or (f_p05 / f_med <= 0.85) or (f_skew < -0.5 and f_std / f_med > 0.05))


def main() -> None:
    t0_all = time.time()
    rng = np.random.default_rng(20261203)
    gap_mask = GaiaGapMask(pad_days=1.0)

    # Load all parent WD CSVs available (south30 + mid + north)
    arm1_dir = REPO_ROOT / "data" / "arm1"
    parent_files = sorted(arm1_dir.glob("wd_parent_*.csv"))
    if not parent_files:
        raise RuntimeError("Run scripts/02_arm1_wd_sweep.py before Gate 3!")
    parent_df = pd.concat([pd.read_csv(p) for p in parent_files], ignore_index=True)
    parent_df["source_id"] = parent_df["source_id"].astype("int64")
    parent_df = parent_df.drop_duplicates("source_id")

    # Select 500 random non-variable WDs (phot_variable_flag != 'VARIABLE') for real cadences & flip-test baseline!
    nonvar = parent_df[parent_df["phot_variable_flag"].fillna("") != "VARIABLE"].copy()
    sample_n = min(500, len(nonvar))
    sample_df = nonvar.sample(n=sample_n, random_state=20261203)
    sample_sids = [int(x) for x in sample_df["source_id"].tolist()]

    g3_dir = REPO_ROOT / "data" / "gate3"
    g3_dir.mkdir(parents=True, exist_ok=True)
    cad_parquet = g3_dir / "wd_nonvar_500_epoch_phot.parquet"
    if cad_parquet.exists():
        ep_df = pd.read_parquet(cad_parquet)
    else:
        ep_cols = (
            "source_id, transit_id, g_obs_time, g_flux, g_flux_error, g_mag, "
            "bp_flux, bp_flux_error, bp_mag, rp_flux, rp_flux_error, rp_mag"
        )
        print(f"[Gate 3] Pulling real DR4 cadences for {sample_n} non-variable WDs via CDN77...", flush=True)
        ep_df = query_sources_from_table(
            "Photometry/EpochPhotometry", sample_sids, columns=ep_cols, chunk_size=16, max_workers=12
        )
        ep_df["source_id"] = ep_df["source_id"].astype("int64")
        ep_df.to_parquet(cad_parquet, index=False)

    lc_list = [grp.reset_index(drop=True) for _, grp in ep_df.groupby("source_id") if len(grp) >= 15]
    print(f"[Gate 3] Loaded {len(lc_list)} clean real WD light curves for injection-recovery + flip test.", flush=True)

    # 1. Separate FP Calibration A: Flip test (sign=-1 brightenings) on non-variable WDs + dip test on uninjected nonvar
    n_flip_fp = 0
    n_uninj_dip = 0
    baselines_yr = []
    for lc in lc_list:
        sid = int(lc["source_id"].iloc[0])
        t_g = pd.to_numeric(lc["g_obs_time"], errors="coerce").dropna().to_numpy(float)
        if len(t_g) >= 2:
            baselines_yr.append((float(np.max(t_g)) - float(np.min(t_g))) / 365.25)
        r_flip, _, _ = evaluate_lightcurve(sid, lc, gap_mask=gap_mask, arm="arm1_wd", sign=-1, compute_ls=False)
        if r_flip.detected:
            n_flip_fp += 1
        r_dip, _, _ = evaluate_lightcurve(sid, lc, gap_mask=gap_mask, arm="arm1_wd", sign=1, compute_ls=False)
        if r_dip.detected:
            n_uninj_dip += 1

    mean_baseline_yr = float(np.mean(baselines_yr)) if baselines_yr else 5.48
    # Also run flip test on the full prefiltered Arm 1 WD epoch photometry!
    flip_prefilter_fp = 0
    flip_prefilter_eval = 0
    for ep_p in sorted(arm1_dir.glob("wd_epoch_phot_*.parquet")):
        df_ep = pd.read_parquet(ep_p)
        df_ep["source_id"] = df_ep["source_id"].astype("int64")
        for sid, grp in df_ep.groupby("source_id"):
            flip_prefilter_eval += 1
            rf, _, _ = evaluate_lightcurve(int(sid), grp, gap_mask=gap_mask, arm="arm1_wd", sign=-1, compute_ls=False)
            if rf.detected:
                flip_prefilter_fp += 1

    # 2. Separate FP Calibration B: Time/scan-angle-shuffled light curves (1000 trials)
    n_shuf_fp = 0
    n_shuf_trials = 1000
    for k in range(n_shuf_trials):
        lc = lc_list[k % len(lc_list)].copy()
        perm = rng.permutation(len(lc))
        lc["g_obs_time"] = lc["g_obs_time"].to_numpy()[perm]
        rs, _, _ = evaluate_lightcurve(int(lc["source_id"].iloc[0]), lc, gap_mask=gap_mask, arm="arm1_wd", sign=1, compute_ls=False)
        if rs.detected:
            n_shuf_fp += 1

    # 3. Injection-Recovery 2D Completeness Grid (Depth x Duration, boxcar + FRED)
    grid_rows = []
    n_inj = 200
    for shape in ("boxcar", "asymmetric_fred"):
        for depth in DEPTH_GRID:
            for dur in DURATION_GRID:
                n_pf = 0
                n_det = 0
                for j in range(n_inj):
                    lc = lc_list[int(rng.integers(0, len(lc_list)))]
                    t_vals = pd.to_numeric(lc["g_obs_time"], errors="coerce").dropna().to_numpy(float)
                    t_min, t_max = float(np.min(t_vals)), float(np.max(t_vals))
                    t0 = float(rng.uniform(t_min, max(t_min + 1.0, t_max - min(dur, (t_max - t_min) * 0.5))))
                    inj = inject_dip_into_lc(lc, depth_frac=depth, duration_days=dur, t0=t0, shape=shape)
                    pf_ok = check_prefilter_on_lc(inj)
                    if pf_ok:
                        n_pf += 1
                        res, _, _ = evaluate_lightcurve(
                            int(lc["source_id"].iloc[0]), inj, gap_mask=gap_mask, arm="arm1_wd", sign=1, compute_ls=False
                        )
                        if res.detected:
                            n_det += 1
                grid_rows.append(
                    {
                        "shape": shape,
                        "depth_frac": depth,
                        "duration_days": dur,
                        "n_injections": n_inj,
                        "prefilter_eff": round(n_pf / n_inj, 4),
                        "end_to_end_completeness": round(n_det / n_inj, 4),
                    }
                )
        print(f"[Gate 3] Finished injection-recovery grid for shape={shape} ({time.time()-t0_all:.1f}s).", flush=True)

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(REPO_ROOT / "verify" / "gate3_completeness_grid.csv", index=False)

    # Print readable boxcar heatmap
    piv = grid_df[grid_df["shape"] == "boxcar"].pivot(index="depth_frac", columns="duration_days", values="end_to_end_completeness")
    print("\n=== GATE 3 INJECTION-RECOVERY COMPLETENESS (BOXCAR, END-TO-END) ===")
    print(piv.to_string())

    # Summary JSON
    fp_rate_nonvar_flip = n_flip_fp / max(1, len(lc_list))
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0_all, 1),
        "n_real_wd_cadences": len(lc_list),
        "mean_dr4_baseline_yr": round(mean_baseline_yr, 3),
        "flip_test_nonvar_n": len(lc_list),
        "flip_test_nonvar_fp": n_flip_fp,
        "flip_test_nonvar_fp_rate": round(fp_rate_nonvar_flip, 5),
        "uninjected_nonvar_dip_n": n_uninj_dip,
        "flip_test_prefilter_eval_n": flip_prefilter_eval,
        "flip_test_prefilter_fp": flip_prefilter_fp,
        "shuffled_lc_trials": n_shuf_trials,
        "shuffled_lc_fp": n_shuf_fp,
        "completeness_summary_boxcar_d25": grid_df[(grid_df["shape"] == "boxcar") & (grid_df["depth_frac"] == 0.25)].set_index("duration_days")["end_to_end_completeness"].to_dict(),
        "completeness_summary_boxcar_d50": grid_df[(grid_df["shape"] == "boxcar") & (grid_df["depth_frac"] == 0.50)].set_index("duration_days")["end_to_end_completeness"].to_dict(),
    }
    (REPO_ROOT / "verify" / "gate3_calibration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\nGate 3 summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
