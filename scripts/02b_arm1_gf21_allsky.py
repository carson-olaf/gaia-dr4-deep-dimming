from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.dip_detector import evaluate_lightcurve
from src.gaia_cdn import REPO_ROOT, query_sources_from_table
from src.scan_law import GaiaGapMask, fetch_scan_angles_batch
from src.vetting import apply_instrumental_vetoes, fetch_environment_neighbors, fetch_spurious_signal


def run_gf21_region(region_name: str, dec_min: float, dec_max: float, max_workers: int = 12) -> dict:
    t0 = time.time()
    arm_dir = REPO_ROOT / "data" / "arm1"
    gf = pd.read_csv(arm_dir / "gf21_allsky_g19p5_snr5.csv", dtype={"source_id": "int64"})
    gf = gf[(gf["DE_ICRS"] >= dec_min) & (gf["DE_ICRS"] < dec_max)].copy()

    # Exclude any WDs already fully evaluated in native DR4 south30
    done_path = arm_dir / "wd_parent_south30.csv"
    if done_path.exists():
        done_ids = set(pd.read_csv(done_path, usecols=["source_id"], dtype={"source_id": "int64"})["source_id"].tolist())
        before = len(gf)
        gf = gf[~gf["source_id"].isin(done_ids)].copy()
        print(f"[{region_name}] GF21 WDs in Dec [{dec_min}, {dec_max}): {before:,} total -> {len(gf):,} new (after excluding {before-len(gf):,} already in south30).", flush=True)

    sids = [int(x) for x in gf["source_id"].tolist()]
    vs_cache = arm_dir / f"gf21_varisummary_{region_name}.parquet"
    if vs_cache.exists():
        vs_df = pd.read_parquet(vs_cache)
    else:
        vs_cols = (
            "source_id, num_selected_g_fov, min_mag_g_fov, max_mag_g_fov, median_mag_g_fov, "
            "range_mag_g_fov, trimmed_range_mag_g_fov, skewness_mag_g_fov, abbe_mag_g_fov, "
            "pearson_mag_g_bp, pearson_mag_g_rp, in_vari_eclipsing_binary, in_vari_rrlyrae, "
            "in_vari_long_period_variable, in_vari_agn, in_vari_flaring_star"
        )
        print(f"[{region_name}] Querying VariSummary on CDN77 for {len(sids):,} WDs...", flush=True)
        vs_df = query_sources_from_table(
            "Variability/VariSummary", sids, columns=vs_cols, chunk_size=24, max_workers=max_workers
        )
        if len(vs_df) > 0:
            vs_df["source_id"] = vs_df["source_id"].astype("int64")
        vs_df.to_parquet(vs_cache, index=False)

    print(f"[{region_name}] Found {len(vs_df):,} WDs in VariSummary ({time.time()-t0:.1f}s).", flush=True)
    if vs_df.empty:
        return {"region": region_name, "n_parent": len(gf), "n_survived": 0}

    vs_df["source_id"] = vs_df["source_id"].astype("int64")
    # Pre-registered lossless dip prefilter on VariSummary (6/6 Gate-2 recovered WDs pass with >= 0.299 mag!)
    dmag = pd.to_numeric(vs_df["max_mag_g_fov"], errors="coerce") - pd.to_numeric(vs_df["median_mag_g_fov"], errors="coerce")
    rng = pd.to_numeric(vs_df["range_mag_g_fov"], errors="coerce")
    pf = vs_df[(dmag >= 0.25) | (rng >= 0.45)].copy()
    pf = pf.drop_duplicates("source_id").reset_index(drop=True)
    pf_sids = [int(x) for x in pf["source_id"].tolist()]
    print(f"[{region_name}] VariSummary dip prefilter: {len(pf_sids):,} WDs (out of {len(gf):,}). Pulling GaiaSource + AllSourceFlags + EpochPhotometry via CDN77...", flush=True)

    gs_df = query_sources_from_table(
        "GaiaSource",
        pf_sids,
        columns=(
            "source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias, "
            "phot_g_mean_mag, bp_rp, ruwe, ipd_gof_harmonic_amplitude, blended, unreliable_astrometry"
        ),
        chunk_size=16,
        max_workers=max_workers,
        verbose=False,
    )
    if gs_df.empty:
        return {"region": region_name, "n_parent": len(gf), "n_survived": 0}
    gs_df["source_id"] = gs_df["source_id"].astype("int64")

    # Apply exact DR4 ZP-corrected pure WD quality cuts
    plx = pd.to_numeric(gs_df["parallax"], errors="coerce")
    perr = pd.to_numeric(gs_df["parallax_error"], errors="coerce")
    bias = pd.to_numeric(gs_df["tentative_parallax_bias"], errors="coerce").fillna(0.0)
    gmag = pd.to_numeric(gs_df["phot_g_mean_mag"], errors="coerce")
    bprp = pd.to_numeric(gs_df["bp_rp"], errors="coerce")
    plx_c = plx - bias
    gs_df["parallax_corr"] = plx_c
    gs_df["parallax_snr_corr"] = plx_c / perr
    gs_df["parallax_snr_raw"] = plx / perr
    gs_df["m_g_corr"] = np.where(plx_c > 0, gmag + 5.0 * np.log10(np.clip(plx_c, 1e-6, None) / 100.0), np.nan)
    clean_gs = gs_df[
        (gs_df["unreliable_astrometry"] == False)
        & (gmag < 19.5)
        & (plx_c > 0)
        & (gs_df["parallax_snr_corr"] > 5.0)
        & (gs_df["m_g_corr"] > 9.5)
        & (gs_df["m_g_corr"] > (10.0 + 2.6 * bprp))
    ].drop_duplicates("source_id")

    merged = clean_gs.merge(pf, on="source_id", how="inner")
    fl_df = query_sources_from_table(
        "All-source/AllSourceFlags",
        [int(x) for x in merged["source_id"].tolist()],
        columns="source_id, phot_variable_flag, phot_variable_best_class, non_single_star, in_qso_candidates, in_galaxy_candidates",
        chunk_size=16,
        max_workers=max_workers,
        verbose=False,
    )
    if len(fl_df) > 0:
        fl_df["source_id"] = fl_df["source_id"].astype("int64")
        merged = merged.merge(fl_df.drop_duplicates("source_id"), on="source_id", how="left")

    eval_sids = [int(x) for x in merged["source_id"].tolist()]
    print(f"[{region_name}] Clean DR4-verified prefiltered WDs: {len(eval_sids):,}. Pulling EpochPhotometry...", flush=True)

    ep_cache = arm_dir / f"wd_epoch_phot_{region_name}.parquet"
    if ep_cache.exists():
        ep_df = pd.read_parquet(ep_cache)
    else:
        ep_cols = (
            "source_id, transit_id, g_obs_time, g_flux, g_flux_error, g_mag, "
            "bp_flux, bp_flux_error, bp_mag, rp_flux, rp_flux_error, rp_mag"
        )
        ep_df = query_sources_from_table(
            "Photometry/EpochPhotometry", eval_sids, columns=ep_cols, chunk_size=16, max_workers=max_workers
        )
        if len(ep_df) > 0:
            ep_df["source_id"] = ep_df["source_id"].astype("int64")
        ep_df.to_parquet(ep_cache, index=False)

    gap_mask = GaiaGapMask(pad_days=1.0)
    ep_df["source_id"] = ep_df["source_id"].astype("int64")
    ep_groups = {int(sid): grp for sid, grp in ep_df.groupby("source_id")}
    meta_map = {int(r["source_id"]): r for r in merged.to_dict("records")}

    raw_rows = []
    det_clean_times: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sid in eval_sids:
        grp = ep_groups.get(sid)
        if grp is None or len(grp) == 0:
            continue
        res, clean_t, dip_mask = evaluate_lightcurve(
            sid, grp, gap_mask=gap_mask, arm="arm1_wd", sign=1, compute_ls=True
        )
        if res.detected:
            det_clean_times[sid] = (clean_t, dip_mask)
        rec = dict(meta_map[sid])
        rec.update(res.to_dict())
        raw_rows.append(rec)

    raw_df = pd.DataFrame(raw_rows)
    det_df = raw_df[raw_df["detected"]].copy() if len(raw_df) > 0 else pd.DataFrame()
    print(f"[{region_name}] Raw epoch detections (before env/spurious/Kuiper): {len(det_df)}", flush=True)

    vetted_rows = []
    if len(det_df) > 0:
        det_df["source_id"] = det_df["source_id"].astype("int64")
        det_sids = [int(x) for x in det_df["source_id"].tolist()]
        env_map = fetch_environment_neighbors(det_sids, max_workers=min(8, max_workers))
        sp_map = fetch_spurious_signal(det_sids, max_workers=min(8, max_workers))

        # Exclude periodic eclipsing binaries / RR Lyrae / AGN from Kuiper bottleneck if flagged, still log all!
        det_df = det_df.sort_values(["max_delta_g_med", "n_dip_scans_a"], ascending=[False, False])
        scan_targets = [
            (int(r["source_id"]), float(r["ra"]), float(r["dec"]), det_clean_times[int(r["source_id"])][0])
            for r in det_df.to_dict("records")
        ]
        print(f"[{region_name}] Batch-fetching CommandedScanLaw scan angles for {len(scan_targets)} detections...", flush=True)
        ang_map = fetch_scan_angles_batch(scan_targets)
        for row in det_df.to_dict("records"):
            sid = int(row["source_id"])
            clean_t, dip_mask = det_clean_times[sid]
            vclass = str(row.get("phot_variable_best_class") or "").upper()
            is_eb_or_cv_dr4 = bool(row.get("in_vari_eclipsing_binary") == True) or any(
                tok in vclass for tok in ("ECL", "RR", "CEP", "LPV", "AGN")
            )
            veto = apply_instrumental_vetoes(
                sid,
                target_g_mag=float(row["phot_g_mean_mag"]),
                ra=float(row["ra"]),
                dec=float(row["dec"]),
                clean_times=clean_t,
                dip_mask=dip_mask,
                env_info=env_map.get(sid),
                sp_info=sp_map.get(sid),
                max_delta_g=max(float(row["max_delta_g_med"]), float(row["max_delta_g_q15"])),
                abbe_g=float(row["abbe_g"]) if pd.notna(row["abbe_g"]) else 1.0,
                run_kuiper=(not is_eb_or_cv_dr4),
                kuiper_perms=2000,
                precomputed_angles=ang_map.get(sid),
            )
            rdict = dict(row)
            rdict.update(veto)
            rdict["parallax_snr_raw_gt5"] = bool(pd.notna(row.get("parallax_snr_raw")) and float(row["parallax_snr_raw"]) > 5.0)
            qso_flag = bool(row.get("in_qso_candidates")) if pd.notna(row.get("in_qso_candidates")) else False
            gal_flag = bool(row.get("in_galaxy_candidates")) if pd.notna(row.get("in_galaxy_candidates")) else False
            rdict["dr4_var_class_flag"] = vclass
            rdict["extragalactic_flag"] = bool(qso_flag or gal_flag)
            rdict["dr4_eb_or_pulsator_flag"] = is_eb_or_cv_dr4
            rdict["survives_instrumental_vetoes"] = bool(
                not veto["any_instrumental_veto"] and not rdict["extragalactic_flag"] and not is_eb_or_cv_dr4
            )
            vetted_rows.append(rdict)

    vet_df = pd.DataFrame(vetted_rows)
    vet_df.to_csv(REPO_ROOT / "verify" / f"arm1_wd_vetted_{region_name}.csv", index=False)
    n_surv = int(vet_df["survives_instrumental_vetoes"].sum()) if len(vet_df) > 0 else 0
    summary = {
        "footprint": region_name,
        "dec_range": [dec_min, dec_max],
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "n_parent_wd": len(gf),
        "n_in_varisummary": len(vs_df),
        "n_dip_prefilter": len(eval_sids),
        "n_raw_detected": len(det_df),
        "n_survived_instrumental": n_surv,
    }
    (REPO_ROOT / "verify" / f"arm1_wd_summary_{region_name}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[{region_name}] DONE: {n_surv} clean non-EB survivors (elapsed {summary['elapsed_seconds']}s).", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=("south30_gf21_rest", "north_gf21", "both"), default="both")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.region in ("south30_gf21_rest", "both"):
        run_gf21_region("south30_gf21_rest", -90.05, -30.0, max_workers=args.workers)
    if args.region in ("north_gf21", "both"):
        run_gf21_region("north_gf21", -30.0, 90.05, max_workers=args.workers)


if __name__ == "__main__":
    main()
