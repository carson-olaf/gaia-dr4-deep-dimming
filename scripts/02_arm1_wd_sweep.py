from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.dip_detector import evaluate_lightcurve
from src.gaia_cdn import (
    REPO_ROOT,
    TableManifest,
    get_duckdb_conn,
    hpx_region_center_and_radius,
    query_sources_from_table,
)
from src.scan_law import GaiaGapMask, fetch_scan_angles_batch
from src.vetting import apply_instrumental_vetoes, fetch_environment_neighbors, fetch_spurious_signal

REGION_RE = re.compile(r"region=([0-9A-B]+)/")


def _scan_gaia_source_wd_shard(
    url: str, dec_min: float, dec_max: float, retries: int = 3
) -> pd.DataFrame:
    plx_c = "(parallax - COALESCE(tentative_parallax_bias, 0.0))"
    mg_c = f"(phot_g_mean_mag + 5.0 * LOG10({plx_c} / 100.0))"
    sql = f"""
        SELECT
            source_id, ra, dec,
            parallax, parallax_error, tentative_parallax_bias,
            {plx_c} AS parallax_corr,
            ({plx_c} / parallax_error) AS parallax_snr_corr,
            (parallax / parallax_error) AS parallax_snr_raw,
            phot_g_mean_mag, bp_rp,
            {mg_c} AS m_g_corr,
            ruwe, ipd_gof_harmonic_amplitude, ipd_frac_multi_peak,
            blended
        FROM read_parquet('{url}')
        WHERE dec >= {dec_min:.2f} AND dec < {dec_max:.2f}
          AND phot_g_mean_mag < 19.5
          AND parallax_error > 0
          AND bp_rp IS NOT NULL
          AND bp_rp BETWEEN -0.8 AND 2.0
          AND unreliable_astrometry = FALSE
          AND {plx_c} > 0
          AND ({plx_c} / parallax_error) > 5.0
          AND {mg_c} > 8.5
          AND {mg_c} > (5.0 + 3.8 * bp_rp)
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            con = get_duckdb_conn(threads=1)
            return con.execute(sql).df()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed GaiaSource shard {url}: {last_exc}")


def sweep_wd_parent_cdn(name: str, dec_min: float, dec_max: float, max_workers: int = 16) -> pd.DataFrame:
    arm_dir = REPO_ROOT / "data" / "arm1"
    arm_dir.mkdir(parents=True, exist_ok=True)
    parent_csv = arm_dir / f"wd_parent_{name}.csv"
    if parent_csv.exists():
        df = pd.read_csv(parent_csv)
        df["source_id"] = df["source_id"].astype("int64")
        print(f"[{name}] Loaded cached parent WD catalog ({len(df):,} WDs) from {parent_csv}.", flush=True)
        return df

    t0 = time.time()
    raw_csv = arm_dir / f"wd_raw_{name}.csv"
    if raw_csv.exists():
        print(f"[{name}] Loading raw ESA TAP WD locus from {raw_csv}...", flush=True)
        raw_df = pd.read_csv(raw_csv)
        raw_df["source_id"] = raw_df["source_id"].astype("int64")
        # Filter unreliable_astrometry == False & exact ZP-corrected WD locus
        unrel = raw_df["unreliable_astrometry"].astype(str).str.lower().isin(["true", "1", "t"])
        plx = pd.to_numeric(raw_df["parallax"], errors="coerce")
        perr = pd.to_numeric(raw_df["parallax_error"], errors="coerce")
        bias = pd.to_numeric(raw_df["tentative_parallax_bias"], errors="coerce").fillna(0.0)
        gmag = pd.to_numeric(raw_df["phot_g_mean_mag"], errors="coerce")
        bprp = pd.to_numeric(raw_df["bp_rp"], errors="coerce")
        plx_c = plx - bias
        raw_df["parallax_corr"] = plx_c
        raw_df["parallax_snr_corr"] = plx_c / perr
        raw_df["parallax_snr_raw"] = plx / perr
        raw_df["m_g_corr"] = np.where(plx_c > 0, gmag + 5.0 * np.log10(np.clip(plx_c, 1e-6, None) / 100.0), np.nan)
        keep = (
            (~unrel)
            & (plx_c > 0)
            & (raw_df["parallax_snr_corr"] > 5.0)
            & (raw_df["m_g_corr"] > 9.5)
            & (raw_df["m_g_corr"] > (10.0 + 2.6 * bprp))
        )
        parent_df = raw_df[keep].drop_duplicates("source_id").reset_index(drop=True)
    else:
        raise RuntimeError(f"Missing {raw_csv}! Run scripts/02a_fetch_allsky_wd_locus.py first.")

    sids = [int(x) for x in parent_df["source_id"].tolist()]
    print(f"[{name}] Exact ZP-corrected pure WD sample: {len(parent_df):,} WDs. Pulling AllSourcePhotometry + VariSummary + AllSourceFlags via CDN77...", flush=True)

    asp_cols = (
        "source_id, phot_g_n_outlier, phot_g_flux_min, phot_g_flux_median, phot_g_flux_max, "
        "phot_g_pc05, phot_g_pc95, phot_g_flux_skewness, phot_g_flux_standard_deviation, "
        "phot_g_abbe_value, phot_g_const_prob"
    )
    asp_df = query_sources_from_table("All-source/AllSourcePhotometry", sids, columns=asp_cols, chunk_size=16, max_workers=min(12, max_workers))
    if len(asp_df) > 0:
        asp_df["source_id"] = asp_df["source_id"].astype("int64")
        parent_df = parent_df.merge(asp_df.drop_duplicates("source_id"), on="source_id", how="left")

    vs_cols = "source_id, max_mag_g_fov, median_mag_g_fov, min_mag_g_fov, range_mag_g_fov, skewness_mag_g_fov, abbe_mag_g_fov"
    vs_df = query_sources_from_table("Variability/VariSummary", sids, columns=vs_cols, chunk_size=16, max_workers=min(12, max_workers))
    if len(vs_df) > 0:
        vs_df["source_id"] = vs_df["source_id"].astype("int64")
        parent_df = parent_df.merge(vs_df.drop_duplicates("source_id"), on="source_id", how="left")

    fl_cols = "source_id, phot_variable_flag, phot_variable_best_class, non_single_star, in_qso_candidates, in_galaxy_candidates"
    fl_df = query_sources_from_table("All-source/AllSourceFlags", sids, columns=fl_cols, chunk_size=16, max_workers=min(12, max_workers))
    if len(fl_df) > 0:
        fl_df["source_id"] = fl_df["source_id"].astype("int64")
        parent_df = parent_df.merge(fl_df.drop_duplicates("source_id"), on="source_id", how="left")

    parent_df.to_csv(parent_csv, index=False)
    print(f"[{name}] Saved full parent WD catalog to {parent_csv} ({len(parent_df):,} rows, {time.time()-t0:.1f}s).", flush=True)
    return parent_df


def apply_wd_prefilter(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    f_med = pd.to_numeric(df["phot_g_flux_median"], errors="coerce")
    f_min = pd.to_numeric(df["phot_g_flux_min"], errors="coerce")
    f_max = pd.to_numeric(df["phot_g_flux_max"], errors="coerce")
    f_p05 = pd.to_numeric(df["phot_g_pc05"], errors="coerce")
    f_p95 = pd.to_numeric(df["phot_g_pc95"], errors="coerce")
    f_skew = pd.to_numeric(df["phot_g_flux_skewness"], errors="coerce")
    f_std = pd.to_numeric(df["phot_g_flux_standard_deviation"], errors="coerce")
    f_nout = pd.to_numeric(df["phot_g_n_outlier"], errors="coerce") if "phot_g_n_outlier" in df.columns else pd.Series(0, index=df.index)
    vs_max = pd.to_numeric(df["max_mag_g_fov"], errors="coerce") if "max_mag_g_fov" in df.columns else pd.Series(np.nan, index=df.index)
    vs_med = pd.to_numeric(df["median_mag_g_fov"], errors="coerce") if "median_mag_g_fov" in df.columns else pd.Series(np.nan, index=df.index)
    vs_min = pd.to_numeric(df["min_mag_g_fov"], errors="coerce") if "min_mag_g_fov" in df.columns else pd.Series(np.nan, index=df.index)

    valid = f_med > 0
    dip_pf = (
        (valid & ((f_min / f_med) <= 0.80))
        | (valid & ((f_p05 / f_med) <= 0.85))
        | (valid & (f_skew < -0.5) & ((f_std / f_med) > 0.05))
        | (valid & (f_nout >= 2) & (f_skew < -0.5))
        | ((vs_max - vs_med) >= 0.25)
    ).fillna(False)

    flip_pf = (
        (valid & ((f_max / f_med) >= 1.25))
        | (valid & ((f_p95 / f_med) >= 1.18))
        | (valid & (f_skew > 0.5) & ((f_std / f_med) > 0.05))
        | (valid & (f_nout >= 2) & (f_skew > 0.5))
        | ((vs_med - vs_min) >= 0.25)
    ).fillna(False)

    return dip_pf, flip_pf


def run_footprint(name: str, dec_min: float, dec_max: float, max_workers: int = 16) -> dict:
    t0 = time.time()
    arm_dir = REPO_ROOT / "data" / "arm1"
    parent_df = sweep_wd_parent_cdn(name, dec_min, dec_max, max_workers=max_workers)

    dip_pf, flip_pf = apply_wd_prefilter(parent_df)
    n_parent = len(parent_df)
    n_dip_pf = int(dip_pf.sum())
    n_flip_pf = int(flip_pf.sum())
    print(
        f"[{name}] Parent WDs={n_parent:,} | Dip prefilter={n_dip_pf:,} ({100*n_dip_pf/max(1,n_parent):.2f}%) | "
        f"Flip prefilter={n_flip_pf:,}",
        flush=True,
    )

    pf_df = parent_df[dip_pf].copy()
    pf_df["source_id"] = pf_df["source_id"].astype("int64")
    pf_sids = [int(x) for x in pf_df["source_id"].tolist()]

    ep_parquet = arm_dir / f"wd_epoch_phot_{name}.parquet"
    if ep_parquet.exists():
        print(f"[{name}] Loading cached EpochPhotometry from {ep_parquet}...", flush=True)
        ep_df = pd.read_parquet(ep_parquet)
    else:
        ep_cols = (
            "source_id, transit_id, g_obs_time, g_flux, g_flux_error, g_mag, "
            "bp_flux, bp_flux_error, bp_mag, rp_flux, rp_flux_error, rp_mag"
        )
        print(f"[{name}] Pulling EpochPhotometry for {len(pf_sids):,} prefiltered WDs via CDN77...", flush=True)
        ep_df = query_sources_from_table(
            "Photometry/EpochPhotometry", pf_sids, columns=ep_cols, chunk_size=16, max_workers=min(12, max_workers)
        )
        ep_df["source_id"] = ep_df["source_id"].astype("int64")
        ep_df.to_parquet(ep_parquet, index=False)
        print(f"[{name}] Saved {len(ep_df):,} epoch rows across {ep_df['source_id'].nunique():,} WDs.", flush=True)

    gap_mask = GaiaGapMask(pad_days=1.0)
    ep_df["source_id"] = ep_df["source_id"].astype("int64")
    ep_groups = {int(sid): grp for sid, grp in ep_df.groupby("source_id")}
    parent_map = {int(r["source_id"]): r for r in pf_df.to_dict("records")}

    raw_records = []
    det_clean_times: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sid in pf_sids:
        grp = ep_groups.get(sid)
        if grp is None or len(grp) == 0:
            continue
        res, clean_t, dip_mask = evaluate_lightcurve(
            sid, grp, gap_mask=gap_mask, arm="arm1_wd", sign=1, compute_ls=True
        )
        if res.detected:
            det_clean_times[sid] = (clean_t, dip_mask)
        rec = dict(parent_map[sid])
        rec.update(res.to_dict())
        raw_records.append(rec)

    raw_df = pd.DataFrame(raw_records)
    det_df = raw_df[raw_df["detected"]].copy() if len(raw_df) > 0 else pd.DataFrame()
    print(f"[{name}] Raw epoch-photometry detections (before env/spurious/Kuiper vetoes): {len(det_df)}", flush=True)

    vetted_rows = []
    if len(det_df) > 0:
        det_df["source_id"] = det_df["source_id"].astype("int64")
        det_sids = [int(x) for x in det_df["source_id"].tolist()]
        env_map = fetch_environment_neighbors(det_sids, max_workers=min(8, max_workers))
        sp_map = fetch_spurious_signal(det_sids, max_workers=min(8, max_workers))
        scan_targets = [
            (int(r["source_id"]), float(r["ra"]), float(r["dec"]), det_clean_times[int(r["source_id"])][0])
            for r in det_df.to_dict("records")
        ]
        print(f"[{name}] Batch-fetching CommandedScanLaw scan angles for {len(scan_targets)} detections...", flush=True)
        ang_map = fetch_scan_angles_batch(scan_targets)

        for row in det_df.to_dict("records"):
            sid = int(row["source_id"])
            clean_t, dip_mask = det_clean_times[sid]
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
                run_kuiper=True,
                kuiper_perms=2000,
                precomputed_angles=ang_map.get(sid),
            )
            rdict = dict(row)
            rdict.update(veto)
            raw_snr_ok = bool(pd.notna(row.get("parallax_snr_raw")) and float(row["parallax_snr_raw"]) > 5.0)
            rdict["parallax_snr_raw_gt5"] = raw_snr_ok
            qso_flag = bool(row.get("in_qso_candidates")) if pd.notna(row.get("in_qso_candidates")) else False
            gal_flag = bool(row.get("in_galaxy_candidates")) if pd.notna(row.get("in_galaxy_candidates")) else False
            rdict["dr4_var_class_flag"] = str(row.get("phot_variable_best_class") or "")
            rdict["extragalactic_flag"] = bool(qso_flag or gal_flag)
            rdict["survives_instrumental_vetoes"] = bool(not veto["any_instrumental_veto"] and not rdict["extragalactic_flag"])
            vetted_rows.append(rdict)

    vet_df = pd.DataFrame(vetted_rows)
    out_vet = REPO_ROOT / "verify" / f"arm1_wd_vetted_{name}.csv"
    vet_df.to_csv(out_vet, index=False)

    n_surv = int(vet_df["survives_instrumental_vetoes"].sum()) if len(vet_df) > 0 else 0
    summary = {
        "footprint": name,
        "dec_range": [dec_min, dec_max],
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "n_parent_wd": n_parent,
        "n_dip_prefilter": n_dip_pf,
        "n_flip_prefilter": n_flip_pf,
        "n_epoch_evaluated": len(raw_df),
        "n_raw_detected": len(det_df),
        "n_survived_instrumental": n_surv,
    }
    (REPO_ROOT / "verify" / f"arm1_wd_summary_{name}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[{name}] DONE: {n_surv} survivors after all instrumental vetoes (elapsed {summary['elapsed_seconds']}s).", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--footprint", choices=("south30", "mid_s", "mid_n", "north", "all"), default="south30")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    g2_path = REPO_ROOT / "verify" / "gate2_controls_receipt.json"
    if not g2_path.exists():
        raise RuntimeError("FAIL-CLOSED: Gate 2 receipt missing! Run scripts/01_gate2_controls.py first.")
    g2 = json.loads(g2_path.read_text(encoding="utf-8"))
    if not g2.get("gate2_pass"):
        raise RuntimeError(f"FAIL-CLOSED: Gate 2 did NOT pass! Failures: {g2.get('failures')}")

    slices = {
        "south30": (-90.0, -30.0),
        "mid_s": (-30.0, 0.0),
        "mid_n": (0.0, 30.0),
        "north": (30.0, 90.05),
    }
    if args.footprint == "all":
        for nm, (d0, d1) in slices.items():
            run_footprint(nm, d0, d1, max_workers=args.workers)
    else:
        d0, d1 = slices[args.footprint]
        run_footprint(args.footprint, d0, d1, max_workers=args.workers)


if __name__ == "__main__":
    main()
