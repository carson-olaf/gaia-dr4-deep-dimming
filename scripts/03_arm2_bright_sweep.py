from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.dip_detector import evaluate_lightcurve
from src.gaia_cdn import (
    REPO_ROOT,
    TableManifest,
    get_duckdb_conn,
    query_sources_from_table,
    region_overlaps_ra_range,
)
from src.scan_law import GaiaGapMask, fetch_scan_angles_batch
from src.vetting import apply_instrumental_vetoes, fetch_environment_neighbors, fetch_spurious_signal

REGION_RE = re.compile(r"region=([0-9A-B]+)/")


def _scan_varisummary_bright_shard(url: str, retries: int = 3) -> pd.DataFrame:
    sql = f"""
        SELECT
            source_id, num_selected_g_fov, min_mag_g_fov, max_mag_g_fov,
            median_mag_g_fov, range_mag_g_fov, trimmed_range_mag_g_fov,
            skewness_mag_g_fov, abbe_mag_g_fov, stetson_mag_g_fov,
            pearson_mag_g_bp, pearson_mag_g_rp,
            in_vari_eclipsing_binary, in_vari_rotation_modulation
        FROM read_parquet('{url}')
        WHERE min_mag_g_fov < 16.0
          AND median_mag_g_fov < 16.1
          AND range_mag_g_fov >= 0.20
          AND (max_mag_g_fov - median_mag_g_fov) >= 0.176
          AND (max_mag_bp - median_mag_bp) >= 0.10
          AND (max_mag_rp - median_mag_rp) >= 0.10
          AND pearson_mag_g_bp > 0.35
          AND pearson_mag_g_rp > 0.35
          AND (
              (skewness_mag_g_fov > 1.00 AND trimmed_range_mag_g_fov >= 0.12)
              OR (abbe_mag_g_fov < 0.50 AND (max_mag_g_fov - median_mag_g_fov) >= 0.35 AND skewness_mag_g_fov > 0.25)
          )
          AND (in_vari_long_period_variable = FALSE OR in_vari_long_period_variable IS NULL)
          AND (in_vari_yso = FALSE OR in_vari_yso IS NULL)
          AND (in_vari_rrlyrae = FALSE OR in_vari_rrlyrae IS NULL)
          AND (in_vari_cepheid = FALSE OR in_vari_cepheid IS NULL)
          AND (in_vari_agn = FALSE OR in_vari_agn IS NULL)
          AND (in_vari_flaring_star = FALSE OR in_vari_flaring_star IS NULL)
          AND (in_vari_microlensing = FALSE OR in_vari_microlensing IS NULL)
          AND (in_vari_rotation_modulation = FALSE OR in_vari_rotation_modulation IS NULL)
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            con = get_duckdb_conn(threads=1)
            return con.execute(sql).df()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed VariSummary shard {url}: {last_exc}")


def sweep_arm2_prefilter_cdn(max_workers: int = 16) -> pd.DataFrame:
    arm_dir = REPO_ROOT / "data" / "arm2"
    arm_dir.mkdir(parents=True, exist_ok=True)
    pf_csv = arm_dir / "arm2_bright_prefilter.csv"
    if pf_csv.exists():
        df = pd.read_csv(pf_csv)
        df["source_id"] = df["source_id"].astype("int64")
        print(f"[Arm 2] Loaded cached prefilter ({len(df):,} rows) from {pf_csv}.", flush=True)
        return df

    t0 = time.time()
    manifest = TableManifest("Variability/VariSummary")
    target_urls = []
    for u in manifest.all_urls:
        m = REGION_RE.search(u)
        if not m:
            continue
        if region_overlaps_ra_range(m.group(1), 15.0, 165.0):
            target_urls.append(u)

    print(f"[Arm 2] Sweeping {len(target_urls)}/{len(manifest.all_urls)} VariSummary CDN77 shards for G<16, RA 1h-11h...", flush=True)
    frames = []
    failed = 0
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_scan_varisummary_bright_shard, u): u for u in target_urls}
        for fut in as_completed(futs):
            done += 1
            try:
                df = fut.result()
                if len(df) > 0:
                    frames.append(df)
            except Exception as exc:
                failed += 1
                print(f"  WARN VariSummary shard failed ({failed}): {exc}", flush=True)
            if done % 100 == 0 or done == len(target_urls):
                n_now = sum(len(f) for f in frames)
                print(f"  [Arm 2] {done}/{len(target_urls)} shards | raw hits={n_now:,} | failed={failed} | {time.time()-t0:.1f}s", flush=True)

    if failed > 0:
        raise RuntimeError(f"FAIL-CLOSED: {failed} VariSummary shards failed in Arm 2!")

    vs_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    vs_df["source_id"] = vs_df["source_id"].astype("int64")
    vs_df = vs_df.drop_duplicates("source_id").reset_index(drop=True)
    # Exclude known periodic eclipsing binaries and rank top 4,000 deepest asymmetric/coherent dippers BEFORE GaiaSource join!
    vs_df = vs_df[vs_df["in_vari_eclipsing_binary"] != True].copy()
    vs_df["_dip_score"] = (
        (vs_df["max_mag_g_fov"] - vs_df["median_mag_g_fov"]).fillna(0)
        + np.clip(vs_df["skewness_mag_g_fov"].fillna(0), 0, 5) * 0.20
        + np.clip(1.0 - vs_df["abbe_mag_g_fov"].fillna(1.0), 0, 1.0) * 0.60
    )
    vs_df = vs_df.sort_values("_dip_score", ascending=False).head(4000).reset_index(drop=True)
    sids = [int(x) for x in vs_df["source_id"].tolist()]
    print(f"[Arm 2] Ranked top {len(sids):,} non-EB asymmetric/coherent bright dippers. Joining GaiaSource + AllSourceFlags via CDN77...", flush=True)

    gs_cols = (
        "source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias, "
        "phot_g_mean_mag, bp_rp, ruwe, ipd_gof_harmonic_amplitude, blended, unreliable_astrometry"
    )
    gs_df = query_sources_from_table("GaiaSource", sids, columns=gs_cols, chunk_size=16, max_workers=min(12, max_workers))
    gs_df["source_id"] = gs_df["source_id"].astype("int64")
    df = vs_df.merge(gs_df.drop_duplicates("source_id"), on="source_id", how="inner")

    # Apply exact RA 15..165, G < 16.0, ZP-corrected parallax S/N > 5, non-WD locus
    plx = pd.to_numeric(df["parallax"], errors="coerce")
    perr = pd.to_numeric(df["parallax_error"], errors="coerce")
    bias = pd.to_numeric(df["tentative_parallax_bias"], errors="coerce").fillna(0.0)
    gmag = pd.to_numeric(df["phot_g_mean_mag"], errors="coerce")
    bprp = pd.to_numeric(df["bp_rp"], errors="coerce")
    plx_c = plx - bias
    df["parallax_corr"] = plx_c
    df["parallax_snr_corr"] = plx_c / perr
    df["parallax_snr_raw"] = plx / perr
    df["m_g_corr"] = np.where(plx_c > 0, gmag + 5.0 * np.log10(np.clip(plx_c, 1e-6, None) / 100.0), np.nan)
    is_wd = (df["m_g_corr"] > 8.5) & (df["m_g_corr"] > (5.0 + 3.8 * bprp))
    keep = (
        (df["ra"] >= 15.0)
        & (df["ra"] <= 165.0)
        & (gmag < 16.0)
        & (df["unreliable_astrometry"] == False)
        & (plx_c > 0)
        & (df["parallax_snr_corr"] > 5.0)
        & (~is_wd)
    )
    df = df[keep].copy().reset_index(drop=True)
    kept_sids = [int(x) for x in df["source_id"].tolist()]

    # Join AllSourceFlags and VariEclipsingBinary (exclude P < 1000 d)
    fl_df = query_sources_from_table(
        "All-source/AllSourceFlags",
        kept_sids,
        columns="source_id, phot_variable_flag, phot_variable_best_class, non_single_star",
        chunk_size=16,
        max_workers=min(12, max_workers),
        verbose=False,
    )
    if len(fl_df) > 0:
        fl_df["source_id"] = fl_df["source_id"].astype("int64")
        df = df.merge(fl_df.drop_duplicates("source_id"), on="source_id", how="left")

    eb_sids = [int(x) for x in df.loc[df["in_vari_eclipsing_binary"] == True, "source_id"].tolist()]
    if eb_sids:
        eb_df = query_sources_from_table(
            "Variability/VariEclipsingBinary",
            eb_sids,
            columns="source_id, frequency",
            chunk_size=16,
            max_workers=min(8, max_workers),
            verbose=False,
        )
        if len(eb_df) > 0:
            eb_df["source_id"] = eb_df["source_id"].astype("int64")
            eb_df = eb_df.rename(columns={"frequency": "eb_frequency"})
            df = df.merge(eb_df.drop_duplicates("source_id"), on="source_id", how="left")
    if "eb_frequency" not in df.columns:
        df["eb_frequency"] = np.nan

    # Exclude periodic EBs with P < 1000 d (eb_frequency >= 0.001)
    df = df[df["eb_frequency"].isna() | (df["eb_frequency"] < 0.001)].copy().reset_index(drop=True)
    df.to_csv(pf_csv, index=False)
    print(f"[Arm 2] Saved prefiltered bright dippers ({len(df):,} rows, {time.time()-t0:.1f}s) to {pf_csv}.", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    g2_path = REPO_ROOT / "verify" / "gate2_controls_receipt.json"
    if not g2_path.exists():
        raise RuntimeError("FAIL-CLOSED: Gate 2 receipt missing! Run scripts/01_gate2_controls.py first.")
    g2 = json.loads(g2_path.read_text(encoding="utf-8"))
    if not g2.get("gate2_pass"):
        raise RuntimeError(f"FAIL-CLOSED: Gate 2 did NOT pass! Failures: {g2.get('failures')}")

    t0 = time.time()
    arm_dir = REPO_ROOT / "data" / "arm2"
    pf_df = sweep_arm2_prefilter_cdn(max_workers=args.workers)

    def is_excluded_vclass(v: object) -> bool:
        s = str(v or "").upper()
        return any(tok in s for tok in ("ECL", "CV", "LPV", "YSO", "RR", "CEP", "DSCT", "S", "AGN", "RCB", "BE"))

    vclass_excl = pf_df["phot_variable_best_class"].apply(is_excluded_vclass) if "phot_variable_best_class" in pf_df.columns else pd.Series(False, index=pf_df.index)
    print(f"[Arm 2] Prefilter total={len(pf_df):,} | Clean non-EB/LPV/YSO/CV vclass={(~vclass_excl).sum():,}", flush=True)

    eval_df = pf_df[~vclass_excl].copy()
    if len(eval_df) > 4000:
        eval_df["_dip_score"] = (
            (eval_df["max_mag_g_fov"] - eval_df["median_mag_g_fov"]).fillna(0)
            + np.clip(eval_df["skewness_mag_g_fov"].fillna(0), 0, 5) * 0.15
            + np.clip(1.0 - eval_df["abbe_mag_g_fov"].fillna(1.0), 0, 1.0) * 0.5
        )
        eval_df = eval_df.sort_values("_dip_score", ascending=False).head(4000)
        print(f"[Arm 2] Ranked top {len(eval_df):,} highest-score asymmetric/coherent bright dippers for EpochPhotometry.", flush=True)

    eval_df["source_id"] = eval_df["source_id"].astype("int64")
    sids = [int(x) for x in eval_df["source_id"].tolist()]
    ep_parquet = arm_dir / "arm2_epoch_phot.parquet"
    if ep_parquet.exists():
        ep_df = pd.read_parquet(ep_parquet)
    else:
        ep_cols = (
            "source_id, transit_id, g_obs_time, g_flux, g_flux_error, g_mag, "
            "bp_flux, bp_flux_error, bp_mag, rp_flux, rp_flux_error, rp_mag"
        )
        print(f"[Arm 2] Pulling EpochPhotometry for {len(sids):,} bright stars via CDN77...", flush=True)
        ep_df = query_sources_from_table(
            "Photometry/EpochPhotometry", sids, columns=ep_cols, chunk_size=16, max_workers=min(12, args.workers)
        )
        ep_df["source_id"] = ep_df["source_id"].astype("int64")
        ep_df.to_parquet(ep_parquet, index=False)

    gap_mask = GaiaGapMask(pad_days=1.0)
    ep_df["source_id"] = ep_df["source_id"].astype("int64")
    ep_groups = {int(sid): grp for sid, grp in ep_df.groupby("source_id")}
    meta_map = {int(r["source_id"]): r for r in eval_df.to_dict("records")}

    raw_rows = []
    det_clean_times: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sid in sids:
        grp = ep_groups.get(sid)
        if grp is None or len(grp) == 0:
            continue
        res, clean_t, dip_mask = evaluate_lightcurve(
            sid, grp, gap_mask=gap_mask, arm="arm2_bright", sign=1, compute_ls=True
        )
        if res.detected:
            det_clean_times[sid] = (clean_t, dip_mask)
        rec = dict(meta_map[sid])
        rec.update(res.to_dict())
        raw_rows.append(rec)

    raw_df = pd.DataFrame(raw_rows)
    det_df = raw_df[raw_df["detected"]].copy() if len(raw_df) > 0 else pd.DataFrame()
    print(f"[Arm 2] Raw detections (after LS periodic EB veto, before env/spurious/Kuiper): {len(det_df)}", flush=True)

    vetted_rows = []
    if len(det_df) > 0:
        det_df["source_id"] = det_df["source_id"].astype("int64")
        det_sids = [int(x) for x in det_df["source_id"].tolist()]
        env_map = fetch_environment_neighbors(det_sids, max_workers=min(8, args.workers))
        sp_map = fetch_spurious_signal(det_sids, max_workers=min(8, args.workers))
        ap_df = query_sources_from_table(
            "Astrophysical_parameters/ApClass",
            det_sids,
            columns="source_id, classlabel_uca, classprob_dsc_combmod_star",
            max_workers=min(8, args.workers),
            verbose=False,
        )
        ap_map = {}
        if len(ap_df) > 0:
            ap_df["source_id"] = ap_df["source_id"].astype("int64")
            ap_map = {int(r["source_id"]): r for r in ap_df.to_dict("records")}

        det_df = det_df.sort_values(["max_delta_g_med", "n_dip_scans_a"], ascending=[False, False])
        scan_targets = [
            (int(r["source_id"]), float(r["ra"]), float(r["dec"]), det_clean_times[int(r["source_id"])][0])
            for r in det_df.to_dict("records")
        ]
        print(f"[Arm 2] Batch-fetching CommandedScanLaw scan angles for ALL {len(scan_targets)} detections...", flush=True)
        ang_map = fetch_scan_angles_batch(scan_targets)
        for rank_i, row in enumerate(det_df.to_dict("records")):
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
            ap = ap_map.get(sid, {})
            uca = str(ap.get("classlabel_uca") or "")
            rcrb_or_carbon = any(k in uca.upper() for k in ("CARBON", "RCB", "CSTAR"))
            rdict = dict(row)
            rdict.update(veto)
            rdict["uca_class"] = uca
            rdict["rcrb_carbon_veto"] = rcrb_or_carbon
            rdict["survives_all_gates"] = bool(not veto["any_instrumental_veto"] and not rcrb_or_carbon)
            vetted_rows.append(rdict)

    vet_df = pd.DataFrame(vetted_rows)
    vet_df.to_csv(REPO_ROOT / "verify" / "arm2_bright_vetted.csv", index=False)
    n_surv = int(vet_df["survives_all_gates"].sum()) if len(vet_df) > 0 else 0
    summary = {
        "arm": "arm2_bright_disk_dippers",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "n_prefilter_total": len(pf_df),
        "n_evaluated": len(raw_df),
        "n_raw_detected": len(det_df),
        "n_survived_all_gates": n_surv,
    }
    (REPO_ROOT / "verify" / "arm2_bright_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Arm 2] DONE: {n_surv} survivors after all gates (elapsed {summary['elapsed_seconds']}s).", flush=True)


if __name__ == "__main__":
    main()
