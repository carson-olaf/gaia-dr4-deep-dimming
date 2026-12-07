from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.gaia_cdn import query_sources_from_table
from src.scan_law import fetch_scan_angles_for_source, kuiper_scan_angle_test


def fetch_environment_neighbors(source_ids: list[int], max_workers: int = 8) -> dict[int, dict[str, Any]]:
    """
    Query Source_environment/GaiaSourceEnvironment on CDN77 for neighbor veto.
    DR4 <75 mas bug scrub: require matched_to_parent == 0 AND 75.0 <= distance_to_parent_source < 2000.0 mas.
    Note: GaiaSourceEnvironment is sharded by source_id/parent_source_id in the same HEALPix region!
    """
    if not source_ids:
        return {}
    from src.gaia_cdn import TableManifest
    import duckdb
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    manifest = TableManifest("Source_environment/GaiaSourceEnvironment")
    sid_by_url_group: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for sid in sorted(set(int(x) for x in source_ids)):
        urls = tuple(manifest.urls_for_source_id(sid))
        sid_by_url_group[urls].append(sid)

    def _run_group(urls: tuple[str, ...], sids: list[int]) -> pd.DataFrame:
        url_sql = "[" + ", ".join(f"'{u}'" for u in urls) + "]"
        sid_sql = ", ".join(str(s) for s in sids)
        sql = f"""
            SELECT parent_source_id, source_id AS neighbor_source_id,
                   distance_to_parent_source, phot_g_mean_mag AS neighbor_g_mag,
                   matched_to_parent
            FROM read_parquet({url_sql})
            WHERE parent_source_id IN ({sid_sql})
              AND matched_to_parent = 0
              AND distance_to_parent_source >= 75.0
              AND distance_to_parent_source < 2000.0
        """
        con = duckdb.connect()
        try:
            try:
                con.execute("LOAD httpfs;")
            except Exception:
                con.execute("INSTALL httpfs; LOAD httpfs;")
            con.execute("SET http_retries = 5; SET threads = 2; SET enable_progress_bar = false;")
            return con.execute(sql).df()
        finally:
            con.close()

    frames = []
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(sid_by_url_group)))) as pool:
        futs = [pool.submit(_run_group, urls, sids) for urls, sids in sid_by_url_group.items()]
        for fut in as_completed(futs):
            df = fut.result()
            if len(df) > 0:
                frames.append(df)

    out: dict[int, dict[str, Any]] = {
        int(sid): {
            "n_neighbors_lt_2arcsec": 0,
            "closest_neighbor_mas": np.nan,
            "brightest_neighbor_g": np.nan,
        }
        for sid in source_ids
    }
    if not frames:
        return out
    all_df = pd.concat(frames, ignore_index=True)
    for pid, grp in all_df.groupby("parent_source_id"):
        pid_i = int(pid)
        out[pid_i] = {
            "n_neighbors_lt_2arcsec": int(len(grp)),
            "closest_neighbor_mas": round(float(grp["distance_to_parent_source"].min()), 1),
            "brightest_neighbor_g": round(float(grp["neighbor_g_mag"].min()), 3)
            if grp["neighbor_g_mag"].notna().any()
            else np.nan,
        }
    return out


def fetch_spurious_signal(source_ids: list[int], max_workers: int = 8) -> dict[int, dict[str, Any]]:
    if not source_ids:
        return {}
    cols = (
        "source_id, phot_g_scanangle_f2, phot_g_scanangle_sig24, phot_g_scanangle_sig2, "
        "phot_g_scanangle_sig4, phot_g_scanangle_red_chi2, phot_g_scanangle_ampl24, "
        "phot_g_corr_exf, phot_g_corr_ipd, astro_scanangle_f2"
    )
    df = query_sources_from_table(
        "SpuriousSignal", source_ids, columns=cols, chunk_size=16, max_workers=max_workers, verbose=False
    )
    if df.empty:
        return {}
    df["source_id"] = df["source_id"].astype("int64")
    return {int(rec["source_id"]): rec for rec in df.to_dict("records")}


def apply_instrumental_vetoes(
    source_id: int,
    target_g_mag: float,
    ra: float,
    dec: float,
    clean_times: np.ndarray,
    dip_mask: np.ndarray,
    env_info: dict[str, Any] | None,
    sp_info: dict[str, Any] | None,
    max_delta_g: float = 0.30,
    abbe_g: float = 1.0,
    run_kuiper: bool = True,
    kuiper_perms: int = 2000,
    precomputed_angles: np.ndarray | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []

    # 1. Environment neighbor (<2", >=75 mas bug scrub, neighbor G < target G + 3.0)
    env_veto = False
    n_nb = 0
    nb_mas = np.nan
    nb_g = np.nan
    if env_info:
        n_nb = int(env_info.get("n_neighbors_lt_2arcsec", 0))
        nb_mas = env_info.get("closest_neighbor_mas", np.nan)
        nb_g = env_info.get("brightest_neighbor_g", np.nan)
        if n_nb > 0 and np.isfinite(nb_g) and (nb_g < target_g_mag + 3.0):
            env_veto = True
            reasons.append(f"neighbor_lt2arcsec_G={nb_g:.2f}_sep={nb_mas:.0f}mas")

    # 2. SpuriousSignal scan-angle harmonic blend veto (sig24 > 5 AND harmonic explains >=30% of dip depth)
    sp_veto = False
    sp_f2 = np.nan
    sp_sig24 = np.nan
    sp_chi2 = np.nan
    sp_ampl24 = np.nan
    if sp_info:
        sp_f2 = float(sp_info["phot_g_scanangle_f2"]) if pd.notna(sp_info.get("phot_g_scanangle_f2")) else np.nan
        sp_sig24 = float(sp_info["phot_g_scanangle_sig24"]) if pd.notna(sp_info.get("phot_g_scanangle_sig24")) else np.nan
        sp_chi2 = float(sp_info["phot_g_scanangle_red_chi2"]) if pd.notna(sp_info.get("phot_g_scanangle_red_chi2")) else np.nan
        sp_ampl24 = float(sp_info["phot_g_scanangle_ampl24"]) if pd.notna(sp_info.get("phot_g_scanangle_ampl24")) else np.nan
        denom = max(0.30, float(max_delta_g) if np.isfinite(max_delta_g) else 0.30)
        if np.isfinite(sp_sig24) and np.isfinite(sp_ampl24) and sp_sig24 > 5.0 and (sp_ampl24 / denom) >= 0.30:
            sp_veto = True
            reasons.append(f"spurious_scanangle_sig24={sp_sig24:.2f}_ampl={sp_ampl24:.3f}")

    # 3. Kuiper scan-angle uniformity test (CommandedScanLaw)
    # Applied to veto temporally uncorrelated / recurring blends (abbe_g >= 0.35);
    # smooth multi-year eclipses (abbe_g < 0.35, e.g., Gaia17bpp) inherently span a subset of precessing scan angles.
    kuiper_veto = False
    kuiper_v = np.nan
    kuiper_p = np.nan
    if run_kuiper and len(clean_times) >= 6 and int(np.sum(dip_mask)) >= 2:
        angles = precomputed_angles if precomputed_angles is not None else fetch_scan_angles_for_source(ra, dec, clean_times)
        kres = kuiper_scan_angle_test(angles, dip_mask, n_perm=kuiper_perms)
        kuiper_v = kres["kuiper_v"]
        kuiper_p = kres["kuiper_p_2samp"]
        is_smooth_multiyear = np.isfinite(abbe_g) and (abbe_g < 0.35)
        if np.isfinite(kuiper_p) and kuiper_p <= 0.01 and not is_smooth_multiyear:
            kuiper_veto = True
            reasons.append(f"kuiper_scan_angle_p={kuiper_p:.4f}")

    return {
        "n_neighbors_lt_2arcsec": n_nb,
        "closest_neighbor_mas": nb_mas,
        "brightest_neighbor_g": nb_g,
        "env_veto": env_veto,
        "sp_phot_f2": round(sp_f2, 3) if np.isfinite(sp_f2) else np.nan,
        "sp_phot_sig24": round(sp_sig24, 3) if np.isfinite(sp_sig24) else np.nan,
        "sp_phot_chi2": round(sp_chi2, 3) if np.isfinite(sp_chi2) else np.nan,
        "sp_phot_ampl24": round(sp_ampl24, 4) if np.isfinite(sp_ampl24) else np.nan,
        "spurious_veto": sp_veto,
        "kuiper_v": kuiper_v,
        "kuiper_p_2samp": kuiper_p,
        "kuiper_veto": kuiper_veto,
        "any_instrumental_veto": bool(env_veto or sp_veto or kuiper_veto),
        "veto_reasons": ";".join(reasons),
    }
