from __future__ import annotations

import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests

from src.gaia_cdn import BASE_URL, MANIFEST_CACHE_DIR, REPO_ROOT

OBMT_INTERCEPT_DAYS = 1396.843600
OBMT_SLOPE_DAYS_PER_NS = 1.157407423543455e-14


def obmt_ns_to_gaia_jd(obmt_ns: np.ndarray | float) -> np.ndarray | float:
    return OBMT_INTERCEPT_DAYS + OBMT_SLOPE_DAYS_PER_NS * np.asarray(obmt_ns, dtype=np.float64)


class GaiaGapMask:
    def __init__(self, gap_csv: Path | None = None, pad_days: float = 1.0) -> None:
        self.pad_days = float(pad_days)
        path = gap_csv or (MANIFEST_CACHE_DIR / "gaia_gap.csv")
        df = pd.read_csv(path)
        sub = df[df["processing_module"].isin(["PHOTO", "ASTRO"])].copy()
        s_jd = obmt_ns_to_gaia_jd(sub["start_time"].to_numpy(dtype=np.float64))
        e_jd = obmt_ns_to_gaia_jd(sub["end_time"].to_numpy(dtype=np.float64))
        dur_hr = (e_jd - s_jd) * 24.0
        reason = sub["reason"].fillna("").astype(str)
        # Keep true photometric / spacecraft-wide disruptions (dur >= 1 hr in PHOTO or major spacecraft events),
        # excluding sub-hour single-CCD AGIS/AstroCalibration/Modelling/Obs blips.
        is_major_photo = (sub["processing_module"] == "PHOTO") & (dur_hr >= 1.0)
        is_spacecraft = reason.str.contains(
            "Decontamination|Refocus|safe mode|Moon eclipse|PDHU|Phased-Array|VPU|Station Keeping",
            case=False,
            regex=True,
        ) & (dur_hr >= 0.5)
        keep = is_major_photo | is_spacecraft
        starts = s_jd[keep] - self.pad_days
        ends = e_jd[keep] + self.pad_days
        order = np.argsort(starts)
        starts = starts[order]
        ends = ends[order]
        merged_s: list[float] = []
        merged_e: list[float] = []
        for s, e in zip(starts, ends):
            if not merged_s or s > merged_e[-1]:
                merged_s.append(float(s))
                merged_e.append(float(e))
            else:
                merged_e[-1] = max(merged_e[-1], float(e))
        self.starts = np.array(merged_s, dtype=np.float64)
        self.ends = np.array(merged_e, dtype=np.float64)
        self.total_masked_days = float(np.sum(self.ends - self.starts))

    def is_in_gap(self, gaia_jd: np.ndarray) -> np.ndarray:
        t = np.asarray(gaia_jd, dtype=np.float64)
        idx = np.searchsorted(self.starts, t, side="right") - 1
        in_gap = np.zeros(len(t), dtype=bool)
        valid = idx >= 0
        in_gap[valid] = t[valid] <= self.ends[idx[valid]]
        return in_gap


def _load_scanlaw_urls() -> list[str]:
    MANIFEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = MANIFEST_CACHE_DIR / "CommandedScanLaw_MD5SUM.txt"
    if cache.exists():
        text = cache.read_text(encoding="utf-8")
    else:
        r = requests.get(f"{BASE_URL}/Auxiliary/CommandedScanLaw/_MD5SUM.txt", timeout=30)
        r.raise_for_status()
        text = r.text
        cache.write_text(text, encoding="utf-8")
    urls = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].endswith(".parquet"):
            urls.append(f"{BASE_URL}/Auxiliary/CommandedScanLaw/{parts[1].lstrip('./')}")
    return sorted(urls)


def _angsep_deg(ra1: np.ndarray, dec1: np.ndarray, ra2: float, dec2: float) -> np.ndarray:
    r1 = np.deg2rad(ra1)
    d1 = np.deg2rad(dec1)
    r2 = math.radians(ra2)
    d2 = math.radians(dec2)
    cos_a = np.sin(d1) * math.sin(d2) + np.cos(d1) * math.cos(d2) * np.cos(r1 - r2)
    return np.rad2deg(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def fetch_scan_angles_for_source(
    ra: float, dec: float, obs_times: np.ndarray, tol_deg: float = 2.0
) -> np.ndarray:
    """Lookup exact Gaia scan position angles (deg, mod 180) from CommandedScanLaw for a star's transits.
    Pushes jd_time bounds + ra/dec filter for fast Parquet row-group pruning."""
    obs_times = np.asarray(obs_times, dtype=np.float64)
    if len(obs_times) == 0:
        return np.array([], dtype=np.float64)

    urls = _load_scanlaw_urls()
    # Build tight jd_time windows around unique transit epochs (merged within 0.2 d) for row-group pruning
    t_sorted = np.sort(obs_times)
    win_s = [float(t_sorted[0]) - 0.02]
    win_e = [float(t_sorted[0]) + 0.02]
    for t in t_sorted[1:]:
        if t - 0.02 <= win_e[-1] + 0.2:
            win_e[-1] = max(win_e[-1], float(t) + 0.02)
        else:
            win_s.append(float(t) - 0.02)
            win_e.append(float(t) + 0.02)
    t_cond = " OR ".join(f"(jd_time BETWEEN {s:.4f} AND {e:.4f})" for s, e in zip(win_s, win_e))

    url_list_sql = "[" + ", ".join(f"'{u}'" for u in urls) + "]"
    cos_dec = max(0.05, math.cos(math.radians(dec)))
    dra = min(180.0, tol_deg / cos_dec)
    dec_lo = max(-90.0, dec - tol_deg)
    dec_hi = min(90.0, dec + tol_deg)

    if ra - dra < 0.0:
        ra_cond_1 = f"(ra_fov1 >= {ra - dra + 360.0:.4f} OR ra_fov1 <= {ra + dra:.4f})"
        ra_cond_2 = f"(ra_fov2 >= {ra - dra + 360.0:.4f} OR ra_fov2 <= {ra + dra:.4f})"
    elif ra + dra > 360.0:
        ra_cond_1 = f"(ra_fov1 >= {ra - dra:.4f} OR ra_fov1 <= {ra + dra - 360.0:.4f})"
        ra_cond_2 = f"(ra_fov2 >= {ra - dra:.4f} OR ra_fov2 <= {ra + dra - 360.0:.4f})"
    else:
        ra_cond_1 = f"(ra_fov1 BETWEEN {ra - dra:.4f} AND {ra + dra:.4f})"
        ra_cond_2 = f"(ra_fov2 BETWEEN {ra - dra:.4f} AND {ra + dra:.4f})"

    sql = f"""
        SELECT jd_time, bjd_fov1, bjd_fov2,
               ra_fov1, dec_fov1, scan_angle_fov1,
               ra_fov2, dec_fov2, scan_angle_fov2
        FROM read_parquet({url_list_sql})
        WHERE ({t_cond})
          AND (
              (dec_fov1 BETWEEN {dec_lo:.4f} AND {dec_hi:.4f} AND {ra_cond_1})
              OR (dec_fov2 BETWEEN {dec_lo:.4f} AND {dec_hi:.4f} AND {ra_cond_2})
          )
    """
    con = duckdb.connect()
    try:
        try:
            con.execute("LOAD httpfs;")
        except Exception:
            con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute("SET threads = 4; SET enable_progress_bar = false;")
        df = con.execute(sql).df()
    finally:
        con.close()

    if df.empty:
        return np.full(len(obs_times), np.nan, dtype=np.float64)

    sep1 = _angsep_deg(df["ra_fov1"].to_numpy(float), df["dec_fov1"].to_numpy(float), ra, dec)
    sep2 = _angsep_deg(df["ra_fov2"].to_numpy(float), df["dec_fov2"].to_numpy(float), ra, dec)
    t_cand = []
    psi_cand = []
    m1 = sep1 <= tol_deg
    if np.any(m1):
        t_cand.append(df.loc[m1, "bjd_fov1"].to_numpy(float))
        psi_cand.append(df.loc[m1, "scan_angle_fov1"].to_numpy(float))
    m2 = sep2 <= tol_deg
    if np.any(m2):
        t_cand.append(df.loc[m2, "bjd_fov2"].to_numpy(float))
        psi_cand.append(df.loc[m2, "scan_angle_fov2"].to_numpy(float))

    if not t_cand:
        return np.full(len(obs_times), np.nan, dtype=np.float64)

    t_all = np.concatenate(t_cand)
    psi_all = np.mod(np.concatenate(psi_cand), 180.0)
    order = np.argsort(t_all)
    t_all = t_all[order]
    psi_all = psi_all[order]

    out = np.full(len(obs_times), np.nan, dtype=np.float64)
    idx = np.searchsorted(t_all, obs_times)
    for i, t in enumerate(obs_times):
        best_dt = 1e9
        best_psi = np.nan
        for j in (idx[i] - 1, idx[i]):
            if 0 <= j < len(t_all):
                dt = abs(t_all[j] - t)
                if dt < best_dt:
                    best_dt = dt
                    best_psi = psi_all[j]
        if best_dt <= 0.05:
            out[i] = best_psi
    return out


def fetch_scan_angles_batch(
    targets: list[tuple[int, float, float, np.ndarray]],
    tol_deg: float = 1.8,
) -> dict[int, np.ndarray]:
    """
    Batch-lookup exact Gaia scan position angles (mod 180 deg) for many stars in ONE single parallel pass
    over the 9 CommandedScanLaw shards (~10s total for 500 stars instead of 10s per star!).
    targets: list of (source_id, ra_deg, dec_deg, obs_times_array)
    """
    from concurrent.futures import ThreadPoolExecutor

    if not targets:
        return {}
    urls = _load_scanlaw_urls()
    # Precompute target unit vectors for ultra-fast vectorized dot-product matching per shard
    sids = [int(t[0]) for t in targets]
    ras = np.array([float(t[1]) for t in targets], dtype=np.float64)
    decs = np.array([float(t[2]) for t in targets], dtype=np.float64)
    times_list = [np.asarray(t[3], dtype=np.float64) for t in targets]
    tx = np.cos(np.deg2rad(decs)) * np.cos(np.deg2rad(ras))
    ty = np.cos(np.deg2rad(decs)) * np.sin(np.deg2rad(ras))
    tz = np.sin(np.deg2rad(decs))
    cos_tol = math.cos(math.radians(tol_deg))

    # Build per-target best (dt, psi) accumulators
    best_dt = [np.full(len(ts), 1e9, dtype=np.float64) for ts in times_list]
    best_psi = [np.full(len(ts), np.nan, dtype=np.float64) for ts in times_list]

    def _read_shard(url: str) -> pd.DataFrame:
        con = duckdb.connect()
        try:
            try:
                con.execute("LOAD httpfs;")
            except Exception:
                con.execute("INSTALL httpfs; LOAD httpfs;")
            con.execute("SET threads = 2; SET enable_progress_bar = false;")
            # Subsample every 6th row (~60s spacing = 1 deg scan step, << 1.8 deg tol, 6x faster!)
            sql = f"""
                SELECT bjd_fov1, ra_fov1, dec_fov1, scan_angle_fov1,
                       bjd_fov2, ra_fov2, dec_fov2, scan_angle_fov2
                FROM (
                    SELECT *, row_number() OVER () AS rn
                    FROM read_parquet('{url}')
                )
                WHERE (rn % 6) = 0
            """
            return con.execute(sql).df()
        finally:
            con.close()

    with ThreadPoolExecutor(max_workers=min(9, len(urls))) as pool:
        dfs = list(pool.map(_read_shard, urls))

    df = pd.concat([d for d in dfs if len(d) > 0], ignore_index=True)
    if df.empty:
        return {sid: arr for sid, arr in zip(sids, best_psi)}

    # Combine FoV1 and FoV2 into one array sorted by time
    t_all = np.concatenate([df["bjd_fov1"].to_numpy(np.float64), df["bjd_fov2"].to_numpy(np.float64)])
    ra_all = np.concatenate([df["ra_fov1"].to_numpy(np.float32), df["ra_fov2"].to_numpy(np.float32)])
    dec_all = np.concatenate([df["dec_fov1"].to_numpy(np.float32), df["dec_fov2"].to_numpy(np.float32)])
    psi_all = np.mod(
        np.concatenate([df["scan_angle_fov1"].to_numpy(np.float32), df["scan_angle_fov2"].to_numpy(np.float32)]),
        180.0,
    )
    order = np.argsort(t_all)
    t_all = t_all[order]
    ra_r = np.deg2rad(ra_all[order])
    dec_r = np.deg2rad(dec_all[order])
    psi_all = psi_all[order]
    vx = np.cos(dec_r) * np.cos(ra_r)
    vy = np.cos(dec_r) * np.sin(ra_r)
    vz = np.sin(dec_r)

    # For each target's exact obs_times, binary-search ±0.03 d window (~50 rows!) and pick closest sky match!
    for idx_t, ts in enumerate(times_list):
        if len(ts) == 0:
            continue
        x0, y0, z0 = tx[idx_t], ty[idx_t], tz[idx_t]
        lo_idx = np.searchsorted(t_all, ts - 0.03, side="left")
        hi_idx = np.searchsorted(t_all, ts + 0.03, side="right")
        for j in range(len(ts)):
            a, b = int(lo_idx[j]), int(hi_idx[j])
            if b <= a:
                continue
            dots = vx[a:b] * x0 + vy[a:b] * y0 + vz[a:b] * z0
            k_best = int(np.argmax(dots))
            if dots[k_best] >= cos_tol:
                dt = abs(float(t_all[a + k_best] - ts[j]))
                if dt < best_dt[idx_t][j]:
                    best_dt[idx_t][j] = dt
                    best_psi[idx_t][j] = float(psi_all[a + k_best])

    return {sid: arr for sid, arr in zip(sids, best_psi)}


def kuiper_two_sample_stat(a_deg: np.ndarray, b_deg: np.ndarray, period: float = 180.0) -> float:
    a = np.sort(np.mod(a_deg, period)) / period
    b = np.sort(np.mod(b_deg, period)) / period
    vals = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, vals, side="right") / len(a)
    cdf_b = np.searchsorted(b, vals, side="right") / len(b)
    diff = cdf_a - cdf_b
    return float(np.max(diff) - np.min(diff))


def kuiper_scan_angle_test(
    all_angles_deg: np.ndarray,
    dip_mask: np.ndarray,
    n_perm: int = 2000,
    seed: int = 20261203,
) -> dict[str, float]:
    """Two-sample permutation Kuiper test (mod 180 deg) of dip scan angles vs non-dip scan angles."""
    valid = np.isfinite(all_angles_deg)
    ang = np.mod(all_angles_deg[valid], 180.0)
    dmask = np.asarray(dip_mask, dtype=bool)[valid]
    n_dip = int(np.sum(dmask))
    n_non = int(np.sum(~dmask))
    if n_dip < 2 or n_non < 2:
        return {"kuiper_v": np.nan, "kuiper_p_2samp": 1.0, "n_dip_angles": n_dip, "n_total_angles": len(ang)}

    v_obs = kuiper_two_sample_stat(ang[dmask], ang[~dmask], period=180.0)
    rng = np.random.default_rng(seed)
    n_tot = len(ang)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n_tot)
        v_p = kuiper_two_sample_stat(ang[perm[:n_dip]], ang[perm[n_dip:]], period=180.0)
        if v_p >= v_obs - 1e-12:
            ge_count += 1
    p_val = (ge_count + 1.0) / (n_perm + 1.0)
    return {
        "kuiper_v": round(v_obs, 4),
        "kuiper_p_2samp": round(float(p_val), 4),
        "n_dip_angles": n_dip,
        "n_total_angles": n_tot,
    }
