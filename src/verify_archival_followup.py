from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.time import Time
from astropy.utils.exceptions import AstropyWarning
from astropy.wcs import WCS

warnings.filterwarnings("ignore", category=AstropyWarning)

from src.gaia_cdn import REPO_ROOT, query_esa_tap_single, query_sources_from_table

FOLLOWUP_DATA_DIR = REPO_ROOT / "data" / "archival_followup"
RAW_CCD_DIR = FOLLOWUP_DATA_DIR / "raw_ccds"
CUTOUT_DIR = FOLLOWUP_DATA_DIR / "cutouts"
SUMMARY_PATH = REPO_ROOT / "verify" / "archival_followup_summary.json"

ASTROARCHIVE_VOHDU = "https://astroarchive.noirlab.edu/api/sia/vohdu"
DATALAB_NSC_SIA = "https://datalab.noirlab.edu/sia/nsc_dr2"
SKYMAPPER_TAP = "https://api.skymapper.nci.org.au/public/tap/sync"
SPARCL_FIND = "https://astrosparcl.datalab.noirlab.edu/api/find/"
IRSA_GATOR = "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query"
PS1_DETECTION = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection.csv"
PTF_IBE = "https://irsa.ipac.caltech.edu/ibe/search/ptf/images/level1"

SHORT_NAMES = {
    5266565932888683904: "J0646-7107",
    5411745104625657344: "J0954-4540",
    1211746751082986880: "J1513+1840",
    2212797391765189760: "J2239+6655",
}

DECAM_TARGET_BANDS = {
    5266565932888683904: ("g", "r", "i"),
    5411745104625657344: ("g", "r", "i"),
    1211746751082986880: ("g", "r"),
}

BAND_RE = re.compile(r"_oo[idw]_([ugrizY]|N395)_")
VERSION_PRIORITY = {"v1": 0, "v2": 1, "ls9": 2, "decaps2": 3, "vx": 4}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gaia_epoch_photometry(source_ids: list[int]) -> pd.DataFrame:
    cache_path = FOLLOWUP_DATA_DIR / "gaia_silver4_ep.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        if set(source_ids).issubset(set(int(x) for x in df["source_id"].unique())):
            return df
    df = query_sources_from_table("Photometry/EpochPhotometry", source_ids, max_workers=4, verbose=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def gaia_dip_summary(ep_df: pd.DataFrame, source_id: int) -> dict[str, Any]:
    sub = ep_df[ep_df["source_id"] == source_id].sort_values("g_obs_time").copy()
    mjd = sub["g_obs_time"].to_numpy(dtype=np.float64) + 55197.0
    g_mag = sub["g_mag"].to_numpy(dtype=np.float64)
    q25 = float(np.nanpercentile(g_mag, 25))
    dg = g_mag - q25
    dip_mask = np.isfinite(dg) & (dg >= 0.30)
    dip_mjds = mjd[dip_mask]
    dip_dgs = dg[dip_mask]
    deepest_idx = int(np.nanargmax(dg))
    return {
        "n_transits": int(len(sub)),
        "g_q25": round(q25, 4),
        "dip_mjd_min": round(float(np.min(dip_mjds)), 5) if len(dip_mjds) else None,
        "dip_mjd_max": round(float(np.max(dip_mjds)), 5) if len(dip_mjds) else None,
        "deepest_mjd": round(float(mjd[deepest_idx]), 5),
        "deepest_delta_g": round(float(dg[deepest_idx]), 4),
        "dip_mjds": [round(float(x), 5) for x in dip_mjds],
        "dip_dgs": [round(float(x), 4) for x in dip_dgs],
    }


def propagate_position(
    ra_deg: float, dec_deg: float, pmra_mas_yr: float, pmdec_mas_yr: float, mjd_obs: float, ref_epoch_yr: float = 2017.5
) -> tuple[float, float]:
    obs_yr = float(Time(mjd_obs, format="mjd").jyear)
    dt_yr = obs_yr - ref_epoch_yr
    cos_dec = max(0.05, math.cos(math.radians(dec_deg)))
    ra_new = ra_deg + (pmra_mas_yr * dt_yr) / (3600000.0 * cos_dec)
    dec_new = dec_deg + (pmdec_mas_yr * dt_yr) / 3600000.0
    return ra_new, dec_new


def parse_votable_rows(xml_text: str) -> list[dict[str, str]]:
    root = ET.fromstring(xml_text)
    fields = [el.attrib.get("name", "") for el in root.iter() if el.tag.endswith("FIELD")]
    rows: list[dict[str, str]] = []
    for tr in root.iter():
        if tr.tag.endswith("TR"):
            vals = [(td.text or "").strip() for td in tr if td.tag.endswith("TD")]
            if len(vals) == len(fields):
                rows.append(dict(zip(fields, vals)))
    return rows


def extract_band_and_key(filename: str) -> tuple[str | None, str, int]:
    bn = os.path.basename(filename)
    m = BAND_RE.search(bn)
    band = m.group(1) if m else None
    prefix_match = re.match(r"^(c4d_\d{6}_\d{6})_oo[idw]_([A-Za-z0-9]+)_([A-Za-z0-9]+)\.fits\.fz$", bn)
    if prefix_match:
        obs_key = f"{prefix_match.group(1)}_{prefix_match.group(2)}"
        ver = prefix_match.group(3)
        prio = VERSION_PRIORITY.get(ver, 10)
    else:
        obs_key = bn
        prio = 10
    return band, obs_key, prio


def discover_decam_frames(
    source_id: int, ra: float, dec: float, bands: tuple[str, ...]
) -> list[dict[str, Any]]:
    resp = requests.get(ASTROARCHIVE_VOHDU, params={"POS": f"{ra:.6f},{dec:.6f}", "SIZE": "0.002"}, timeout=40)
    resp.raise_for_status()
    vohdu_rows = parse_votable_rows(resp.text)

    dq_by_key: dict[str, tuple[int, str, str]] = {}
    sci_by_key: dict[str, tuple[int, dict[str, Any]]] = {}

    for row in vohdu_rows:
        afn = row.get("archive_filename", "")
        bn = os.path.basename(afn)
        url = row.get("url", "")
        band, obs_key, prio = extract_band_and_key(bn)
        if band not in bands or not url:
            continue
        if "_ood_" in bn:
            prev = dq_by_key.get(obs_key)
            if prev is None or prio < prev[0]:
                dq_by_key[obs_key] = (prio, bn, url)
        elif "_ooi_" in bn:
            prev = sci_by_key.get(obs_key)
            if prev is None or prio < prev[0]:
                sci_by_key[obs_key] = (
                    prio,
                    {
                        "source": "astroarchive_vohdu",
                        "obs_key": obs_key,
                        "band": band,
                        "filename": bn,
                        "date_obs_hint": row.get("file_dateobs", ""),
                        "science_url": url,
                    },
                )

    if source_id == 5411745104625657344:
        sia_resp = requests.get(DATALAB_NSC_SIA, params={"POS": f"{ra:.6f},{dec:.6f}", "SIZE": "0.05"}, timeout=40)
        if sia_resp.status_code == 200 and "<TR>" in sia_resp.text:
            sia_rows = parse_votable_rows(sia_resp.text)
            for row in sia_rows:
                acc = row.get("access_url", "")
                m_ref = re.search(r"siaRef=([^&]+)", acc)
                if not m_ref:
                    continue
                bn = m_ref.group(1)
                band, obs_key, prio = extract_band_and_key(bn)
                if band not in bands:
                    continue
                wide_url = re.sub(r"SIZE=[^&]+", "SIZE=0.075,0.075", acc)
                if row.get("prodtype") == "dqmask":
                    if obs_key not in dq_by_key:
                        dq_by_key[obs_key] = (prio + 20, bn, wide_url)
                elif row.get("prodtype") == "image":
                    if obs_key not in sci_by_key:
                        sci_by_key[obs_key] = (
                            prio + 20,
                            {
                                "source": "datalab_nsc_cutout",
                                "obs_key": obs_key,
                                "band": band,
                                "filename": bn,
                                "date_obs_hint": row.get("date_obs", ""),
                                "science_url": wide_url,
                            },
                        )

    frames: list[dict[str, Any]] = []
    for obs_key, (_, info) in sorted(sci_by_key.items()):
        dq_entry = dq_by_key.get(obs_key)
        info["dq_filename"] = dq_entry[1] if dq_entry else None
        info["dq_url"] = dq_entry[2] if dq_entry else None
        frames.append(info)
    frames.sort(key=lambda x: x["obs_key"])
    return frames


def fetch_comparison_stars(source_id: int, ra: float, dec: float, radius_deg: float = 0.085) -> pd.DataFrame:
    cache_csv = FOLLOWUP_DATA_DIR / f"gaia_comp_{source_id}.csv"
    if cache_csv.exists():
        return pd.read_csv(cache_csv)
    adql = (
        "SELECT TOP 250 source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.4f})) "
        "AND phot_g_mean_mag BETWEEN 14.8 AND 19.2 "
        "AND ruwe < 1.25"
    )
    df = query_esa_tap_single(adql, timeout=45)
    df["source_id"] = df["source_id"].astype("int64")
    df = df[df["source_id"] != source_id].copy()
    coords_ra = df["ra"].to_numpy(dtype=np.float64)
    coords_dec = df["dec"].to_numpy(dtype=np.float64)
    cos_d = math.cos(math.radians(dec))
    keep = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        dra = (coords_ra - coords_ra[i]) * cos_d * 3600.0
        ddec = (coords_dec - coords_dec[i]) * 3600.0
        dist = np.hypot(dra, ddec)
        dist[i] = 999.0
        if np.min(dist) < 6.0:
            keep[i] = False
    df = df[keep].reset_index(drop=True)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return df


def download_cached(url: str, dest: Path, timeout: int = 60) -> Path:
    if dest.exists() and dest.stat().st_size > 2880:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for _ in range(3):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            if len(resp.content) < 2880:
                raise RuntimeError(f"Unexpectedly small FITS payload ({len(resp.content)} bytes) from {url}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Failed downloading {url}: {last_exc}")


def open_image_hdu(fits_path: Path) -> tuple[np.ndarray, fits.Header, fits.Header]:
    with fits.open(fits_path) as hdul:
        primary_hdr = hdul[0].header.copy()
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, dtype=np.float64), hdu.header.copy(), primary_hdr
    raise ValueError(f"No 2D image HDU found in {fits_path}")


def pixel_scale_arcsec(wcs: WCS) -> float:
    cd = wcs.pixel_scale_matrix
    scales = np.sqrt(np.sum(cd ** 2, axis=0)) * 3600.0
    return float(np.mean(scales))


def sigma_clipped_stats(values: np.ndarray, sigma: float = 3.0, iters: int = 3) -> tuple[float, float]:
    vals = values[np.isfinite(values)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    for _ in range(iters):
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        std = 1.4826 * mad
        if std <= 0.0:
            break
        mask = np.abs(vals - med) <= sigma * std
        if np.sum(mask) < 5 or np.sum(mask) == len(vals):
            break
        vals = vals[mask]
    med = float(np.median(vals))
    std = float(1.4826 * np.median(np.abs(vals - med)))
    return med, std


def measure_aperture(
    img: np.ndarray,
    dq: np.ndarray | None,
    x0: float,
    y0: float,
    pix_scale: float,
    gain: float,
    saturate: float,
    ap_radii_arcsec: tuple[float, ...] = (1.5, 2.0, 2.5),
    sky_in_arcsec: float = 5.0,
    sky_out_arcsec: float = 8.5,
    recenter: bool = True,
) -> dict[str, Any]:
    ny, nx = img.shape
    edge_dist = float(min(x0, y0, nx - 1 - x0, ny - 1 - y0))
    box_r = int(math.ceil(sky_out_arcsec / pix_scale)) + 4
    ix = int(round(x0))
    iy = int(round(y0))
    if ix - box_r < 0 or ix + box_r >= nx or iy - box_r < 0 or iy + box_r >= ny:
        return {"valid": False, "edge_dist_px": round(edge_dist, 1), "reason": "near_edge"}

    sub = img[iy - box_r : iy + box_r + 1, ix - box_r : ix + box_r + 1]
    yy, xx = np.mgrid[iy - box_r : iy + box_r + 1, ix - box_r : ix + box_r + 1]
    r_init = np.hypot(xx - x0, yy - y0) * pix_scale
    sky_mask_init = (r_init >= sky_in_arcsec) & (r_init <= sky_out_arcsec)
    sky_med, sky_rms = sigma_clipped_stats(sub[sky_mask_init])
    if not np.isfinite(sky_med) or not np.isfinite(sky_rms) or sky_rms <= 0.0:
        return {"valid": False, "edge_dist_px": round(edge_dist, 1), "reason": "bad_sky"}

    xc, yc = x0, y0
    centroid_shift_arcsec = 0.0
    if recenter:
        c_mask = r_init <= 1.5
        c_flux = np.clip(sub[c_mask] - sky_med, 0.0, None)
        c_sum = float(np.sum(c_flux))
        if c_sum > 5.0 * sky_rms * math.sqrt(max(1, int(np.sum(c_mask)))):
            xc_try = float(np.sum(xx[c_mask] * c_flux) / c_sum)
            yc_try = float(np.sum(yy[c_mask] * c_flux) / c_sum)
            shift = math.hypot(xc_try - x0, yc_try - y0) * pix_scale
            if shift <= 1.2:
                xc, yc = xc_try, yc_try
                centroid_shift_arcsec = shift

    rr = np.hypot(xx - xc, yy - yc) * pix_scale
    sky_mask = (rr >= sky_in_arcsec) & (rr <= sky_out_arcsec)
    sky_med, sky_rms = sigma_clipped_stats(sub[sky_mask])
    n_sky = int(np.sum(sky_mask & np.isfinite(sub)))

    ap_core_mask = rr <= 2.0
    ap_inner_mask = rr <= 1.2
    peak_adu = float(np.nanmax(sub[ap_core_mask]))
    saturated = bool(peak_adu >= 0.80 * saturate)

    dq_available = bool(dq is not None and dq.shape == img.shape)
    dq_max: int | None = None
    dq_nonzero_px: int | None = None
    dq_core_max: int | None = None
    dq_core_nonzero_px: int | None = None
    if dq_available and dq is not None:
        sub_dq = dq[iy - box_r : iy + box_r + 1, ix - box_r : ix + box_r + 1]
        dq_vals = sub_dq[ap_core_mask]
        dq_max = int(np.nanmax(dq_vals)) if len(dq_vals) else 0
        dq_nonzero_px = int(np.sum(dq_vals > 0))
        dq_inner_vals = sub_dq[ap_inner_mask]
        dq_core_max = int(np.nanmax(dq_inner_vals)) if len(dq_inner_vals) else 0
        dq_core_nonzero_px = int(np.sum(dq_inner_vals > 0))

    aps: dict[str, dict[str, Any]] = {}
    for rad in ap_radii_arcsec:
        mask = rr <= rad
        n_ap = int(np.sum(mask))
        vals = sub[mask]
        if not np.all(np.isfinite(vals)):
            aps[f"{rad:.1f}"] = {"flux": float("nan"), "mag": float("nan"), "err": float("nan"), "snr": 0.0}
            continue
        net_flux = float(np.sum(vals - sky_med))
        var_sky = n_ap * (sky_rms ** 2) * (1.0 + (n_ap / max(1.0, float(n_sky))))
        var_src = max(0.0, net_flux) / max(0.5, gain)
        flux_err = math.sqrt(var_sky + var_src)
        snr = net_flux / flux_err if flux_err > 0.0 else 0.0
        if net_flux > 0.0:
            mag = -2.5 * math.log10(net_flux)
            mag_err = (2.5 / math.log(10.0)) * (flux_err / net_flux)
        else:
            mag = float("nan")
            mag_err = float("nan")
        aps[f"{rad:.1f}"] = {
            "flux": net_flux,
            "flux_err": flux_err,
            "mag": mag,
            "err": mag_err,
            "snr": snr,
        }

    ap2 = aps["2.0"]
    fwhm_est_arcsec = float("nan")
    if ap2["snr"] >= 10.0:
        w_mask = rr <= 2.5
        w_vals = np.clip(sub[w_mask] - sky_med, 0.0, None)
        w_sum = float(np.sum(w_vals))
        if w_sum > 0.0:
            r2_mean = float(np.sum((rr[w_mask] ** 2) * w_vals) / w_sum)
            fwhm_est_arcsec = 2.355 * math.sqrt(max(0.01, r2_mean / 2.0))

    return {
        "valid": True,
        "x_px": round(xc, 2),
        "y_px": round(yc, 2),
        "edge_dist_px": round(edge_dist, 1),
        "centroid_offset_arcsec": round(centroid_shift_arcsec, 3),
        "sky_med_adu": round(sky_med, 2),
        "sky_rms_adu": round(sky_rms, 3),
        "peak_adu": round(peak_adu, 1),
        "saturated": saturated,
        "dq_available": dq_available,
        "dq_max": dq_max,
        "dq_nonzero_px": dq_nonzero_px,
        "dq_core_max": dq_core_max,
        "dq_core_nonzero_px": dq_core_nonzero_px,
        "fwhm_est_arcsec": round(fwhm_est_arcsec, 2) if np.isfinite(fwhm_est_arcsec) else None,
        "aps": aps,
    }


def save_cutout_fits(
    img: np.ndarray,
    hdr: fits.Header,
    primary_hdr: fits.Header,
    wcs: WCS,
    x0: float,
    y0: float,
    pix_scale: float,
    out_path: Path,
    half_size_arcsec: float = 60.0,
) -> str:
    ny, nx = img.shape
    half_px = int(round(half_size_arcsec / pix_scale))
    ix = int(round(x0))
    iy = int(round(y0))
    x1 = max(0, ix - half_px)
    x2 = min(nx, ix + half_px)
    y1 = max(0, iy - half_px)
    y2 = min(ny, iy + half_px)
    cut = np.asarray(img[y1:y2, x1:x2], dtype=np.float32)
    cut_wcs = wcs.slice((slice(y1, y2), slice(x1, x2)))
    out_hdr = cut_wcs.to_header()
    for key in ("MJD-OBS", "DATE-OBS", "FILTER", "EXPTIME", "EXPNUM", "CCDNUM", "AIRMASS", "SEEING", "FWHM", "SATURATE", "MAGZERO"):
        if key in hdr:
            out_hdr[key] = hdr[key]
        elif key in primary_hdr:
            out_hdr[key] = primary_hdr[key]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=cut, header=out_hdr).writeto(out_path, overwrite=True)
    return sha256_file(out_path)


def header_val(hdr: fits.Header, primary_hdr: fits.Header, keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in hdr and hdr[k] not in (None, ""):
            return hdr[k]
        if k in primary_hdr and primary_hdr[k] not in (None, ""):
            return primary_hdr[k]
    return default


def adjust_hdu_url(url: str, delta: int) -> str:
    m = re.search(r"(\?hdus=0,)(\d+)$", url)
    if not m:
        return url
    new_idx = max(1, int(m.group(2)) + delta)
    return f"{url[:m.start()]}{m.group(1)}{new_idx}"


def process_single_decam_frame(
    target_row: dict[str, Any],
    frame_info: dict[str, Any],
    comp_df: pd.DataFrame,
    gaia_dip: dict[str, Any],
) -> dict[str, Any]:
    sid = int(target_row["source_id"])
    short = SHORT_NAMES[sid]
    obs_key = frame_info["obs_key"]

    deltas = (1, 0, -1) if frame_info["source"] == "astroarchive_vohdu" else (0,)
    chosen_delta = 0
    sci_url_used = frame_info["science_url"]
    sci_path = RAW_CCD_DIR / short / f"{obs_key}_sci.fits.fz"
    img: np.ndarray | None = None
    hdr: fits.Header | None = None
    primary_hdr: fits.Header | None = None
    wcs: WCS | None = None
    mjd_obs = float("nan")
    date_obs = ""
    xt, yt = float("nan"), float("nan")

    for delta in deltas:
        cand_url = adjust_hdu_url(frame_info["science_url"], delta)
        cand_path = RAW_CCD_DIR / short / f"{obs_key}_d{delta:+d}_sci.fits.fz"
        try:
            download_cached(cand_url, cand_path)
            c_img, c_hdr, c_phdr = open_image_hdu(cand_path)
            c_wcs = WCS(c_hdr)
            c_mjd = float(header_val(c_hdr, c_phdr, ("MJD-OBS", "MJDOBS"), float("nan")))
            c_date = str(header_val(c_hdr, c_phdr, ("DATE-OBS",), frame_info.get("date_obs_hint", "")))
            if not np.isfinite(c_mjd) and c_date:
                clean_iso = c_date.split("+")[0].strip().replace(" ", "T")
                c_mjd = float(Time(clean_iso, format="isot").mjd)
            ra_t, dec_t = propagate_position(
                float(target_row["ra_deg"]),
                float(target_row["dec_deg"]),
                float(target_row["pmra_mas_yr"]),
                float(target_row["pmdec_mas_yr"]),
                c_mjd,
            )
            c_xt, c_yt = c_wcs.world_to_pixel_values(ra_t, dec_t)
            c_xt, c_yt = float(c_xt), float(c_yt)
            if 0.0 <= c_xt < c_img.shape[1] and 0.0 <= c_yt < c_img.shape[0]:
                chosen_delta = delta
                sci_url_used = cand_url
                sci_path = cand_path
                img, hdr, primary_hdr, wcs = c_img, c_hdr, c_phdr, c_wcs
                mjd_obs, date_obs, xt, yt = c_mjd, c_date, c_xt, c_yt
                break
        except Exception:
            continue

    if img is None or hdr is None or primary_hdr is None or wcs is None:
        return {
            "obs_key": obs_key,
            "band": frame_info["band"],
            "filename": frame_info["filename"],
            "source": frame_info["source"],
            "science_url": frame_info["science_url"],
            "dq_url": frame_info.get("dq_url"),
            "mjd_obs": float("nan"),
            "date_obs": frame_info.get("date_obs_hint", ""),
            "in_core_dip_window": False,
            "in_near_dip_window": False,
            "in_gaia_dip_window": False,
            "target": {"valid": False, "reason": "target_outside_hdu"},
            "n_clean_comp_in_frame": 0,
            "_comp_mags": {"1.5": {}, "2.0": {}, "2.5": {}},
        }

    dq_img: np.ndarray | None = None
    dq_url_used: str | None = None
    if frame_info.get("dq_url"):
        dq_url_used = adjust_hdu_url(frame_info["dq_url"], chosen_delta)
        dq_path = RAW_CCD_DIR / short / f"{obs_key}_d{chosen_delta:+d}_dq.fits.fz"
        try:
            download_cached(dq_url_used, dq_path)
            dq_img, _, _ = open_image_hdu(dq_path)
        except Exception:
            dq_img = None

    pix_scale = pixel_scale_arcsec(wcs)
    exptime = float(header_val(hdr, primary_hdr, ("EXPTIME", "EXPOSURE"), 0.0))
    expnum = header_val(hdr, primary_hdr, ("EXPNUM",), None)
    ccdnum = header_val(hdr, primary_hdr, ("CCDNUM",), None)
    airmass = header_val(hdr, primary_hdr, ("AIRMASS",), None)
    seeing_hdr = header_val(hdr, primary_hdr, ("FWHM", "SEEING"), None)
    saturate = float(header_val(hdr, primary_hdr, ("SATURATE", "SATURATA"), 45000.0))
    gain = float(header_val(hdr, primary_hdr, ("ARAWGAIN", "GAIN", "GAINA"), 4.0))

    target_meas = measure_aperture(img, dq_img, xt, yt, pix_scale, gain, saturate, recenter=True)
    cutout_path = CUTOUT_DIR / short / f"{obs_key}.fits"
    cutout_sha = save_cutout_fits(img, hdr, primary_hdr, wcs, xt, yt, pix_scale, cutout_path) if target_meas.get("valid") else None

    comp_mags: dict[str, dict[int, float]] = {"1.5": {}, "2.0": {}, "2.5": {}}
    comp_fwhms: list[float] = []
    if target_meas.get("valid"):
        for _, crow in comp_df.iterrows():
            csid = int(crow["source_id"])
            pmra_c = float(crow["pmra"]) if pd.notna(crow["pmra"]) else 0.0
            pmdec_c = float(crow["pmdec"]) if pd.notna(crow["pmdec"]) else 0.0
            cra, cdec = propagate_position(float(crow["ra"]), float(crow["dec"]), pmra_c, pmdec_c, mjd_obs, ref_epoch_yr=2016.0)
            xc, yc = wcs.world_to_pixel_values(cra, cdec)
            xc, yc = float(xc), float(yc)
            if not (35.0 < xc < img.shape[1] - 35.0 and 35.0 < yc < img.shape[0] - 35.0):
                continue
            cm = measure_aperture(img, dq_img, xc, yc, pix_scale, gain, saturate, recenter=True)
            if not cm.get("valid") or cm["saturated"] or cm["dq_max"] not in (None, 0):
                continue
            if cm["aps"]["2.0"]["snr"] < 20.0 or cm["centroid_offset_arcsec"] > 0.8:
                continue
            for rad_key in ("1.5", "2.0", "2.5"):
                m_val = cm["aps"][rad_key]["mag"]
                if np.isfinite(m_val):
                    comp_mags[rad_key][csid] = float(m_val)
            if cm["fwhm_est_arcsec"] is not None:
                comp_fwhms.append(float(cm["fwhm_est_arcsec"]))

    dip_mjds = np.array(gaia_dip["dip_mjds"], dtype=np.float64)
    nearest_idx = int(np.argmin(np.abs(dip_mjds - mjd_obs)))
    signed_dt = float(mjd_obs - dip_mjds[nearest_idx])
    in_core_window = bool(gaia_dip["dip_mjd_min"] - 5.0 <= mjd_obs <= gaia_dip["dip_mjd_max"] + 5.0)
    in_near_window = bool(gaia_dip["dip_mjd_min"] - 20.0 <= mjd_obs <= gaia_dip["dip_mjd_max"] + 20.0)

    return {
        "obs_key": obs_key,
        "band": frame_info["band"],
        "filename": frame_info["filename"],
        "source": frame_info["source"],
        "science_url": sci_url_used,
        "dq_url": dq_url_used,
        "mjd_obs": round(mjd_obs, 5),
        "date_obs": date_obs,
        "exptime_s": round(exptime, 1),
        "expnum": int(expnum) if expnum is not None and str(expnum).isdigit() else expnum,
        "ccdnum": int(ccdnum) if ccdnum is not None and str(ccdnum).isdigit() else ccdnum,
        "airmass": round(float(airmass), 3) if airmass is not None else None,
        "seeing_hdr": round(float(seeing_hdr), 2) if seeing_hdr is not None else None,
        "fwhm_stars_arcsec": round(float(np.median(comp_fwhms)), 2) if comp_fwhms else None,
        "pix_scale_arcsec": round(pix_scale, 4),
        "mjd_delta_nearest_gaia_dip_days": round(signed_dt, 3),
        "abs_mjd_delta_nearest_gaia_dip_days": round(abs(signed_dt), 3),
        "in_core_dip_window": in_core_window,
        "in_near_dip_window": in_near_window,
        "in_gaia_dip_window": in_near_window,
        "cutout_path": str(cutout_path.relative_to(REPO_ROOT)) if cutout_sha else None,
        "cutout_sha256": cutout_sha,
        "target": target_meas,
        "n_clean_comp_in_frame": len(comp_mags["2.0"]),
        "_comp_mags": comp_mags,
    }


def compute_band_differential_photometry(
    frames: list[dict[str, Any]],
    dip_mjd_min: float,
    dip_mjd_max: float,
) -> list[dict[str, Any]]:
    by_band: dict[str, list[dict[str, Any]]] = {}
    for fr in frames:
        by_band.setdefault(fr["band"], []).append(fr)

    output: list[dict[str, Any]] = []
    for band, bframes in sorted(by_band.items()):
        valid_strict = [
            f for f in bframes
            if f["target"].get("valid")
            and not f["target"]["saturated"]
            and f["target"]["dq_max"] in (None, 0)
            and f["target"]["edge_dist_px"] >= 25.0
            and f["n_clean_comp_in_frame"] >= 5
            and f["target"]["aps"]["2.0"]["snr"] >= 10.0
            and np.isfinite(f["target"]["aps"]["2.0"]["mag"])
        ]
        valid_core_clean = [
            f for f in bframes
            if f["target"].get("valid")
            and not f["target"]["saturated"]
            and f["target"]["dq_core_max"] in (None, 0)
            and f["target"]["edge_dist_px"] >= 25.0
            and f["n_clean_comp_in_frame"] >= 5
            and f["target"]["aps"]["2.0"]["snr"] >= 10.0
            and np.isfinite(f["target"]["aps"]["2.0"]["mag"])
        ]
        baseline_pool = [
            f for f in valid_strict
            if not (dip_mjd_min - 45.0 <= f["mjd_obs"] <= dip_mjd_max + 45.0)
        ]
        baseline_used_core_dq = False
        if not baseline_pool:
            baseline_pool = [
                f for f in valid_core_clean
                if not (dip_mjd_min - 45.0 <= f["mjd_obs"] <= dip_mjd_max + 45.0)
            ]
            baseline_used_core_dq = len(baseline_pool) > 0
        if not baseline_pool:
            for f in bframes:
                f_clean = {k: v for k, v in f.items() if k != "_comp_mags"}
                f_clean["diff_phot"] = {"status": "no_out_of_window_baseline"}
                output.append(f_clean)
            continue

        ref_frame = max(baseline_pool, key=lambda x: (x["n_clean_comp_in_frame"], x["target"]["aps"]["2.0"]["snr"]))
        ref_comp = ref_frame["_comp_mags"]

        rel_by_ap: dict[str, dict[str, float]] = {"1.5": {}, "2.0": {}, "2.5": {}}
        meta_by_key: dict[str, dict[str, Any]] = {}

        for f in bframes:
            obs_key = f["obs_key"]
            if not f["target"].get("valid") or not np.isfinite(f["target"]["aps"]["2.0"]["mag"]):
                meta_by_key[obs_key] = {"status": "invalid_target"}
                continue

            ap_results: dict[str, Any] = {}
            for rad_key in ("1.5", "2.0", "2.5"):
                shared = sorted(set(f["_comp_mags"][rad_key].keys()) & set(ref_comp[rad_key].keys()))
                if len(shared) < 3:
                    ap_results[rad_key] = None
                    continue
                diffs = np.array([f["_comp_mags"][rad_key][cs] - ref_comp[rad_key][cs] for cs in shared], dtype=np.float64)
                zp_shift, scatter = sigma_clipped_stats(diffs, sigma=3.0, iters=3)
                inliers = np.abs(diffs - zp_shift) <= max(0.05, 3.0 * scatter)
                n_used = int(np.sum(inliers))
                if n_used >= 3:
                    zp_shift = float(np.median(diffs[inliers]))
                    scatter = float(1.4826 * np.median(np.abs(diffs[inliers] - zp_shift)))
                t_mag = f["target"]["aps"][rad_key]["mag"]
                t_err = f["target"]["aps"][rad_key]["err"]
                rel_mag = float(t_mag - zp_shift)
                zp_err = float(scatter / math.sqrt(max(1, n_used)))
                rel_by_ap[rad_key][obs_key] = rel_mag
                ap_results[rad_key] = {
                    "rel_mag": rel_mag,
                    "phot_err": float(t_err),
                    "zp_shift": float(zp_shift),
                    "n_comp_stars": n_used,
                    "comp_scatter_mad": float(scatter),
                    "comp_zp_err": zp_err,
                }
            meta_by_key[obs_key] = {"status": "ok" if ap_results["2.0"] is not None else "too_few_comp_stars", "aps": ap_results}

        base_keys = [f["obs_key"] for f in baseline_pool if f["obs_key"] in rel_by_ap["2.0"]]
        base_mags_2 = np.array([rel_by_ap["2.0"][k] for k in base_keys], dtype=np.float64)
        base_med_2 = float(np.median(base_mags_2))
        base_scatter_2 = float(1.4826 * np.median(np.abs(base_mags_2 - base_med_2))) if len(base_mags_2) >= 2 else 0.0
        base_err_2 = float(
            math.sqrt(
                np.median([meta_by_key[k]["aps"]["2.0"]["phot_err"] ** 2 + meta_by_key[k]["aps"]["2.0"]["comp_zp_err"] ** 2 for k in base_keys])
                / max(1, len(base_keys))
            )
        )
        base_med_15 = float(np.median([rel_by_ap["1.5"][k] for k in base_keys if k in rel_by_ap["1.5"]]))
        base_med_25 = float(np.median([rel_by_ap["2.5"][k] for k in base_keys if k in rel_by_ap["2.5"]]))

        for f in bframes:
            obs_key = f["obs_key"]
            f_clean = {k: v for k, v in f.items() if k != "_comp_mags"}
            info = meta_by_key[obs_key]
            if info.get("status") != "ok":
                f_clean["diff_phot"] = {"status": info.get("status")}
                output.append(f_clean)
                continue

            ap2 = info["aps"]["2.0"]
            dm_2 = float(ap2["rel_mag"] - base_med_2)
            sigma_formal = float(math.sqrt(ap2["phot_err"] ** 2 + ap2["comp_zp_err"] ** 2 + base_err_2 ** 2))
            sigma_tot = float(math.sqrt(sigma_formal ** 2 + base_scatter_2 ** 2))
            z_score = float(dm_2 / sigma_tot) if sigma_tot > 0.0 else float("nan")
            dm_15 = float(info["aps"]["1.5"]["rel_mag"] - base_med_15) if info["aps"]["1.5"] else None
            dm_25 = float(info["aps"]["2.5"]["rel_mag"] - base_med_25) if info["aps"]["2.5"] else None

            f_clean["diff_phot"] = {
                "status": "ok",
                "is_baseline_epoch": obs_key in base_keys,
                "baseline_uses_core_dq_clean": baseline_used_core_dq,
                "n_baseline_epochs_in_band": len(base_keys),
                "baseline_ref_obs_key": ref_frame["obs_key"],
                "baseline_scatter_mad": round(base_scatter_2, 4),
                "baseline_err": round(base_err_2, 4),
                "delta_mag_ap2p0": round(dm_2, 4),
                "delta_mag_ap1p5": round(dm_15, 4) if dm_15 is not None else None,
                "delta_mag_ap2p5": round(dm_25, 4) if dm_25 is not None else None,
                "sigma_formal": round(sigma_formal, 4),
                "sigma_total": round(sigma_tot, 4),
                "z_score": round(z_score, 2),
                "phot_err": round(ap2["phot_err"], 4),
                "comp_zp_err": round(ap2["comp_zp_err"], 4),
                "comp_scatter_mad": round(ap2["comp_scatter_mad"], 4),
                "n_comp_stars": int(ap2["n_comp_stars"]),
                "target_snr_ap2p0": round(float(f["target"]["aps"]["2.0"]["snr"]), 1),
            }
            output.append(f_clean)

    output.sort(key=lambda x: (x["mjd_obs"], x["band"]))
    return output


def query_skymapper_dr4(ra: float, dec: float, gaia_dip: dict[str, Any]) -> dict[str, Any]:
    adql_m = (
        "SELECT object_id, raj2000, dej2000, g_psf, e_g_psf, r_psf, e_r_psf, i_psf, e_i_psf, ngood "
        "FROM dr4.master "
        f"WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.0015))"
    )
    rm = requests.post(SKYMAPPER_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql_m}, timeout=30)
    rm.raise_for_status()
    if "object_id" not in rm.text or len(rm.text.strip().splitlines()) < 2:
        return {"matched": False, "epochs": []}
    dfm = pd.read_csv(StringIO(rm.text))
    oid = int(dfm.iloc[0]["object_id"])

    adql_p = (
        "SELECT p.object_id, p.image_id, p.filter, i.date AS mjd_obs, p.mag_psf, p.e_mag_psf, "
        "p.mag_petro, p.flags, p.nimaflags, p.use_in_clipped, i.exp_time, i.image_type, i.img_qual "
        "FROM dr4.photometry AS p JOIN dr4.images AS i ON p.image_id = i.image_id "
        f"WHERE p.object_id = {oid} ORDER BY i.date ASC"
    )
    rp = requests.post(SKYMAPPER_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql_p}, timeout=30)
    rp.raise_for_status()
    dfp = pd.read_csv(StringIO(rp.text))

    dip_mjds = np.array(gaia_dip["dip_mjds"], dtype=np.float64)
    dip_min, dip_max = gaia_dip["dip_mjd_min"], gaia_dip["dip_mjd_max"]

    base_by_band: dict[str, dict[str, Any]] = {}
    for band, grp in dfp.groupby("filter"):
        clean = grp[(grp["flags"] == 0) & (grp["nimaflags"] == 0)]
        out_win = clean[~clean["mjd_obs"].between(dip_min - 20.0, dip_max + 20.0)]
        if len(out_win) > 0:
            bmag = float(np.median(out_win["mag_psf"]))
            berr = float(np.median(out_win["e_mag_psf"]) / math.sqrt(len(out_win)))
            bscatter = float(1.4826 * np.median(np.abs(out_win["mag_psf"].to_numpy(dtype=np.float64) - bmag))) if len(out_win) >= 2 else 0.0
            base_by_band[str(band)] = {
                "mag": round(bmag, 4),
                "err": round(berr, 4),
                "scatter_mad": round(bscatter, 4),
                "n_epochs": int(len(out_win)),
                "use_in_clipped_values": [int(x) for x in out_win["use_in_clipped"].tolist()],
            }

    epochs: list[dict[str, Any]] = []
    for _, row in dfp.iterrows():
        mjd = float(row["mjd_obs"])
        band = str(row["filter"])
        mag = float(row["mag_psf"])
        err = float(row["e_mag_psf"])
        nearest = float(mjd - dip_mjds[int(np.argmin(np.abs(dip_mjds - mjd)))])
        dm = None
        sig = None
        z_sc = None
        if band in base_by_band:
            binfo = base_by_band[band]
            bmag = float(binfo["mag"])
            berr = float(binfo["err"])
            bscatter = float(binfo["scatter_mad"])
            tot_err = math.sqrt(err ** 2 + berr ** 2 + bscatter ** 2)
            dm = round(mag - bmag, 4)
            sig = round(tot_err, 4)
            z_sc = round((mag - bmag) / tot_err, 2)
        in_core = bool(dip_min - 5.0 <= mjd <= dip_max + 5.0)
        in_near = bool(dip_min - 20.0 <= mjd <= dip_max + 20.0)
        epochs.append(
            {
                "image_id": str(row["image_id"]),
                "filter": band,
                "mjd_obs": round(mjd, 5),
                "iso": str(Time(mjd, format="mjd").iso),
                "mag_psf": round(mag, 4),
                "e_mag_psf": round(err, 4),
                "flags": int(row["flags"]),
                "nimaflags": int(row["nimaflags"]),
                "img_qual": int(row["img_qual"]),
                "use_in_clipped": int(row["use_in_clipped"]),
                "in_core_dip_window": in_core,
                "in_near_dip_window": in_near,
                "in_gaia_dip_window": in_near,
                "mjd_delta_nearest_gaia_dip_days": round(nearest, 3),
                "delta_mag_vs_baseline": dm,
                "sigma_total": sig,
                "z_score": z_sc,
            }
        )
    return {
        "matched": True,
        "object_id": oid,
        "master": {k: (None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)) for k, v in dfm.iloc[0].to_dict().items()},
        "baseline_by_band": base_by_band,
        "epochs": epochs,
    }


def query_ps1_and_ptf(ra: float, dec: float, gaia_dip: dict[str, Any]) -> dict[str, Any]:
    r_ps = requests.get(PS1_DETECTION, params={"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": "0.001", "pagesize": "300"}, timeout=45)
    r_ps.raise_for_status()
    ps_df = pd.read_csv(StringIO(r_ps.text)) if r_ps.text.strip() else pd.DataFrame()
    dip_min, dip_max = gaia_dip["dip_mjd_min"], gaia_dip["dip_mjd_max"]
    if len(ps_df) > 0:
        t_min = float(ps_df["obsTime"].min())
        t_max = float(ps_df["obsTime"].max())
        n_in_win = int(ps_df["obsTime"].between(dip_min - 30.0, dip_max + 30.0).sum())
    else:
        t_min = None
        t_max = None
        n_in_win = 0

    r_ptf = requests.get(PTF_IBE, params={"POS": f"{ra:.6f},{dec:.6f}", "SIZE": "0.01"}, timeout=30)
    r_ptf.raise_for_status()
    ptf_lines = [l for l in r_ptf.text.splitlines() if l.strip() and not l.startswith("\\") and not l.startswith("|")]
    ptf_in_win = 0
    for line in ptf_lines:
        m = re.search(r"\b(5\d{4}\.\d+)\b", line)
        if m:
            mjd = float(m.group(1))
            if dip_min - 30.0 <= mjd <= dip_max + 30.0:
                ptf_in_win += 1

    return {
        "ps1_dr2_n_detections": int(len(ps_df)),
        "ps1_dr2_mjd_min": round(t_min, 4) if t_min is not None else None,
        "ps1_dr2_mjd_max": round(t_max, 4) if t_max is not None else None,
        "ps1_dr2_iso_max": str(Time(t_max, format="mjd").iso) if t_max is not None else None,
        "ps1_dr2_n_in_dip_window": n_in_win,
        "ptf_level1_n_images": len(ptf_lines),
        "ptf_level1_n_in_dip_window": ptf_in_win,
    }


def query_sparcl_spectra(ra: float, dec: float) -> dict[str, Any]:
    resp = requests.post(
        SPARCL_FIND,
        json={
            "outfields": ["sparcl_id", "data_release", "ra", "dec", "redshift", "spectype", "specprimary"],
            "search": [["ra", ra - 0.002, ra + 0.002], ["dec", dec - 0.002, dec + 0.002]],
        },
        timeout=30,
    )
    resp.raise_for_status()
    payload = resp.json()
    records = payload[1:] if len(payload) > 1 else []
    return {
        "service": "NOIRLab SPARCL (DESI-DR1, DESI-EDR, SDSS-DR17, BOSS-DR17)",
        "n_spectra_within_7p2_arcsec": len(records),
        "records": records,
    }


def query_neowise_gator(ra: float, dec: float, gaia_dip: dict[str, Any]) -> dict[str, Any]:
    resp = requests.get(
        IRSA_GATOR,
        params={
            "catalog": "neowiser_p1bs_psd",
            "spatial": "cone",
            "objstr": f"{ra:.6f} {dec:+.6f}",
            "radius": "3",
            "radunits": "arcsec",
            "outfmt": "1",
            "selcols": "ra,dec,mjd,w1mpro,w1sigmpro,w1snr,w2mpro,w2sigmpro,w2snr,qual_frame,qi_fact,saa_sep,moon_masked,cc_flags",
        },
        timeout=45,
    )
    resp.raise_for_status()
    rows: list[dict[str, Any]] = []
    header: list[str] = []
    for line in resp.text.splitlines():
        if line.startswith("|") and not header:
            header = [c.strip() for c in line.strip("|").split("|")]
            continue
        if not line.strip() or line.startswith("\\") or line.startswith("|"):
            continue
        parts = line.split()
        if len(parts) >= len(header):
            rec = dict(zip(header, parts[: len(header)]))
            mjd = float(rec["mjd"])
            rows.append(
                {
                    "mjd": round(mjd, 4),
                    "iso": str(Time(mjd, format="mjd").iso),
                    "w1mpro": None if rec["w1mpro"] == "null" else float(rec["w1mpro"]),
                    "w1sigmpro": None if rec["w1sigmpro"] == "null" else float(rec["w1sigmpro"]),
                    "w1snr": None if rec["w1snr"] == "null" else float(rec["w1snr"]),
                    "w2mpro": None if rec["w2mpro"] == "null" else float(rec["w2mpro"]),
                    "w2snr": None if rec["w2snr"] == "null" else float(rec["w2snr"]),
                    "qual_frame": int(rec["qual_frame"]),
                    "qi_fact": float(rec["qi_fact"]),
                    "dist_arcsec": float(rec["dist"]),
                    "in_gaia_dip_window": bool(gaia_dip["dip_mjd_min"] - 30.0 <= mjd <= gaia_dip["dip_mjd_max"] + 30.0),
                }
            )
    rows.sort(key=lambda x: x["mjd"])
    return {
        "service": "IRSA Gator neowiser_p1bs_psd (3 arcsec cone)",
        "n_detections": len(rows),
        "n_in_dip_window": sum(1 for r in rows if r["in_gaia_dip_window"]),
        "detections": rows,
    }


def evaluate_falsification(
    decam_frames: list[dict[str, Any]], skymapper: dict[str, Any] | None
) -> dict[str, Any]:
    in_window_checked: list[dict[str, Any]] = []
    for fr in decam_frames:
        dp = fr.get("diff_phot", {})
        if dp.get("status") != "ok":
            continue
        if not fr["in_near_dip_window"]:
            continue
        if fr["target"]["dq_core_max"] not in (None, 0) or fr["target"]["saturated"] or dp["sigma_total"] >= 0.15:
            continue
        dm = dp["delta_mag_ap2p0"]
        in_window_checked.append(
            {
                "survey": "DECam",
                "obs_key": fr["obs_key"],
                "band": fr["band"],
                "mjd_obs": fr["mjd_obs"],
                "in_core_dip_window": fr["in_core_dip_window"],
                "in_near_dip_window": fr["in_near_dip_window"],
                "dq_available": fr["target"]["dq_available"],
                "dq_max": fr["target"]["dq_max"],
                "delta_mag": dm,
                "sigma": dp["sigma_total"],
                "z_score": dp["z_score"],
                "flat_at_baseline": bool(abs(dm) <= 0.10),
            }
        )
    if skymapper and skymapper.get("matched"):
        for ep in skymapper["epochs"]:
            if not ep["in_near_dip_window"] or ep["flags"] != 0 or ep["nimaflags"] != 0:
                continue
            dm = ep.get("delta_mag_vs_baseline")
            if dm is None:
                continue
            in_window_checked.append(
                {
                    "survey": "SkyMapper_DR4",
                    "obs_key": ep["image_id"],
                    "band": ep["filter"],
                    "mjd_obs": ep["mjd_obs"],
                    "in_core_dip_window": ep["in_core_dip_window"],
                    "in_near_dip_window": ep["in_near_dip_window"],
                    "dq_available": True,
                    "dq_max": 0,
                    "delta_mag": dm,
                    "sigma": ep["sigma_total"],
                    "z_score": ep["z_score"],
                    "flat_at_baseline": bool(abs(dm) <= 0.10),
                }
            )
    flat_epochs = [x for x in in_window_checked if x["flat_at_baseline"]]
    dimmed_epochs = [x for x in in_window_checked if x["delta_mag"] >= 0.20 and (x["z_score"] or 0.0) >= 5.0]
    core_epochs = [x for x in in_window_checked if x["in_core_dip_window"]]
    dq_verified = [x for x in in_window_checked if x["dq_available"] and x["dq_max"] == 0]
    return {
        "n_in_window_external_epochs": len(in_window_checked),
        "n_in_core_dip_window_5d": len(core_epochs),
        "n_in_near_dip_window_20d": len(in_window_checked),
        "n_in_window_dq_zero_verified": len(dq_verified),
        "n_in_window_flat_within_0p10mag": len(flat_epochs),
        "n_in_window_confirmed_dim_ge0p20mag_5sig": len(dimmed_epochs),
        "falsification_triggered_ge2_flat": len(flat_epochs) >= 2,
        "in_window_epochs": in_window_checked,
    }


def run_all() -> dict[str, Any]:
    silver_df = pd.read_csv(REPO_ROOT / "verify" / "silver_wd_candidates.csv")
    source_ids = [int(x) for x in silver_df["source_id"].tolist()]
    ep_df = load_gaia_epoch_photometry(source_ids)

    results: dict[str, Any] = {
        "generated_utc": str(Time.now().iso),
        "method": {
            "decam_image_source": "NOIRLab Astro Data Archive SIA vohdu single-CCD InstCal HDUs (+ DataLab NSC DR2 cutout service for pre-2016 J0954-4540 frames) with matching _ood_ DQ masks",
            "differential_photometry": "Circular aperture photometry (primary r=2.0 arcsec; cross-checked at 1.5 and 2.5 arcsec; sigma-clipped sky annulus 5.0-8.5 arcsec) anchored to isolated Gaia DR3 local comparison stars (RUWE<1.25, 14.8<G<19.2, >6 arcsec neighbor-free, DQ=0 when archived, unsaturated, S/N>20) with 3-sigma-clipped ensemble differential zero-point alignment per filter and empirical baseline MAD scatter added in quadrature to formal errors",
            "falsification_rule": "Flag candidate if >=2 clean external epochs inside the near dip window [Gaia dip_mjd_min - 20d, dip_mjd_max + 20d] (also split by +-5d core dip window) sit flat within +-0.10 mag of baseline",
        },
        "candidates": {},
    }

    for _, row in silver_df.iterrows():
        trow = row.to_dict()
        sid = int(trow["source_id"])
        short = SHORT_NAMES[sid]
        ra = float(trow["ra_deg"])
        dec = float(trow["dec_deg"])
        gdip = gaia_dip_summary(ep_df, sid)
        print(f"\n=== Verifying {short} (Gaia DR4 {sid}) ===", flush=True)

        decam_frames: list[dict[str, Any]] = []
        if sid in DECAM_TARGET_BANDS:
            comp_df = fetch_comparison_stars(sid, ra, dec)
            discovered = discover_decam_frames(sid, ra, dec, DECAM_TARGET_BANDS[sid])
            print(f"  Discovered {len(discovered)} DECam frames, {len(comp_df)} Gaia comparison stars", flush=True)
            raw_results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(process_single_decam_frame, trow, fr, comp_df, gdip) for fr in discovered]
                for fut in as_completed(futs):
                    raw_results.append(fut.result())
            decam_frames = compute_band_differential_photometry(raw_results, gdip["dip_mjd_min"], gdip["dip_mjd_max"])
            for fr in decam_frames:
                dp = fr.get("diff_phot", {})
                if dp.get("status") == "ok":
                    tag = "IN-WIN" if fr["in_gaia_dip_window"] else ("BASE  " if dp["is_baseline_epoch"] else "OUT   ")
                    print(
                        f"  [{tag}] {fr['obs_key']} ({fr['band']}) MJD={fr['mjd_obs']:.2f} "
                        f"dt={fr['mjd_delta_nearest_gaia_dip_days']:+7.2f}d | "
                        f"dmag={dp['delta_mag_ap2p0']:+.3f}+/-{dp['sigma_total']:.3f} ({dp['z_score']:+6.1f}sig) "
                        f"[1.5\"={dp['delta_mag_ap1p5']}, 2.5\"={dp['delta_mag_ap2p5']}] "
                        f"Ncomp={dp['n_comp_stars']} mad={dp['comp_scatter_mad']:.3f} dq={fr['target']['dq_max']} sat={fr['target']['saturated']}",
                        flush=True,
                    )
                else:
                    print(f"  [SKIP  ] {fr['obs_key']} ({fr['band']}) status={dp.get('status')}", flush=True)

        skymapper = query_skymapper_dr4(ra, dec, gdip) if dec < 0.0 else None
        if skymapper and skymapper.get("matched"):
            print(f"  SkyMapper DR4 object_id={skymapper['object_id']} ({len(skymapper['epochs'])} epochs)", flush=True)
            for ep in skymapper["epochs"]:
                if ep["in_gaia_dip_window"] or ep["filter"] == "g":
                    print(
                        f"    SM {ep['image_id']} ({ep['filter']}) MJD={ep['mjd_obs']:.2f} "
                        f"mag={ep['mag_psf']:.3f}+/-{ep['e_mag_psf']:.3f} dm={ep['delta_mag_vs_baseline']} "
                        f"z={ep['z_score']} flags={ep['flags']}/{ep['nimaflags']}",
                        flush=True,
                    )

        ps1_ptf = query_ps1_and_ptf(ra, dec, gdip) if dec > -30.0 else None
        if ps1_ptf:
            print(f"  PS1/PTF: {ps1_ptf}", flush=True)

        sparcl = query_sparcl_spectra(ra, dec)
        print(f"  SPARCL spectra: {sparcl['n_spectra_within_7p2_arcsec']}", flush=True)

        neowise = query_neowise_gator(ra, dec, gdip) if sid == 1211746751082986880 else None
        if neowise:
            print(f"  NEOWISE Gator: n={neowise['n_detections']} in_win={neowise['n_in_dip_window']}", flush=True)

        falsif = evaluate_falsification(decam_frames, skymapper)
        print(
            f"  FALSIFICATION CHECK: in_win={falsif['n_in_window_external_epochs']}, "
            f"flat={falsif['n_in_window_flat_within_0p10mag']}, "
            f"confirmed_dim={falsif['n_in_window_confirmed_dim_ge0p20mag_5sig']}, "
            f"triggered={falsif['falsification_triggered_ge2_flat']}",
            flush=True,
        )

        results["candidates"][str(sid)] = {
            "short_name": short,
            "source_id": sid,
            "regime": trow["regime"],
            "ra_deg": ra,
            "dec_deg": dec,
            "gaia_dip": gdip,
            "decam_frames": decam_frames,
            "skymapper_dr4": skymapper,
            "ps1_dr2_and_ptf": ps1_ptf,
            "sparcl_spectroscopy": sparcl,
            "neowise_gator": neowise,
            "falsification_check": falsif,
        }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {SUMMARY_PATH}", flush=True)
    return results


if __name__ == "__main__":
    run_all()
