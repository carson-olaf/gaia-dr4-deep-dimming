from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import pandas as pd
import requests

SIMBAD_TAP_CFA = "https://simbad.harvard.edu/simbad/sim-tap/sync"
VIZIER_ASU_CFA = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
NOIRLAB_TAP = "https://datalab.noirlab.edu/tap/sync"


def query_simbad_cone(ra: float, dec: float, radius_arcsec: float = 5.0) -> list[dict[str, Any]]:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT oid, main_id, otype, ra, dec, nbref, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.7f}, {dec:.7f})) * 3600.0 AS sep_arcsec "
        "FROM basic "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {rad_deg:.6f})) "
        "ORDER BY sep_arcsec ASC"
    )
    resp = requests.post(
        SIMBAD_TAP_CFA,
        data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
        timeout=25,
    )
    resp.raise_for_status()
    payload = resp.json()
    cols = [m["name"] for m in payload.get("metadata", [])]
    return [dict(zip(cols, row)) for row in payload.get("data", [])]


def query_simbad_bibcodes(oid: int) -> list[str]:
    adql = (
        "SELECT TOP 15 b.bibcode FROM has_ref AS h "
        "JOIN ref AS b ON h.oidbibref = b.oidbib "
        f"WHERE h.oidref = {int(oid)} ORDER BY b.bibcode DESC"
    )
    resp = requests.post(
        SIMBAD_TAP_CFA,
        data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
        timeout=20,
    )
    if resp.status_code != 200:
        return []
    return [row[0] for row in resp.json().get("data", []) if row]


def query_vizier_catalog(
    catalog: str, ra: float, dec: float, radius_arcsec: float = 5.0, max_rows: int = 5
) -> list[dict[str, str]]:
    resp = requests.post(
        VIZIER_ASU_CFA,
        data={
            "-source": catalog,
            "-c": f"{ra:.7f} {dec:+.7f}",
            "-c.rs": str(radius_arcsec),
            "-out.max": str(max_rows),
        },
        timeout=25,
    )
    resp.raise_for_status()
    lines = [l for l in resp.text.splitlines() if l.strip() and not l.startswith("#")]
    if len(lines) < 4:
        return []
    header = [c.strip() for c in lines[0].split("\t")]
    rows = []
    for line in lines[3:]:
        parts = [c.strip() for c in line.split("\t")]
        if len(parts) == len(header):
            rows.append(dict(zip(header, parts)))
    return rows


def query_irsa_votable(
    table: str, cols: str, ra: float, dec: float, radius_arcsec: float = 5.0, top_n: int = 500
) -> list[dict[str, str]]:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP {int(top_n)} {cols} FROM {table} "
        f"WHERE CONTAINS(POINT('J2000', ra, dec), CIRCLE('J2000', {ra:.7f}, {dec:.7f}, {rad_deg:.6f}))=1"
    )
    resp = requests.post(
        IRSA_TAP,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "VOTABLE", "QUERY": adql},
        timeout=30,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    fields = [el.attrib.get("name", "") for el in root.iter() if el.tag.endswith("FIELD")]
    rows = []
    for tr in root.iter():
        if tr.tag.endswith("TR"):
            vals = [(td.text or "").strip() for td in tr if td.tag.endswith("TD")]
            if len(vals) == len(fields):
                rows.append(dict(zip(fields, vals)))
    return rows


def query_neowise_lc(ra: float, dec: float, radius_arcsec: float = 3.0) -> pd.DataFrame:
    rows = query_irsa_votable(
        "neowiser_p1bs_psd",
        "mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,qual_frame,qi_fact,saa_sep,moon_masked,cc_flags",
        ra,
        dec,
        radius_arcsec=radius_arcsec,
        top_n=2000,
    )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in ["mjd", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "qual_frame", "qi_fact", "saa_sep"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def query_ztf_irsa_lc(ra: float, dec: float, radius_arcsec: float = 2.0) -> pd.DataFrame:
    """Query ZTF public DR light curve via IRSA ZTF lightcurve API."""
    url = (
        "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
        f"?POS=CIRCLE+{ra:.6f}+{dec:.6f}+{radius_arcsec/3600.0:.6f}&FORMAT=CSV"
    )
    resp = requests.get(url, timeout=30)
    if resp.status_code != 200 or not resp.text.strip():
        return pd.DataFrame()
    from io import StringIO
    try:
        df = pd.read_csv(StringIO(resp.text))
        return df
    except Exception:
        return pd.DataFrame()


def query_noirlab_desi_dr1(ra: float, dec: float, radius_arcsec: float = 3.0) -> pd.DataFrame:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 5 targetid, mean_fiber_ra, mean_fiber_dec, z, zerr, zwarn, spectype, subtype "
        "FROM desi_dr1.zpix "
        f"WHERE q3c_radial_query(mean_fiber_ra, mean_fiber_dec, {ra:.7f}, {dec:.7f}, {rad_deg:.6f}) "
        "AND zcat_primary = 1"
    )
    try:
        resp = requests.post(
            NOIRLAB_TAP,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
            timeout=25,
        )
        if resp.status_code != 200 or not resp.text.strip():
            return pd.DataFrame()
        from io import StringIO
        return pd.read_csv(StringIO(resp.text))
    except Exception:
        return pd.DataFrame()


def query_spherex_obscore(ra: float, dec: float, radius_arcsec: float = 10.0) -> int:
    """Count SPHEREx spectral image observations covering (ra, dec) via IRSA TAP spherex.obscore."""
    rad_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT COUNT(*) AS n_obs FROM spherex.obscore "
        f"WHERE CONTAINS(POINT('ICRS', {ra:.7f}, {dec:.7f}), s_region)=1"
    )
    try:
        resp = requests.post(
            IRSA_TAP,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
            timeout=20,
        )
        if resp.status_code == 200:
            lines = [l.strip() for l in resp.text.splitlines() if l.strip()]
            if len(lines) >= 2:
                return int(float(lines[1]))
    except Exception:
        pass
    return 0


def query_fink_cone(ra: float, dec: float, radius_arcsec: float = 3.0) -> list[dict[str, Any]]:
    """Query Fink Rubin LSST public alert stream conesearch (HTTP 200 live-verified)."""
    out = []
    try:
        resp = requests.post(
            "https://api.lsst.fink-portal.org/api/v1/conesearch",
            json={"ra": ra, "dec": dec, "radius": radius_arcsec},
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list):
                for item in data:
                    item["_stream"] = "fink_lsst"
                    out.append(item)
    except Exception:
        pass
    return out


def query_antares_cone(ra: float, dec: float, radius_arcsec: float = 3.0) -> list[dict[str, Any]]:
    """Query ANTARES public broker cone search."""
    url = "https://api.antares.noirlab.edu/v1/loci"
    params = {
        "filter[sky_distance]": f"{ra:.6f},{dec:.6f},{radius_arcsec/3600.0:.6f}",
        "page[limit]": 5,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            return resp.json().get("data", [])
    except Exception:
        pass
    return []
