"""Brightness of the four Silver-tier white dwarfs on the UK Schmidt, POSS-I, Quick-V and POSS-II plates.

The four white dwarfs dimmed by 31-72 per cent in Gaia DR4 (2015-2019). This script measures them on every
Digitized Sky Survey (DSS) plate that covers them, to look for earlier deep dimming in 1950-1995.

Plates. 20 arcmin DSS cutouts are fetched from the STScI DSS server for every DSS survey (POSS-I O and E,
Quick V, the "poss2ukstu" blue, red and infrared plates, and the two GSC plate products) into plates/dss/
(not committed: the DSS images are licensed CC BY-NC-SA 4.0). One plate is kept per (PLATEID, DATE-OBS), so
the GSC products, which repeat the other plates, are counted once. The southern pair is covered only by UK
Schmidt plates (SERC-J, AAO-SES R and SERC-I); the northern pair by POSS-I, Quick V and POSS-II.

Positions. Every Gaia DR3 source within 0.15 deg (G < 21) is moved from 2016.0 to the plate date with its proper
motion, so the white dwarf (12-43 mas/yr) and its comparison stars are measured where they were on the plate.

Photometry. Aperture sums of radius 3 arcsec (checks at 2.5 and 4 arcsec), with the background taken as the
median in a 10-20 arcsec annulus. Instrumental magnitude m = -2.5 log10(sum).

Calibration (local, per plate). The comparison stars are Gaia DR3 sources matched within 1 arcsec to SkyMapper DR4
(south) or Pan-STARRS1 DR2 (north), point-like in that survey, with RUWE < 1.4, no Gaia source within 10 arcsec
brighter than 3 mag fainter than the star itself, and within 1.0 mag and 0.5 mag in colour of the white dwarf's
Gaia-predicted magnitude and colour in the plate's band. If fewer than 15 stars qualify, the window widens in steps
(1.0/0.8, 1.5/0.8, 1.5/any, 2.0/any mag) until 15 do. Bands: blue plates (O, J) and Quick V to g, red
plates (E, F, R) to r, infrared plates (I, N) to i. The fit is band = a + b m + c colour (g-r for g and r, r-i for i),
clipped at 3 sigma. The error is the standard deviation of the comparison stars' leave-one-out residuals. A second,
independent calibration does the same with Gaia DR3 G and BP-RP in place of the survey band and colour.

Expected brightness. (1) The band magnitude predicted from the white dwarf's Gaia DR3 G and BP-RP, using a quadratic
fit of (band - G) against BP-RP for unreddened point sources near the Galactic poles (SkyMapper DR4 south, PS1 DR2
north). (2) The white dwarf's own SkyMapper DR4 or PS1 mean PSF magnitude in the band, reported as dm_vs_catalogue.
dm = plate magnitude minus expected magnitude (1); positive means fainter, as for dG in the Gaia DR4 search.

Miss probability. p_all_plates_miss = (1 - f)^n_plates treats every plate as an independent look. The POSS-I O and E
plates of each northern star were taken on the same night, so counting nights instead of plates raises the chance
that all plates miss a Gaia-like dip from 0.76 to 0.80 (J1513+1840) and from 0.52 to 0.58 (J2239+6655).

Detection. The flux noise is the standard deviation of aperture sums at 400 random places with no Gaia source within
10 arcsec. A white dwarf with S/N < 3 is reported as an upper limit: the magnitude of a 3-sigma aperture sum through
the same calibration. The plate's 3-sigma limit is reported for every plate.

Writes plates/plate_photometry.json and plates/plate_photometry.csv. Run from the repository root:
    uv run --no-project -q --with astroquery,astropy,photutils,numpy,requests,pyvo python plates/plate_photometry.py
"""

import csv
import io
import json
import time
from pathlib import Path

import astropy.units as u
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DSS = HERE / "dss"
SIZE_ARCMIN = 20
RADIUS_DEG = 0.15
SURVEYS = ["poss1_blue", "poss1_red", "quickv", "poss2ukstu_blue", "poss2ukstu_red", "poss2ukstu_ir",
           "phase2_gsc1", "phase2_gsc2"]
AP, AP_CHECKS, ANN = 3.0, (2.5, 4.0), (10.0, 20.0)
SNR_MIN = 3.0
RNG = np.random.default_rng(20261210)


def band_of(survey):
    """DSS SURVEY keyword -> (catalogue band, colour) used to calibrate the plate."""
    s = survey.upper()
    if s.endswith("-I") or s.endswith("-N"):
        return "i", ("r", "i")
    if s.endswith(("-E", "-F", "-ER", "-SES", "-R")):
        return "r", ("g", "r")
    return "g", ("g", "r")  # POSSI-O, SERC-J, POSSII-J, Pal-QV


def load_objects():
    rows = list(csv.DictReader(open(ROOT / "verify" / "silver_wd_candidates.csv")))
    out = {}
    for r in rows:
        name = "J" + r["ra_hms"].replace(":", "")[:4] + r["dec_dms"].replace(":", "")[:5]
        out[name] = dict(dr4_source_id=int(r["source_id"]), ra=float(r["ra_deg"]), dec=float(r["dec_deg"]),
                         ref_epoch=float(r["ref_epoch"]), pmra=float(r["pmra_mas_yr"]), pmdec=float(r["pmdec_mas_yr"]),
                         G=float(r["phot_g_mean_mag"]), bp_rp=float(r["bp_rp"]),
                         max_delta_g=float(r["max_delta_g_mag"]), n_dip_transits=int(r["n_dip_transits"]),
                         n_transits_clean=int(r["n_transits_clean"]), dip_epoch_range=r["dip_epoch_range"])
    return out


def get(url, params, tries=4, timeout=300):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as err:
            print(f"  request failed ({err}), retry {k + 1}")
            time.sleep(5 * (k + 1))
    raise RuntimeError(url)


def fetch(name, o):
    d = DSS / name
    d.mkdir(parents=True, exist_ok=True)
    for s in SURVEYS:
        out = d / f"{s}.fits"
        if out.exists() or out.with_suffix(".none").exists():
            continue
        r = get("https://archive.stsci.edu/cgi-bin/dss_search",
                dict(v=s, r=f"{o['ra']}", d=f"{o['dec']}", e="J2000", h=SIZE_ARCMIN, w=SIZE_ARCMIN, f="fits"))
        if r.content[:6] == b"SIMPLE":
            out.write_bytes(r.content)
        else:
            out.with_suffix(".none").write_text("no plate")


def plates(name):
    seen, out = set(), []
    for s in SURVEYS:
        f = DSS / name / f"{s}.fits"
        if not f.exists():
            continue
        h = fits.getheader(f)
        key = (str(h["PLATEID"]).strip(), h["DATE-OBS"][:10])
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(dss_survey=s, survey=h["SURVEY"].strip(), plateid=key[0], label=str(h["PLTLABEL"]).strip(),
                        date=key[1], date_obs=h["DATE-OBS"], exposure_min=float(h["EXPOSURE"]),
                        emulsion=str(h["EMULSION"]).strip(), filter=str(h.get("FILTER", "")).strip()))
    return sorted(out, key=lambda p: p["date"])


def gaia_field(name, o):
    cache = DSS / name / "gaia_dr3.ecsv"
    if not cache.exists():
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = -1
        t = Gaia.launch_job_async(f"""SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag AS g, bp_rp, ruwe
            FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({o['ra']},{o['dec']},{RADIUS_DEG}))
            AND phot_g_mean_mag < 21""").get_results()
        t.write(cache, overwrite=True)
    return Table.read(cache)


def survey_field(name, o):
    """SkyMapper DR4 (dec < 0) or PS1 DR2 mean PSF magnitudes, with a point-source flag."""
    cache = DSS / name / "survey.ecsv"
    if not cache.exists():
        if o["dec"] < 0:
            import pyvo
            tap = pyvo.dal.TAPService("https://api.skymapper.nci.org.au/public/tap/")
            t = tap.search(f"""SELECT object_id, raj2000 AS ra, dej2000 AS dec, g_psf AS g, r_psf AS r, i_psf AS i,
                class_star, flags FROM dr4.master WHERE 1=CONTAINS(POINT('ICRS',raj2000,dej2000),
                CIRCLE('ICRS',{o['ra']},{o['dec']},{RADIUS_DEG}))""", maxrec=200000).to_table()
            t["point"] = (np.asarray(t["class_star"], float) > 0.8) & (np.asarray(t["flags"]) < 4)
            t.meta["catalogue"] = "SkyMapper DR4"
        else:
            r = get("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv",
                    dict(ra=o["ra"], dec=o["dec"], radius=RADIUS_DEG, nDetections_gt=2, pagesize=100000,
                         columns="objID,raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,iMeanKronMag"), timeout=300)
            c = Table.read(io.BytesIO(r.content), format="csv")
            t = Table(dict(object_id=c["objID"], ra=c["raMean"], dec=c["decMean"], g=c["gMeanPSFMag"],
                           r=c["rMeanPSFMag"], i=c["iMeanPSFMag"]))
            kron = np.asarray(c["iMeanKronMag"], float)
            t["point"] = (np.asarray(t["i"], float) - kron) < 0.05
            t.meta["catalogue"] = "Pan-STARRS1 DR2"
        for b in "gri":
            v = np.asarray(t[b], float)
            v[(v < -900) | (v == 0)] = np.nan
            t[b] = v
        t.write(cache, overwrite=True)
    return Table.read(cache)


TRANSFORM_FIELDS = {"south": ("SkyMapper DR4", 12.86, -27.13), "north": ("Pan-STARRS1 DR2", 192.86, 27.13)}
TRANSFORM_RADIUS = {"south": 1.0, "north": 0.5}  # deg; the PS1 API times out on 1 deg


def transformation(hemi):
    """(band - G) as a quadratic in BP-RP, fitted on unreddened point sources within 1 deg (south) or 0.5 deg (north) of the Galactic pole
    (south: SkyMapper DR4, north: PS1 DR2), for 14 < G < 19 and -0.5 < BP-RP < 1.2."""
    cache = DSS / f"transform_{hemi}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cat, ra, dec = TRANSFORM_FIELDS[hemi]
    o = dict(ra=ra, dec=dec)
    name = f"_pole_{hemi}"
    (DSS / name).mkdir(parents=True, exist_ok=True)
    global RADIUS_DEG
    keep, RADIUS_DEG = RADIUS_DEG, TRANSFORM_RADIUS[hemi]
    try:
        gaia, st = gaia_field(name, o), survey_field(name, o)
    finally:
        RADIUS_DEG = keep
    g, bprp = np.asarray(gaia["g"], float), np.asarray(gaia["bp_rp"], float)
    ruwe = np.nan_to_num(np.asarray(gaia["ruwe"], float), nan=9)
    cg, cs = SkyCoord(gaia["ra"], gaia["dec"], unit="deg"), SkyCoord(st["ra"], st["dec"], unit="deg")
    idx, d2d, _ = cg.match_to_catalog_sky(cs)
    ok = (d2d.arcsec < 1.0) & np.asarray(st["point"], bool)[idx] & (ruwe < 1.4)
    out = {}
    for b in "gri":
        mb = np.where(ok, np.asarray(st[b], float)[idx], np.nan)
        s = ok & np.isfinite(mb) & np.isfinite(bprp) & (g > 14) & (g < 19) & (bprp > -0.5) & (bprp < 1.2)
        for _ in range(5):
            cf = np.polyfit(bprp[s], mb[s] - g[s], 2)
            r = mb - g - np.polyval(cf, bprp)
            s &= np.abs(r) < 3 * max(1.4826 * np.median(np.abs(r[s])), 0.01)
        blue = s & (bprp < 0.5)
        out[b] = dict(catalogue=cat, field_ra=ra, field_dec=dec, radius_deg=TRANSFORM_RADIUS[hemi],
                      coef=[float(c) for c in cf], n=int(s.sum()), n_bp_rp_below_0p5=int(blue.sum()),
                      rms=round(float(np.std(r[s])), 3), rms_bp_rp_below_0p5=round(float(np.std(r[blue])), 3))
        print(f"  {hemi} {b} - G = poly{np.round(cf, 4).tolist()}(BP-RP): {s.sum()} stars ({blue.sum()} with "
              f"BP-RP < 0.5), rms {np.std(r[s]):.3f} ({np.std(r[blue]):.3f} for the blue ones)")
    cache.write_text(json.dumps(out, indent=1))
    return out


def background(img, ann):
    out = []
    for mk in ann.to_mask():
        v = mk.multiply(img)
        out.append(np.nan if v is None else np.median(v[mk.data > 0]))
    return np.array(out)


def apsum(img, x, y, pix, r_arcsec):
    pos = np.c_[x, y]
    ap = CircularAperture(pos, r_arcsec / pix)
    an = CircularAnnulus(pos, ANN[0] / pix, ANN[1] / pix)
    return np.asarray(aperture_photometry(img, ap)["aperture_sum"]) - background(img, an) * ap.area


def fit_local(m, col, mag, sel, it):
    design = lambda mm, cc: np.c_[np.ones(np.size(mm)), mm, cc]
    sel = sel.copy()
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(design(m[sel], col[sel]), mag[sel], rcond=None)
        res = mag - design(m, col) @ coef
        sel &= np.abs(res) < 3 * max(1.4826 * np.median(np.abs(res[sel])), 0.05)
    loo = []
    for k in np.where(sel)[0]:
        s2 = sel.copy()
        s2[k] = False
        cf, *_ = np.linalg.lstsq(design(m[s2], col[s2]), mag[s2], rcond=None)
        loo.append(mag[k] - (design(np.array([m[k]]), np.array([col[k]])) @ cf)[0])
    return coef, sel, np.array(loo), design


def measure_plate(name, o, p, gaia, surv, wd, expected):
    hdu = fits.open(DSS / name / f"{p['dss_survey']}.fits")[0]
    img, w = hdu.data.astype(float), WCS(hdu.header)
    pix = float(abs(w.proj_plane_pixel_scales()[0].to(u.arcsec).value))
    dt = Time(p["date"]).decimalyear - 2016.0
    ra0, de0 = np.asarray(gaia["ra"], float), np.asarray(gaia["dec"], float)
    ra = ra0 + np.nan_to_num(np.asarray(gaia["pmra"], float)) * dt / 3.6e6 / np.cos(np.radians(de0))
    de = de0 + np.nan_to_num(np.asarray(gaia["pmdec"], float)) * dt / 3.6e6
    x, y = w.world_to_pixel(SkyCoord(ra, de, unit="deg"))
    edge = ANN[1] / pix + 3
    inside = (x > edge) & (y > edge) & (x < img.shape[1] - edge) & (y < img.shape[0] - edge)
    band, (c1, c2) = band_of(p["survey"])
    flux = {r: apsum(img, x, y, pix, r) for r in (AP,) + AP_CHECKS}

    # flux noise from empty apertures
    cg = SkyCoord(ra, de, unit="deg")
    rx, ry = RNG.uniform(edge, img.shape[1] - edge, 4000), RNG.uniform(edge, img.shape[0] - edge, 4000)
    rc = w.pixel_to_world(rx, ry)
    _, d2d, _ = rc.match_to_catalog_sky(cg)
    empty = d2d.arcsec > 10
    rx, ry = rx[empty][:400], ry[empty][:400]
    noise = {r: float(1.4826 * np.median(np.abs(apsum(img, rx, ry, pix, r) - np.median(apsum(img, rx, ry, pix, r)))))
             for r in (AP,) + AP_CHECKS}

    m = {r: -2.5 * np.log10(np.clip(f, 1e-3, None)) for r, f in flux.items()}
    g = np.asarray(gaia["g"], float)
    bprp = np.asarray(gaia["bp_rp"], float)
    ruwe = np.nan_to_num(np.asarray(gaia["ruwe"], float), nan=9)
    it = wd["idx"]
    smag, scol, spoint = surv["mag"][band], surv["mag"][c1] - surv["mag"][c2], surv["point"]
    exp_band = expected["from_gaia"][band]
    out = dict(p, series=p["survey"], band=band, colour=f"{c1}-{c2}", pixel_arcsec=round(pix, 3),
               decimal_year=round(float(Time(p["date"]).decimalyear), 3))
    base = inside & wd["iso"] & (ruwe < 1.4) & (flux[AP] > 0)
    base[it] = False
    for cal in ("survey", "gaia"):
        if cal == "survey":
            mag, col, ok = smag, scol, base & spoint & np.isfinite(smag) & np.isfinite(scol)
            tcol, texp = expected["from_gaia"][c1] - expected["from_gaia"][c2], exp_band
        else:
            mag, col, ok = g, bprp, base & np.isfinite(g) & np.isfinite(bprp)
            tcol, texp = o["dr3_bp_rp"], o["dr3_G"]
        # comparison stars within 1 mag of the white dwarf and as close to its colour as the field allows
        for win, cwin in ((1.0, 0.5), (1.0, 0.8), (1.5, 0.8), (1.5, 9.9), (2.0, 9.9)):
            sel = ok & (np.abs(mag - texp) < win) & (np.abs(col - tcol) < cwin)
            if sel.sum() >= 15:
                break
        res = {}
        for r in (AP,) + AP_CHECKS:
            coef, s2, loo, design = fit_local(m[r], col, mag, sel, it)
            snr = float(flux[r][it] / noise[r])
            m_lim = float((design(np.array([-2.5 * np.log10(SNR_MIN * noise[r])]), np.array([tcol])) @ coef)[0])
            if snr >= SNR_MIN:
                mt = float((design(np.array([m[r][it]]), np.array([tcol])) @ coef)[0])
            else:
                mt = None
            res[r] = dict(mag=None if mt is None else round(mt, 3), err=round(float(np.std(loo)), 3),
                          snr=round(snr, 1), limit_3sigma=round(m_lim, 2), detected=bool(snr >= SNR_MIN),
                          n_comp=int(s2.sum()), comp_window_mag=win, comp_window_colour=cwin,
                          comp_median_colour=round(float(np.median(col[s2])), 2), wd_colour=round(float(tcol), 3),
                          slope=round(float(coef[1]), 3),
                          colour_coef=round(float(coef[2]), 3),
                          dm=None if mt is None else round(mt - texp, 3),
                          dm_limit=round(m_lim - texp, 2),
                          n_comp_resid_beyond=None if mt is None else int(np.sum(np.abs(loo) >= abs(mt - texp))))
        key = "phot" if cal == "survey" else "gaia_G_check"
        out[key] = res[AP]
        out[key]["checks"] = {f"{r:g}arcsec": dict(mag=res[r]["mag"], dm=res[r]["dm"], err=res[r]["err"],
                                                   snr=res[r]["snr"]) for r in AP_CHECKS}
    out["expected_from_gaia"] = round(exp_band, 3)
    out["expected_catalogue"] = round(expected["catalogue"][band], 3)
    s = out["phot"]
    s["dm_vs_catalogue"] = None if s["mag"] is None else round(s["mag"] - expected["catalogue"][band], 3)
    s = out["phot"]
    print(f"  {p['survey']:9s} {p['label']:9s} {p['date']} {band}: "
          + (f"{s['mag']:.2f} +/- {s['err']:.2f} (S/N {s['snr']:.0f}), dm = {s['dm']:+.2f}"
             if s["detected"] else f"not detected (S/N {s['snr']:.1f}), > {s['limit_3sigma']:.2f}")
          + f"; expected from Gaia {exp_band:.2f} (catalogue {expected['catalogue'][band]:.2f}); limit {s['limit_3sigma']:.2f};"
          f" {s['n_comp']} comps (+/-{s['comp_window_mag']} mag, colour +/-{s['comp_window_colour']}, median"
          f" {s['comp_median_colour']} vs {s['wd_colour']:.2f}); Gaia-G check dm = "
          + (f"{out['gaia_G_check']['dm']:+.2f} +/- {out['gaia_G_check']['err']:.2f}" if out["gaia_G_check"]["detected"] else "n/a"))
    return out


def run(name, o):
    print(f"{name} (Gaia DR4 {o['dr4_source_id']})")
    fetch(name, o)
    gaia = gaia_field(name, o)
    st = survey_field(name, o)
    cat = st.meta.get("catalogue", "SkyMapper DR4" if o["dec"] < 0 else "Pan-STARRS1 DR2")
    # the white dwarf in DR3: nearest source to the DR4 position moved to 2016.0
    dt = 2016.0 - o["ref_epoch"]
    c16 = SkyCoord(o["ra"] + o["pmra"] * dt / 3.6e6 / np.cos(np.radians(o["dec"])),
                   o["dec"] + o["pmdec"] * dt / 3.6e6, unit="deg")
    cg = SkyCoord(gaia["ra"], gaia["dec"], unit="deg")
    sep = cg.separation(c16).arcsec
    it = int(np.argmin(sep))
    g = np.asarray(gaia["g"], float)
    o["dr3_source_id"], o["dr3_sep_arcsec"] = int(gaia["source_id"][it]), round(float(sep[it]), 3)
    o["dr3_G"], o["dr3_bp_rp"] = round(float(g[it]), 3), round(float(gaia["bp_rp"][it]), 3)
    o["gaia_dr3_2016"] = {k: float(gaia[k][it]) for k in ("ra", "dec", "pmra", "pmdec")}
    o["neighbours_within_15arcsec"] = [dict(sep_arcsec=round(float(sep[k]), 1), G=round(float(g[k]), 2))
                                       for k in np.argsort(sep) if 0 < sep[k] - sep[it] and sep[k] < 15]
    iso = np.ones(len(gaia), bool)
    a1, a2, _, _ = cg.search_around_sky(cg, 10 * u.arcsec)
    for a, b in zip(a1, a2):
        if a != b and g[b] < g[a] + 3:
            iso[a] = False
    # survey magnitudes for the Gaia sources (catalogue positions are 2012-2016; match radius 1")
    cs = SkyCoord(st["ra"], st["dec"], unit="deg")
    idx, d2d, _ = cg.match_to_catalog_sky(cs)
    ok = d2d.arcsec < 1.0
    mags = {b: np.where(ok, np.asarray(st[b], float)[idx], np.nan) for b in "gri"}
    point = ok & np.asarray(st["point"], bool)[idx]
    surv = dict(mag=mags, point=point)
    wd_cat = {b: float(mags[b][it]) for b in "gri"}
    o["catalogue"] = cat
    o["catalogue_mags"] = {b: round(v, 3) for b, v in wd_cat.items()}
    o["catalogue_sep_arcsec"] = round(float(d2d.arcsec[it]), 2)
    # band magnitudes expected from the white dwarf's Gaia DR3 G and BP-RP (high-latitude transformation)
    tr = transformation("south" if o["dec"] < 0 else "north")
    from_gaia = {b: float(o["dr3_G"] + np.polyval(tr[b]["coef"], o["dr3_bp_rp"])) for b in "gri"}
    o["gaia_to_band"] = {b: dict(tr[b], predicted=round(from_gaia[b], 3)) for b in "gri"}
    print(f"  DR3 {o['dr3_source_id']} at {o['dr3_sep_arcsec']}\" G {o['dr3_G']} BP-RP {o['dr3_bp_rp']}; "
          f"{cat} g r i = {o['catalogue_mags']}; from Gaia colours {[round(v, 2) for v in from_gaia.values()]}; "
          f"neighbours <15\": {o['neighbours_within_15arcsec']}")
    wd = dict(idx=it, iso=iso)
    expected = dict(catalogue=wd_cat, from_gaia=from_gaia)
    o["plates"] = [measure_plate(name, o, p, gaia, surv, wd, expected) for p in plates(name)]
    # summary: largest fade, 3-sigma fade sensitivity, and the chance that random plates all miss a Gaia-like dip
    det = [p for p in o["plates"] if p["phot"]["detected"]]
    f = o["n_dip_transits"] / o["n_transits_clean"]
    o["summary"] = dict(
        n_plates=len(o["plates"]), n_detected=len(det),
        years=f"{min(p['date'][:4] for p in o['plates'])}-{max(p['date'][:4] for p in o['plates'])}",
        max_dm=max(p["phot"]["dm"] for p in det), max_dm_sigma=round(max(p["phot"]["dm"] / p["phot"]["err"] for p in det), 1),
        fade_3sigma_range=[round(min(3 * p["phot"]["err"] for p in det), 2), round(max(3 * p["phot"]["err"] for p in det), 2)],
        n_fainter_than_0p3=sum(p["phot"]["dm"] - p["phot"]["err"] > 0.3 for p in det),
        gaia_dip_fraction=round(f, 3), p_all_plates_miss=round((1 - f) ** len(o["plates"]), 2),
        dip_depth_mag_detectable=[bool(p["expected_from_gaia"] + o["max_delta_g"] < p["phot"]["limit_3sigma"]) for p in o["plates"]])
    print(f"  summary {o['summary']}")
    for p in o["plates"]:
        print(f"    {p['label']}: checks {p['phot']['checks']}")
    return o


def main():
    objs = load_objects()
    out = {n: run(n, o) for n, o in objs.items()}
    (HERE / "plate_photometry.json").write_text(json.dumps(out, indent=1))
    cols = ["object", "dr4_source_id", "series", "label", "plateid", "date", "decimal_year", "exposure_min",
            "emulsion", "filter", "band", "detected", "snr", "mag", "err", "limit_3sigma", "expected_catalogue",
            "expected_from_gaia", "dm", "dm_limit", "n_comp", "gaia_G_dm", "gaia_G_err"]
    with open(HERE / "plate_photometry.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for n, o in out.items():
            for p in o["plates"]:
                s, gg = p["phot"], p["gaia_G_check"]
                wr.writerow([n, o["dr4_source_id"], p["series"], p["label"], p["plateid"], p["date"], p["decimal_year"],
                             p["exposure_min"], p["emulsion"], p["filter"], p["band"], s["detected"], s["snr"],
                             s["mag"], s["err"], s["limit_3sigma"], p["expected_catalogue"], p["expected_from_gaia"],
                             s["dm"], s["dm_limit"], s["n_comp"], gg["dm"], gg["err"]])


if __name__ == "__main__":
    main()
