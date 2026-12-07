from __future__ import annotations

import time
from io import StringIO

import pandas as pd
import requests

from src.gaia_cdn import REPO_ROOT


def fetch_strip_sync(strip_name: str, dec_min: float, dec_max: float, retries: int = 3) -> pd.DataFrame:
    out_csv = REPO_ROOT / "data" / "arm1" / f"wd_strip_{strip_name}.csv"
    if out_csv.exists():
        df = pd.read_csv(out_csv)
        print(f"  [{strip_name}] Cached ({len(df):,} WDs)", flush=True)
        return df
    q = f"""
SELECT
    source_id, ra, dec,
    parallax, parallax_error, tentative_parallax_bias,
    phot_g_mean_mag, bp_rp,
    ruwe, ipd_gof_harmonic_amplitude, ipd_frac_multi_peak,
    blended, unreliable_astrometry
FROM gaiadr4.gaia_source
WHERE dec >= {dec_min:.2f} AND dec < {dec_max:.2f}
  AND phot_g_mean_mag < 19.5
  AND parallax_error > 0
  AND parallax > 0
  AND parallax_over_error > 4.5
  AND bp_rp IS NOT NULL
  AND bp_rp BETWEEN -0.8 AND 1.8
  AND ruwe < 2.5
  AND (phot_g_mean_mag + 5.0 * LOG10(parallax / 100.0)) > 9.5
  AND (phot_g_mean_mag + 5.0 * LOG10(parallax / 100.0)) > (10.0 + 2.6 * bp_rp)
"""
    last_exc: Exception | None = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            print(f"  [{strip_name}] ESA TAP sync Dec [{dec_min}, {dec_max}) (attempt {attempt+1})...", flush=True)
            r = requests.post(
                "https://gea.esac.esa.int/tap-server/tap/sync",
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q},
                timeout=300,
            )
            r.raise_for_status()
            df = pd.read_csv(StringIO(r.text))
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_csv, index=False)
            print(f"  [{strip_name}] Saved {len(df):,} WDs in {time.time()-t0:.1f}s.", flush=True)
            return df
        except Exception as exc:
            last_exc = exc
            print(f"  [{strip_name}] Attempt {attempt+1} failed after {time.time()-t0:.1f}s: {exc}", flush=True)
            time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"Failed strip {strip_name}: {last_exc}")


def main() -> None:
    groups = {
        "mid_s": [("m30_m15", -30.0, -15.0), ("m15_00", -15.0, 0.0)],
        "mid_n": [("p00_p15", 0.0, 15.0), ("p15_p30", 15.0, 30.0)],
        "north": [("p30_p50", 30.0, 50.0), ("p50_p90", 50.0, 90.05)],
    }
    for grp_name, strips in groups.items():
        grp_csv = REPO_ROOT / "data" / "arm1" / f"wd_raw_{grp_name}.csv"
        if grp_csv.exists():
            print(f"[{grp_name}] Already assembled at {grp_csv}", flush=True)
            continue
        dfs = [fetch_strip_sync(sn, d0, d1) for sn, d0, d1 in strips]
        merged = pd.concat(dfs, ignore_index=True).drop_duplicates("source_id")
        merged.to_csv(grp_csv, index=False)
        print(f"[{grp_name}] Assembled {len(merged):,} WDs -> {grp_csv}", flush=True)


if __name__ == "__main__":
    main()
