from __future__ import annotations

import re
import time
import threading
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd
import requests

BASE_URL = "https://cdn.gea.esac.esa.int/Gaia/gdr4"
REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_CACHE_DIR = REPO_ROOT / "data" / "manifests"
REGION_RE = re.compile(r"region=([0-9A-B]+)/")

_thread_local = threading.local()


def get_duckdb_conn(threads: int = 1) -> duckdb.DuckDBPyConnection:
    conn = getattr(_thread_local, "conn", None)
    if conn is None:
        conn = duckdb.connect()
        try:
            conn.execute("LOAD httpfs;")
        except Exception:
            conn.execute("INSTALL httpfs; LOAD httpfs;")
        conn.execute(
            f"SET http_retries = 5; SET http_retry_wait_ms = 400; "
            f"SET threads = {int(threads)}; SET enable_progress_bar = false;"
        )
        _thread_local.conn = conn
    return conn


def source_id_to_hpx12_str(source_id: int) -> str:
    h = int(source_id) >> 35
    face = h >> 24
    rem = h & ((1 << 24) - 1)
    digits = []
    for _ in range(12):
        digits.append(str(rem & 3))
        rem >>= 2
    return f"{face:X}" + "".join(reversed(digits))


def hpx_region_center_and_radius(reg: str) -> tuple[float, float, float]:
    """Exact nested HEALPix region string (e.g. '92310') -> (ra_deg, dec_deg, conservative_radius_deg)."""
    import math

    face = int(reg[0], 16)
    digits = [int(c) for c in reg[1:]]
    nside = 1 << len(digits)
    ix = 0
    iy = 0
    for d in digits:
        ix = (ix << 1) | (d & 1)
        iy = (iy << 1) | ((d >> 1) & 1)
    u = (ix + 0.5) / nside
    v = (iy + 0.5) / nside
    jrll = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
    jpll = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7]
    t_f = jrll[face] - (u + v)
    if t_f < 1.0:
        z = 1.0 - (t_f ** 2) / 3.0
        phi = (math.pi / 4.0) * (jpll[face] + (u - v) / max(1e-9, t_f))
    elif t_f > 3.0:
        s = 4.0 - t_f
        z = -1.0 + (s ** 2) / 3.0
        phi = (math.pi / 4.0) * (jpll[face] + (u - v) / max(1e-9, s))
    else:
        z = (2.0 / 3.0) * (2.0 - t_f)
        phi = (math.pi / 4.0) * (jpll[face] + (u - v))
    ra = math.degrees(phi) % 360.0
    dec = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    rad = 75.0 / nside
    return ra, dec, rad


def region_overlaps_ra_range(reg: str, ra_min: float, ra_max: float) -> bool:
    import math

    ra, dec, rad = hpx_region_center_and_radius(reg)
    if abs(dec) + rad >= 85.0:
        return True
    half_ra = min(180.0, rad / max(0.08, math.cos(math.radians(abs(dec)))))
    # Check cyclic overlap with [ra_min, ra_max]
    for shift in (-360.0, 0.0, 360.0):
        lo = ra - half_ra + shift
        hi = ra + half_ra + shift
        if hi >= ra_min and lo <= ra_max:
            return True
    return False


class TableManifest:
    def __init__(self, remote_prefix: str) -> None:
        self.remote_prefix = remote_prefix.strip("/")
        self.name = self.remote_prefix.split("/")[-1]
        self.region_to_urls: dict[str, list[str]] = defaultdict(list)
        self.all_urls: list[str] = []
        self._load()

    def _load(self) -> None:
        MANIFEST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = MANIFEST_CACHE_DIR / f"{self.name}_MD5SUM.txt"
        if cache_path.exists():
            text = cache_path.read_text(encoding="utf-8")
        else:
            url = f"{BASE_URL}/{self.remote_prefix}/_MD5SUM.txt"
            resp = requests.get(url, timeout=45)
            resp.raise_for_status()
            text = resp.text
            cache_path.write_text(text, encoding="utf-8")

        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) != 2 or not parts[1].endswith(".parquet"):
                continue
            rel = parts[1].lstrip("./")
            full_url = f"{BASE_URL}/{self.remote_prefix}/{rel}"
            self.all_urls.append(full_url)
            m = REGION_RE.search(rel)
            if m:
                self.region_to_urls[m.group(1)].append(full_url)

    def urls_for_source_id(self, source_id: int) -> list[str]:
        if not self.region_to_urls:
            return list(self.all_urls)
        hpx = source_id_to_hpx12_str(source_id)
        for prefix_len in range(len(hpx), 0, -1):
            pref = hpx[:prefix_len]
            if pref in self.region_to_urls:
                return self.region_to_urls[pref]
        raise KeyError(
            f"No shard region matched source_id={source_id} (hpx={hpx}) in {self.remote_prefix}"
        )

    def urls_for_source_ids(self, source_ids: Iterable[int]) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for sid in source_ids:
            for u in self.urls_for_source_id(int(sid)):
                if u not in seen:
                    seen.add(u)
                    ordered.append(u)
        return ordered


def _query_one_group(args: tuple[list[str], list[int], str, int]) -> pd.DataFrame:
    urls, sids, columns, retries = args
    url_list_sql = "[" + ", ".join(f"'{u}'" for u in urls) + "]"
    sid_list_sql = ", ".join(str(s) for s in sids)
    sql = f"SELECT {columns} FROM read_parquet({url_list_sql}) WHERE source_id IN ({sid_list_sql})"
    last_exc: Exception | None = None
    for attempt in range(retries):
        con = duckdb.connect()
        try:
            try:
                con.execute("LOAD httpfs;")
            except Exception:
                con.execute("INSTALL httpfs; LOAD httpfs;")
            con.execute(
                "SET http_retries = 5; SET http_retry_wait_ms = 400; "
                "SET threads = 2; SET enable_progress_bar = false;"
            )
            return con.execute(sql).df()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
        finally:
            con.close()
    raise RuntimeError(f"CDN parquet query failed after {retries} attempts: {last_exc}")


def query_sources_from_table(
    remote_prefix: str,
    source_ids: Iterable[int],
    columns: str = "*",
    chunk_size: int = 16,
    max_workers: int = 8,
    retries: int = 3,
    verbose: bool = True,
) -> pd.DataFrame:
    unique_sids = sorted(set(int(x) for x in source_ids))
    if not unique_sids:
        return pd.DataFrame()

    manifest = TableManifest(remote_prefix)
    sid_by_url_group: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for sid in unique_sids:
        urls = tuple(manifest.urls_for_source_id(sid))
        sid_by_url_group[urls].append(sid)

    tasks: list[tuple[list[str], list[int], str, int]] = []
    batch_urls: list[str] = []
    batch_sids: list[int] = []
    for urls, sids in sid_by_url_group.items():
        if len(urls) >= chunk_size:
            for i in range(0, len(urls), chunk_size):
                tasks.append((list(urls[i : i + chunk_size]), sids, columns, retries))
            continue
        if batch_urls and len(batch_urls) + len(urls) > chunk_size:
            tasks.append((batch_urls, batch_sids, columns, retries))
            batch_urls = []
            batch_sids = []
        batch_urls.extend(urls)
        batch_sids.extend(sids)
    if batch_urls:
        tasks.append((batch_urls, batch_sids, columns, retries))

    if len(tasks) == 1 or max_workers <= 1:
        frames = [df for df in (_query_one_group(t) for t in tasks) if len(df) > 0]
    else:
        frames = []
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            futs = [pool.submit(_query_one_group, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                df = fut.result()
                done += 1
                if len(df) > 0:
                    frames.append(df)
                if verbose and (done % 10 == 0 or done == len(tasks)):
                    print(
                        f"    [{manifest.name}] {done}/{len(tasks)} shard-batches done",
                        flush=True,
                    )

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _tap_json_to_df(payload: dict) -> pd.DataFrame:
    data = payload.get("data", [])
    cols = [m["name"] for m in payload.get("metadata", [])]
    if not data:
        return pd.DataFrame(columns=cols)
    if isinstance(data[0], dict):
        return pd.DataFrame(data)
    return pd.DataFrame(data, columns=cols)


def query_ari_tap(adql: str, timeout: int = 300) -> pd.DataFrame:
    tap = "https://gaia.ari.uni-heidelberg.de/tap/sync"
    resp = requests.post(
        tap,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
        timeout=timeout,
    )
    resp.raise_for_status()
    return _tap_json_to_df(resp.json())


def query_ari_tap_async(adql: str, out_csv: Path, poll_interval: float = 3.0, max_wait_s: float = 1800.0) -> pd.DataFrame:
    """Submit a UWS async ADQL query to ARI/GAVO TAP (4h timeout, 10M row limit) and stream CSV to out_csv."""
    import xml.etree.ElementTree as ET

    base = "https://gaia.ari.uni-heidelberg.de/tap/async"
    resp = requests.post(
        base,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN", "QUERY": adql},
        allow_redirects=False,
        timeout=60,
    )
    if resp.status_code in (302, 303) and "Location" in resp.headers:
        job_url = resp.headers["Location"]
    else:
        resp.raise_for_status()
        job_url = resp.url

    t0 = time.time()
    phase = "PENDING"
    while time.time() - t0 < max_wait_s:
        p_resp = requests.get(f"{job_url}/phase", timeout=30)
        p_resp.raise_for_status()
        phase = p_resp.text.strip().upper()
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            err_txt = requests.get(f"{job_url}/error", timeout=30).text
            raise RuntimeError(f"ARI TAP async job {job_url} {phase}: {err_txt[:600]}")
        time.sleep(poll_interval)
    else:
        raise TimeoutError(f"ARI TAP async job {job_url} timed out in phase={phase}")

    res_xml = requests.get(f"{job_url}/results", timeout=30).text
    root = ET.fromstring(res_xml)
    result_url = None
    for el in root.iter():
        if el.tag.endswith("result"):
            for k, v in el.attrib.items():
                if k.endswith("href"):
                    result_url = v
                    break
    if not result_url:
        result_url = f"{job_url}/results/result"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(result_url, stream=True, timeout=300) as dl:
        dl.raise_for_status()
        with out_csv.open("wb") as fh:
            for chunk in dl.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    return pd.read_csv(out_csv)


def query_esa_tap_single(adql: str, timeout: int = 120) -> pd.DataFrame:
    """Strictly sequential single-query ESA TAP helper (<=1 concurrent)."""
    tap = "https://gea.esac.esa.int/tap-server/tap/sync"
    resp = requests.post(
        tap,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
        timeout=timeout,
    )
    resp.raise_for_status()
    return _tap_json_to_df(resp.json())
