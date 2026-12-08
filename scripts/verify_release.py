from __future__ import annotations

import csv
import hashlib
import json
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sha256_manifest(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip().split()[0]


def verify_checksums() -> None:
    prereg_actual = sha256_file(ROOT / "PREREG_v1.1.yaml")
    prereg_expected = read_sha256_manifest(ROOT / "PREREG_v1.1.sha256")
    assert prereg_actual == prereg_expected, f"PREREG_v1.1.yaml SHA-256 mismatch: {prereg_actual} != {prereg_expected}"

    receipt = json.loads((ROOT / "verify/gate2_controls_receipt.json").read_text(encoding="utf-8"))
    assert receipt["prereg_v1_sha256"] == prereg_actual, "gate2_controls_receipt.json prereg SHA-256 mismatch"
    assert receipt["gate2_pass"] is True, "gate2_controls_receipt.json gate2_pass is not true"

    ranking_actual = sha256_file(ROOT / "verify/frozen_dr4_ranking.csv")
    ranking_expected = read_sha256_manifest(ROOT / "verify/frozen_dr4_ranking.sha256")
    assert ranking_actual == ranking_expected, f"frozen_dr4_ranking.csv SHA-256 mismatch: {ranking_actual} != {ranking_expected}"
    print(f"[OK] SHA-256 checksums verified (PREREG_v1.1={prereg_actual[:12]}..., frozen_ranking={ranking_actual[:12]}...)")


def verify_controls_and_calibration() -> None:
    with (ROOT / "verify/gate2_controls_table.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 18, f"Expected 18 Gate 2 controls, got {len(rows)}"
    pos_wd = [r for r in rows if r["control_role"] == "positive_wd" and r["survives_all_gates"] == "True"]
    req_wd = [r for r in rows if r["control_role"] == "positive_wd" and r["required_recovery"] == "True"]
    req_wd_hit = [r for r in req_wd if r["survives_all_gates"] == "True"]
    pos_ms = [r for r in rows if r["control_role"] == "positive_ms_giant" and r["survives_all_gates"] == "True"]
    neg_fp = [r for r in rows if r["control_role"] == "negative_post2020" and r["survives_all_gates"] == "True"]
    assert len(req_wd) == 5 and len(req_wd_hit) == 5, f"Expected 5/5 required Gate 2 debris WDs, got {len(req_wd_hit)}/{len(req_wd)}"
    assert len(pos_wd) == 6, f"Expected 6/11 recovered Gate 2 debris WDs, got {len(pos_wd)}"
    assert len(pos_ms) == 3, f"Expected 3 recovered Gate 2 MS/giant dippers, got {len(pos_ms)}"
    assert len(neg_fp) == 0, f"Expected 0 negative-control false positives, got {len(neg_fp)}"

    g3 = json.loads((ROOT / "verify/gate3_calibration_summary.json").read_text(encoding="utf-8"))
    assert g3["flip_test_nonvar_n"] == 499, f"Expected 499 Gate 3 cadences, got {g3['flip_test_nonvar_n']}"
    assert g3["flip_test_nonvar_fp"] == 0, f"Expected 0 nonvariable flip FPs, got {g3['flip_test_nonvar_fp']}"
    assert g3["shuffled_lc_trials"] == 1000 and g3["shuffled_lc_fp"] == 0, "Shuffled LC FP check failed"
    with (ROOT / "verify/gate3_completeness_grid.csv").open(encoding="utf-8") as fh:
        grid_rows = list(csv.DictReader(fh))
    total_inj = sum(int(r["n_injections"]) for r in grid_rows)
    assert total_inj == 16800, f"Expected 16,800 Gate 3 injections, got {total_inj}"
    print(f"[OK] Gate 2 controls (5/5 required, 6/11 known debris WDs, 3/3 MS/giants, 0/4 neg FPs) & Gate 3 ({g3['flip_test_nonvar_n']} cadences, {total_inj:,} injections, 0 FPs)")


def verify_candidates_and_ruled_out() -> None:
    with (ROOT / "verify/silver_wd_candidates.csv").open(encoding="utf-8") as fh:
        silver = list(csv.DictReader(fh))
    assert len(silver) == 4, f"Expected 4 Silver WDs, got {len(silver)}"
    silver_ids = {int(r["source_id"]) for r in silver}

    with (ROOT / "verify/corroborated_survivors.csv").open(encoding="utf-8") as fh:
        corr = {int(r["source_id"]): r for r in csv.DictReader(fh)}
    dossier = {int(d["source_id"]): d for d in json.loads((ROOT / "verify/top15_forensic_dossier.json").read_text(encoding="utf-8"))}

    for r in silver:
        sid = int(r["source_id"])
        assert sid in corr and sid in dossier, f"Silver WD {sid} missing from verification artifacts"
        c = corr[sid]
        d = dossier[sid]
        assert abs(float(r["max_delta_g_mag"]) - float(c["max_delta_g_med"])) < 1e-4, f"dG mismatch on {sid}"
        assert abs(float(r["dip_span_days"]) - float(c["dip_span_days_a"])) < 0.05, f"span mismatch on {sid}"
        assert int(r["n_dip_transits"]) == int(c["n_dip_transits_a"]), f"n_dip_transits mismatch on {sid}"
        assert int(r["n_dip_visits"]) == int(c["n_dip_vis_periods_a"]), f"n_dip_visits mismatch on {sid}"
        gal_l = float(r["gal_l_deg"])
        expected_erass1 = False if gal_l > 180.0 else "outside_footprint"
        assert d["erass1_xray_match"] == expected_erass1, f"eRASS1 footprint/match check failed on {sid}"
        assert r["erass1_xray"] == str(expected_erass1), f"silver CSV eRASS1 check failed on {sid}"
        assert d["rosat_xray_match"] is False and r["rosat_xray"] == "False", f"ROSAT X-ray check failed on {sid}"

    with (ROOT / "verify/gate2_controls_table.csv").open(encoding="utf-8") as fh:
        pos_wd_ctrl_ids = {int(r["source_id"]) for r in csv.DictReader(fh) if r["control_role"] == "positive_wd"}

    with (ROOT / "verify/RULED_OUT.csv").open(encoding="utf-8") as fh:
        ruled = list(csv.DictReader(fh))
    assert len(ruled) == 277, f"Expected 277 ruled-out rows, got {len(ruled)}"
    ruled_ids = {int(r["source_id"]) for r in ruled}
    assert silver_ids.isdisjoint(ruled_ids), f"Silver WD overlaps RULED_OUT.csv: {silver_ids & ruled_ids}"
    assert pos_wd_ctrl_ids.isdisjoint(ruled_ids), f"Known debris WD control overlaps RULED_OUT.csv: {pos_wd_ctrl_ids & ruled_ids}"
    print(f"[OK] 4 Silver WDs cross-checked against corroborated_survivors.csv & dossier; RULED_OUT.csv ({len(ruled)} rows, 0 overlap)")


def verify_archival_followup() -> None:
    followup = json.loads((ROOT / "verify/archival_followup_summary.json").read_text(encoding="utf-8"))
    cands = followup["candidates"]
    expected_sids = {"5266565932888683904", "5411745104625657344", "1211746751082986880", "2212797391765189760"}
    assert set(cands.keys()) == expected_sids, f"Archival followup keys mismatch: {set(cands.keys())}"
    for sid, entry in cands.items():
        falsif = entry["falsification_check"]
        assert falsif["falsification_triggered_ge2_flat"] is False, f"Falsification triggered on {sid}"
        assert entry["sparcl_spectroscopy"]["n_spectra_within_7p2_arcsec"] == 0, f"Unexpected SPARCL spectrum on {sid}"
    j0646 = cands["5266565932888683904"]["falsification_check"]
    assert j0646["n_in_core_dip_window_5d"] == 5 and j0646["n_in_window_dq_zero_verified"] == 5, "Expected 5/5 DQ=0 core-window DECam frames on J0646-7107"
    assert j0646["n_in_window_confirmed_dim_ge0p20mag_5sig"] == 5, "Expected 5 confirmed >=5sig DECam dip frames on J0646-7107"
    j0954 = cands["5411745104625657344"]["falsification_check"]
    assert j0954["n_in_core_dip_window_5d"] == 5 and j0954["n_in_near_dip_window_20d"] == 7, "Expected 5 core + 2 near-window epochs on J0954-4540"
    assert j0954["n_in_window_dq_zero_verified"] == 6, "Expected 6/7 DQ=0/flags=0 epochs on J0954-4540"
    assert j0954["n_in_window_confirmed_dim_ge0p20mag_5sig"] == 5, "Expected 5 confirmed >=5sig DECam+SkyMapper dip epochs on J0954-4540"
    assert (ROOT / "figures/silver_multitelescope_confirmation.png").exists(), "Missing multi-telescope confirmation figure"
    print("[OK] Archival DECam/SkyMapper/PS1/SPARCL verification summary & confirmation figure validated (0 falsification triggers)")


def verify_syntax() -> None:
    py_files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
    print(f"[OK] py_compile passed on {len(py_files)} Python files")


def main() -> None:
    verify_checksums()
    verify_controls_and_calibration()
    verify_candidates_and_ruled_out()
    verify_archival_followup()
    verify_syntax()
    print("ALL RELEASE INTEGRITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
