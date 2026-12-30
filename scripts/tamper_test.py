"""32 adversarial tamper tests for PC-1483.

Each test mutates a critical invariant, mathematical sign, contour parameter,
data artifact, manifest SHA-256, audit schema, or Python optimization guard
in an isolated temporary copy (or subprocess) and asserts that verification
REJECTS the tampering.

Refuses optimized Python (-O / PYTHONOPTIMIZE) with exit code 2.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_qc import REPO_ROOT, refuse_optimized_python  # noqa: E402

refuse_optimized_python()


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _check_json_invariants(data_dir: pathlib.Path) -> None:
    t1 = json.loads((data_dir / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((data_dir / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((data_dir / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((data_dir / "results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((data_dir / "results_t5.json").read_text(encoding="utf-8"))
    aud = json.loads((data_dir / "audit_report.json").read_text(encoding="utf-8"))

    # T1 invariants
    assert t1["dps"] == 80
    assert t1["symbolic"]["euler_lagrange_residual"] == "0"
    assert t1["symbolic"]["on_shell_action_matches_2402"] is True
    assert t1["symbolic"]["airy_wdw_reduction_exact"] is True
    assert t1["symbolic"]["wkb_exponent_equals_S_over_2hbar"] is True
    assert len(t1["symbolic"]["saddles"]) == 4
    s_pp = [s for s in t1["symbolic"]["saddles"] if s["c1"] == 1 and s["c2"] == 1][0]
    assert "negative (LV)" in s_pp["Re_iS_sign"]
    s_pm = [s for s in t1["symbolic"]["saddles"] if s["c1"] == 1 and s["c2"] == -1][0]
    assert "positive (HH)" in s_pm["Re_iS_sign"]
    assert float(t1["exact_airy_propagators"]["G_causal_ray_err_12"]) < 1e-50
    assert float(t1["symbolic"]["tensor_perturbation_checks"][0]["N4_Re_iS2_at_u10_H1"]) < 0
    assert float(t1["symbolic"]["tensor_perturbation_checks"][0]["N1_Re_iS2_at_u10_H1"]) > 0
    assert len(t1["two_vacuum_table"]) == 4
    assert float(t1["two_vacuum_table"][0]["ln_J1_over_J2_LV_leading"]) > 0
    assert float(t1["two_vacuum_table"][0]["ln_J1_over_J2_HH_leading"]) < 0

    # T2 invariants
    assert t2["dps"] == 80
    assert len(t2["thimbles"]) == 7
    assert float(t2["gamma0_resurgence"]["cancellation_rel_err"]) < 1e-40
    assert float(t2["gamma0_resurgence"]["lateral_borel_S0p_minus_S0m_rel_err"]) < 1e-35
    assert float(t2["lhp_open_question"]["wdw_residual_rel"]) < 1e-45
    assert float(t2["lhp_open_question"]["continuity_gap_pm1e10_rel"]) < 1e-7
    assert t2["lhp_open_question"]["theta0_is_real_up_to_phase_pi_over_2"] is True

    # T3 invariants
    assert t3["robin"]["q_sol_satisfies_EOM_and_BC"] is True
    assert t3["robin"]["all_4_saddles_verified"] is True
    assert t3["robin"]["r_max_limit_large_q1"] == "3"
    assert t3["robin"]["upper_saddle_weight_formula_verified"] is True
    assert t3["robin"]["mixed_regime_example"]["no_saddle_gives_exp_minus_S2_for_vac2"] is True
    assert abs(float(t3["robin"]["mixed_regime_example"]["vac2_N1_coeff_of_S2"]) - (-87.0 / 256.0)) < 1e-12
    ln_mix_t3 = float(t3["robin"]["mixed_regime_example"]["ln_J1_over_J2_mixed_if_N1_dominates"])
    assert abs(ln_mix_t3 - (103.0 / 8.0) * (3.141592653589793 ** 2)) < 1e-9
    assert float(t3["robin"]["mixed_regime_example"]["ln_J1_over_J2_pure_HH"]) < ln_mix_t3 < float(
        t3["robin"]["mixed_regime_example"]["ln_J1_over_J2_pure_LV"]
    )
    assert t3["neumann_2402_sec4"]["eq30_exact_match"] is True
    assert t3["neumann_2402_sec4"]["eq31_exact_match"] is True
    assert t3["neumann_2402_sec4"]["universal_across_all_H_i"] is True
    assert float(t3["neumann_2402_sec4"]["eq38_borel_laplace_rel_err"]) < 1e-45

    # T4 invariants
    assert t4["fR_wald"]["c2_drops_out_of_trace_EOM"] is True
    assert t4["fR_wald"]["c2_cancels_in_S2_minus_S1"] is True
    assert t4["fR_wald"]["SE_equals_minus_SWald_exact_identity"] is True
    assert t4["gauss_bonnet_4d"]["chi_S4"] == 2
    assert t4["gauss_bonnet_4d"]["chi_B4"] == 1
    assert t4["gauss_bonnet_4d"]["gb_cancels_in_two_vacuum_S4_ratio"] is True
    assert t4["gauss_bonnet_4d"]["critical_alpha_GB_Lambda_zero_crossing"] == "-3/4"

    # T5 invariants
    assert t5["rate_equation"]["eq84_exact_match"] is True
    assert t5["rate_equation"]["swampy_limit_sensitivity"] == 1
    assert float(t5["rate_equation"]["m5_inv_min_entry"]) > 0
    assert float(t5["rate_equation"]["m5_neumann_80term_err"]) < 1e-50
    assert t5["etw_and_cdl"]["boundary_correction_is_2x_bos"] is True
    assert t5["etw_and_cdl"]["cdl_eq22_mink_matches_Sf_with_lhopital"] is True
    assert abs(float(t5["etw_and_cdl"]["mixed_Robin_params_S1_20_S2_40"]["f_W2"]) - 31.0 / 32.0) < 1e-12
    assert abs(float(t5["etw_and_cdl"]["mixed_Robin_params_T3_S2_over_S1_16"]["f_W2"]) - (-87.0 / 256.0)) < 1e-12
    assert t5["etw_and_cdl"]["phase_diagram_S1_20_S2_40"][0]["mixed_Robin"]["winner"] == "vac2"

    # Audit invariants (strictly no hardcoded verified/confirmed booleans; AUD-10 withdrawn!)
    assert aud["checked_by_calculation_count"] >= 10
    assert aud["manual_reading_only_count"] >= 20
    assert all(item["id"] != "AUD-10" for item in aud["checked_by_calculation"])
    for item in aud["checked_by_calculation"]:
        assert "verified" not in item and "confirmed" not in item
        expected_flag = bool(float(item["rel_diff"]) > float(item["tolerance"]))
        assert item["flagged"] is expected_flag


def _verify_manifest(repo_root: pathlib.Path, manifest_path: pathlib.Path) -> None:
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, info in m["files"].items():
        p = repo_root / rel
        assert p.is_file(), f"Missing manifest file {rel}"
        assert _sha256(p) == info["sha256"], f"SHA mismatch {rel}"
        assert p.stat().st_size == info["size"], f"Size mismatch {rel}"


def run_all_tamper_tests() -> tuple[int, int, list[dict[str, str]]]:
    data_src = REPO_ROOT / "data"
    # Baseline must pass before tampering
    _check_json_invariants(data_src)

    results: list[dict[str, str]] = []

    def expect_reject(tid: str, desc: str, fn) -> None:
        rejected = False
        try:
            fn()
        except Exception:
            rejected = True
        if not rejected:
            raise AssertionError(f"Tamper test FAILED to reject: {tid} ({desc})")
        results.append({"id": tid, "description": desc, "status": "REJECTED"})

    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp) / "data"
        shutil.copytree(data_src, td)

        def mutate(fname: str, mut_fn) -> None:
            p = td / fname
            orig = p.read_text(encoding="utf-8")
            try:
                obj = json.loads(orig)
                mut_fn(obj)
                p.write_text(json.dumps(obj), encoding="utf-8")
                _check_json_invariants(td)
            finally:
                p.write_text(orig, encoding="utf-8")

        # 1-6: T1 tampers
        expect_reject("TM-01", "T1 wrong dps=53", lambda: mutate("results_t1.json", lambda o: o.__setitem__("dps", 53)))
        expect_reject("TM-02", "T1 nonzero EL residual", lambda: mutate("results_t1.json", lambda o: o["symbolic"].__setitem__("euler_lagrange_residual", "1")))
        expect_reject("TM-03", "T1 flipped N_{+,+} sign to HH", lambda: mutate("results_t1.json", lambda o: [s for s in o["symbolic"]["saddles"] if s["c1"] == 1 and s["c2"] == 1][0].__setitem__("Re_iS_sign", "positive (HH)")))
        expect_reject("TM-04", "T1 ray contour non-invariance", lambda: mutate("results_t1.json", lambda o: o["exact_airy_propagators"].__setitem__("G_causal_ray_err_12", "1e-5")))
        expect_reject("TM-05", "T1 flipped tensor N4 stability sign", lambda: mutate("results_t1.json", lambda o: o["symbolic"]["tensor_perturbation_checks"][0].__setitem__("N4_Re_iS2_at_u10_H1", "5.0")))
        expect_reject("TM-06", "T1 flipped two-vacuum LV ratio sign", lambda: mutate("results_t1.json", lambda o: o["two_vacuum_table"][0].__setitem__("ln_J1_over_J2_LV_leading", "-10.0")))

        # 7-11: T2 tampers
        expect_reject("TM-07", "T2 missing Stokes case", lambda: mutate("results_t2.json", lambda o: o["thimbles"].pop("region_iii_theta_pos")))
        expect_reject("TM-08", "T2 failed resurgence cancellation", lambda: mutate("results_t2.json", lambda o: o["gamma0_resurgence"].__setitem__("cancellation_rel_err", "1e-3")))
        expect_reject("TM-09", "T2 failed lateral Borel discontinuity", lambda: mutate("results_t2.json", lambda o: o["gamma0_resurgence"].__setitem__("lateral_borel_S0p_minus_S0m_rel_err", "1e-3")))
        expect_reject("TM-10", "T2 nonzero LHP WDW residual", lambda: mutate("results_t2.json", lambda o: o["lhp_open_question"].__setitem__("wdw_residual_rel", "1e-4")))
        expect_reject("TM-11", "T2 broken LHP continuity", lambda: mutate("results_t2.json", lambda o: o["lhp_open_question"].__setitem__("continuity_gap_pm1e10_rel", "0.1")))

        # 12-16: T3 tampers
        expect_reject("TM-12", "T3 broken Robin BC", lambda: mutate("results_t3.json", lambda o: o["robin"].__setitem__("q_sol_satisfies_EOM_and_BC", False)))
        expect_reject("TM-13", "T3 wrong large-q1 S2/S1 limit (2 instead of 3)", lambda: mutate("results_t3.json", lambda o: o["robin"].__setitem__("r_max_limit_large_q1", "2")))
        expect_reject("TM-14", "T3 corrupted mixed-Robin exponent (old bogus 335.57)", lambda: mutate("results_t3.json", lambda o: o["robin"]["mixed_regime_example"].__setitem__("ln_J1_over_J2_mixed_if_N1_dominates", "335.5665496370381930")))
        expect_reject("TM-15", "T3 broken Neumann Eq. (31) identity", lambda: mutate("results_t3.json", lambda o: o["neumann_2402_sec4"].__setitem__("eq31_exact_match", False)))
        expect_reject("TM-16", "T3 broken Eq. (38) Borel-Laplace error", lambda: mutate("results_t3.json", lambda o: o["neumann_2402_sec4"].__setitem__("eq38_borel_laplace_rel_err", "1e-2")))

        # 17-20: T4 tampers
        expect_reject("TM-17", "T4 wrong R^2 cancellation flag", lambda: mutate("results_t4.json", lambda o: o["fR_wald"].__setitem__("c2_cancels_in_S2_minus_S1", False)))
        expect_reject("TM-18", "T4 broken SE = -SWald identity", lambda: mutate("results_t4.json", lambda o: o["fR_wald"].__setitem__("SE_equals_minus_SWald_exact_identity", False)))
        expect_reject("TM-19", "T4 wrong Euler char chi(S^4)=1", lambda: mutate("results_t4.json", lambda o: o["gauss_bonnet_4d"].__setitem__("chi_S4", 1)))
        expect_reject("TM-20", "T4 wrong GB critical zero-crossing", lambda: mutate("results_t4.json", lambda o: o["gauss_bonnet_4d"].__setitem__("critical_alpha_GB_Lambda_zero_crossing", "-1/2")))

        # 21-24: T5 tampers
        expect_reject("TM-21", "T5 negative M^-1 entry", lambda: mutate("results_t5.json", lambda o: o["rate_equation"].__setitem__("m5_inv_min_entry", "-0.001")))
        expect_reject("TM-22", "T5 diverged Neumann series", lambda: mutate("results_t5.json", lambda o: o["rate_equation"].__setitem__("m5_neumann_80term_err", "1e-2")))
        expect_reject("TM-23", "T5 wrong ETW Boundary/BoS factor", lambda: mutate("results_t5.json", lambda o: o["etw_and_cdl"].__setitem__("boundary_correction_is_2x_bos", False)))
        expect_reject("TM-24", "T5 broken CdL Minkowski limit", lambda: mutate("results_t5.json", lambda o: o["etw_and_cdl"].__setitem__("cdl_eq22_mink_matches_Sf_with_lhopital", False)))

        # 25-26: Audit schema tampers
        expect_reject("TM-25", "Audit forbidden hardcoded verified boolean", lambda: mutate("audit_report.json", lambda o: o["checked_by_calculation"][0].__setitem__("verified", True)))
        expect_reject("TM-26", "Audit flipped flagged boolean", lambda: mutate("audit_report.json", lambda o: o["checked_by_calculation"][0].__setitem__("flagged", not o["checked_by_calculation"][0]["flagged"])))

        # 27-28: Manifest SHA-256 and missing file tampers
        fake_root = pathlib.Path(tmp) / "mroot"
        fake_root.mkdir()
        (fake_root / "a.txt").write_text("clean", encoding="utf-8")
        mf = fake_root / "manifest.json"
        mf.write_text(
            json.dumps({"files": {"a.txt": {"sha256": _sha256(fake_root / "a.txt"), "size": 5}}}),
            encoding="utf-8",
        )
        _verify_manifest(fake_root, mf)

        def tamper_sha() -> None:
            (fake_root / "a.txt").write_text("dirty", encoding="utf-8")
            try:
                _verify_manifest(fake_root, mf)
            finally:
                (fake_root / "a.txt").write_text("clean", encoding="utf-8")

        def tamper_missing() -> None:
            (fake_root / "a.txt").unlink()
            try:
                _verify_manifest(fake_root, mf)
            finally:
                (fake_root / "a.txt").write_text("clean", encoding="utf-8")

        expect_reject("TM-27", "Manifest SHA-256 mismatch on mutated byte", tamper_sha)
        expect_reject("TM-28", "Manifest missing file", tamper_missing)

        # 29-30: -O and PYTHONOPTIMIZE=1 must be refused with exit code 2!
        def tamper_dash_O() -> None:
            p = subprocess.run(
                [sys.executable, "-O", "-B", str(REPO_ROOT / "scripts" / "check_all.py")],
                capture_output=True,
                text=True,
            )
            if p.returncode == 2:
                raise RuntimeError("Properly refused python3 -O with exit 2")

        def tamper_pyopt() -> None:
            env = dict(os.environ)
            env["PYTHONOPTIMIZE"] = "1"
            p = subprocess.run(
                ["bash", str(REPO_ROOT / "verify.sh")],
                capture_output=True,
                text=True,
                env=env,
            )
            if p.returncode == 2:
                raise RuntimeError("Properly refused PYTHONOPTIMIZE=1 with exit 2")

        expect_reject("TM-29", "python3 -O refused with exit 2", tamper_dash_O)
        expect_reject("TM-30", "PYTHONOPTIMIZE=1 refused with exit 2", tamper_pyopt)
        expect_reject("TM-31", "T3 wrong vac2 upper-saddle coeff (-1 instead of -87/256)", lambda: mutate("results_t3.json", lambda o: o["robin"]["mixed_regime_example"].__setitem__("vac2_N1_coeff_of_S2", "-1.0")))
        expect_reject("TM-32", "T5 wrong mixed-Robin winner (vac1 instead of vac2 at S1=20,S2=40,W1=1.5)", lambda: mutate("results_t5.json", lambda o: o["etw_and_cdl"]["phase_diagram_S1_20_S2_40"][0]["mixed_Robin"].__setitem__("winner", "vac1")))

    return len(results), len(results), results


def main() -> None:
    passed, total, details = run_all_tamper_tests()
    out = {"passed": passed, "total": total, "tests": details}
    out_path = REPO_ROOT / "data" / "tamper_report.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"TAMPER OK: {passed}/{total} rejected")


if __name__ == "__main__":
    main()
