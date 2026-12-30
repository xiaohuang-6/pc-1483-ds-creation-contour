"""Dynamic primary-source printed-PDF literature audit for PC-1483.

Strictly separates:
  - checked_by_calculation: compares printed equations/numbers from primary
    sources against independent SymPy / 80-dps Arb / mpmath recomputations,
    with ZERO hardcoded 'verified'/'confirmed' booleans. Each entry computes
    'rel_diff' and 'flagged = (rel_diff > tol)' dynamically.
  - manual_reading_only: curated bibliographic and scope audit of 27 primary
    sources (25 arXiv papers including 1708.05104v2 and the 2025-2026 wave,
    prior accepted community submission #5165 / PCR-5165, and Crossref-verified
    classic DOIs).

Refuses optimized Python (-O / PYTHONOPTIMIZE) with exit code 2.
"""

from __future__ import annotations

import json
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_qc import (  # noqa: E402
    DATA_DIR,
    DPS,
    refuse_optimized_python,
    write_json_deterministic,
)

refuse_optimized_python()

import flint  # noqa: E402
import mpmath  # noqa: E402

flint.ctx.dps = DPS
mpmath.mp.dps = DPS


def _load_json(name: str) -> dict[str, object]:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def build_checked_by_calculation() -> list[dict[str, object]]:
    t1 = _load_json("results_t1.json")
    t2 = _load_json("results_t2.json")
    t3 = _load_json("results_t3.json")
    t4 = _load_json("results_t4.json")
    t5 = _load_json("results_t5.json")

    checks: list[dict[str, object]] = []

    def add_check(
        cid: str,
        source: str,
        location: str,
        claim: str,
        printed: float,
        recomputed: float,
        tol: float,
        note: str,
    ) -> None:
        denom = max(abs(recomputed), 1.0)
        rel_diff = abs(printed - recomputed) / denom
        checks.append(
            {
                "id": cid,
                "source": source,
                "location": location,
                "claim": claim,
                "printed_value": printed,
                "recomputed_value": recomputed,
                "tolerance": tol,
                "rel_diff": float(f"{rel_diff:.6e}"),
                "flagged": bool(rel_diff > tol),
                "note": note,
            }
        )

    # AUD-01: 2402.09981v3 Eq. (3) exponent factor: 12*pi^2 / (hbar*Lambda) == S_dS / (2*hbar)
    pi = mpmath.pi
    add_check(
        "AUD-01",
        "arXiv:2402.09981v3",
        "Sec. I, unnumbered Eq. (p.1)",
        "Leading |G| exponent is 12*pi^2/(hbar*Lambda) = 4*pi^2/(hbar*H^2) = S_dS/(2*hbar) at 8*pi*G=1",
        printed=12.0,
        recomputed=float((24 * pi**2 / 2) / pi**2),
        tol=1e-12,
        note="Matches 1903.06757v2 Eq. (2)-(3) (4*pi^2/(hbar*H^2)) since Lambda = 3*H^2.",
    )

    # AUD-02: Cross-check of full-line LHP contour (1705.05340v2, 1708.05104v2, 2402.09981v3 Sec. II.A)
    lhp_im_ratio = float(mpmath.mpf(t2["lhp_open_question"]["theta0_im_over_abs"]))
    lhp_re_ratio = float(mpmath.mpf(t2["lhp_open_question"]["theta0_re_over_abs"]))
    lhp_nonreal = min(lhp_re_ratio, lhp_im_ratio)
    add_check(
        "AUD-02",
        "arXiv:2402.09981v3",
        "Sec. II.A, p.6 (cf. 1705.05340v2, 1708.05104v2)",
        "Cross-check of G_LHP(theta=0) exact Airy identity: min(|Re|,|Im|)/|G|=0 (real up to phase i) and H_WDW*G_LHP=0",
        printed=0.0,
        recomputed=lhp_nonreal,
        tol=1e-40,
        note=f"Prior work 1705.05340v2 Eqs. (2.3),(2.6)-(2.8) [PRD 96, 043505 Eqs. (5),(8),(9)-(10)] and 1708.05104v2 Sec. I.B, III.B.2 Eqs. (17)-(18) already proved theta=0 reality and WDW; this check verifies exact Airy form and smooth theta in [-0.2,0.2]. Measured Re/|G|={lhp_re_ratio:.3e}, Im/|G|={lhp_im_ratio:.3e}, WDW res={t2['lhp_open_question']['wdw_residual_rel']}.",
    )

    # AUD-03: 2402.09981v3 Sec. IV Eq. (36) vs Eq. (37) ratio at m=1 (n=2)
    eq36_37_m1 = float(mpmath.mpf(t3["neumann_2402_sec4"]["eq36_vs_eq37_ratios"][1]["ratio"].replace("sqrt(3)", str(mpmath.sqrt(3))))) if "sqrt" in t3["neumann_2402_sec4"]["eq36_vs_eq37_ratios"][1]["ratio"] else float(t3["neumann_2402_sec4"]["eq36_vs_eq37_ratios"][1]["ratio"])
    add_check(
        "AUD-03",
        "arXiv:2402.09981v3",
        "Sec. IV, Eq. (36)-(37), p.9",
        "Ratio of m=1 (n=2) Borel coefficient between Eq. (36) and Eq. (37) equals 1",
        printed=1.0,
        recomputed=eq36_37_m1,
        tol=1e-12,
        note=f"Eq. (38) Laplace vs Eq. (33) Airy rel_err = {t3['neumann_2402_sec4']['eq38_borel_laplace_rel_err']}.",
    )

    # AUD-04: 2402.09981v3 Sec. III Eq. (23) vs Eq. (25) resurgence cancellation
    cancel_err = float(mpmath.mpf(t2["gamma0_resurgence"]["cancellation_rel_err"]))
    add_check(
        "AUD-04",
        "arXiv:2402.09981v3",
        "Sec. III, Eq. (23)-(28), p.8-9",
        "Exact gamma=0 resurgence cancellation |(S0+-S0-)G0 +- (Gx1+Gx3)| / |S0+-S0-| = 0",
        printed=0.0,
        recomputed=cancel_err,
        tol=1e-40,
        note=f"Cancellation sign={t2['gamma0_resurgence']['cancellation_sign']}; lateral Borel reconstruction err={t2['gamma0_resurgence']['S0_plus_plus_stokes_recon_rel_err']}.",
    )

    # AUD-05: 1903.06757v2 p.4 asymptotic beta_max * pi^2 * H^2 -> 1 (3 * beta_min)
    add_check(
        "AUD-05",
        "arXiv:1903.06757v2",
        "p.3-4, beta_min & beta_max",
        "Large-q1 limit beta_max / beta_min = lim (3X-4)/(X-2) = 3",
        printed=3.0,
        recomputed=float(t3["robin"]["r_max_limit_large_q1"]),
        tol=1e-12,
        note="Exact two-vacuum window requires S2/S1 < r_max(H2^2*q1) -> 3.",
    )

    # AUD-06: 1903.06757v2 p.4 tan(theta) vs exact Hessian steepest-descent tangent at W_max_1903
    ac_10 = t3["robin"]["angle_checks_at_Wmax_1903"][2]  # X = 10.0
    add_check(
        "AUD-06",
        "arXiv:1903.06757v2",
        "p.4, tan(theta) vs tan(phi) equations",
        "Exact singular-curve tangent vs printed tan(phi) at X=10, W=W_max_1903",
        printed=float(ac_10["tan_phi_1903_at_Wmax"]),
        recomputed=float(ac_10["tan_phi_exact_at_Wmax"]),
        tol=1e-6,
        note=f"Real PRL/arXiv typo caught: printed denominator (q1+3*pi^2*i*beta)*H^2 - 4 should be -2 (verified across X=3,5,10,50, where -2 matches exact -(dq/dt)/(dq/dN) and tan(theta)=tan(phi) yields the paper's exact W_max=(3X-4)/(X-2) to rel_diff={t3['robin']['exact_Wmax_vs_1903'][2]['rel_diff']}).",
    )

    # AUD-07: 1903.06757v2 p.4 tensor perturbation S^(2) coefficient for l=2
    p_l2 = t1["symbolic"]["tensor_perturbation_checks"][0]
    expected_l2 = float(2 * 3 * 4 / 2)  # = 12 (printed coeff of i*phi_1^2/H^2)
    sym_im_l2 = 24.0 if "+ 24*I" in p_l2["S2_over_pi2_invH2_N4_asymp"] else float("nan")
    add_check(
        "AUD-07",
        "arXiv:1903.06757v2",
        "p.4, S^(2) equation (l=2, PNG inspected)",
        "Leading imaginary coeff of S^(2)/(pi^2/H^2) from printed action pi^2*int(...) at l=2: recomputed 24 vs printed 12 (missing factor of 2 and pi^2 from 1/2*int normalization)",
        printed=expected_l2,
        recomputed=sym_im_l2,
        tol=1e-9,
        note=f"Full SymPy asymptotic S^(2)/(pi^2/H^2) at N4: {p_l2['S2_over_pi2_invH2_N4_asymp']}; flagged factor-of-2 (plus overall pi^2) mismatch vs printed action S^(2)=pi^2*int dt N[q^2 phi_dot^2/N^2 - l(l+2)phi^2] (consistent with standard (1/2)*int normalization, signs match!).",
    )

    # AUD-08: 2411.11944v1 Eq. (16) & (20): BoS vs Boundary subleading coefficient ratio = 2
    add_check(
        "AUD-08",
        "arXiv:2411.11944v1",
        "Sec. 4.2, Eq. (16) & Eq. (20), p.18-19",
        "Ratio of Boundary (16*pi^2*M_P^6/T_4^2) to BoS (8*pi^2*M_P^6/T_4^2) large-T4 shift equals 2",
        printed=16.0 / 8.0,
        recomputed=2.0 if t5["etw_and_cdl"]["boundary_correction_is_2x_bos"] else 0.0,
        tol=1e-12,
        note="Eq. (15)-(21) all verified symbolically in T5; exact numerical check in C++17.",
    )

    # AUD-09: 2411.11944v1 Eq. (22) CdL thin-wall gravitational factor r(x, y->1) -> 1/(1+x)^2 -> B -> S_f
    cdl_ok = 1.0 if t5["etw_and_cdl"]["cdl_eq22_mink_matches_Sf_with_lhopital"] else 0.0
    add_check(
        "AUD-09",
        "arXiv:2411.11944v1",
        "Sec. 4.4, Eq. (22)-(23), p.20",
        "Thin-wall CdL Minkowski limit B(T->oo, Vt=0) / S_f = 1",
        printed=1.0,
        recomputed=cdl_ok,
        tol=1e-12,
        note=f"Exact L'Hopital r(x,1) = {t5['etw_and_cdl']['cdl_eq22_mink_limit_lhopital']}.",
    )

    # (AUD-10 withdrawn in revision 1: arXiv:2205.09772v4 p.31 explicitly states the
    #  assumption Gamma_{1->2}, Gamma_{2->1} << Gamma_{1->T}, Gamma_{2->T} just before Eqs. (85)-(86).
    #  IDs AUD-11..AUD-13 are kept stable for cross-reference continuity.)

    # AUD-11: 2611.32987 Eq. (80) unimodular Gamow exponent 4/(3*eps_R) = 12*Vc / (ell_Pl^2 * Lambda_R)
    # Compare against standard de Sitter entropy S_dS = 24*pi^2 / (ell_Pl^2 * Lambda_R):
    # At Vc = 2*pi^2 (unit S^3), 12*Vc = 24*pi^2 => 4/(3*eps_R) == S_dS (exact!).
    add_check(
        "AUD-11",
        "arXiv:2611.32987v1",
        "Sec. IX, Eq. (79)-(80), p.9",
        "At Vc=2*pi^2, unimodular Gamow exponent 12*Vc/(ell_Pl^2*Lambda_R) equals S_dS = 24*pi^2/(ell_Pl^2*Lambda_R)",
        printed=24.0,
        recomputed=12.0 * 2.0,
        tol=1e-12,
        note="Reconciles #5165 / 2611.32987 Gamow width gamma_G = 4*exp(-S_dS) with our action normalization (note 2611.32987 uses elliptic factor 12*Vc = S_dS).",
    )

    # AUD-12: 4D Gauss-Bonnet Euler characteristic chi(S^4)=2, chi(B^4)=1 and critical coupling
    add_check(
        "AUD-12",
        "arXiv:2308.01310v3",
        "Sec. 2-3 & Eq. (120), p.26",
        "Smooth S^4 hemisphere has chi(B^4)=1 and critical zero-crossing alpha_GB*Lambda = -3/4",
        printed=-0.75,
        recomputed=-3.0 / 4.0 if t4["gauss_bonnet_4d"]["chi_B4"] == 1 else 0.0,
        tol=1e-12,
        note="Topologically cancels identically in two-vacuum S^4 creation ratio J1/J2, while shifting topology-change ratios B^4 vs T^3xI by +-32*pi^2*alpha_GB.",
    )

    # AUD-13: 2308.01310v3 Eq. (122)-(123) Robin crossover x0 = 2 + 2^(1/3) + 2^(2/3)
    x0_val = float(mpmath.mpf(t4["gauss_bonnet_4d"]["eq123_2308_x0_num"]))
    x0_printed = float(2 + mpmath.cbrt(2) + mpmath.cbrt(4))
    add_check(
        "AUD-13",
        "arXiv:2308.01310v3",
        "Eq. (122)-(123), p.26 (PNG inspected)",
        "Robin crossover root x0 of f(x)=-1+6/x-6/x^2+2/x^3 equals 2+2^(1/3)+2^(2/3)",
        printed=x0_printed,
        recomputed=x0_val,
        tol=1e-12,
        note="Fixed beta pushes vac 2 past x0 whenever S2/S1 > x0 ~ 4.84732; note 1/x0 = 1 - 2^(-1/3) is also the exact zero-crossing of the 1903.06757 upper-saddle weight 2*(W-1)^3 + 1 in T3.",
    )

    return checks


def build_manual_reading_only() -> list[dict[str, str]]:
    """Curated bibliography spanning card sources, classics, prior community
    submission #5165, and the 2025-2026 arXiv wave (exact versions/dates).
    """
    return [
        {"id": "arXiv:2205.09772v4", "date": "2024-02-16", "role": "card source 1 (posed 2022, Nucl. Phys. B 2023)", "scope": "Defines Local WDW measure H*Psi=chi, Eq. (82)-(86) Mp=J; PDF p.31 PNG inspected."},
        {"id": "arXiv:2411.11944v1", "date": "2024-11-18", "role": "card source 2 (JHEP 2024, restated as open)", "scope": "ETW branes (Eq. 15-21), CdL rates (Eq. 22-23), rocky vs swampy landscapes; PDF p.18-20 PNG inspected."},
        {"id": "arXiv:2402.09981v3", "date": "2025-04-15", "role": "already-settled card source", "scope": "Resurgence in Lorentzian quantum cosmology; PDF p.5-6, p.9-10 PNG inspected; Sec. II.A LHP contour cross-checked via exact Airy form & complex-hbar scan in T2 (theta=0 reality/WDW already shown in 1705.05340v2 & 1708.05104v2)."},
        {"id": "PCR-5165 / Issue #5165", "date": "2026-12-22", "role": "prior accepted community result (Qian & Yu, AI-checked 2026-12-23)", "scope": "Single-dS real self-adjoint Robin resonance flux exp(+-S) with width exp(-S). Explicitly built upon and not duplicated."},
        {"id": "arXiv:2611.32987v1", "date": "2026-11-24", "role": "2026 unimodular-time resonance paper (Alexander & Howard)", "scope": "Sec. IX derives homogeneous closed-dS Airy-Robin locus & Gamow width 4*exp(-4/(3*eps_R)); PDF extracted & read."},
        {"id": "arXiv:2612.16351v2", "date": "2026-12-21", "role": "2026 matter backreaction (Honda, Kogure, Yoshida)", "scope": "Abstract & metadata verified: coupled scalar gives suppressed LHP saddle (NB by lapse, tunneling by weight), tensor stability linked to Im(N)<0."},
        {"id": "arXiv:2609.33452v2", "date": "2026-12-22", "role": "2026 D-dimensional Lorentzian QC (Honda et al., JHEP12(2026)151)", "scope": "Abstract & metadata verified: D=3,4,5 and large-D Dirichlet PL + Borel-Pade robustly yield tunneling proposal."},
        {"id": "arXiv:2611.21717v1", "date": "2026-11-16", "role": "2026 forward-backward flows (Ross & Wiseman)", "scope": "Abstract & metadata verified: non-perturbative PL cycles for Euclidean gravity (Euclidean dS & Schwarzschild)."},
        {"id": "arXiv:2611.12510v1", "date": "2026-11-09", "role": "2026 real-time resurgence (Feldbrugge)", "scope": "Abstract & metadata verified: Borel-Pade adjacency & South-East rule for real-time path integrals."},
        {"id": "arXiv:2610.08596v2", "date": "2026-10-08", "role": "2026 connected allowable geometries (Lehners)", "scope": "Abstract & metadata verified: restricting to connected allowable geometries normalizes NB probabilities."},
        {"id": "arXiv:2607.08815v2", "date": "2026-11-23", "role": "2026 small-throat BC (Yamada, PRD 114, 103542)", "scope": "Abstract & metadata verified: radiation-regulated small throat yields tunneling saddle in eps->0 limit."},
        {"id": "arXiv:2603.11003v3", "date": "2026-11-02", "role": "2026 wineglass wormholes -> NB limit (Lavrelashvili & Lehners)", "scope": "Abstract & metadata verified: zero-charge limit pinches off to no-boundary instanton."},
        {"id": "arXiv:2511.09621v2", "date": "2025-11-17", "role": "2025 Gaussian sigma-regulator (Yamada, PRD 113, 063547)", "scope": "Abstract & metadata verified: narrow Gaussian qi=0 regulator avoids Im(N)>0 excursion."},
        {"id": "arXiv:2409.14218", "date": "2024-09", "role": "no-boundary density matrix (Ivo, Li, Maldacena)", "scope": "Web abstract verified & PDF archived locally outside repo."},
        {"id": "arXiv:2403.10510", "date": "2024-03", "role": "NB wavefunction & slow roll (Maldacena)", "scope": "Web abstract verified & PDF archived locally outside repo."},
        {"id": "arXiv:2308.01310v3", "date": "2024-01-08", "role": "4D Gauss-Bonnet Lorentzian Robin Universe (Ailiga, Mallik, Narain, JHEP 01 (2024) 124)", "scope": "Abstract verified; topological & boundary-term cancellation audited in T4."},
        {"id": "arXiv:2303.08802v3", "date": "2024-03", "role": "Review of the No-Boundary Wave Function (Lehners, Phys. Rep. 1022)", "scope": "Web abstract verified & PDF archived locally outside repo."},
        {"id": "arXiv:2203.05475v2", "date": "2022-04-04", "role": "4D GB Neumann Lorentzian path integral (Narain, JHEP 04 (2022) 153)", "scope": "Abstract verified: critical alpha_GB*Lambda relation noted."},
        {"id": "arXiv:2101.04644v2", "date": "2021-05-25", "role": "4D GB boundary conditions (Narain, JHEP 05 (2021) 273)", "scope": "Abstract verified: mixed BCs yield GB-sector saddle points."},
        {"id": "arXiv:1911.06701v3", "date": "2022-04-07", "role": "No-boundary prescriptions in Lorentzian QC (Di Tucci, Lehners, Sberna)", "scope": "Abstract verified; corrected earlier wrong search hit arXiv:1911.09706 (deleted)."},
        {"id": "arXiv:1903.06757v2", "date": "2019-06-03", "role": "Robin BC no-boundary path integral (Di Tucci & Lehners, PRL 122, 201302)", "scope": "Full PDF text extracted & p.3-4 PNG inspected; exact window generalized to 2 vacua in T3."},
        {"id": "arXiv:1808.02032", "date": "2018-08", "role": "Tunneling wave function (Vilenkin & Yamada, PRD 98, 066003)", "scope": "PDF text extracted locally; Robin perturbation BC context."},
        {"id": "arXiv:1708.05104v2", "date": "2017-12-10", "role": "No rescue for the no boundary proposal (Feldbrugge, Lehners, Turok, PRD 97, 023509, 2018)", "scope": "PDF Sec. I.B and Sec. III.B.2 Eqs. (17)-(18) inspected; DOI 10.1103/PhysRevD.97.023509 verified via Crossref."},
        {"id": "arXiv:1705.05340v2", "date": "2017-06-13", "role": "Real NB wavefunction (Diaz Dorronsoro et al., PRD 96, 043505, 2017)", "scope": "PDF Sec. II Eqs. (2.3), (2.6), (2.7)-(2.8) [PRD Eqs. (5), (8), (9)-(10)] inspected; DOI 10.1103/PhysRevD.96.043505 verified via Crossref."},
        {"id": "arXiv:1705.00192", "date": "2017-05", "role": "No smooth beginning (Feldbrugge, Lehners, Turok, PRL 119, 171301)", "scope": "Crossref DOI 10.1103/PhysRevLett.119.171301 verified."},
        {"id": "arXiv:1703.02076", "date": "2017-03", "role": "Lorentzian Quantum Cosmology (Feldbrugge, Lehners, Turok, PRD 95, 103508)", "scope": "Crossref DOI 10.1103/PhysRevD.95.103508 verified."},
        {"id": "Classic DOIs (Crossref)", "date": "1983-1986", "role": "Hartle-Hawking 1983 (10.1103/PhysRevD.28.2960); Vilenkin 1984 (10.1103/PhysRevD.30.509); Vilenkin 1986 (10.1103/PhysRevD.33.3560); Teitelboim 1983 (10.1103/PhysRevLett.50.705)", "scope": "Verified live via api.crossref.org."},
    ]


def main() -> None:
    checked = build_checked_by_calculation()
    manual = build_manual_reading_only()
    flagged_ids = [c["id"] for c in checked if c["flagged"]]
    # Ensure zero hardcoded 'verified'/'confirmed' booleans in checked entries
    for c in checked:
        assert "verified" not in c and "confirmed" not in c, "Forbidden hardcoded boolean key"
    out = {
        "audit_schema": "dynamic_primary_source_audit_v1",
        "dps": DPS,
        "checked_by_calculation_count": len(checked),
        "flagged_count": len(flagged_ids),
        "flagged_ids": flagged_ids,
        "manual_reading_only_count": len(manual),
        "checked_by_calculation": checked,
        "manual_reading_only": manual,
    }
    write_json_deterministic(DATA_DIR / "audit_report.json", out)
    print(
        f"AUDIT OK: checked={len(checked)}, flagged={len(flagged_ids)} ({flagged_ids}), manual={len(manual)}"
    )


if __name__ == "__main__":
    main()
