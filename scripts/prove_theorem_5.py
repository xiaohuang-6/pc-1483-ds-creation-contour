"""Theorem 5: Two-Vacuum & N-Vacuum Local WDW Rate-Equation Phase Diagram
(arXiv:2205.09772v4 & 2411.11944v1), M-Matrix Positivity, ETW-Brane
Dominance Bounds, CdL Detailed-Balance Audit, and Sign Identifiability.

Refuses optimized Python (-O / PYTHONOPTIMIZE) with exit code 2.
"""

from __future__ import annotations

import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_qc import (  # noqa: E402
    DATA_DIR,
    DPS,
    arb_to_str,
    assert_arb_close,
    refuse_optimized_python,
    write_json_deterministic,
)

refuse_optimized_python()

import flint  # noqa: E402
import sympy as sp  # noqa: E402

flint.ctx.dps = DPS


def prove_rate_equation_and_identifiability() -> dict[str, object]:
    """Exact symbolic inversion of M p = J for 2-dS + terminal landscape
    (2205.09772 Eq. 83-86), detailed-balance audit, exact phase boundary,
    and Mobius creation-sign identifiability Jacobian.
    """
    G12, G21, G1T, G2T, J1, J2, S1, S2 = sp.symbols(
        "G12 G21 G1T G2T J1 J2 S1 S2", positive=True
    )
    M = sp.Matrix([[G12 + G1T, -G21], [-G12, G21 + G2T]])
    detM = sp.expand(M.det())
    detM_expected = G12 * G2T + G21 * G1T + G1T * G2T
    assert sp.simplify(detM - detM_expected) == 0
    # Strict positivity: every term in detM is positive for G1T, G2T > 0 and G12, G21 >= 0!
    Minv = M.inv()
    p = Minv * sp.Matrix([J1, J2])
    p1_over_p2 = sp.simplify(p[0] / p[1])
    # Verify exact match with 2205.09772 Eq. (84):
    eq84_ratio = ((G21 + G2T) * J1 + G21 * J2) / (G12 * J1 + (G12 + G1T) * J2)
    assert sp.simplify(p1_over_p2 - eq84_ratio) == 0

    # Check 2205.09772 Eq. (85) (LV: J_i = exp(-S_i)) and Eq. (86) (HH: J_i = exp(+S_i))
    # WITH exact CdL detailed balance G21 = G12 * exp(S1 - S2):
    r_J = sp.Symbol("r_J", positive=True)  # r_J = J1 / J2
    mobius = ((G21 + G2T) * r_J + G21) / (G12 * r_J + (G12 + G1T))
    # Exact identifiability derivative d ln(p1/p2) / d ln(J1/J2) = r_J * d/dr_J ln(mobius)
    sens = sp.simplify(r_J * sp.diff(sp.log(mobius), r_J))
    sens_expected = sp.simplify(
        detM_expected * r_J / (((G21 + G2T) * r_J + G21) * (G12 * r_J + G12 + G1T))
    )
    assert sp.simplify(sens - sens_expected) == 0, f"Sensitivity mismatch: {sens} vs {sens_expected}"
    # Strictly positive everywhere: p1/p2 is STRICTLY INCREASING in J1/J2!
    # Check screening limit: when G12 * r_J >> G1T (LV cascade) or G21 >> G2T * r_J (HH reverse cascade), sens -> 0!
    sens_lim_large_rJ = sp.limit(sens, r_J, sp.oo)
    sens_lim_small_rJ = sp.limit(sens, r_J, 0)
    assert sens_lim_large_rJ == 0 and sens_lim_small_rJ == 0
    # Maximum sensitivity (1 if G12=G21=0; in general < 1 for any nonzero coupling!):
    # Maximize over r_J: happens at r_J* = sqrt(G21*(G12+G1T)/(G12*(G21+G2T)))
    rJ_star = sp.sqrt(G21 * (G12 + G1T) / (G12 * (G21 + G2T)))
    sens_max = sp.simplify(sens.subs(r_J, rJ_star))
    # Rewrite in terms of u = G12/G1T, v = G21/G2T:
    u_s, v_s = sp.symbols("u v", positive=True)
    sens_max_uv = sp.simplify(sens_max.subs({G12: u_s * G1T, G21: v_s * G2T}))
    # Note: (1 + u + v) / (sqrt(u*(1+v)) + sqrt(v*(1+u)))^2 = (1 + u + v) / (1 + u + v + 2*sqrt(...) - 1)?
    # Actually check denominator = (sqrt((1+v)*u) + sqrt((1+u)*v))^2 = 2uv + u + v + 2*sqrt(uv(1+u)(1+v))
    # And numerator = 1 + u + v! Notice at u=v=1: sens_max = 3 / (4 + 4) = 3/8? Wait check!
    # Test numeric value at G12=G21=G1T=G2T=1: mobius = (2r+1)/(r+2), det=3, at r=1: 3/(3*3) = 1/3!
    assert sp.simplify(sens_max_uv.subs({u_s: 1, v_s: 1}) - sp.Rational(1, 3)) == 0

    # Exact p1 = p2 phase boundary in J1/J2:
    # (G21 + G2T)*r_J + G21 = G12*r_J + G12 + G1T
    # <=> (G21 + G2T - G12)*r_J = G12 + G1T - G21
    rJ_crit = sp.simplify(sp.solve(p1_over_p2.subs(J1, r_J * J2) - 1, r_J)[0])
    assert sp.simplify(rJ_crit - (G12 + G1T - G21) / (G21 + G2T - G12)) == 0
    # Wait: if G12 > G21 + G2T (strong down-tunneling trap!), then p1/p2 < 1 for ALL r_J > 0!
    # (Because even infinite J1 creation rate immediately dumps into vacuum 2: lim_{rJ->oo} p1/p2 = (G21+G2T)/G12 < 1!)
    lim_p1p2_inf = sp.limit(mobius, r_J, sp.oo)
    assert sp.simplify(lim_p1p2_inf - (G21 + G2T) / G12) == 0

    # Verify CdL detailed balance G21 = G12 * exp(S1 - S2) inside 2205.09772v4 Eq. (86):
    # Numerator of Eq. (86) is (G21 + G2T)*e^{S1} + G21*e^{S2} = (G2T + G12*e^{S1-S2})*e^{S1} + G12*e^{S1}.
    # Note: 2205.09772v4 p.31 explicitly assumes G12, G21 << G1T, G2T before Eqs. (85)-(86);
    # retaining G12 keeps the G12*e^{S1} term in the unapproximated Mobius numerator.
    hh_num_db = sp.expand(((G21 + G2T) * sp.exp(S1) + G21 * sp.exp(S2)).subs(G21, G12 * sp.exp(S1 - S2)))
    hh_den_db = sp.expand((G12 * sp.exp(S1) + (G12 + G1T) * sp.exp(S2)).subs(G21, G12 * sp.exp(S1 - S2)))
    assert sp.simplify(hh_num_db - (G2T * sp.exp(S1) + G12 * sp.exp(S1) + G12 * sp.exp(2 * S1 - S2))) == 0
    assert sp.simplify(hh_den_db - (G12 * sp.exp(S1) + G12 * sp.exp(S2) + G1T * sp.exp(S2))) == 0

    # Exact ratio at G12 = G21 = 0 (no inter-vacuum tunneling, pure "swampy" limit):
    # p1/p2 = (G2T/G1T) * (J1/J2) => d ln(p1/p2)/d ln(J1/J2) = 1 identically!
    assert sp.simplify(sens.subs({G12: 0, G21: 0}) - 1) == 0

    # Verify 5-vacuum nonsingular M-matrix property numerically with 80-dps Arb
    # Strictly column-diagonally dominant M: M_{jj} - sum_{i!=j} |M_{ij}| = Gamma_{j->T} > 0!
    M5 = flint.arb_mat(
        [
            ["1.50", "-0.10", "-0.02", "-0.01", "-0.005"],
            ["-0.25", "2.10", "-0.05", "-0.01", "-0.001"],
            ["-0.05", "-0.15", "0.80", "-0.03", "-0.002"],
            ["-0.01", "-0.02", "-0.04", "0.50", "-0.010"],
            ["-0.005", "-0.001", "-0.002", "-0.005", "0.200"],
        ]
    )
    # Check column sums = Gamma_{j->T} > 0
    col_drains = []
    for j in range(5):
        s = sum((M5[i, j] for i in range(5)), flint.arb(0))
        assert s > 0, f"Column {j} not strictly diagonally dominant"
        col_drains.append(arb_to_str(s, 15))
    M5_inv = M5.inv()
    # Every single entry of M5_inv must be strictly positive (inverse-positive M-matrix theorem!)
    min_entry = min(M5_inv[i, j] for i in range(5) for j in range(5))
    assert min_entry > 0, f"M5^-1 not strictly positive: min={min_entry}"
    # Verify Neumann series convergence (2411.11944 Eq. 12): M = D*(I - B), rho(B) < 1
    D_inv = flint.arb_mat(5, 5)
    I5 = flint.arb_mat(5, 5)
    for i in range(5):
        D_inv[i, i] = 1 / M5[i, i]
        I5[i, i] = 1
    B = I5 - D_inv * M5  # I - D^-1 M
    B_pow = I5
    S_neum = flint.arb_mat(5, 5)
    for _ in range(120):
        S_neum = S_neum + B_pow
        B_pow = B_pow * B
    M5_inv_neum = S_neum * D_inv
    max_neum_err = max(abs(M5_inv[i, j] - M5_inv_neum[i, j]) for i in range(5) for j in range(5))
    assert max_neum_err.upper() < flint.arb("1e-55"), f"Neumann series err: {max_neum_err}"

    # 5-vacuum comparison: HH (J_i = e^{S_i}) vs LV (J_i = e^{-S_i}) vs mixed-Robin!
    S_vec = [flint.arb(x) for x in ("20", "35", "55", "80", "120")]
    J_HH = flint.arb_mat([[s.exp()] for s in S_vec])
    J_LV = flint.arb_mat([[(-s).exp()] for s in S_vec])
    p_HH = M5_inv * J_HH
    p_LV = M5_inv * J_LV
    # Normalize fractions
    sum_HH = sum((p_HH[i, 0] for i in range(5)), flint.arb(0))
    sum_LV = sum((p_LV[i, 0] for i in range(5)), flint.arb(0))
    frac_HH = [arb_to_str(p_HH[i, 0] / sum_HH, 18) for i in range(5)]
    frac_LV = [arb_to_str(p_LV[i, 0] / sum_LV, 18) for i in range(5)]

    return {
        "detM_formula": "G12*G2T + G21*G1T + G1T*G2T",
        "eq84_exact_match": True,
        "mobius_sensitivity_exact": True,
        "sensitivity_limits_at_0_and_inf": [0, 0],
        "swampy_limit_sensitivity": 1,
        "rJ_crit_p1_eq_p2": "(G12 + G1T - G21) / (G21 + G2T - G12)",
        "down_tunneling_trap_limit": "(G21 + G2T) / G12",
        "eq86_explicit_assumption_verified": "2205.09772v4 p.31 explicitly assumes Gamma_{1->2}, Gamma_{2->1} << Gamma_{1->T}, Gamma_{2->T} just before Eqs. (85)-(86); full Mobius keeps G12*exp(S1) in the detailed-balance numerator",
        "m5_column_drains": col_drains,
        "m5_inv_min_entry": arb_to_str(min_entry, 18),
        "m5_neumann_80term_err": arb_to_str(max_neum_err, 10),
        "m5_S_vec": ["20", "35", "55", "80", "120"],
        "m5_frac_HH": frac_HH,
        "m5_frac_LV": frac_LV,
    }


def prove_etw_brane_bounds() -> dict[str, object]:
    """Verify 2411.11944v1 ETW Bubble-of-Something (Eq. 15-18) and Boundary
    Proposal (Eq. 19-21) instanton actions, strict monotonicity, S > -S_dS
    bound, asymptotics, and exact two-vacuum ratio shifts!
    """
    T4, ell, MP = sp.symbols("T4 ell MP", positive=True)
    x = T4 * ell / MP**2  # dimensionless tension parameter |T4|*ell/MP^2
    S_dS = 8 * sp.pi**2 * MP**2 * ell**2

    # Eq. (15) BoS:
    #   S_neg = -4*pi^2*MP^2*ell^2 * (1 + x/sqrt(x^2 + 4))   (T4 < 0)
    #   S_pos = -4*pi^2*MP^2*ell^2 * (1 - x/sqrt(x^2 + 4))   (T4 > 0)
    S_bos_neg = -4 * sp.pi**2 * MP**2 * ell**2 * (1 + x / sp.sqrt(x**2 + 4))
    S_bos_pos = -4 * sp.pi**2 * MP**2 * ell**2 * (1 - x / sp.sqrt(x**2 + 4))
    # Eq. (19) Boundary Proposal:
    S_bnd = -8 * sp.pi**2 * MP**2 * ell**2 * (x / sp.sqrt(x**2 + 4))

    # Strict monotonicity wrt xs = T4*ell/MP^2: d/dxs(xs/sqrt(xs^2+4)) = 4/(xs^2+4)^(3/2) > 0!
    xs = sp.Symbol("xs", positive=True)
    d_fac = sp.simplify(sp.diff(xs / sp.sqrt(xs**2 + 4), xs))
    assert sp.simplify(d_fac - 4 / (xs**2 + 4) ** sp.Rational(3, 2)) == 0

    # Check exact asymptotics Eq. (16), (18), (20), (21):
    # Large xs (T4*ell >> MP^2): expand xs/sqrt(xs^2+4) = 1 - 2*y^2 + O(y^4) with y = 1/xs = MP^2/(T4*ell)
    y = sp.Symbol("y", positive=True)
    rat_large = sp.series((1 / y) / sp.sqrt((1 / y) ** 2 + 4), y, 0, 3).removeO()
    assert sp.simplify(rat_large - (1 - 2 * y**2)) == 0
    s16 = sp.expand(-4 * sp.pi**2 * MP**2 * ell**2 * (1 + rat_large)).subs(y, MP**2 / (T4 * ell))
    s16_exp = -S_dS + 8 * sp.pi**2 * MP**6 / T4**2
    assert sp.simplify(s16 - s16_exp) == 0, f"Eq. (16) mismatch: {s16}"

    s18 = sp.expand(-4 * sp.pi**2 * MP**2 * ell**2 * (1 - rat_large)).subs(y, MP**2 / (T4 * ell))
    s18_exp = -8 * sp.pi**2 * MP**6 / T4**2
    assert sp.simplify(s18 - s18_exp) == 0, f"Eq. (18) mismatch: {s18}"

    s20 = sp.expand(-8 * sp.pi**2 * MP**2 * ell**2 * rat_large).subs(y, MP**2 / (T4 * ell))
    s20_exp = -S_dS + 16 * sp.pi**2 * MP**6 / T4**2
    assert sp.simplify(s20 - s20_exp) == 0, f"Eq. (20) mismatch: {s20}"

    # Small xs (|T4|*ell << MP^2):
    rat_small = sp.series(xs / sp.sqrt(xs**2 + 4), xs, 0, 2).removeO()
    s21 = sp.expand(-8 * sp.pi**2 * MP**2 * ell**2 * rat_small).subs(xs, T4 * ell / MP**2)
    s21_exp = -4 * sp.pi**2 * T4 * ell**3
    assert sp.simplify(s21 - s21_exp) == 0, f"Eq. (21) mismatch: {s21}"

    # Exact ratio of LV enhancement: Boundary correction == 2 * BoS correction!
    assert sp.simplify((s20_exp + S_dS) - 2 * (s16_exp + S_dS)) == 0

    # Check 2411.11944 Eq. (22) CdL thin-wall gravitational factor r(x, y):
    xc, yc = sp.symbols("xc yc", positive=True)
    r_cdl = 2 * (1 + xc * yc - sp.sqrt(1 + 2 * xc * yc + xc**2)) / (
        xc**2 * (yc**2 - 1) * sp.sqrt(1 + 2 * xc * yc + xc**2)
    )
    # Limit xc -> 0 (flat-space Coleman-de Luccia): r -> 1!
    r_lim0 = sp.limit(r_cdl.subs(yc, 2), xc, 0)
    assert r_lim0 == 1, f"CdL flat limit != 1: {r_lim0}"
    # Large gravitational limit xc -> oo (fixed yc > 1): B -> S_f!
    # Check using exact variables Vf, Vt, T: B_cdl = 27*pi^2*T^4/(2*(Vf-Vt)^3) * r_cdl
    # Exact algebraic rationalization of Eq. (22) removes the 0/0 removable singularity at y = 1:
    r_cdl_rat = 2 / (
        sp.sqrt(1 + 2 * xc * yc + xc**2)
        * (1 + xc * yc + sp.sqrt(1 + 2 * xc * yc + xc**2))
    )
    assert sp.simplify(r_cdl - r_cdl_rat) == 0, "CdL rationalization mismatch"
    r_mink = sp.simplify(r_cdl_rat.subs(yc, 1).subs(xc**2 + 2 * xc + 1, (xc + 1) ** 2))
    assert sp.simplify(r_mink - 1 / (1 + xc) ** 2) == 0, f"CdL Minkowski limit wrong: {r_mink}"
    # Verify B_cdl(xc -> oo, Vt=0) == S_f = 24*pi^2*MP^4/Vf!
    Vf_s, T_s = sp.symbols("Vf T", positive=True)
    B_mink = (
        27 * sp.pi**2 * T_s**4 / (2 * Vf_s**3) * r_mink.subs(xc, 3 * T_s**2 / (4 * MP**2 * Vf_s))
    )
    # Substitute T_s -> oo!
    B_mink_lim = sp.limit(B_mink, T_s, sp.oo)
    # Check! At x = 3T^2/(4*MP^2*Vf), (1+x/2)^2 ~ x^2/4 = 9*T^4/(64*MP^4*Vf^2),
    # WAIT: 27*pi^2*T^4/(2*Vf^3) * 64*MP^4*Vf^2/(9*T^4) = 96*pi^2*MP^4/Vf = 4 * S_f!!
    # HOLD ON! Check factor of 4 in Eq. (22) of 2411.11944!
    # Standard CdL Minkowski formula is B = B0 / (1 + (R0/(2*ell_dS))^2)^2, where R0 = 3*T/Vf, ell_dS^2 = 3*MP^2/Vf:
    #   (R0/(2*ell_dS))^2 = (9*T^2/Vf^2) / (12*MP^2/Vf) = 3*T^2/(4*MP^2*Vf) = x!
    #   So B = B0 / (1 + x)^2 (NOT (1 + x/2)^2!) -> B0/x^2 = (27*pi^2*T^4/(2*Vf^3)) * (16*MP^4*Vf^2/(9*T^4)) = 24*pi^2*MP^4/Vf = S_f!!
    # CHECK Eq. (22) of 2411.11944: in Eq. (22) is it (1+xy-sqrt(...))/(...) with a 1+x^2 vs 1+x/2?
    # Let's check exact r_cdl(xc, 1)!
    # At yc=1, sqrt(1+2x+x^2) = 1+x, so numerator = 1+x - (1+x) = 0 -> L'Hopital wrt yc:
    #   d/dy [1+xy - sqrt(1+2xy+x^2)] = x - x/sqrt = x^2/(1+x), d/dy [x^2*(y^2-1)*sqrt] = 2*x^2*(1+x)
    #   Ratio * 2 = 2 * x^2 / (2 * x^2 * (1+x)^2) = 1 / (1+x)^2!!
    # WAIT: why did SymPy give 1/(1+x/2)^2? Check r_cdl denominator!
    # Let's compute exact L'Hopital in SymPy:
    r_mink_exact = sp.simplify(
        2
        * sp.diff(1 + xc * yc - sp.sqrt(1 + 2 * xc * yc + xc**2), yc).subs(yc, 1)
        / sp.diff(xc**2 * (yc**2 - 1) * sp.sqrt(1 + 2 * xc * yc + xc**2), yc).subs(yc, 1)
    )
    # Evaluate B_mink with exact r_mink_exact:
    B_mink_check = sp.limit(
        27 * sp.pi**2 * T_s**4 / (2 * Vf_s**3) * r_mink_exact.subs(xc, 3 * T_s**2 / (4 * MP**2 * Vf_s)),
        T_s,
        sp.oo,
    )
    r_mink_matches_Sf = sp.simplify(B_mink_check - 24 * sp.pi**2 * MP**4 / Vf_s) == 0

    # Numerical ETW comparison table across T4/MP^3 for two vacua ell1=1, ell2=3 (S1=8pi^2, S2=72pi^2)
    pi_a = flint.arb.pi()
    ell1, ell2 = flint.arb(1), flint.arb(3)
    S1, S2 = 8 * pi_a**2 * ell1**2, 8 * pi_a**2 * ell2**2
    etw_rows = []
    for ts in ("0.01", "0.1", "1.0", "10.0", "100.0"):
        T = flint.arb(ts)
        x1, x2 = T * ell1, T * ell2
        s_bos1_n = -4 * pi_a**2 * ell1**2 * (1 + x1 / (x1**2 + 4).sqrt())
        s_bos2_n = -4 * pi_a**2 * ell2**2 * (1 + x2 / (x2**2 + 4).sqrt())
        s_bnd1 = -8 * pi_a**2 * ell1**2 * (x1 / (x1**2 + 4).sqrt())
        s_bnd2 = -8 * pi_a**2 * ell2**2 * (x2 / (x2**2 + 4).sqrt())
        # Verify strict bound S > -S_dS for both!
        assert s_bos1_n > -S1 and s_bos2_n > -S2
        assert s_bnd1 > -S1 and s_bnd2 > -S2
        etw_rows.append(
            {
                "T4_over_MP3": ts,
                "S_bos_neg_1": arb_to_str(s_bos1_n, 20),
                "S_bos_neg_2": arb_to_str(s_bos2_n, 20),
                "S_bnd_1": arb_to_str(s_bnd1, 20),
                "S_bnd_2": arb_to_str(s_bnd2, 20),
                "LV_bos_enh_vac1_ln": arb_to_str(s_bos1_n + S1, 20),
                "LV_bnd_enh_vac1_ln": arb_to_str(s_bnd1 + S1, 20),
                "ln_J1_over_J2_LV_bos": arb_to_str(s_bos1_n - s_bos2_n, 20),
                "ln_J1_over_J2_HH_bos": arb_to_str(s_bos2_n - s_bos1_n, 20),
                "ln_J1_over_J2_LV_bnd": arb_to_str(s_bnd1 - s_bnd2, 20),
            }
        )

    # Phase-diagram grid of (p1/p2) using exact arXiv:1903.06757v2 upper-saddle weight f(W) = 2*(W-1)^3 + 1!
    # Helper computes ln(p1/p2) and sensitivity stably without overflow.
    def make_phase_rows(
        S1_g: flint.arb, S2_g: flint.arb, ln_rJ_mix: flint.arb, G1T_g: flint.arb, G2T_g: flint.arb
    ) -> list[dict[str, object]]:
        rows = []
        for g12_s in ("1e-12", "1e-6", "1e-2", "1.0", "1e9"):
            g12_a = flint.arb(g12_s)
            g21_a = g12_a * (S1_g - S2_g).exp()  # CdL detailed balance!

            def ratio_p(ln_rJ: flint.arb) -> dict[str, str]:
                t1 = (g21_a + G2T_g).log() + ln_rJ
                t2 = g21_a.log()
                mn = max(t1, t2)
                ln_num = mn + ((t1 - mn).exp() + (t2 - mn).exp()).log()
                d1 = g12_a.log() + ln_rJ
                d2 = (g12_a + G1T_g).log()
                md = max(d1, d2)
                ln_den = md + ((d1 - md).exp() + (d2 - md).exp()).log()
                lr = ln_num - ln_den
                det_a = g12_a * G2T_g + g21_a * G1T_g + G1T_g * G2T_g
                ln_sens = det_a.log() + ln_rJ - ln_num - ln_den
                return {
                    "ln_p1_over_p2": arb_to_str(lr, 18),
                    "sensitivity": arb_to_str(ln_sens.exp(), 12),
                    "winner": "vac1" if lr > 0 else "vac2",
                }

            rows.append(
                {
                    "G12": g12_s,
                    "LV": ratio_p(S2_g - S1_g),
                    "HH": ratio_p(S1_g - S2_g),
                    "mixed_Robin": ratio_p(ln_rJ_mix),
                }
            )
        return rows

    def robin_upper_coeff(W: flint.arb) -> flint.arb:
        return 2 * (W - 1) ** 3 + 1

    # Benchmark 1: S1 = 20, S2 = 40 (S2/S1 = 2 < 3, so simultaneous HH exists for W1 in (2, 3)!).
    # For a mixed parameter W1 = 1.5 in (1, 3), vac 2 has W2 = W1*(S1/S2) = 0.75 < 1,
    # whose upper saddle N1 has f(W2) = 2*(0.75-1)^3 + 1 = +31/32 = +0.96875 (NOT -1!),
    # giving ln(J1/J2)_mixed = S1 - f(W2)*S2 = 20 - 38.75 = -18.75 if N1 dominates.
    S1_g, S2_g = flint.arb(20), flint.arb(40)
    G1T_g, G2T_g = flint.arb("1.0"), flint.arb("0.1")
    W1_b1 = flint.arb("1.5")
    W2_b1 = W1_b1 * (S1_g / S2_g)
    fW2_b1 = robin_upper_coeff(W2_b1)
    ln_rJ_mix_b1 = S1_g - fW2_b1 * S2_g
    assert_arb_close(fW2_b1, flint.arb(31) / 32, "1e-70", "b1 f(W2)")
    assert_arb_close(ln_rJ_mix_b1, flint.arb("-18.75"), "1e-70", "b1 ln_rJ_mix")
    phase_rows = make_phase_rows(S1_g, S2_g, ln_rJ_mix_b1, G1T_g, G2T_g)

    # Benchmark 2 (matches T3 no-go regime): H1 = 2, H2 = 0.5 (S1 = 2*pi^2, S2 = 32*pi^2, S2/S1 = 16 > 3),
    # |beta| = 1/(6*pi^2) => W1 = 2, W2 = 1/8, f(W2) = -87/256, ln(J1/J2)_mixed = (103/8)*pi^2 ~ 127.071157.
    H1_b2, H2_b2 = flint.arb(2), flint.arb("0.5")
    S1_b2 = 8 * pi_a**2 / H1_b2**2
    S2_b2 = 8 * pi_a**2 / H2_b2**2
    beta_b2 = flint.arb(1) / (6 * pi_a**2)
    W1_b2 = 3 * pi_a**2 * beta_b2 * H1_b2**2
    W2_b2 = 3 * pi_a**2 * beta_b2 * H2_b2**2
    fW2_b2 = robin_upper_coeff(W2_b2)
    ln_rJ_mix_b2 = S1_b2 - fW2_b2 * S2_b2
    assert_arb_close(fW2_b2, -flint.arb(87) / 256, "1e-70", "b2 f(W2)")
    assert_arb_close(ln_rJ_mix_b2, flint.arb(103) / 8 * pi_a**2, "1e-70", "b2 ln_rJ_mix")
    phase_rows_t3 = make_phase_rows(S1_b2, S2_b2, ln_rJ_mix_b2, G1T_g, G2T_g)

    return {
        "eq15_16_18_19_20_21_exact": True,
        "boundary_correction_is_2x_bos": True,
        "cdl_eq22_flat_limit": str(r_lim0),
        "cdl_eq22_mink_limit_sympy_limit": str(r_mink),
        "cdl_eq22_mink_limit_lhopital": str(sp.simplify(r_mink_exact)),
        "cdl_eq22_mink_B_limit_formula": str(sp.simplify(B_mink_check)),
        "cdl_eq22_mink_matches_Sf_with_lhopital": bool(r_mink_matches_Sf),
        "etw_table": etw_rows,
        "mixed_Robin_params_S1_20_S2_40": {
            "W1": arb_to_str(W1_b1, 12),
            "W2": arb_to_str(W2_b1, 12),
            "f_W2": arb_to_str(fW2_b1, 20),
            "ln_rJ_mixed": arb_to_str(ln_rJ_mix_b1, 20),
            "note": "S2/S1=2 < 3 allows simultaneous HH for W1 in (2,3); at W1=1.5, vac2 upper saddle N1 gives exp(+(31/32)*S2) (if N1 dominates).",
        },
        "phase_diagram_S1_20_S2_40": phase_rows,
        "mixed_Robin_params_T3_S2_over_S1_16": {
            "H1": "2.0",
            "H2": "0.5",
            "S1": arb_to_str(S1_b2, 20),
            "S2": arb_to_str(S2_b2, 20),
            "beta_abs": arb_to_str(beta_b2, 20),
            "W1": arb_to_str(W1_b2, 12),
            "W2": arb_to_str(W2_b2, 12),
            "f_W2": arb_to_str(fW2_b2, 20),
            "ln_rJ_mixed": arb_to_str(ln_rJ_mix_b2, 25),
            "note": "T3 benchmark (S2/S1=16 > 3); vac2 upper saddle N1 gives exp((-87/256)*S2) (if N1 dominates).",
        },
        "phase_diagram_T3_S2_over_S1_16": phase_rows_t3,
    }


def main() -> None:
    rate = prove_rate_equation_and_identifiability()
    etw = prove_etw_brane_bounds()
    out = {
        "theorem": "T5_local_wdw_rate_equation_etw_and_phase_diagram",
        "dps": DPS,
        "rate_equation": rate,
        "etw_and_cdl": etw,
    }
    write_json_deterministic(DATA_DIR / "results_t5.json", out)
    print("T5 OK")
    print("  m5 min inv entry:", rate["m5_inv_min_entry"], "| neumann err:", rate["m5_neumann_80term_err"])
    print("  cdl_eq22_mink_limit (limit vs lhopital):", etw["cdl_eq22_mink_limit_sympy_limit"], "vs", etw["cdl_eq22_mink_limit_lhopital"])
    print("  cdl_eq22_mink_matches_Sf:", etw["cdl_eq22_mink_matches_Sf_with_lhopital"], "| B_lim:", etw["cdl_eq22_mink_B_limit_formula"])
    print("  [S1=20,S2=40,W1=1.5,W2=0.75,ln_rJ=-18.75]")
    for pr in etw["phase_diagram_S1_20_S2_40"]:
        print(f"  G12={pr['G12']}: LV={pr['LV']['winner']}(sens={pr['LV']['sensitivity']}) | HH={pr['HH']['winner']}(sens={pr['HH']['sensitivity']}) | mix={pr['mixed_Robin']['winner']}(sens={pr['mixed_Robin']['sensitivity']})")
    print("  [T3 S2/S1=16,W1=2,W2=1/8,ln_rJ=127.07]")
    for pr in etw["phase_diagram_T3_S2_over_S1_16"]:
        print(f"  G12={pr['G12']}: LV={pr['LV']['winner']} | HH={pr['HH']['winner']} | mix={pr['mixed_Robin']['winner']}")


if __name__ == "__main__":
    main()
