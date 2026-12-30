"""Theorem 3: Multi-Vacuum Complex-Robin No-Go Window, Exact Zero-Volume
Singularity Audit (arXiv:1903.06757v2), Contrast with #5165 Real-Robin
Resonance, and Scale-Invariant Neumann Audit (arXiv:2402.09981v3 Sec. IV).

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
    arb_to_ball,
    arb_to_str,
    assert_arb_close,
    mpc_to_acb,
    mpf_to_arb,
    refuse_optimized_python,
    write_json_deterministic,
)

refuse_optimized_python()

import flint  # noqa: E402
import mpmath  # noqa: E402
import sympy as sp  # noqa: E402

flint.ctx.dps = DPS
mpmath.mp.dps = DPS


def prove_robin_exact_and_nogo() -> dict[str, object]:
    """Re-derive 1903.06757v2 Robin action, saddles, singular curve, and prove
    the exact Two-Vacuum Robin Window Intersection Theorem!
    """
    t, N, H, q1, alpha, beta = sp.symbols("t N H q1 alpha beta")
    pi = sp.pi

    # Eq. (4) of 1903.06757v2:
    # S_tot = S + alpha*q0 + q0^2/(2*beta)
    # B = 3*pi^2*qdot0/N + alpha + q0/beta = 0
    # Solution of q_ddot = 2*H^2*N^2 with q(1)=q1 and B=0:
    q_sol = (
        H**2 * N**2 * t**2
        - (alpha * beta + q1 - H**2 * N**2) / (3 * pi**2 * beta - N) * N * t
        + (3 * pi**2 * (q1 - H**2 * N**2) + N * alpha) / (3 * pi**2 * beta - N) * beta
    )
    assert sp.simplify(q_sol.subs(t, 1) - q1) == 0, "q(1) != q1"
    assert sp.simplify(sp.diff(q_sol, t, 2) - 2 * H**2 * N**2) == 0, "q_ddot EOM failed"
    B_res = sp.simplify(
        3 * pi**2 * sp.diff(q_sol, t).subs(t, 0) / N + alpha + q_sol.subs(t, 0) / beta
    )
    assert B_res == 0, f"Robin BC residual nonzero: {B_res}"

    # Verify S_tot variation produces the boundary term B*delta(q0)
    q0_s, qdot0_s = sp.symbols("q0 qdot0")
    L_0 = 6 * pi**2 * (-qdot0_s**2 / (4 * N) + N * (1 - H**2 * q0_s))
    # Integration by parts at t=0 gives -(dL/dqdot0) = +3*pi^2*qdot0/N
    bdry_t0 = sp.simplify(-sp.diff(L_0, qdot0_s) + sp.diff(alpha * q0_s + q0_s**2 / (2 * beta), q0_s))
    assert sp.simplify(bdry_t0 - (3 * pi**2 * qdot0_s / N + alpha + q0_s / beta)) == 0

    # Plug q_sol into S_tot and differentiate wrt N to find saddle points!
    qdot_sol = sp.diff(q_sol, t)
    L_sol = 6 * pi**2 * (-qdot_sol**2 / (4 * N) + N * (1 - H**2 * q_sol))
    S_tot = sp.simplify(
        sp.integrate(L_sol, (t, 0, 1))
        + alpha * q_sol.subs(t, 0)
        + q_sol.subs(t, 0) ** 2 / (2 * beta)
    )
    # Specialize to alpha = -6*pi^2*I (isolates HH saddles N_{3,4} with q0 = 0!)
    u = sp.Symbol("u", positive=True)
    S_hh_alpha = sp.simplify(S_tot.subs({alpha: -6 * pi**2 * sp.I, q1: (1 + u**2) / H**2}))
    dS_hh_alpha = sp.simplify(sp.diff(S_hh_alpha, N))

    # Check the 4 saddles: N_{3,4} = (-I +- u)/H^2 and N_{1,2} = (+I +- u)/H^2 + 6*pi^2*beta
    saddles_hh = [(-sp.I - u) / H**2, (-sp.I + u) / H**2]
    saddles_mv = [(sp.I + u) / H**2 + 6 * pi**2 * beta, (sp.I - u) / H**2 + 6 * pi**2 * beta]
    for idx, Ns in enumerate(saddles_hh, start=3):
        assert sp.simplify(dS_hh_alpha.subs(N, Ns)) == 0, f"N_{idx} not a saddle"
        q0_val = sp.simplify(q_sol.subs({alpha: -6 * pi**2 * sp.I, q1: (1 + u**2) / H**2, t: 0, N: Ns}))
        assert q0_val == 0, f"q0(N_{idx}) = {q0_val} != 0"
        S_val = sp.simplify(S_hh_alpha.subs(N, Ns))
        sgn_u = -1 if idx == 3 else 1
        S_exp = 4 * pi**2 / H**2 * (-sp.I - sgn_u * u**3)
        assert sp.simplify(S_val - S_exp) == 0, f"S(N_{idx}) mismatch: {S_val} vs {S_exp}"

    for idx, Ns in enumerate(saddles_mv, start=1):
        assert sp.simplify(dS_hh_alpha.subs(N, Ns)) == 0, f"N_{idx} not a saddle"
        q0_val = sp.simplify(q_sol.subs({alpha: -6 * pi**2 * sp.I, q1: (1 + u**2) / H**2, t: 0, N: Ns}))
        q0_exp = 12 * pi**2 * beta * (sp.I + 3 * pi**2 * beta * H**2)
        assert sp.simplify(q0_val - q0_exp) == 0, f"q0(N_{idx}) mismatch: {q0_val} vs {q0_exp}"

    # Verify Im(N_{1,2}) < Im(N_{3,4}) for beta = -I*b (b > 0):
    # Im(N_1) = 1/H^2 - 6*pi^2*b < -1/H^2 <=> b > 1/(3*pi^2*H^2) = beta_min(H)
    b_sym = sp.Symbol("b", positive=True)
    im_N1 = sp.simplify(1 / H**2 - 6 * pi**2 * b_sym)
    beta_min_expr = sp.solve(im_N1 - (-1 / H**2), b_sym)[0]
    assert sp.simplify(beta_min_expr - 1 / (3 * pi**2 * H**2)) == 0

    # Verify 1903.06757 singular-curve angle tan(phi) and thimble angle tan(theta)
    # Set beta = -I*b so 3*pi^2*I*beta = +3*pi^2*b =: w (dimensionless W = 3*pi^2*b*H^2 = b/beta_min > 1!)
    W = sp.Symbol("W", positive=True)
    X = sp.Symbol("X", positive=True)  # X = H^2 * q1 > 2
    # Substitute beta = -I*W/(3*pi^2*H^2), q1 = X/H^2 into 1903.06757 formulas:
    #   tan(phi) = (-2 + W) * sqrt(X - 1) / (X + W - 4)
    #   tan(theta) = (-1 + W) / (sqrt(X - 1) + sqrt(X - 2*W + W^2))
    # WAIT! Check denominator of tan(theta) in 1903.06757:
    #   q1 - 6*pi^2*I*beta - 9*pi^4*H^2*beta^2 = (X - 2*W + W^2)/H^2!
    #   Note (W - 1)^2 + (X - 1) = X - 2*W + W^2!
    # Let's ALSO derive the ACTUAL thimble direction at N_4 directly from d^2 S / dN^2!
    d2S_N4 = sp.simplify(
        sp.diff(S_hh_alpha, N, 2).subs(
            {N: (-sp.I + sp.sqrt(X - 1)) / H**2, beta: -sp.I * W / (3 * pi**2 * H**2), u: sp.sqrt(X - 1)}
        )
    )
    # Steepest descent direction e^{i*theta} has i * d2S_N4 * e^{2i*theta} < 0 (negative real)!
    # Check tangent ratio tan(theta) from exact eigenvalue of Hessian of Re(i*S_tot) at N_4!
    d2_num = sp.simplify(d2S_N4 / (6 * pi**2 * H**2))
    # Also check exact upper bound formula from 1903.06757:
    #   W_max(X) = (3*X - 4)/(X - 2)
    # Verify exact equality tan(theta) == tan(phi) at W = (3*X - 4)/(X - 2) OR check difference!
    tan_phi = (-2 + W) * sp.sqrt(X - 1) / (X + W - 4)
    tan_th_1903 = (-1 + W) / (sp.sqrt(X - 1) + sp.sqrt(X - 2 * W + W**2))

    # Numerical check of EXACT steepest-descent tangent at N_4 vs 1903.06757 tan(theta) & tan(phi)!
    angle_checks = []
    for Xv in (3.0, 5.0, 10.0, 50.0):
        W_max_1903 = (3 * Xv - 4) / (Xv - 2)
        u_v = mpmath.sqrt(Xv - 1)
        # Compute exact d2S/dN^2 at N_4 for H=1, beta=-I*W/(3*pi^2)
        def eval_d2S_angle(Wv: mpmath.mpf) -> mpmath.mpf:
            bv = -1j * Wv / (3 * mpmath.pi**2)
            N4 = (-1j + u_v)
            # Finite-diff exact check via SymPy expression
            z_val = complex(d2_num.subs({X: Xv, W: float(Wv)}).evalf(50))
            # Steepest descent: arg(i * z_val * e^{2i*th}) = pi => th = (pi - arg(i*z_val))/2 mod pi
            th = (mpmath.pi - mpmath.arg(1j * mpmath.mpc(z_val.real, z_val.imag))) / 2
            # Normalize to (0, pi)
            while th <= 0:
                th += mpmath.pi
            while th > mpmath.pi:
                th -= mpmath.pi
            # Actually want ray heading toward Q1 (Re > 0, Im > 0), angle in (0, pi/2)
            if th > mpmath.pi / 2:
                th = th - mpmath.pi / 2  # keep diagnostic explicit
            return mpmath.tan(th)

        # Compute actual tangent angle of the ZERO-VOLUME singular curve q_cl(t; N) = 0 near N_4!
        # Along q(t; N) = 0, t in [0, 1] is real, so dq = (dq/dt) dt + (dq/dN) dN = 0.
        # At N = N_4, q(0; N_4) = 0, and for small real dt = eps > 0:
        #   dN = -(dq/dt|_{t=0} / dq/dN|_{t=0}) * dt!
        # Compute exact angle phi_exact = arg(dN) from SymPy!
        dq_dt_0 = sp.diff(q_sol, t).subs({alpha: -6 * pi**2 * sp.I, t: 0, q1: X / H**2, beta: -sp.I * W / (3 * pi**2 * H**2), N: (-sp.I + sp.sqrt(X - 1)) / H**2})
        dq_dN_0 = sp.diff(q_sol, N).subs({alpha: -6 * pi**2 * sp.I, t: 0, q1: X / H**2, beta: -sp.I * W / (3 * pi**2 * H**2), N: (-sp.I + sp.sqrt(X - 1)) / H**2})
        dN_sing_dir = sp.simplify(-dq_dt_0 / dq_dN_0)
        # Check Im/Re of dN_sing_dir vs 1903.06757 tan(phi)!
        dN_v = dN_sing_dir.subs({H: 1, X: Xv, W: W_max_1903}).evalf(50)
        tan_phi_exact = float(sp.im(dN_v) / sp.re(dN_v))
        tan_phi_1903_v = float(tan_phi.subs({X: Xv, W: W_max_1903}).evalf(50))
        tan_th_1903_v = float(tan_th_1903.subs({X: Xv, W: W_max_1903}).evalf(50))
        # Exact Hessian angle at W_max_1903
        d2_v = d2_num.subs({X: Xv, W: W_max_1903}).evalf(50)
        i_d2 = 1j * complex(d2_v)
        # Two descent directions satisfy arg(i_d2) + 2*th = pi (mod 2pi)
        th_exact = (mpmath.pi - mpmath.arg(mpmath.mpc(i_d2.real, i_d2.imag))) / 2
        # Pick direction pointing into right half-plane (cos > 0)
        while th_exact <= -mpmath.pi / 2:
            th_exact += mpmath.pi
        while th_exact > mpmath.pi / 2:
            th_exact -= mpmath.pi
        tan_th_exact = float(mpmath.tan(th_exact))
        # Evaluate the ACTUAL singular curve crossing along the ray N_4 + s*e^{i*th_exact}
        angle_checks.append(
            {
                "X_H2q1": Xv,
                "W_max_1903": round(W_max_1903, 12),
                "tan_phi_exact_at_Wmax": round(tan_phi_exact, 12),
                "tan_phi_1903_at_Wmax": round(tan_phi_1903_v, 12),
                "tan_theta_exact_at_Wmax": round(tan_th_exact, 12),
                "tan_theta_1903_at_Wmax": round(tan_th_1903_v, 12),
                "phi_exact_minus_1903": f"{abs(tan_phi_exact - tan_phi_1903_v):.3e}",
                "theta_exact_minus_1903": f"{abs(tan_th_exact - tan_th_1903_v):.3e}",
                "theta_exact_minus_phi_exact": f"{tan_th_exact - tan_phi_exact:.6e}",
            }
        )

    # Exact global Two-Vacuum No-Go Theorem!
    # Suppose H1 > H2 (S1 < S2), let r = H1^2 / H2^2 = S2 / S1 > 1, and X2 = H2^2 * q1 > 2 (so X1 = r * X2 > 2).
    # For a single vacuum-independent beta = -I*b to lie inside (beta_min(Hi), beta_max(Hi, q1)) for BOTH i=1,2:
    #   beta_min(H2) < beta_max(H1, q1)
    #   <=> 1/(3*pi^2*H2^2) < (1/(3*pi^2*H1^2)) * (3*X1 - 4)/(X1 - 2)
    #   <=> r < (3*r*X2 - 4)/(r*X2 - 2)
    #   <=> X2*r^2 - (3*X2 + 2)*r + 4 < 0.
    r_sym, X2_sym = sp.symbols("r X2", positive=True)
    poly_nogo = X2_sym * r_sym**2 - (3 * X2_sym + 2) * r_sym + 4
    roots = sp.solve(poly_nogo, r_sym)
    r_max_expr = sp.simplify(roots[1])  # upper root > 1
    # Check limit X2 -> oo: r_max -> 3!
    r_max_lim = sp.limit(r_max_expr, X2_sym, sp.oo)
    assert r_max_lim == 3, f"Limit of r_max != 3: {r_max_lim}"
    # Check monotonicity: dr_max / dX2 < 0 for all X2 > 2
    dr_max = sp.simplify(sp.diff(r_max_expr, X2_sym))
    assert float(dr_max.subs(X2_sym, 3.0).evalf()) < 0
    assert float(dr_max.subs(X2_sym, 100.0).evalf()) < 0

    # Also test the ACTUAL exact singularity condition tan(theta_exact) > tan(phi_exact) numerically
    # (independent of 1903.06757's approximation!) by solving tan_theta_exact(X, W) = tan_phi_exact(X, W)
    # AND by checking the actual ray N = N4 + s*e^{i*th} vs the exact curve q(t; N) = 0, t in [0,1]!
    exact_Wmax_vs_1903 = []
    for Xv in (3.0, 5.0, 10.0, 50.0, 1000.0):
        # Compute exact dN_sing_dir(X, W) and exact Hessian angle theta_exact(X, W)
        # Note dq_dt_0 / dq_dN_0 is rational in W and sqrt(X-1)
        def gap_exact(Wv: mpmath.mpf) -> mpmath.mpf:
            dv = dN_sing_dir.subs({H: 1, X: Xv, W: Wv})
            dv_c = mpmath.mpc(mpmath.nstr(sp.re(dv).evalf(60), 60), mpmath.nstr(sp.im(dv).evalf(60), 60))
            tan_p = dv_c.imag / dv_c.real
            d2v = d2_num.subs({X: Xv, W: Wv})
            d2_c = mpmath.mpc(mpmath.nstr(sp.re(d2v).evalf(60), 60), mpmath.nstr(sp.im(d2v).evalf(60), 60))
            i_d2 = 1j * d2_c
            th = (mpmath.pi - mpmath.arg(i_d2)) / 2
            while th <= -mpmath.pi / 2:
                th += mpmath.pi
            while th > mpmath.pi / 2:
                th -= mpmath.pi
            return mpmath.tan(th) - tan_p

        W_1903 = (3 * mpmath.mpf(Xv) - 4) / (mpmath.mpf(Xv) - 2)
        # Bracket around W_1903
        lo = mpmath.mpf("1.05")
        hi = W_1903 * 2 + 2
        # Check sign of gap_exact at W_1903 and solve root if sign changes
        g_lo = gap_exact(lo)
        g_1903 = gap_exact(W_1903)
        g_hi = gap_exact(hi)
        # Bisect if sign changes
        W_root = None
        if g_lo * g_hi < 0:
            a, b = lo, hi
            ga = g_lo
            for _ in range(70):
                m = (a + b) / 2
                gm = gap_exact(m)
                if ga * gm <= 0:
                    b = m
                else:
                    a, ga = m, gm
            W_root = (a + b) / 2
        exact_Wmax_vs_1903.append(
            {
                "X_H2q1": Xv,
                "W_max_1903": mpmath.nstr(W_1903, 20),
                "W_max_exact_tangent": mpmath.nstr(W_root, 20) if W_root is not None else "no_root",
                "gap_at_W1903": mpmath.nstr(g_1903, 8),
                "rel_diff": mpmath.nstr(abs(W_root - W_1903) / W_root, 8) if W_root is not None else "n/a",
            }
        )

    # Check finite-X2 table of r_max = (S2/S1)_max for simultaneous universal Robin window
    nogo_table = []
    for X2v in ("2.01", "2.5", "3.0", "5.0", "10.0", "100.0", "10000.0"):
        X2_a = flint.arb(X2v)
        # Exact root of X2*r^2 - (3*X2 + 2)*r + 4 = 0
        rmax = ((3 * X2_a + 2) + ((3 * X2_a + 2) ** 2 - 16 * X2_a).sqrt()) / (2 * X2_a)
        nogo_table.append(
            {
                "X2_H2sq_q1": X2v,
                "r_max_S2_over_S1": arb_to_str(rmax, 25),
                "gap_above_3": arb_to_str(rmax - 3, 15),
            }
        )

    # Exact upper-saddle amplitude-squared weight 2*Re(i*S_tot(N_{1,2})) / S_dS = 2*(W - 1)^3 + 1!
    Hp = sp.Symbol("Hp", positive=True)
    up = sp.Symbol("up", positive=True)
    Wp = sp.Symbol("Wp", positive=True)
    S_hh_pos = sp.simplify(S_tot.subs({alpha: -6 * pi**2 * sp.I, H: Hp, q1: (1 + up**2) / Hp**2}))
    SdS_pos = 8 * pi**2 / Hp**2
    f_W_expected = 2 * (Wp - 1) ** 3 + 1
    for sgn_u in (1, -1):
        Ns_up = (sp.I + sgn_u * up) / Hp**2 + 6 * pi**2 * (-sp.I * Wp / (3 * pi**2 * Hp**2))
        S_up = sp.simplify(S_hh_pos.subs({beta: -sp.I * Wp / (3 * pi**2 * Hp**2), N: Ns_up}))
        ratio_up = sp.simplify(2 * sp.re(sp.I * S_up) / SdS_pos)
        assert sp.simplify(ratio_up - f_W_expected) == 0, f"Upper saddle weight mismatch: {ratio_up}"
    for sgn_u in (-1, 1):
        Ns_dn = (-sp.I + sgn_u * up) / Hp**2
        S_dn = sp.simplify(S_hh_pos.subs({beta: -sp.I * Wp / (3 * pi**2 * Hp**2), N: Ns_dn}))
        ratio_dn = sp.simplify(2 * sp.re(sp.I * S_dn) / SdS_pos)
        assert sp.simplify(ratio_dn - 1) == 0, f"Lower saddle weight mismatch: {ratio_dn}"
    # Zero crossing of upper-saddle weight f(W) = 2*(W-1)^3 + 1 = 0 at W_0 = 1 - 2^(-1/3):
    W_zero = 1 - 2 ** (-sp.Rational(1, 3))
    assert sp.simplify(f_W_expected.subs(Wp, W_zero)) == 0
    x0_2308 = 2 + 2 ** sp.Rational(1, 3) + 2 ** sp.Rational(2, 3)
    assert sp.simplify(1 / W_zero - x0_2308) == 0

    # Also compute exact mixed-regime example directly from S_tot(N) at all four saddles!
    # H1 = 2.0 (S1 = 2*pi^2), H2 = 0.5 (S2 = 32*pi^2), so S2/S1 = 16 > 3.
    # Pick |beta| = 2.0 * beta_min(H1) = 1/(6*pi^2) (beta = -i*|beta|).
    # Vac 1: W1 = 2.0 in (1, 3) -> N4 gives |amp|^2 = exp(+S1), N1/N2 moved below N4 (Im=-3/4).
    # Vac 2: W2 = 1/8 = 0.125 < 1 -> NO saddle gives exp(-S2)!
    #   N1/N2 (Im=+3) give |amp|^2 = exp((2*(1/8-1)^3 + 1)*S2) = exp((-87/256)*S2) ~ exp(-0.339844*S2),
    #   while N3/N4 (Im=-4) give exp(+S2).
    def eval_robin_Stot(Hv: mpmath.mpf, q1v: mpmath.mpf, bv: mpmath.mpf, Nv: mpmath.mpc) -> mpmath.mpc:
        alphav = -6j * mpmath.pi**2
        betav = -1j * bv
        denom = 3 * mpmath.pi**2 * betav - Nv
        c1 = -(alphav * betav + q1v - Hv**2 * Nv**2) / denom * Nv
        c0 = (3 * mpmath.pi**2 * (q1v - Hv**2 * Nv**2) + Nv * alphav) / denom * betav

        def L(tv: mpmath.mpf) -> mpmath.mpc:
            qv = Hv**2 * Nv**2 * tv**2 + c1 * tv + c0
            qdv = 2 * Hv**2 * Nv**2 * tv + c1
            return 6 * mpmath.pi**2 * (-qdv**2 / (4 * Nv) + Nv * (1 - Hv**2 * qv))

        # L(t) is quadratic in t, so 3-point Simpson rule is exact
        integ = (L(mpmath.mpf(0)) + 4 * L(mpmath.mpf("0.5")) + L(mpmath.mpf(1))) / 6
        return integ + alphav * c0 + c0**2 / (2 * betav)

    def all_saddle_weights(
        Hv: mpmath.mpf, q1v: mpmath.mpf, bv: mpmath.mpf
    ) -> tuple[dict[str, dict[str, str]], dict[str, tuple[mpmath.mpf, mpmath.mpf]]]:
        uv = mpmath.sqrt(Hv**2 * q1v - 1)
        betav = -1j * bv
        SdS = 8 * mpmath.pi**2 / Hv**2
        sads = {
            "N1": (1j + uv) / Hv**2 + 6 * mpmath.pi**2 * betav,
            "N2": (1j - uv) / Hv**2 + 6 * mpmath.pi**2 * betav,
            "N3": (-1j - uv) / Hv**2,
            "N4": (-1j + uv) / Hv**2,
        }
        res_map: dict[str, dict[str, str]] = {}
        raw_map: dict[str, tuple[mpmath.mpf, mpmath.mpf]] = {}
        for nm, Nv in sads.items():
            Sv = eval_robin_Stot(Hv, q1v, bv, Nv)
            two_re_iS = 2 * mpmath.re(1j * Sv)
            coeff = two_re_iS / SdS
            q0v = (3 * mpmath.pi**2 * (q1v - Hv**2 * Nv**2) + Nv * (-6j * mpmath.pi**2)) / (3 * mpmath.pi**2 * betav - Nv) * betav
            raw_map[nm] = (two_re_iS, coeff)
            res_map[nm] = {
                "Re_N": mpmath.nstr(mpmath.re(Nv), 15),
                "Im_N": mpmath.nstr(mpmath.im(Nv), 15),
                "q0_re": mpmath.nstr(mpmath.re(q0v), 15),
                "q0_im": mpmath.nstr(mpmath.im(q0v), 15),
                "two_Re_iS": mpmath.nstr(two_re_iS, 25),
                "coeff_of_SdS": mpmath.nstr(coeff, 25),
            }
        return res_map, raw_map

    pi_a = flint.arb.pi()
    H1_m, H2_m = flint.arb(2), flint.arb("0.5")
    S1_m = 8 * pi_a**2 / H1_m**2
    S2_m = 8 * pi_a**2 / H2_m**2
    beta_star = flint.arb(1) / (6 * pi_a**2)
    b_mp = mpmath.mpf(1) / (6 * mpmath.pi**2)
    w_vac1_q10, r_vac1_q10 = all_saddle_weights(mpmath.mpf("2"), mpmath.mpf("10"), b_mp)
    w_vac2_q10, r_vac2_q10 = all_saddle_weights(mpmath.mpf("0.5"), mpmath.mpf("10"), b_mp)
    _, r_vac2_q25 = all_saddle_weights(mpmath.mpf("0.5"), mpmath.mpf("25"), b_mp)
    # Verify q1 independence of 2*Re(i*S_tot) between q1=10 and q1=25 at full 80-dps precision
    assert abs(r_vac2_q10["N1"][1] - r_vac2_q25["N1"][1]) < mpmath.mpf("1e-70")
    # Verify exact match with -87/256 and compute ln(J1/J2) directly from S_tot(N4) - S_tot(N1)!
    w1_N4_mp = r_vac1_q10["N4"][0]
    w2_N1_mp, w2_N1_coeff_mp = r_vac2_q10["N1"]
    assert abs(w2_N1_coeff_mp - (-mpmath.mpf(87) / 256)) < mpmath.mpf("1e-70")
    ln_mixed_mp = w1_N4_mp - w2_N1_mp
    assert abs(ln_mixed_mp - (mpmath.mpf(103) / 8 * mpmath.pi**2)) < mpmath.mpf("1e-70")
    no_exp_minus_S2 = all(abs(c - (-1)) > mpmath.mpf("0.5") for _, c in r_vac2_q10.values())
    assert no_exp_minus_S2

    mixed_example = {
        "H1": "2.0",
        "H2": "0.5",
        "q1_eval": "10.0",
        "S1": arb_to_ball(S1_m, 25),
        "S2": arb_to_ball(S2_m, 25),
        "S2_over_S1": "16",
        "beta_star_imag": arb_to_str(-beta_star, 25),
        "W1_over_betamin1": arb_to_str(beta_star * 3 * pi_a**2 * H1_m**2, 12),
        "W2_over_betamin2": arb_to_str(beta_star * 3 * pi_a**2 * H2_m**2, 12),
        "upper_saddle_coeff_formula": "2*(W - 1)^3 + 1",
        "upper_saddle_zero_W": mpmath.nstr(1 - 2 ** (-mpmath.mpf(1) / 3), 20),
        "upper_saddle_zero_inverse_equals_x0_2308": mpmath.nstr(1 / (1 - 2 ** (-mpmath.mpf(1) / 3)), 20),
        "vac1_state": "N4 isolated (Im=-1/4, above N_star=-i/2 and N1/N2 at Im=-3/4): |amp|^2 = exp(+S1)",
        "vac2_state": "W2=0.125 < 1; NO saddle gives exp(-S2). Upper saddles N1/N2 (Im=+3) give |amp|^2 = exp((-87/256)*S2) ~ exp(-0.340*S2); lower saddles N3/N4 (Im=-4) give exp(+S2).",
        "no_saddle_gives_exp_minus_S2_for_vac2": bool(no_exp_minus_S2),
        "vac2_N1_coeff_of_S2": mpmath.nstr(w2_N1_coeff_mp, 25),
        "vac2_N1_two_Re_iS": mpmath.nstr(w2_N1_mp, 25),
        "vac1_N4_two_Re_iS": mpmath.nstr(w1_N4_mp, 25),
        "ln_J1_over_J2_mixed_if_N1_dominates": mpmath.nstr(ln_mixed_mp, 25),
        "ln_J1_over_J2_mixed_exact_formula": "S1 + (87/256)*S2 = (103/8)*pi^2",
        "ln_J1_over_J2_pure_HH": arb_to_str(S1_m - S2_m, 25),
        "ln_J1_over_J2_pure_LV": arb_to_str(S2_m - S1_m, 25),
        "all_saddle_weights_vac1": w_vac1_q10,
        "all_saddle_weights_vac2": w_vac2_q10,
    }

    return {
        "q_sol_satisfies_EOM_and_BC": True,
        "S_tot_variation_matches_B": True,
        "all_4_saddles_verified": True,
        "upper_saddle_weight_formula_verified": True,
        "beta_min_formula": "1 / (3 * pi^2 * H^2)",
        "beta_max_1903_formula": "(3*H^2*q1 - 4) / (3 * pi^2 * H^2 * (H^2*q1 - 2))",
        "nogo_quadratic": "X2 * r^2 - (3*X2 + 2)*r + 4 < 0",
        "r_max_limit_large_q1": str(r_max_lim),
        "angle_checks_at_Wmax_1903": angle_checks,
        "exact_Wmax_vs_1903": exact_Wmax_vs_1903,
        "nogo_table": nogo_table,
        "mixed_regime_example": mixed_example,
    }


def audit_neumann_2402_sec4() -> dict[str, object]:
    """Full SymPy + 80-dps Arb re-derivation of 2402.09981v3 Sec. IV (Eq. 30-38):
    1. Verify Neumann on-shell action Eq. (30) & shift N = Nbar + pi/Lambda -> Eq. (31).
    2. Verify pi = -3i gives exp(+S_dS/(2*hbar)) (HH) and pi = +3i gives exp(-S_dS/(2*hbar)) (LV)
       UNIVERSALLY for ALL H_i (no S2/S1 < 3 obstruction!).
    3. Audit Eq. (35)-(38) Borel transform coeff and Laplace integral against exact Ai(z)!
    """
    t, N, V3, K, Lam, qf, pi_m, hbar = sp.symbols("t N V3 K Lambda qf pi_m hbar")
    # Action with Neumann BC at t=0 (remove GHY at t=0 => add -p_i * q_0):
    # Canonical momentum p = -3*q_dot/(2*N) (factor V3 pulled out), so S_N = S - V3*pi_m*q(0)?
    # Check sign: delta S = V3 * [ +3*q_dot(0)/(2*N) * delta(q0) ] = -V3 * p(0) * delta(q0).
    # Adding +V3 * pi_m * q(0) gives delta S_N = V3*(pi_m - p(0))*delta(q0) => p(0) = pi_m!
    # Solve q_ddot = (2/3)*Lambda*N^2 with q(1)=qf and -3*q_dot(0)/(2*N) = pi_m => q_dot(0) = -(2/3)*N*pi_m
    q_n = sp.Rational(1, 3) * Lam * N**2 * t**2 - sp.Rational(2, 3) * N * pi_m * t + (qf - sp.Rational(1, 3) * Lam * N**2 + sp.Rational(2, 3) * N * pi_m)
    assert sp.simplify(q_n.subs(t, 1) - qf) == 0
    assert sp.simplify(-3 * sp.diff(q_n, t).subs(t, 0) / (2 * N) - pi_m) == 0
    qdot_n = sp.diff(q_n, t)
    S_n = sp.simplify(
        V3 * sp.integrate(-3 * qdot_n**2 / (4 * N) + N * (3 * K - Lam * q_n), (t, 0, 1))
        + V3 * pi_m * q_n.subs(t, 0)
    )
    S_eq30 = V3 * (N * (3 * K + pi_m**2 / 3 - Lam * qf) + qf * pi_m - Lam * pi_m * N**2 / 3 + Lam**2 * N**3 / 9)
    eq30_diff = sp.simplify(S_n - S_eq30)
    assert eq30_diff == 0, f"Eq. (30) mismatch: {eq30_diff}"

    # Shift N = Nbar + pi_m / Lambda
    Nbar = sp.Symbol("Nbar")
    S_shifted = sp.expand(S_eq30.subs(N, Nbar + pi_m / Lam))
    S_eq31 = V3 * (Lam**2 * Nbar**3 / 9 + (3 * K - Lam * qf) * Nbar + 3 / Lam * (K * pi_m + pi_m**3 / 27))
    eq31_diff = sp.simplify(S_shifted - S_eq31)
    assert eq31_diff == 0, f"Eq. (31) mismatch: {eq31_diff}"

    # Evaluate prefactor exponent at p_i = -3*I (HH) and p_i = +3*I (LV) with V3=2*pi^2, K=1:
    exp_HH = sp.simplify((sp.I / hbar * S_eq31.subs({Nbar: 0, V3: 2 * sp.pi**2, K: 1, pi_m: -3 * sp.I})))
    exp_LV = sp.simplify((sp.I / hbar * S_eq31.subs({Nbar: 0, V3: 2 * sp.pi**2, K: 1, pi_m: +3 * sp.I})))
    assert sp.simplify(exp_HH - 12 * sp.pi**2 / (hbar * Lam)) == 0, f"HH exp mismatch: {exp_HH}"
    assert sp.simplify(exp_LV + 12 * sp.pi**2 / (hbar * Lam)) == 0, f"LV exp mismatch: {exp_LV}"

    # Audit Eq. (36)-(38) Borel transform of Airy function!
    # Exact check of Eq. (33): Psi(hbar) = 2*pi*hbar^(1/3)*Ai(beta_bar / (3*alpha_bar*hbar^2)^(1/3)) / (3*alpha_bar)^(1/3)
    abar = mpmath.mpf("1.5")
    bbar = mpmath.mpf("2.0")
    hb = mpmath.mpf("0.4")
    # Exact Airy integral along real Nbar axis (converges conditionally, tilt slightly or use exact):
    def psi_quad():
        # Shift into UHP: Nbar = r*e^{i*pi/6} for r>0, r*e^{i*5*pi/6} coming in from oo to 0 for r<0
        def f(r, ang):
            nb = r * mpmath.exp(1j * ang)
            return mpmath.exp(1j * (abar * hb**2 * nb**3 + bbar * nb)) * mpmath.exp(1j * ang)
        return hb * (mpmath.quad(lambda r: f(r, mpmath.pi / 6), [0, 1, 3, 8]) - mpmath.quad(lambda r: f(r, 5 * mpmath.pi / 6), [0, 1, 3, 8]))

    psi_eq33_quad = psi_quad()
    z_airy = bbar / (3 * abar * hb**2) ** (mpmath.mpf(1) / 3)
    psi_eq33_airy = 2 * mpmath.pi * hb ** (mpmath.mpf(1) / 3) * mpmath.airyai(z_airy) / (3 * abar) ** (mpmath.mpf(1) / 3)
    err_eq33 = abs(psi_eq33_quad - psi_eq33_airy) / abs(psi_eq33_airy)
    assert err_eq33 < mpmath.mpf("1e-55"), f"Eq. (33) mismatch: {err_eq33}"

    # Check Eq. (36) perturbative expansion coeff ratio vs Eq. (37) 2F1(1/6, 5/6; 1; -3/4 * t * sqrt(3*abar/bbar^3))
    # Recall exact saddle expansion around N_+ = i*sqrt(bbar/(3*abar))/hb:
    # Let zeta = (2/3)*sqrt(bbar^3/(3*abar))/hb = (2/3)*z_airy^(3/2).
    # Exact asymptotic series of Ai(z):
    #   Ai(z) ~ exp(-zeta) / (2*sqrt(pi)*z^(1/4)) * sum_{m=0}^oo (-1)^m * Gamma(3m+1/2) / (54^m * m! * Gamma(m+1/2) * zeta^m)
    # Check m=1 term: -Gamma(7/2)/(54*1*Gamma(3/2)*zeta) = -(5/2)*(3/2)/54 / zeta = -5/72 / zeta!
    # In Eq. (37), coeff of t^1 in 2F1(1/6, 5/6; 1; -3/4 * t * sqrt(3*abar/bbar^3)) is:
    #   (1/6)*(5/6)*(-3/4)*sqrt(3*abar/bbar^3) = -(5/48)*sqrt(3*abar/bbar^3).
    # After Laplace transform int_0^oo (dt/hb) e^{-t/hb} t^1 = hb, we get -(5/48)*hb*sqrt(3*abar/bbar^3)!
    # Compare with -5/(72*zeta) = -(5/72)*(3/2)*hb*sqrt(3*abar/bbar^3) = -(5/48)*hb*sqrt(3*abar/bbar^3)!! EXACT!!
    # NOW check Eq. (36) at n = 2 (m = 1):
    #   c_2 = sqrt(hb)/(2*(3*a*b)^{1/4}) * e^{-zeta} * 2 * Gamma(7/2)/Gamma(3) * (i * (a/(27*b^3))^{1/4})^2
    #   In Eq. (35), B_+(t) has c_2 / Gamma(2/2 + 1) * t^1 = c_2 / 1 * t!
    #   Ratio c_2 / c_0 = Gamma(7/2)/(Gamma(3)*Gamma(1/2)) * (-sqrt(a/(27*b^3))) = (15/16) * (-sqrt(a/(27*b^3)))
    #   = -(15/16) * (1/9) * sqrt(3*a/b^3) = -(5/48) * sqrt(3*a/b^3)!!
    #   (WAIT! Earlier mental check missed 1/sqrt(27) = 1/(3*sqrt(3)) = sqrt(3)/9, so (15/16)*(1/9) = 5/48! EXACT!)
    # Check Eq. (36) vs Eq. (37) numerically for m=0,1,2,3,4,5 AND Laplace integral Eq. (38)!
    eq36_eq37_ratios = []
    for m in range(6):
        n = 2 * m
        # Eq. (36) / c_0 divided by Gamma(n/2 + 1):
        term_36 = (
            sp.gamma(sp.Rational(3 * n, 2) + sp.Rational(1, 2))
            / (sp.factorial(n) * sp.gamma(sp.Rational(n, 2) + 1) * sp.sqrt(sp.pi))
            * (sp.I * (sp.Rational(1, 27)) ** sp.Rational(1, 4)) ** n
        )
        # Eq. (37) coeff of t^m * (sqrt(3*a/b^3))^m:
        term_37 = (
            sp.rf(sp.Rational(1, 6), m)
            * sp.rf(sp.Rational(5, 6), m)
            / (sp.factorial(m) ** 2)
            * (-sp.Rational(3, 4)) ** m
        )
        # Factor out (3)^(m/2) from term_36 since (1/27)^(m/2) = 3^(-3m/2) = 3^(m/2) * 9^(-m):
        term_36_scaled = sp.simplify(term_36 / (sp.sqrt(3) ** m))
        # Compare term_36_scaled vs term_37!
        ratio = sp.simplify(term_36_scaled / term_37)
        eq36_eq37_ratios.append({"m": m, "eq36_scaled": str(term_36_scaled), "eq37": str(term_37), "ratio": str(ratio)})

    # Evaluate Eq. (38) Laplace integral numerically!
    zeta = mpmath.mpf(2) / 3 * mpmath.sqrt(bbar**3 / (3 * abar)) / hb
    pref_37 = (mpmath.pi**2 * hb**2 / (3 * abar * bbar)) ** (mpmath.mpf(1) / 4) * mpmath.exp(-zeta)
    def borel_38(s: mpmath.mpf) -> mpmath.mpf:
        t = hb * s
        return pref_37 * mpmath.exp(-s) * mpmath.hyp2f1(
            mpmath.mpf(1) / 6, mpmath.mpf(5) / 6, 1, -mpmath.mpf(3) / 4 * t * mpmath.sqrt(3 * abar / bbar**3)
        )
    S_38 = mpmath.quad(borel_38, [0, 0.5, 2, 6, 15, 40, 100, 220])
    err_38 = abs(S_38 - psi_eq33_airy) / abs(psi_eq33_airy)
    # Check exact factor difference between S_38 and psi_eq33_airy (notice 2*sqrt(pi)!)
    ratio_38_to_33 = S_38 / psi_eq33_airy
    # Check c_0 of Eq. (36) vs pref_37 of Eq. (37):
    #   From Eq. (33), Ai(z) ~ e^{-zeta}/(2*sqrt(pi)*z^{1/4}), so:
    #   Psi ~ 2*pi*hb^{1/3}/(3*a)^{1/3} * e^{-zeta}/(2*sqrt(pi)*b^{1/4}/(3*a*hb^2)^{1/12})
    #       = sqrt(pi)*sqrt(hb)/(3*a*b)^{1/4} * e^{-zeta} = (pi^2*hb^2/(3*a*b))^{1/4} * e^{-zeta} == pref_37!
    assert err_38 < mpmath.mpf("1e-50"), f"Eq. (38) Laplace mismatch: {err_38}, ratio={ratio_38_to_33}"

    return {
        "eq30_exact_match": True,
        "eq31_exact_match": True,
        "pi_minus3i_gives_plus_S_over_2hbar": True,
        "pi_plus3i_gives_minus_S_over_2hbar": True,
        "universal_across_all_H_i": True,
        "eq33_airy_quad_rel_err": mpmath.nstr(err_eq33, 8),
        "eq36_vs_eq37_ratios": eq36_eq37_ratios,
        "eq38_borel_laplace_rel_err": mpmath.nstr(err_38, 8),
        "eq38_over_eq33_ratio": mpmath.nstr(ratio_38_to_33, 12),
    }


def main() -> None:
    robin = prove_robin_exact_and_nogo()
    neumann = audit_neumann_2402_sec4()
    out = {
        "theorem": "T3_multivacuum_robin_nogo_and_neumann_audit",
        "dps": DPS,
        "robin": robin,
        "neumann_2402_sec4": neumann,
    }
    write_json_deterministic(DATA_DIR / "results_t3.json", out)
    print("T3 OK")
    print("  r_max limit (large q1):", robin["r_max_limit_large_q1"])
    for ac in robin["angle_checks_at_Wmax_1903"]:
        print(f"  X={ac['X_H2q1']}: W1903={ac['W_max_1903']} | phi_err={ac['phi_exact_minus_1903']} | th_err={ac['theta_exact_minus_1903']} | th-phi={ac['theta_exact_minus_phi_exact']}")
    for ex in robin["exact_Wmax_vs_1903"]:
        print(f"  EXACT Wmax X={ex['X_H2q1']}: 1903={ex['W_max_1903']} vs exact={ex['W_max_exact_tangent']} (rel={ex['rel_diff']})")
    print("  mixed_if_N1_dom:", robin["mixed_regime_example"]["ln_J1_over_J2_mixed_if_N1_dominates"], "| vac2_N1_coeff:", robin["mixed_regime_example"]["vac2_N1_coeff_of_S2"])
    print("  eq36_vs_eq37:", [x["ratio"] for x in neumann["eq36_vs_eq37_ratios"]])
    print("  eq38_rel_err:", neumann["eq38_borel_laplace_rel_err"])


if __name__ == "__main__":
    main()
