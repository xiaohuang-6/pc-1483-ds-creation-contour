# PC-1483 — Two-Vacuum Picard–Lefschetz Classification, Resurgence & LHP Continuity, Multi-Vacuum Robin No-Go Window, Higher-Curvature Cancellation, and Local WDW Phase Diagram

This repository contains a **partial result** toward OpenRSI Physics Commons problem **[PC-1483 · Hartle-Hawking no-boundary versus Linde-Vilenkin tunneling rate for de Sitter vacuum creation](https://openrsi.foundation/openrsi-physics/commons/p/PC-1483/)** (`PC-001483`).

## Relationship to Prior Work

- **Builds on and does not duplicate** accepted community submission **[#5165](https://github.com/OpenRSI-Foundation/physics-commons/issues/5165)** (`PCR-5165`, Qian & Yu, 22 Dec 2026, AI-checked 23 Dec 2026), which analyzed a *real* self-adjoint Robin condition in a single closed de Sitter minisuperspace with outgoing inhomogeneous forcing (overlapping with `arXiv:2611.32987v1`, Sec. IX).
- **Directly addresses** PC-1483's stated *"possible first step"* (two de Sitter vacua under fixed Picard–Lefschetz contours), cross-checks the full-line LHP lapse contour of `arXiv:1705.05340v2` / `1708.05104v2` / `2402.09981v3` Sec. II.A via exact non-perturbative Airy identities and a complex-$\hbar$ phase scan, proves a universal **two-vacuum complex-Robin no-go window** $S_2/S_1 < 3$ (large-$q_f$ limit), proves **topological cancellation vs non-universality** in 4D Gauss–Bonnet and $f(R)$ gravity, derives the **exact two-vacuum & $N$-vacuum local WDW rate-equation phase diagram / identifiability Jacobian** (including ETW-brane bounds), and delivers a dynamic audit of `12` calculation-checked claims and `27` primary-source entries (`33` distinct sources in `sources.md`, including `arXiv:1708.05104v2` and 2025–2026 arXiv preprints through 22 Dec 2026).

We do **not** claim that a UV completion uniquely selects a single cosmological boundary condition across the full string landscape; that overarching question remains open.

## Headline Results

| Theorem | Script | Certified Key Result |
|---|---|---|
| **T1** | `scripts/prove_theorem_1.py` | Exact 4-saddle ($N_{c_1,c_2} = c_1(u + c_2 i)/H_i^2$) & Airy propagators: $G_{\rm causal} = A\operatorname{Ai}(z_0)[\operatorname{Ai}(z_f)+i\operatorname{Bi}(z_f)]$ (`3.13e-63`), $G_{\rm UHP} = 2A\operatorname{Ai}(z_0)\operatorname{Ai}(z_f)$ (`5.67e-79`), $G_{\rm LHP} = iA[\operatorname{Bi}(z_0)\operatorname{Ai}(z_f)+\operatorname{Ai}(z_0)\operatorname{Bi}(z_f)]$ (`1.13e-79`, `Re/|G|=1.72e-145`). Exact 2-vacuum ratios & tensor-mode sign check ($l=2,3,4$). |
| **T2** | `scripts/prove_theorem_2.py` | 8-saddle $x$-plane thimble audit of `arXiv:2402.09981v3` Regions (i)–(iii); $\gamma=0$ resurgence cancellation to `5.85e-81`, lateral Borel discontinuity to `5.85e-81`, exact Stokes reconstruction $G_{\rm full} = \mathcal{S}_0^+ G_0 + G_{x_1} + G_{x_3} = \mathcal{S}_0^- G_0$ to `1.70e-81`; exact non-perturbative LHP Airy identity (`2.40e-80`) and smooth complex-$\hbar$ scan $\theta\in[-0.2,0.2]$ (with $\theta=0$ reality/WDW credited to `1705.05340v2` & `1708.05104v2`; $\hat{H}_{\rm WDW} G_{\rm LHP} = 0$ to `1.54e-79`). |
| **T3** | `scripts/prove_theorem_3.py` | **Two-Vacuum Complex-Robin No-Go Theorem:** A vacuum-independent imaginary Robin parameter $\beta = -i|\beta|$ (`arXiv:1903.06757v2`) lies inside both nonsingular HH windows iff $X_2 r^2 - (3X_2+2)r + 4 < 0$ ($r=S_2/S_1$, $X_2=H_2^2 q_1$), implying $S_2/S_1 < 3$ as $X_2 \to \infty$. Exact upper-saddle weight $2(W-1)^3+1$ computed directly from $S_{\rm tot}$ gives $f(1/8) = -87/256$ ($\ln(J_1/J_2)_{\rm mixed} = (103/8)\pi^2 \approx 127.071$ if $N_1$ dominates for vac 2, no saddle gives $e^{-S_2}$). Contrasts with `#5165` real-Robin fine-tuning and verifies scale-invariant Neumann `arXiv:2402.09981v3` Sec. IV (`eq38_rel_err = 5.79e-81`). |
| **T4** | `scripts/prove_theorem_4.py` | Exact $f(R)$ trace EOM, $S_E = -S_{\rm Wald}$ (`< 2.2e-78`), constant $c_2 R^2$ cancellation in $S_2-S_1$ vs $c_3 R^3$ shift $24\pi^2(L_1-L_2)(1/(L_1 L_2)-32 c_3)$. 4D Gauss–Bonnet $\chi(S^4)=2$, $\chi(B^4)=1$, exact cancellation in two-vacuum $S^4$ ratios, zero-crossing $\alpha_{\rm GB}\Lambda = -3/4$, and `arXiv:2308.01310v3` crossover $x_0 = 2 + 2^{1/3} + 2^{2/3}$. |
| **T5** | `scripts/prove_theorem_5.py` | Exact 2-dS M-matrix inversion, Möbius creation-sign identifiability Jacobian (`sens` $\to 1$ in swampy limit, $\to 0$ in cascade/trap regimes; exact Robin `mixed_Robin` columns for both $S_1=20,S_2=40$ and $S_2/S_1=16$), 5-dS inverse-positive M-matrix & 120-term Neumann series (`0e-78`), ETW BoS/Boundary bounds (`2411.11944v1` Eqs. 15–21), and rationalized CdL limit `r(x,1)=1/(1+x)^2` ($B \to S_f$). |
| **Audit** | `scripts/audit_literature.py` | Dynamic primary-source audit: `12` `checked_by_calculation` entries (zero hardcoded `verified`/`confirmed` booleans, **`2` dynamically flagged:** `AUD-06` PRL typo in `1903.06757v2` $\tan\varphi$ denominator `-4` vs `-2`, `AUD-07` `1903.06757v2` $S^{(2)}$ factor-of-2 / $\pi^2$ normalization; `AUD-10` withdrawn in revision 1 because `2205.09772v4` explicitly states $\Gamma_{1\to 2}\ll\Gamma_{1\to T},\Gamma_{2\to T}$) + `27` `manual_reading_only` entries. |

## Verification Summary

- **Independent ISO C++17 cross-check** (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, zero warnings, zero external dependencies):
  `T1_ERR=2.82e-13`, `T2_ERR=9.93e-16`, `T3_ERR=1.62e-15`, `T4_ERR=2.84e-16`, `T5_ERR=1.11e-16` (`CPP_MAX_ERR=2.82e-13`).
- **C++17 vs 80-dps Arb/mpmath:** `G_causal_rel=2.644e-13`, `G_LHP0_rel=6.454e-14`, `G_x1_rel=4.627e-16`, `r_max10_rel=0.000e+00`, `mixed_lnr_rel=7.828e-16`.
- **Adversarial tamper suite:** `32/32` rejected (`data/tamper_report.json`), including `python3 -O` and `PYTHONOPTIMIZE=1` refusal with exit code `2`.
- **Hygiene:** `PYC_COUNT=0`, `LEAK_HITS=0`, SHA-256 `manifest.json` verified.

## Reproduce

```bash
bash verify.sh
```

Dependencies: Python 3.13 with `sympy`, `python-flint`, `mpmath`, `numpy`, and `g++` supporting `-std=c++17`. Note `verify.sh` refuses `PYTHONOPTIMIZE` and `-O` with exit code `2`.

## Repository Layout

- `proof.md` — full mathematical proofs and tables
- `sources.md` — verified references, arXiv versions/dates, and Crossref DOIs
- `log.md` — chronological audit and bug-catch notes
- `scripts/` — `common_qc.py`, `prove_theorem_1..5.py`, `audit_literature.py`, `tamper_test.py`, `check_all.py`
- `cpp/qc_check.cpp` — independent zero-dependency ISO C++17 cross-check
- `data/` — deterministic certified JSON outputs (`results_t1..t5.json`, `audit_report.json`, `tamper_report.json`)
- `summary.json`, `check_output.txt`, `manifest.json`, `trace/events.jsonl`
- `verify.sh` — single-command verifier
- `LICENSE` — Apache-2.0 (code) and CC BY 4.0 (text/data)
