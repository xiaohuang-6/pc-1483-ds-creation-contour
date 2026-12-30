# Complete Mathematical Proofs — PC-1483

**Scope:** Partial result toward OpenRSI Physics Commons **[PC-1483](https://openrsi.foundation/openrsi-physics/commons/p/PC-1483/)**: *Hartle–Hawking no-boundary versus Linde–Vilenkin tunneling rate for de Sitter vacuum creation*. We build on (and do **not** duplicate) prior accepted submission [#5165](https://github.com/OpenRSI-Foundation/physics-commons/issues/5165) (`PCR-5165`, Qian & Yu, Dec 2026) and the already-settled resurgence analysis `arXiv:2402.09981v3`.

**Units:** Unless noted otherwise, $8\pi G = M_P^{-2} = 1$, spatial 3-sphere volume $V_3 = 2\pi^2$, curvature $K = 1$, cosmological constant $\Lambda_i = 3H_i^2$, Gibbons–Hawking entropy $S_i = 8\pi^2/H_i^2 = 24\pi^2/\Lambda_i$ (or $S_i/\hbar$ restoring $\hbar$). All symbolic identities are verified in `SymPy 1.14.0`, numerical bounds in `python-flint 0.9.0` (80-dps Arb) and `mpmath 1.4.1` (80–140 dps), and independently cross-checked in zero-dependency ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`).

---

## Theorem 1 — Two-Vacuum Picard–Lefschetz Classification, Exact Airy Propagators, and Tensor-Mode Stability

**Setup.** In minisuperspace $ds^2 = -(N^2/q)\,dt^2 + q\,d\Omega_3^2$ with $q(0)=q_i$, $q(1)=q_f$ and constant lapse $\dot N = 0$, the Einstein–Hilbert action with GHY boundary terms is
$$S[N,q] = 6\pi^2 \int_0^1 dt \left[ -\frac{\dot q^2}{4N} + N(1 - H^2 q) \right] = V_3 \int_0^1 dt \left[ -\frac{3\dot q^2}{4N} + N(3K - \Lambda q) \right].$$
The classical solution $q_{\rm cl}(t) = H^2 N^2 t(t-1) + (q_f - q_i)t + q_i$ satisfies the Euler–Lagrange equation identically (`euler_lagrange_residual = "0"`) and yields
$$S_{\rm on}(N) = \alpha N^3 + \beta N + \frac{\gamma}{N}, \qquad \alpha = \frac{V_3 \Lambda^2}{36},\quad \beta = V_3\!\left(3 - \frac{\Lambda(q_i+q_f)}{2}\right),\quad \gamma = -\frac{3V_3}{4}(q_f-q_i)^2.$$

**Saddle Points ($q_i = 0$, $q_f > H^{-2}$).** Writing $u = \sqrt{H^2 q_f - 1} > 0$, the four stationary points in the `1903.06757` convention are
$$N_{c_1, c_2} = \frac{c_1}{H^2}(u + c_2 i), \qquad S(N_{c_1,c_2}) = \frac{4\pi^2}{H^2}\,c_1\bigl(c_2 i - u^3\bigr), \qquad c_1, c_2 \in \{-1, +1\}.$$
The real part of the exponent is $\operatorname{Re}[i S(N_{c_1,c_2})/\hbar] = -c_1 c_2 \frac{4\pi^2}{\hbar H^2} = -\operatorname{sgn}(\operatorname{Im} N)\frac{S_{\rm dS}}{2\hbar}$:
- Upper half-plane ($\operatorname{Im} N > 0$, $c_1 c_2 = +1$): **tunneling / Linde–Vilenkin** weight $e^{-S_{\rm dS}/(2\hbar)}$, Euclidean regularity slope $\dot q(0)/(2N) = -i$.
- Lower half-plane ($\operatorname{Im} N < 0$, $c_1 c_2 = -1$): **no-boundary / Hartle–Hawking** weight $e^{+S_{\rm dS}/(2\hbar)}$, Euclidean regularity slope $\dot q(0)/(2N) = +i$.

**Exact Airy Propagators.** The Wheeler–DeWitt operator $\hat{H}_{\rm WDW} = -\frac{\hbar^2}{3V_3}\partial_q^2 + V_3(3 - 3H^2 q)$ reduces identically to $\psi''(z) - z\psi(z)$ under $z(q) = c(H^{-2} - q)$ with $c = (9V_3^2 H^2/\hbar^2)^{1/3}$. At $q_i = 0$, $\frac{2}{3} z_0^{3/2} = \frac{S_{\rm dS}}{2\hbar} = \frac{4\pi^2}{\hbar H^2}$ exactly. Letting $A = \frac{3\pi V_3}{\hbar c}$ and taking principal $\sqrt{N}$ ($\arg N \in (-\pi, \pi)$) in $G[q_f,0] = \sqrt{\frac{3iV_3}{4\pi\hbar}}\int \frac{dN}{\sqrt{N}} e^{iS_{\rm on}(N)/\hbar}$, deformed 80–140 dps quadrature certifies all three fixed-contour prescriptions (`H=0.9, q_f=3.0, \hbar=1`, $A = 13.1362639121617995\dots$):

| Contour Prescription | Exact Closed Form | Numerical Verification | Leading Weight $|G|^2$ |
|---|---|---|---|
| Causal $N \in (0,\infty)$ | $A\,\operatorname{Ai}(z_0)\bigl[\operatorname{Ai}(z_f) + i\operatorname{Bi}(z_f)\bigr]$ | ratio `1.0 - 3.13e-63 i`; ray independence `1.02e-84` | $e^{-S_i}$ (LV) |
| Full-line UHP ($N \in (-\infty,\infty)$ above $0$) | $2A\,\operatorname{Ai}(z_0)\operatorname{Ai}(z_f)$ | rel err `5.67e-79`; `Im/|G|=0.0`; 2nd point `2.0+0i` | $e^{-S_i}$ (LV) |
| Full-line LHP ($N \in (-\infty,\infty)$ below $0$) | $iA\bigl[\operatorname{Bi}(z_0)\operatorname{Ai}(z_f) + \operatorname{Ai}(z_0)\operatorname{Bi}(z_f)\bigr]$ | rel err `1.13e-79`; `Re/|G|=1.72e-145`; 2nd point `1.0000000000i` | $e^{+S_i}$ (HH) |

Note that early evaluation of $G_{\rm LHP}$ along a small semicircle $r_0 = 1$ suffered catastrophic cancellation from $\exp(+|\gamma|/r_0)$; choosing $r_0 = 2.2$ (near $|N_4| = \sqrt{q_f}/H$) and 140-dps internal arithmetic eliminates cancellation and confirms both coefficients $c_A/(A\operatorname{Bi}(z_0)) = i$ (`Re = 1.00e-145`) and $c_B/(A\operatorname{Ai}(z_0)) = i$ (`Re = -2.57e-103`) identically.

**Two-Vacuum Ratios ($S_1 < S_2$, $H_1 > H_2$).** Certified 80-dps values from `data/results_t1.json`:

| Benchmark | $S_2/S_1$ | $S_2 - S_1$ | $\ln(J_1/J_2)_{\rm LV}^{\rm exact\,Airy}$ | $\ln(J_1/J_2)_{\rm LV}^{\rm 1\text{-}loop\,WKB}$ | $\ln(J_1/J_2)_{\rm HH} - \ln(J_1/J_2)_{\rm LV}$ |
|---|---|---|---|---|---|
| `near_degenerate` ($q_f=4$) | `1.5625` | `44.413220` | `44.085019` | `44.086257` | `-88.826440` |
| `factor_3_robin_threshold` ($q_f=10$) | `3.0000` | `52.637890` | `52.046148` | `52.052855` | `-105.275780` |
| `hierarchy_10x` ($q_f=50$) | `10.0000` | `710.611517` | `709.355631` | `709.358754` | `-1421.223034` |
| `infl_vs_late_toy` ($q_f=250$) | `25.0000` | `7579.856180` | `7577.998552` | `7577.999394` | `-15159.712360` |

**Tensor Perturbations ($l = 2, 3, 4$).** Using the regular mode $g(t)/\sqrt{q}$ in `S^{(2)} = \pi^2 \int_0^1 dt\, N [q^2 \dot\phi^2/N^2 - l(l+2)\phi^2]`, SymPy confirms the exact mode ODE residual is `0` for $l=2,3,4$ and gives the exact large-$u$ expansion of $S^{(2)}/(\pi^2/H^2)$:
- $l=2$: $N_4$ (LHP/HH) gives $-8u + 24i + 64/u - 192i/u^2$ ($\operatorname{Re}[iS^{(2)}] = -219.4855 < 0$ at $u=10, H=1$, **Gaussian suppressed**); $N_1$ (UHP/LV) gives the conjugate imaginary part ($\operatorname{Re}[iS^{(2)}] = +219.4855 > 0$, **inverse-Gaussian enhanced**).
- $l=3$: $-15u \pm 60i + \dots$ ($\mp 515.6017$); $l=4$: $-24u \pm 120i + \dots$ ($\mp 956.9568$).
- This flags `AUD-07` in `arXiv:1903.06757v2` p. 4, whose printed coefficient $l(l+1)(l+2)/2$ (12 at $l=2$) corresponds to the standard $\frac{1}{2}\int$ normalization rather than the printed $\pi^2\int$ (factor of $2\pi^2$ difference; stability signs match).

---

## Theorem 2 — Resurgence, Exact Borel–Laplace Cancellation, Exact Non-Perturbative LHP Airy Form, and Complex-$\hbar$ Phase Scan

**8-Saddle $x$-Plane Decomposition.** Setting $N = x^2$ yields $F(x) = \frac{i}{\hbar}(\alpha x^6 + \beta x^2 + \gamma/x^2)$ with 8 saddle points $x_n^\pm = e^{i\pi n/2}\bigl[(\pm(-1)^n\sqrt{12\alpha\gamma+\beta^2}-\beta)/(6\alpha)\bigr]^{1/4}$ ($n=0,1,2,3$), all verified to $< 10^{-70}$ (and $< 10^{-15}$ in C++17). Normalized RK4 dual-thimble tracking under $\hbar = e^{i\theta}$ reproduces the exact causal Stokes behavior of `arXiv:2402.09981v3` Figs. 3 and 5:
- **Region (i)** ($\alpha=1, \beta=-3, \gamma=-0.1, \theta=0$): non-degenerate (`pos_x = ['x_0^+', 'x_0^-']`).
- **Region (ii)** ($\alpha=1, \beta=-3, \gamma=-1$): on Stokes line at $\theta=0$ (`gap=0`); both $\theta = +\pi/10$ and $\theta = -\pi/10$ (`gap=0.037605`) select the same unique tunneling saddle `pos_x = ['x_0^+']`.
- **Region (iii)** ($\alpha=1, \beta=3, \gamma=-0.1$): on Stokes line at $\theta=0$ (`gap=0`); $\theta = +\pi/10$ yields `pos_x = ['x_0^+', 'x_0^-']` (`n_full_x`: 4 saddles $x_0^\pm, x_2^\pm$), while $\theta = -\pi/10$ jumps to `pos_x = ['x_0^+']` (`n_full_x`: 2 tunneling saddles $x_0^+, x_2^+$).

*(Note on methodology: the hyperbola-crossing diagnostic counters `n_uhp_N` and `n_lhp_N` in `data/results_t2.json` count unsigned curve crossings and can include canceling $\pm 1$ loops; exact signed homology weights for UHP/LHP come from the exact Airy identities of Theorem 1 and the exact resurgence identity below.)*

**Exact $\gamma = 0$ Resurgence Cancellation (`alpha=1, beta=2, hbar=0.2`, $t_0 = \sqrt{4\beta^3/(27\alpha)} = \sqrt{32/27}$).** SymPy verifies the perturbative coefficients $c_n$ and Borel hypergeometric identity ${}_2F_1(\frac{1}{6}, \frac{5}{6}; 1; \frac{27t^2\alpha}{4\beta^3})$ exactly for $n=0,\dots,5$. Integrating the discontinuity along $[t_0, \infty)$ using ${}_2F_1(\frac{1}{6},\frac{5}{6};1;z+i0) - {}_2F_1(\frac{1}{6},\frac{5}{6};1;z-i0) = i\,{}_2F_1(\frac{1}{6},\frac{5}{6};1;1-z)$ (checked to `< 1e-30`) and integrating $G|_{x_1}$ along the convergent upper-half-plane contour $\arg x = \frac{5\pi}{12} \to \text{arc}(|x_1|) \to \frac{\pi}{12}$ gives:
- Cancellation $|(\mathcal{S}_0^+ - \mathcal{S}_0^-)G_0 + (G|_{x_1} + G|_{x_3})| / |\text{disc}| =$ **`5.8511506e-81`**.
- Lateral Borel difference vs Eq. (23) discontinuity: **`5.8511059e-81`**.
- Exact reconstruction of $G_{\rm full}$ (integrated along $\arg x = \pi/12$):
  $$G_{\rm full} = \mathcal{S}_0^- G_0 = \mathcal{S}_0^+ G_0 + G|_{x_1} + G|_{x_3}$$
  both holding to **`1.7020883e-81`**, proving that the Stokes multiplier jump ($0 \to +1$ for $x_1, x_3$) cancels the Borel discontinuity identically. Note $G|_{x_1}/L_0 = 0.47847852714436186087$ (i.e. $n_{x_1} = \frac{1}{2}$ in Eq. (27) so $2G|_{x_1}/L_0 = 0.956957$ matches the 1-loop prediction $1 - \frac{5}{12}\sqrt{3\alpha/\beta^3}\,\hbar = 0.948969$ up to $\mathcal{O}(\hbar^2)$).

**Exact Non-Perturbative LHP Airy Form and Complex-$\hbar$ Phase Scan (`arXiv:2402.09981v3` Sec. II.A, p. 6; cf. `arXiv:1705.05340v2`, `arXiv:1708.05104v2`).** For Region (ii) ($q_i=0, q_f > 3/\Lambda$) with $N\in(-\infty,\infty)$ bypassing $N=0$ in the LHP, `arXiv:2402.09981v3` asks whether the $\theta \to 0^\pm$ limit of $G_{\rm LHP}(\hbar)$ is continuous, real, and satisfies the Wheeler–DeWitt equation. We explicitly **withdraw** any claim to have newly established the $\theta=0$ reality or homogeneous Wheeler–DeWitt properties: Diaz Dorronsoro et al. (`arXiv:1705.05340v2`, Sec. II, Eqs. (2.3), (2.6), (2.7)–(2.8); published *Phys. Rev. D* **96**, 043505, Eqs. (5), (8), (9)–(10)) and Feldbrugge, Lehners, and Turok (`arXiv:1708.05104v2`, Sec. I.B and Sec. III.B.2, Eqs. (17)–(18); *Phys. Rev. D* **97**, 023509) already showed that this exact whole-real-line lapse contour passing below $N=0$ yields a real solution of the homogeneous Wheeler–DeWitt equation at $\theta=0$ (in our principal-$\sqrt{N}$ branch convention, this carries an overall phase $i$). What our 140-dps deformed contour quadrature across $\theta \in \{0.2, 0.05, 10^{-4}, 10^{-10}, 0, -10^{-10}, -10^{-4}, -0.05, -0.2\}$ adds beyond those semiclassical saddle-point analyses is:
1. **Exact non-perturbative closed form (all $\theta$):** $G_{\rm LHP}(q_f,0;\hbar) = i A\bigl[\operatorname{Bi}(z_0)\operatorname{Ai}(z_f) + \operatorname{Ai}(z_0)\operatorname{Bi}(z_f)\bigr]$, matching quadrature to **`2.40e-80`** at $\theta=0$ and `< 1e-55` for every $\theta$ scanned.
2. **Smooth continuity across $\theta = 0$:** Along the complex-$\hbar$ phase scan, no Stokes jump appears in the full sum; $|G_{\rm LHP}(+10^{-10}) - G_{\rm LHP}(-10^{-10})|/|G_{\rm LHP}(0)| = 1.0302\times 10^{-8} = \mathcal{O}(2|S(N_4)|\theta)$.
3. **Reality up to global phase (consistency check with `1705.05340v2`):** At $\theta = 0$, $\operatorname{Re}(G_{\rm LHP})/|G_{\rm LHP}| =$ **`5.84e-146`** (purely imaginary in our $\sqrt{N}$ branch, hence a real standing wave up to $i$).
4. **Wheeler–DeWitt equation (consistency check with `1705.05340v2`):** Differentiating directly under the contour integral gives $|\hat{H}_{\rm WDW} G_{\rm LHP}|/|G_{\rm LHP}| =$ **`1.537e-79`**.

---

## Theorem 3 — Multi-Vacuum Complex-Robin No-Go Window and Scale-Invariant Neumann Audit

**Exact Verification of `arXiv:1903.06757v2` (Complex/Euclidean Robin BC).** Augmenting the action by $S_{\rm tot} = S + \alpha q_0 + q_0^2/(2\beta)$ yields the Robin BC $B = 3\pi^2\dot q_0/N + \alpha + q_0/\beta = 0$ (`B_res = 0`). Setting $\alpha = -6\pi^2 i$ fixes the lower saddles $N_{3,4} = (-i \pm u)/H^2$ at $q_0 = 0$ with $S(N_{3,4}) = \frac{4\pi^2}{H^2}(-i \mp u^3)$ while moving $N_{1,2} = (i \pm u)/H^2 + 6\pi^2\beta$ with $q_0 = 12\pi^2\beta(i + 3\pi^2\beta H^2)$. For imaginary $\beta = -i|\beta|$, isolating $N_4$ below $N_1$ requires $|\beta| > \beta_{\min}(H) = \frac{1}{3\pi^2 H^2}$, while avoiding the zero-volume singular locus $q_{\rm cl}(t;N)=0$ requires $|\beta| < \beta_{\max}(H, q_1) = \frac{1}{3\pi^2 H^2}\frac{3H^2 q_1 - 4}{H^2 q_1 - 2}$ (for $H^2 q_1 > 2$).

**Audit Catch (`AUD-06`).** Direct implicit differentiation of $q_{\rm cl}(t; N) = 0$ at $(t=0, N=N_4)$ yields the exact tangent $\tan\varphi_{\rm exact} = \frac{(-2+W)\sqrt{X-1}}{X+W-2}$ ($W = 3\pi^2|\beta|H^2$, $X = H^2 q_1$), whereas `arXiv:1903.06757v2` p. 4 prints denominator $X + W - 4$ (`7.21%` discrepancy at $X=10$, `35.4%` at $X=3$). Our exact Hessian steepest-descent angle matches the paper's printed $\tan\theta$ to `0.000e+00` (`X=10, 50`), and solving $\tan\theta_{\rm exact} = \tan\varphi_{\rm exact}$ reproduces the paper's exact upper bound $W_{\max}(X) = (3X-4)/(X-2)$ to **`4.50e-22`** (`X=10`) and **`4.64e-24`** (`X=50`).

**Two-Vacuum Complex-Robin No-Go Theorem.** For two de Sitter vacua with $H_1 > H_2$ ($r \equiv S_2/S_1 = H_1^2/H_2^2 > 1$) and common final size $q_1$ with $X_2 \equiv H_2^2 q_1 > 2$, a single vacuum-independent $\beta = -i|\beta|$ lies inside both windows $(\beta_{\min}(H_i), \beta_{\max}(H_i, q_1))$ if and only if $\beta_{\min}(H_2) < \beta_{\max}(H_1, q_1)$, i.e.,
$$X_2 r^2 - (3X_2 + 2)r + 4 < 0 \iff r < r_{\max}(X_2) = \frac{3X_2 + 2 + \sqrt{(3X_2+2)^2 - 16X_2}}{2X_2}.$$
The bound decreases monotonically with $X_2$ toward $\lim_{X_2\to\infty} r_{\max}(X_2) = \mathbf{3}$:

| $X_2 = H_2^2 q_1$ | `2.01` | `2.5` | `3.0` | `5.0` | `10.0` | `100.0` | `10000.0` |
|---|---|---|---|---|---|---|---|
| $r_{\max} = (S_2/S_1)_{\max}$ | `3.411728` | `3.317745` | `3.257334` | `3.145683` | `3.069694` | `3.006696` | `3.000067` |

**Exact Robin Saddle Weights and Mixed-Regime Benchmark.** Evaluating the exact on-shell Robin action $S_{\rm tot}(N)$ (SymPy and 80-dps numerical quadrature, independent of $q_1$) with $W \equiv 3\pi^2|\beta|H^2$ gives
$$2\operatorname{Re}[i S_{\rm tot}(N_{1,2})] = \bigl[2(W-1)^3 + 1\bigr] S_{\rm dS}, \qquad 2\operatorname{Re}[i S_{\rm tot}(N_{3,4})] = +S_{\rm dS}.$$
In particular, $2(W-1)^3+1 = -1$ (i.e., $e^{-S_{\rm dS}}$) occurs only in the Dirichlet limit $W=0$, and crosses zero at $W_0 = 1 - 2^{-1/3} \approx 0.206299$, where $1/W_0 = 2 + 2^{1/3} + 2^{2/3} = x_0 \approx 4.847322$ (matching the `arXiv:2308.01310v3` crossover in Theorem 4). For $H_1 = 2, H_2 = 0.5$ ($S_1 = 2\pi^2, S_2 = 32\pi^2, S_2/S_1 = 16 > 3$) and $|\beta| = 2\beta_{\min}(H_1) = 1/(6\pi^2) \approx 0.016887$ (evaluated directly from $S_{\rm tot}$ at $q_1 = 10$ and cross-checked at $q_1 = 25$):
- Vacuum 1 ($W_1 = 2.0 \in (1, 3)$): $N_4$ ($\operatorname{Im} N = -1/4$, above $N_\star = -i/2$ and $N_{1,2}$ at $\operatorname{Im} N = -3/4$) gives $|{\rm amp}|^2 = e^{+S_1}$ (`+19.739209`); $N_{1,2}$ give $e^{+3S_1}$ (`+59.217626`).
- Vacuum 2 ($W_2 = 0.125 = 1/8 < 1$): **no saddle** of the `arXiv:1903.06757v2` action gives $e^{-S_2}$. Its upper saddles $N_{1,2}$ ($\operatorname{Im} N = +3$) give $|{\rm amp}|^2 = \exp\bigl(-\frac{87}{256}S_2\bigr) \approx \exp(-0.339844\,S_2)$ (`-107.331948`), while its lower saddles $N_{3,4}$ ($\operatorname{Im} N = -4$) give $e^{+S_2}$ (`+315.827341`).
- Consequently, *if* the upper saddle $N_1$ dominates for vacuum 2 while $N_4$ dominates for vacuum 1, direct computation gives $\ln(J_1/J_2)_{\rm mixed} = S_1 + \frac{87}{256}S_2 = \frac{103}{8}\pi^2 \approx \mathbf{127.071157}$ (strictly between pure HH `-296.088132` and pure LV `+296.088132`, rather than $S_1+S_2 = 335.57$). Unlike `#5165` (where *real* Robin resonance requires exponential tuning $\delta\beta \sim e^{-S_i}$), here the $\mathcal{O}(1)$-width complex Euclidean Robin window still fails to keep both vacua in their HH regimes once $S_2/S_1 \ge 3$.

**Scale-Invariant Neumann Comparison (`arXiv:2402.09981v3` Sec. IV).** Exact SymPy derivation confirms Eqs. (30)–(31) verbatim: shifting $N = \bar N + p_i/\Lambda$ yields
$$G[q_f; p_i] = \Psi(\hbar)\exp\!\left[\frac{iV_3}{\hbar}\frac{3}{\Lambda}\!\left(K p_i + \frac{p_i^3}{27}\right)\right],$$
so vacuum-independent $p_i = -3i$ gives $+S_i/(2\hbar)$ (HH) and $p_i = +3i$ gives $-S_i/(2\hbar)$ (LV) for **all** $H_i$ simultaneously without a $S_2/S_1 < 3$ obstruction. The Borel-transform coefficients in Eqs. (36) and (37) agree identically (`ratio = 1` for $m=0,\dots,5$), and the Laplace integral Eq. (38) reproduces Eq. (33) to **`5.786e-81`**.

---

## Theorem 4 — Higher-Curvature ($f(R)$ Wald Entropy & 4D Einstein–Gauss–Bonnet) Cancellation and Thresholds

**$f(R)$ Gravity ($f(R) = R - 2\Lambda + c_2 R^2 + c_3 R^3$).** On a round $S^4$ of radius $\ell$ ($R = 12/\ell^2$, $\operatorname{Vol}(S^4) = \frac{8}{3}\pi^2\ell^4$), the constant-curvature trace EOM is $R f'(R) - 2f(R) = 4\Lambda - R + c_3 R^3 = 0$, and the Euclidean action satisfies the exact identity $S_E = -S_{\rm Wald} = -8\pi^2\ell^2 f'(R)$ (verified non-perturbatively to `< 2.2e-78` at $c_3 \in \{-0.01, 0, 0.005, 0.02\}$):
- **$R^2$ cancellation:** $c_2 R^2$ drops out of the trace EOM identically and shifts $S_{\rm Wald} = \frac{24\pi^2}{\Lambda} + 192\pi^2 c_2$ by a vacuum-independent constant, so $S_2 - S_1$ is strictly independent of $c_2$.
- **$R^3$ non-universality:** To $\mathcal{O}(c_3)$, $S_{\rm Wald} = \frac{24\pi^2}{\Lambda} + 192\pi^2 c_2 + 768\pi^2 c_3\Lambda$, giving $S_2 - S_1 = 24\pi^2(\Lambda_1 - \Lambda_2)\bigl(\frac{1}{\Lambda_1\Lambda_2} - 32c_3\bigr)$. Reversing the sign of $S_2 - S_1$ requires $c_3 > 1/(32\Lambda_1\Lambda_2)$, outside perturbative EFT control ($|c_3|\Lambda_1^2 \ll 1$) whenever $\Lambda_2 \ll \Lambda_1$.

**4D Einstein–Gauss–Bonnet ($S = \frac{1}{2}\int \sqrt{-g}[R - 2\Lambda + \alpha_{\rm GB}\mathcal{G}]$).** On round $S^4$, $\mathcal{G}_E = 24/\ell^4$, confirming $\chi(S^4) = 2$ and hemisphere $\chi(B^4) = 1$. The boundary integral contributes $\pm 16\pi^2\alpha_{\rm GB}$ to the amplitude exponent ($\pm 32\pi^2\alpha_{\rm GB}$ to $|G|^2$), giving total exponent $\pm\frac{12\pi^2}{\Lambda}(1 + \frac{4}{3}\alpha_{\rm GB}\Lambda)$ — matching `arXiv:2308.01310v3` Eq. (120) ($\bar\Lambda = \Lambda/(1+4\alpha\Lambda/3)$) and `arXiv:2203.05475v2` Eq. (74) (zero crossing $\alpha_{\rm GB}\Lambda = -3/4$):
- **Two-vacuum cancellation:** For two smooth $B^4$ hemispheres ($\chi=1$), $\alpha_{\rm GB}$ cancels identically in $J_1/J_2$ (verified at $\alpha_{\rm GB} \in \{-1.5, -0.5, 0, 0.5, 1.0\}$). It shifts only *topology-changing* ratios (e.g. $B^4$ vs $T^3\times I$ by $\pm 32\pi^2\alpha_{\rm GB}$).
- **Multi-vacuum Robin crossover in `arXiv:2308.01310v3`:** Eqs. (121)–(123) define $f(x) = -1 + 6/x - 6/x^2 + 2/x^3$ with $f'(x) = -6(x-1)^2/x^4 \le 0$ and exact root $x_0 = 2 + 2^{1/3} + 2^{2/3} \approx 4.847322101863$. Because $\beta_{\rm dom} = -i\Lambda/(2\sqrt{k})$ scales linearly with $\Lambda$, a single fixed $\beta$ sets $x_2/x_1 = S_2/S_1$, pushing vacuum 2 past $x_0$ into the negative-exponent regime whenever $S_2/S_1 > x_0$.

---

## Theorem 5 — Local WDW Rate-Equation Phase Diagram, M-Matrix Positivity, ETW Branes, and Identifiability

**2-dS + Terminal Inversion & Möbius Identifiability (`arXiv:2205.09772v4` Eqs. 83–86).** Exact inversion of $Mp = J$ gives $\det M = \Gamma_{1\to 2}\Gamma_{2\to T} + \Gamma_{2\to 1}\Gamma_{1\to T} + \Gamma_{1\to T}\Gamma_{2\to T} > 0$ and
$$\frac{p_1}{p_2} = \frac{(\Gamma_{2\to 1}+\Gamma_{2\to T})r_J + \Gamma_{2\to 1}}{\Gamma_{1\to 2} r_J + (\Gamma_{1\to 2}+\Gamma_{1\to T})}, \qquad r_J \equiv \frac{J_1}{J_2}.$$
The logarithmic sensitivity (identifiability Jacobian) is
$$\frac{\partial \ln(p_1/p_2)}{\partial \ln(J_1/J_2)} = \frac{r_J \det M}{\bigl[(\Gamma_{2\to 1}+\Gamma_{2\to T})r_J + \Gamma_{2\to 1}\bigr]\bigl[\Gamma_{1\to 2}r_J + \Gamma_{1\to 2}+\Gamma_{1\to T}\bigr]} > 0.$$
It equals $1$ in the uncoupled ("swampy") limit $\Gamma_{1\to 2} = \Gamma_{2\to 1} = 0$ and vanishes as $r_J \to 0$ or $r_J \to \infty$ whenever inter-vacuum tunneling is nonzero. The exact $p_1 = p_2$ boundary is $r_J^{\rm crit} = (\Gamma_{1\to 2}+\Gamma_{1\to T}-\Gamma_{2\to 1})/(\Gamma_{2\to 1}+\Gamma_{2\to T}-\Gamma_{1\to 2})$; for $\Gamma_{1\to 2} > \Gamma_{2\to 1}+\Gamma_{2\to T}$ (down-tunneling trap), $p_1/p_2 < (\Gamma_{2\to 1}+\Gamma_{2\to T})/\Gamma_{1\to 2} < 1$ for *every* $r_J > 0$.

With CdL detailed balance $\Gamma_{2\to 1} = \Gamma_{1\to 2}e^{S_1-S_2}$, the exact unapproximated HH numerator is $\Gamma_{2\to T}e^{S_1} + \Gamma_{1\to 2}e^{S_1} + \Gamma_{1\to 2}e^{2S_1-S_2}$. Note that `arXiv:2205.09772v4` (p. 31, immediately before Eqs. (85)–(86)) **explicitly states** the assumption that tunneling to the terminal vacuum is much faster than tunneling between de Sitter vacua ($\Gamma_{1\to 2}, \Gamma_{2\to 1} \ll \Gamma_{1\to T}, \Gamma_{2\to T}$), approximating the diagonals by $\Gamma_{1\to T}, \Gamma_{2\to T}$ so that $\Gamma_{1\to 2}e^{S_1}$ drops out; accordingly Eq. (86) is consistent with its stated assumptions (`AUD-10` withdrawn in revision 1), and the tables below evaluate the exact unapproximated Möbius solution across all $\Gamma_{1\to 2}$.

**Screening Benchmark 1 ($S_1=20, S_2=40, \Gamma_{1\to T}=1, \Gamma_{2\to T}=0.1$, CdL detailed balance).** Because $S_2/S_1 = 2 < 3$ lies below the Theorem 3 no-go threshold, $W_1 \in (2, 3)$ admits a simultaneous HH window for both vacua; for illustration, the `Mixed Robin` column uses $W_1 = 1.5, W_2 = 0.75$ with the exact `1903.06757v2` upper-saddle weight $f(W_2) = 2(W_2-1)^3 + 1 = +\frac{31}{32} = 0.96875$, giving $\ln(J_1/J_2)_{\rm mixed} = S_1 - \frac{31}{32}S_2 = -18.75$ (if $N_1$ dominates for vacuum 2):

| $\Gamma_{1\to 2}$ | LV Winner (sens.) | HH Winner (sens.) | Mixed Robin Winner (sens., $W_1=1.5$) |
|---|---|---|---|
| `1e-12` | `vac1` (`0.999515`) | `vac2` (`1.000000`) | `vac2` (`1.000000`) |
| `1e-6` | `vac1` (`2.057e-3`) | `vac2` (`0.999990`) | `vac2` (`1.000000`) |
| `1e-2` | `vac1` (`2.082e-7`) | `vac2` (`0.909091`) | `vac2` (`0.972148`) |
| `1.0` | `vac2` (`4.122e-9`) | `vac2` (`0.090909`) | `vac2` (`0.258729`) |
| `1e9` | `vac2` (`9.537e-11`) | `vac2` (`1.000e-10`) | `vac2` (`3.490e-10`) |

**Screening Benchmark 2 (Theorem 3 no-go regime: $H_1=2, H_2=0.5, S_1=2\pi^2, S_2=32\pi^2, S_2/S_1=16 > 3, |\beta|=1/(6\pi^2), \Gamma_{1\to T}=1, \Gamma_{2\to T}=0.1$).** Here $W_1=2, W_2=1/8, f(W_2)=-87/256$, giving $\ln(J_1/J_2)_{\rm mixed} = (103/8)\pi^2 \approx 127.071157$ if $N_1$ dominates for vacuum 2:

| $\Gamma_{1\to 2}$ | LV Winner | HH Winner | Mixed Robin Winner ($W_1=2, W_2=1/8$) |
|---|---|---|---|
| `1e-12` | `vac1` | `vac2` | `vac1` |
| `1e-6` | `vac1` | `vac2` | `vac1` |
| `1e-2` | `vac1` | `vac2` | `vac1` |
| `1.0` | `vac2` | `vac2` | `vac2` |
| `1e9` | `vac2` | `vac2` | `vac2` |

**5-Vacuum Nonsingular M-Matrix & Neumann Series.** A strictly column-diagonally dominant 5-dS rate matrix (positive terminal drains) yields strictly positive $M^{-1}$ (`min entry = 0.00487856275552328263`), matching the 120-term Neumann series (`arXiv:2411.11944v1` Eq. 12) to `0e-78` at 80 dps. For $S = (20, 35, 55, 80, 120)$, HH puts `97.20%` of probability in vacuum 5 ($S_5=120$), while LV puts `78.90%` in vacuum 1 ($S_1=20$) and cascades `2.15%` into vacuum 5 despite direct $J_5/J_1 = e^{-100}$.

**ETW Branes & Rationalized CdL Factor (`arXiv:2411.11944v1` Eqs. 15–23).** SymPy verifies all asymptotic formulas (Eqs. 16, 18, 20, 21) verbatim, strict monotonicity $\frac{d}{dx}\frac{x}{\sqrt{x^2+4}} = \frac{4}{(x^2+4)^{3/2}} > 0$, and the exact factor-of-2 relation between Boundary ($16\pi^2 M_P^6/T_4^2$) and Bubble-of-Something ($8\pi^2 M_P^6/T_4^2$) large-$T_4$ shifts. Rationalizing Eq. (22) removes the $0/0$ singularity at $y=1$, giving $r(x,1) = 1/(1+x)^2$ and verifying $B(T\to\infty, V_t=0) = S_f = 24\pi^2 M_P^4/V_f$.

---

## Independent Verification & Primary-Source Audit

- **ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, zero warnings):** `T1_ERR=2.82e-13`, `T2_ERR=9.93e-16`, `T3_ERR=1.62e-15`, `T4_ERR=2.84e-16`, `T5_ERR=1.11e-16`, matching 80-dps Arb/mpmath (`G_causal_rel=2.644e-13`, `G_LHP0_rel=6.454e-14`, `G_x1_rel=4.627e-16`, `r_max10_rel=0.000e+00`, `mixed_lnr_rel=7.828e-16`).
- **Dynamic audit (`data/audit_report.json`):** `12` `checked_by_calculation` entries (zero hardcoded `verified`/`confirmed` booleans), `2` flagged (`AUD-06`, `AUD-07`; `AUD-10` withdrawn in revision 1), `27` `manual_reading_only` entries spanning `arXiv:1705.05340v2`, `arXiv:1708.05104v2`, `2025–2026` arXiv preprints through 22 Dec 2026 (`2511.09621v2`, `2603.11003v3`, `2607.08815v2`, `2609.33452v2`, `2610.08596v2`, `2611.12510v1`, `2611.21717v1`, `2611.32987v1`, `2612.16351v2`), `#5165`/`PCR-5165`, and Crossref-verified classic DOIs.
- **Tamper tests:** `32/32` rejected (`python3 -O` and `PYTHONOPTIMIZE=1` refused with exit code `2`), `PYC_COUNT=0`, `LEAK_HITS=0`, SHA-256 `manifest.json` verified.
