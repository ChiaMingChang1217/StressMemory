# Modulus transfer | 16 December 2026

## Constitutive basis
Write r = (1−g)/g and let z denote the coupled solution (F, c, V). At fixed z the mechanical free energy is
Ψ = E∞ Js [W(G) + r W(H)], G = Js^(−1/3)F, H = G V^(−1).
Differentiating with respect to F at fixed c and V and using σ = (∂Ψ/∂F) Fᵀ/J gives the compressive out-of-plane stress
s = −E∞ Js/J [μ(Js^(−2/3)−1) + λ ln(det G) + r {μ(Js^(−2/3) exp(−2l)−1) + λ ln(det H)}],
where Vzz = exp(l) and Fzz = 1. For the A−B difference write y(g) = Q(g) + r(g) U(g), with Q the equilibrium contribution and U the relaxing contribution per unit r. At g0 = 0.25, r0 = 3. For k = r/r0 the exact remainder is
y(g) − k y(g0) = Q(g) − k Q(g0) + r [U(g) − U(g0)].
Both the deformation and concentration can change with g. The mean relative RMS remainder across 16 Phase 6E pairs per g was 9.33% at 0.375 and 53.39% at 0.625. These numbers concern direct rescaling of FEM fields. The proposed estimator instead rescales a predicted amplitude using the observed images at the target g.

## Diagnostic
For original prediction p, unit direction u = p/RMS(p), corrected prediction b u and a = RMS(p), the FEM projection q = mean(u y) gives ΔMSE = (b−a)(b+a−2q). All four adverse Phase 6E pairs showed positive mean a−q and negative mean b−q. The identity was checked per draw. These observations informed the hypothesis.

## Fixed evaluation
Use the existing pulse and original weights and actual g. Corrected field = k Hybrid(x,g,De). No calibration, projection or FEM label at inference. Compare against the original and unscaled Hybrid. Only g = 0.45 and 0.70 enter the primary endpoint. Families 305–308 were previously simulated at 0.25 but excluded from Phase 6E. The new combinations are unobserved. Reuse 0.25 as a numerical check only. Both windows, De = 0.1 and 0.2, g varied alone at fixed E∞, 32 cells per side, cap 1/800. Use 8 × 16 frames at 25% and 75%, 500 matched draws with ±0.001 independent uniform errors per history. Primary statistic is mean corrected minus original ZZ RMSE in kPa across 32 new pairs, weighting the four families equally. Report all worsening cases and each g, De and window. No threshold adjustment. Four families provide a descriptive sensitivity check within a single constitutive law.
