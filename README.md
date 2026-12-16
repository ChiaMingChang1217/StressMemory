# StressMemory

Can a concentration image distinguish two loading histories yet leave the stress difference poorly determined? StressMemory studies this question in constrained swelling films. Paired simulations exchange the order of surface flux patterns while preserving the cumulative dose at every surface position.

## Reproduce the main comparison

From the repository root, use Python 3.12 in a clean environment.

```sh
python -m pip install -r requirements.txt
python verify.py
```

The replay uses the supplied predictions' inputs, FEM labels and frozen weights. It recomputes five estimators for 256 pairs under 500 matched noise draws per pair, checks the window classifications and repeats the family bootstrap. It runs on a CPU without FEniCSx. Run Python with assertions enabled.

| Mean out-of-plane field RMSE (kPa) | Original | Envelope | Hybrid |
|---|---:|---:|---:|
| Early exchange | 12.153 | 1.410 | 3.895 |
| Late exchange | 15.262 | 10.611 | 7.094 |

The primary comparison averages over 16 held-out spatial families. At equilibrium modulus fraction g = 0.25 and eight Deborah numbers between 0.10 and 0.20, mean Hybrid minus original RMSE was −8.213 kPa. Two pairs worsened. The window-specific comparison is exploratory. Noise draws and repeated settings within a family share a physical case. All observations are synthetic.

## Data and code

- [Paired observations](phase6B/observations.npz) contain normalised concentration differences X (256 × 2 × 8 × 16) at 25% and 75% of loading and terminal Y_kPa (256 × 16 × 16). Both use history A minus B. Positive stress denotes compression. The keys family, De and window identify each row in the [score table](phase6B/results/ZZ_scores.csv). E and L denote early and late exchange. The replay adds uniform pixel errors bounded by 0.001 per history before estimation.
- [Training arrays](Manuscript/npj_panels/training.npz) and [metadata](Manuscript/npj_panels/training.csv) describe 80 training pairs. The panels directory contains numerical figure sources and plotting scripts. [Phase 4](phase4) contains model training, transfer tests, the locked baseline, and timing comparisons.
- [Phase 1](phase1) supplies shared inputs for the [Phase 5 solver](phase5/model.py). [Phase 6A](phase6A) examines the origin of stress errors. [Phase 6C](phase6C) contains the amplitude models and weights. [Phase 6B](phase6B/protocol.md) records their prospective evaluation.
- [Refinement](phase6D/results/refinement.csv) checks four selected family and material combinations at five discretisations. [Modulus transfer](phase6E/results/transfer.csv) tests sensitivity to g. [Ratio rescaling](phase6E/results/exploratory_ratio.csv) was devised after inspecting those data and is exploratory.
- Run `python phase6B/figures.py` to regenerate the held-out comparison and refinement figures. The [amplitude diagnostics](phase6B/projection.csv) distinguish development families 101–108 and 201–216 from held-out families 301–316.

## Optional FEM regeneration

The computational runs used DOLFINx 0.11.0.post0 with UFL, Basix, PETSc and MUMPS on Linux. The analysis requirements file covers the replay only. Use a separate clone for regeneration because simulation scripts write results into the phase folders. Preserve file bytes for locked hashes.

```sh
cd phase6B
python3 run6.py plan 4 0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u run6.py run 4 0
python3 score6.py
```

The run requests four workers and no time limit. It solves 512 histories. The plan command only checks readiness. The compact release omits raw per-step FEM outputs. Some development and plotting scripts require regenerated fields from earlier phases. The verified standalone route is `verify.py`. No experimental measurements or claims of transfer to other constitutive laws are included.

## Transfer across modulus fractions

Run `python phase6F/replay.py` for the two material-parameter panels and `python phase6F/figure11.py` to plot the second. The paired.npz arrays contain normalised paired inputs X and terminal ZZ differences Y (kPa) in the row order of diagnostic6E.csv followed by results/transfer.csv. Each panel includes 16 reused reference pairs. The ratio correction was proposed after inspecting the first panel. The [fixed protocol](phase6F/protocol.md) for the second covers 32 new combinations from four families at g = 0.45 and 0.70. The scaled estimator reduced mean error relative to the original predictor in 28 pairs. All four increases were late exchanges at g = 0.70 and De = 0.20. This checks parameter sensitivity within one constitutive model.
Run `python phase6F/figure7.py` to rebuild the paired timing figure from the phase4 data. The upper image strip shows family 24. The two rows of squares show whether both individual frames separately resolve the pair.

## Publication figures

The final plates use the scripts in artwork (1–6 and 8–10, with S1 produced by plate6.py) and phase6F (7 and 11). For example, run `python artwork/plate9_10.py`. Each writes vector PDF, TIFF and JPEG previews next to the source script. Figure 1 uses pre-rendered schematic slabs, with the simulation fields and flux coefficients in slabs.npz. Its extrusion is illustrative. The other scripts use stored numerical sources. Use the artwork scripts in preference to the earlier plotting routines.

## Elastic control and figure numbering

Run `python elastic_control/control.py` to generate the matched terminal comparison. The compact terminal arrays contain 72 matched pairs (nine flux families, two windows and four constitutive settings). Concentration is dimensionless. Stress channels are in MPa before conversion. The elastic case suppresses the relaxing branch at fixed equilibrium modulus. Concentration can change through coupling.

For the condensed manuscript the eight figures correspond in order to plate1, plate2, elastic_control/control, phase6F/figure7, plate4, plate6 (branch interaction), plate9_10 (held-out comparison), and phase6F/figure11. Supplementary figures S1–S5 correspond to plate6 (refinement), plate3, plate5, plate8, and plate9_10 (amplitude overshoot). Script names retain the development numbering.
