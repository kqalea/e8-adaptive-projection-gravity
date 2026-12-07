# e8-adaptive-projection-gravity

[![CI](https://github.com/kqalea/e8-adaptive-projection-gravity/actions/workflows/ci.yml/badge.svg)](https://github.com/kqalea/e8-adaptive-projection-gravity/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24858803.svg)](https://doi.org/10.5281/zenodo.24858803)

Five dependency-free Rust engines that audit adaptive contravariant projection on a 3D
**D6 ⊂ E8 → H3** icosahedral quasicrystal: rank-3 discrete metric-automorphism tori, a
rank-4 **E8^(1)** glue-code torus, a 64×–76× Schwarzschild-horizon adaptive/frozen
comparison, a tuned discrete-time crossing of **c_EM^2 = 1**, and a fixed-proper-volume
Jacobson entanglement balance.

Reproducibility artifact for *Adaptive Contravariant Projection, Discrete
Metric-Automorphism Tori, and Strong-Field Regularization Audits on Cut-and-Project
Icosahedral Quasicrystals* (20-page manuscript in [`paper/paper_6.pdf`](paper/paper_6.pdf)).

**Preprint archived on Zenodo**: concept DOI [`10.5281/zenodo.24858803`](https://doi.org/10.5281/zenodo.24858803) (this release: version DOI `10.5281/zenodo.24858804`).

## Why adaptive projection

Paper 5 showed that a fixed-vertex 3D lattice behaves like an elastic solid at one
loop: at a 64× horizon volume the mesh tears, and a spatial-only Wilson term leaves
`c_EM^2 = 1.52–1.82` on both `D_6` and `Z^3`. A cut-and-project quasicrystal carries an
extra kinematic degree of freedom that a periodic lattice does not — the acceptance
window in the orthogonal internal space.

This repository treats phason strain as a regulator: applying the inverse metric
`g^{-1/2}(x)` to the window recruits vertices until proper cell volumes stay `O(1)`.
The kinematic identity `g^{1/2} g^{-1/2} = 1` is not the claim. The claim under audit
is which exact discrete symmetries, strong-field behaviours, and one-loop entanglement
regularities survive on a real curved mesh — and which do not.

## What is here

```
src/      five engines, zero external crates
logs/     17 authoritative logs (+1 auxiliary = 18 files)
paper/    paper_6.tex, paper_6.pdf (20 pages), figs/ (4 pgfplots figures)
tools/    verify_paper6_numbers.py (47 checks against 12 logs)
```

### The five engines

| engine | what it does | wall clock (archived run) |
| --- | --- | --- |
| `e8_paper6_exp0_pisot_phason_smoke` | Pisot self-similarity, phason-hull smoothing, 2D entanglement-corner drift, large-shear T1 yield | ~9.5 min |
| `e8_paper6_wave1_e8_d6d2_and_window_dsi` | `D_6 + D_2` automorphisms, `E8^(1)` glue-code torus, all `3^4 = 81` mod-3 classes, four-shape window DSI | ~2.7 min |
| `e8_paper6_wave2_exp1_horizon_gravity` | `64×` Schwarzschild horizon and inhomogeneous-throat audits, adaptive vs frozen, phason shifts | ~24.6 min |
| `e8_paper6_wave3_cem2_and_jacobson_ee` | discrete `4^4` time, `c_EM^2` crossing, nine-point `(Λ, k_0)` scan | ~45.6 min |
| `e8_paper6_wave3_exp3b_jacobson_ee` | fixed-proper-volume 2D entanglement balance, three-wall lock, 1-hop conformal operator | ~4.5 min |

Wall clocks are the totals printed in the archived reference-machine logs; the flags and
longer scans are in [`REPRODUCE.md`](REPRODUCE.md). All five build at **0 error /
0 warning** with `rustc -O`.

## Headline numbers

| quantity | value | source |
| --- | --- | --- |
| `Γ_diag(D_6)` | `Z^3`, diagonal stretches lift iff `k_1 ≡ k_2 ≡ k_3 (mod 3)`; map error `4.97e-16`, spectral invariance `1.63e-14` | `paper6_g0_2_shear_automorphism.log` |
| `E8^(1)` glue torus | `Glue_{Z_2^2}(D_6 + D_2)`, `240/240` roots, cosets `64/48/64/64`, `3/81` mod-3 classes pass (`78` fail) | `paper6_r1_exp2a_all81.log` |
| horizon `s_H = 4.0` (`64×`) | origin adaptive `0.582×` (`−41.8%`), frozen `0.255×`; four-shift off-origin mean `0.979 ± 0.141` | `paper6_r1_exp1_audits.log` |
| Pisot point `s_* = φ^3` (`76×`) | adaptive `1.00007×` vs frozen `0.2167×` (`−78.3%`); a regulator self-similarity point, not a physical horizon | same |
| tuned cavity crossing | `c_EM^2 = 1` at `a_τ* = 1.2591` (`D_6`) and `1.1150` (`Z^3`); `4^4` torus identity `6.22e-15`; `< 0.7%` IR plateau | `paper6_r1_exp2b_multiobs.log` |
| fixed-proper-volume Jacobson | adaptive `+1.157 ± 0.165` (`R^2 = 0.979`) vs frozen `−0.673 ± 0.147`; `8.3σ` apart at `R_int = 4.40` | `paper6_r1_exp3b_wall_lock.log` |
| provenance | `47` checks against `12` of the `17` authoritative logs, all PASS | `tools/verify_paper6_numbers.py` |

## The honest part

**The asymptotic Jacobson slope is open.** The entangling balls hold only `24–45`
vertices at `R_ent ≈ 2a`, so the reported `+1.157 ± 0.165` is a finite-radius,
volume-locked value; `γ_J → +1.000` at `R_ent ≫ 2a` is explicitly not claimed.

**`c_EM^2 = 1` is a cavity crossing, not an SO(4) restoration.** The tuned
`a_τ*` gives a `Λ`-matched IR plateau, then drifts by `+6.5%` near the
temporal-doubler threshold. It is a discrete-time regulator result, not a universal
continuum statement.

**The absolute G_N normalisation is waived.** The bulk Wilson regulator amplitude
inherited from Paper 5 has no predictive status here; the durable result is the
sign separation between adaptive and frozen meshes under a locked proper volume.

**The `E8^(1)` factorisation is kinematic.** A full dynamical `(3+1)D` Lorentzian
theory is left to future work, and `ln φ`-periodic DSI does not decouple as a
power-law irrelevant operator. This is a strong-field lattice regulator, not a
solution to the weak-field Collins/PPN/SME fine-tuning problem.

**Only diagonal and conformal metrics are tested.** General non-diagonal or rotated
metric fields, and rotations of the internal window, remain untested.

## Reproducing

```bash
cd src
for f in *.rs; do rustc -O "$f" -o "/tmp/${f%.rs}"; done
cd .. && python3 tools/verify_paper6_numbers.py    # 47 checks, 12 logs: PASS
```

The engines run their audits with no arguments or with the flags tabulated in
[`REPRODUCE.md`](REPRODUCE.md); the default archived runs take 1.7–24.6 minutes each. CI
builds the five engines at 0 error / 0 warning and runs the provenance gate. The PDF is
a committed artifact, so CI never invokes LaTeX.

## Citation and license

Code (`src/`, `tools/`) is MIT; the manuscript, figures and logs are CC BY 4.0. See
[`CITATION.cff`](CITATION.cff), [`LICENSE`](LICENSE),
[`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt) and [`LICENSING.md`](LICENSING.md).

Author: Yen-Fu Chen (ORCID [0009-0007-5349-6846](https://orcid.org/0009-0007-5349-6846),
`dev@jecision.com`). Archived at Zenodo: concept DOI
[`10.5281/zenodo.24858803`](https://doi.org/10.5281/zenodo.24858803) (this release: version DOI
`10.5281/zenodo.24858804`).

```bibtex
@software{chen_paper6_2026,
  author  = {Chen, Yen-Fu},
  title   = {Adaptive Contravariant Projection, Discrete Metric-Automorphism Tori,
             and Strong-Field Regularization Audits on Cut-and-Project Icosahedral Quasicrystals},
  year    = {2026},
  version = {v1.0.0},
  doi     = {10.5281/zenodo.24858803},
  url     = {https://github.com/kqalea/e8-adaptive-projection-gravity}
}
```

Companion artifacts: Paper 5 one-loop spectral action
[`10.5281/zenodo.24791749`](https://doi.org/10.5281/zenodo.24791749), Paper 2
[`10.5281/zenodo.24734895`](https://doi.org/10.5281/zenodo.24734895), Paper 3A
[`10.5281/zenodo.24750508`](https://doi.org/10.5281/zenodo.24750508) and Paper 3B
[`10.5281/zenodo.24759523`](https://doi.org/10.5281/zenodo.24759523) and Paper 4
[`10.5281/zenodo.24889292`](https://doi.org/10.5281/zenodo.24889292).
