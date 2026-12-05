# e8-adaptive-projection-gravity

**Adaptive contravariant projection, discrete metric-automorphism tori, and strong-field regularisation audits on cut-and-project icosahedral quasicrystals.**

Paper 6 of the *E8 Planck-lattice emergent universe* program. The manuscript (`paper/paper_6.tex`, `paper/paper_6.pdf`) reports a five-engine, machine-precision audit of the causal-inversion proposal: contravariant window projection is primary, the 3D lattice is the consequence.

## Headline results

* **Rank-3 diagonal metric automorphisms** of the D6 quasicrystal: `Gamma_diag(D6) = Z^3`, i.e. `k1 = k2 = k3 (mod 3)`, with four test generators and exact point-set/spectrum agreement.
* **Rank-4 E8^(1) glue-code torus**: `E8^(1) = Glue_{Z2^2}(D6 + D2)`, 240/240 roots, cosets 64/48/64/64, glue-coset 3-cycle, and an exhaustive `3^4 = 81` mod-3 enumeration (3 pass / 78 fail).
* **Strong-field horizon audit**: at the exact Schwarzschild horizon `s_H = 4.0` (64x volume) the frozen lattice collapses to `0.217x` at `phi^3`, while adaptive projection revives to `1.00007x`; the origin `0.582x` dip is an icosahedral shell artifact, with the four-shift off-origin mean `0.979 +- 0.141`.
* **Tuned discrete-time cavity crossing**: `c_EM^2 = 1` is reached at `a_tau* = 1.259` (D6) and `1.115` (Z3), with the 4^4 torus identity at `6.22e-15` and a `Lambda`-matched IR plateau.
* **Jacobson fixed-proper-volume entanglement audit**: after locking the real Voronoi volume, the adaptive slope converges with wall distance to `+1.157 +- 0.165` (R^2 = 0.979) at `R_int = 4.40`, while the frozen control stays negative (`-0.673 +- 0.147`), an 8.3-sigma separation.

## Honest boundaries

* The asymptotic `gamma_J -> +1.000` limit (`R_ent >> 2a`) is explicitly **open**; the reported slopes are finite-radius, volume-locked values.
* The continuum `c_EM^2 = 1` plateau is a `Lambda`-matched cavity crossing, not a universal `SO(4)` restoration; it drifts by `+6.5%` at the temporal-doubler threshold.
* The bulk Wilson regulator amplitude inherited from Paper 5 is not assigned predictive status (absolute `G_N` normalisation waived).
* The `E8^(1)` factorisation is kinematic; a full (3+1)D dynamical Lorentzian theory is left to future work.
* `ln phi`-periodic DSI does not decouple as a power-law irrelevant operator; the construction is a strong-field lattice regulator, not a solution to the weak-field Collins/PPN/SME fine-tuning problem.

## Layout

```
paper/      manuscript (v3, 20 pages, 0 error/0 overfull/0 undefined) and four pgfplots figures
src/        five single-file, zero-dependency Rust engines (rustc -O, 0 error/0 warning)
logs/       18 unmodified numerical execution logs
tools/      verify_paper6_numbers.py: every headline number traced to a log
paper/figs/ figure sources and compiled PDFs
```

## Reproduce

```bash
cd src && for f in *.rs; do rustc -O "$f" -o "/tmp/${f%.rs}"; done
cd ../paper && pdflatex -interaction=nonstopmode paper_6.tex && pdflatex -interaction=nonstopmode paper_6.tex
cd .. && python3 tools/verify_paper6_numbers.py
```

The engine flags and the log-to-table index are in `REPRODUCE.md`.

## License

Code: MIT (`LICENSE`). Manuscript, figures, logs: CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`). See `LICENSING.md`.

## Citation

Archived release: `v1.0.0`, DOI `10.5281/zenodo.24858804` (record reserved; resolves when the archive is published). See `ZENODO_METADATA.md` and `CITATION.cff`.
