# Paper 6 v1.0.0 — Adaptive Contravariant Projection, Discrete Metric-Automorphism Tori, and Strong-Field Regularization Audits on Cut-and-Project Icosahedral Quasicrystals

This is the first public release of the Paper 6 reproducibility artifact: the 20-page manuscript, five single-file zero-dependency Rust engines, the 17 authoritative execution logs (+1 auxiliary = 18 files), four pgfplots figures, the number-traceability checker, and the CI that builds and verifies all of it.

**Archived at Zenodo:** concept DOI `10.5281/zenodo.24858803` (this release: version DOI `10.5281/zenodo.24858804`).

## Highlights

- **Rank-3 metric automorphisms.** `Γ_diag(D_6) ≅ Z³` (index 9) with an improper E8^(1) coupling; the exhaustive `3^4 = 81` mod-3 enumeration gives exactly **3 PASS / 78 fail**.
- **Glue-code torus.** `E8^(1) = Glue_{Z2²}(D6 ⊕ D2)` with 240/240 roots, cosets 64/48/64/64, and the glue-coset 3-cycle.
- **Strong-field horizon audit.** At the exact Schwarzschild horizon `s_H = 4.0` (64× volume) the frozen lattice collapses to **`0.255×`**; the origin adaptive value is `0.582×`, an icosahedral shell artifact, while the four-shift off-origin mean is **`0.979 ± 0.141`**.
- **Pisot self-similarity point.** At `s_* = φ³` (76× volume) the frozen lattice sits at `0.217×` while adaptive projection revives to **`1.00007×`**; this is a regulator self-similarity point, not a physical horizon.
- **Tuned discrete-time cavity crossing.** `c_EM² = 1` at `a_τ* = 1.2591` (D6), with the `4⁴` torus identity at `6.22×10⁻¹⁵` and a `Λ`-matched IR plateau.
- **Fixed-proper-volume entanglement audit.** After locking the real Voronoi volume, the adaptive slope settles at **`+1.157 ± 0.165`** (`R² = 0.979`) at `R_int = 4.40`, while the frozen control stays negative (**`−0.673 ± 0.147`**), an **8.3σ** separation.
- **DEC quality.** `6,948` cells / `31,221` edges, zero negative star entries, `max/min = 1,821`, divergence error `2.09×10⁻¹⁴`.

## What is in this release

```
paper/      manuscript (20 pages) and four pgfplots figures (tex + pdf)
src/        five single-file, zero-dependency Rust engines (Phase 12)
logs/       17 authoritative numerical execution logs (+1 auxiliary = 18 files)
tools/      verify_paper6_numbers.py — every headline number traced to a log
```

Reproduce:

```bash
cd src && for f in *.rs; do rustc -O "$f" -o "/tmp/${f%.rs}"; done
cd ../paper && pdflatex paper_6.tex && pdflatex paper_6.tex
cd .. && python3 tools/verify_paper6_numbers.py
```

## Verification

- Five engines: `rustc -O`, 0 errors / 0 warnings.
- Manuscript: 0 errors / 0 overfull / 0 undefined references.
- `tools/verify_paper6_numbers.py`: **47 checks, all PASS**.
- CI: builds the five engines and runs the checker (no LaTeX/Lean step; the PDF is a committed artifact).

## Known open issues

Stated in the README and §7 of the manuscript: the asymptotic `γ_J → +1.000` limit (`R_ent ≫ 2a`) remains open; the continuum `c_EM²` plateau is a `Λ`-matched cavity crossing, not a universal `SO(4)` restoration; the bulk Wilson amplitude is not assigned predictive status; the `E8^(1)` factorisation is kinematic; weak-field Collins/PPN/SME protection is not claimed; and the variable-`N[g]` path-integral measure is an open foundational problem.

## Citation

```bibtex
@software{chen2026paper6,
  author       = {Chen, Yen-Fu},
  title        = {Adaptive Contravariant Projection, Discrete Metric-Automorphism Tori,
                  and Strong-Field Regularization Audits on Cut-and-Project Icosahedral Quasicrystals},
  year         = {2026},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24858804},
  url          = {https://github.com/kqalea/e8-adaptive-projection-gravity}
}
```

## License

Code: MIT. Manuscript, figures, logs: CC BY 4.0. The logs are unmodified execution outputs.
