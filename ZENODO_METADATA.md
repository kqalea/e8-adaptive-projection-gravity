# Zenodo metadata

## Workflow (option 1: reserved DOI, draft only)

1. In the Zenodo upload form, click **Reserve DOI** (the draft stays private; the DOI is *reserved* but not yet resolvable).
2. Paste the reserved DOI number below and in `CITATION.cff`; keep the record as a **draft** until the final release.
3. Publish only once, at the end of the submission round; no per-version re-archiving is needed.
4. Related identifiers can be added at any time before publishing.

| Field | Value |
|---|---|
| Reserved DOI | `10.5281/zenodo.24858804` (reserved; resolves after publish) |
| Concept DOI | assigned at the first publish (reserved DOI becomes the v1.0.0 record) |
| Title | Adaptive Contravariant Projection, Discrete Metric-Automorphism Tori, and Strong-Field Regularisation Audits on Cut-and-Project Icosahedral Quasicrystals |
| Creator | Chen, Yen-Fu (ORCID `0009-0007-5349-6846`, Jecision Digital Co., Ltd.) |
| Resource type | Software |
| Publication date | 2026-12-05 |
| Version | v1.0.0 |
| Language | English |
| License | CC BY 4.0 (manuscript, figures, logs); code MIT (stated in the description) |
| Access | Private draft (publish later; choose Open or Restricted at publish time) |

## Description

> Five single-file, zero-dependency Rust engines and 18 unmodified execution logs accompanying Paper 6: rank-3 D6 metric automorphisms, the rank-4 E8^(1) glue-code torus with its exhaustive 3^4 mod-3 lock, the 64x Schwarzschild-horizon adaptive/frozen audit including the four-shift off-origin phason mean, the tuned discrete-time cavity crossing of c_EM^2 = 1, and the fixed-proper-volume entanglement audit with real Voronoi volume locking and the three-wall Frozen/Adaptive comparison. The manuscript (v3, 20 pages) and four pgfplots figures are included. Code is MIT-licensed; the manuscript, figures and logs are CC BY 4.0. The logs are unmodified execution outputs.

## Keywords

quasicrystal; cut-and-project; E8 lattice; strong-field gravity; entanglement entropy; metric automorphism; adaptive projection

## Related identifiers (add before publishing)

| Relation | Identifier | Notes |
|---|---|---|
| isSupplementTo | `10.5281/zenodo.24775982` | Paper 5 (v2.0.1 concept DOI) |
| references | `10.5281/zenodo.24734895` | Paper 2 (concept DOI) |
| references | `10.5281/zenodo.24750508` | Paper 3A (concept DOI) |
| references | `10.5281/zenodo.24759523` | Paper 3B (concept DOI) |
| isSupplementedBy | GitHub `kqalea/e8-adaptive-projection-gravity` | **private repository**; add the URL only if/when it becomes public |

## After reserving the DOI

Fill the reserved number in this file and in `CITATION.cff` (`doi:`), commit, and push. Do not cite the DOI publicly before the record is published (a reserved DOI does not resolve).
