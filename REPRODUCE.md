# Reproduction guide

## Build and run

```bash
cd src
rustc -O e8_paper6_exp0_pisot_phason_smoke.rs -o /tmp/exp0
rustc -O e8_paper6_wave1_e8_d6d2_and_window_dsi.rs -o /tmp/wave1
rustc -O e8_paper6_wave2_exp1_horizon_gravity.rs -o /tmp/wave2
rustc -O e8_paper6_wave3_cem2_and_jacobson_ee.rs -o /tmp/wave3a
rustc -O e8_paper6_wave3_exp3b_jacobson_ee.rs -o /tmp/wave3b
```

Each engine prints its gates and measurements; the archived logs in `logs/` are the exact outputs used by the manuscript.

## Key flags

| Flag | Experiment |
|---|---|
| `--g0-3-all81` | exhaustive 3^4 mod-3 residue classes |
| `--wave2-r1` | phason average, six-point k0, D6-generation scaling, throat audits |
| `--exp2b-r1` | BZ-clamp independence and nine-point Lambda/k0 scan |
| `--exp3b-r1` | weak-form Rayleigh convergence, real Voronoi volume lock, per-radius jackknife |
| `--exp3b-wall-lock` | three-wall Frozen/Adaptive volume-locked comparison |

## Number traceability

`python3 tools/verify_paper6_numbers.py` parses the manuscript and the logs and exits non-zero on any mismatch.

## Logs

The 17 authoritative files (+1 auxiliary = 18) in `logs/` are the unmodified execution outputs (English gates and numbers). Do not edit them.
