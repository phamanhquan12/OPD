# V16 — Transport Variance Decomposition

V15 Q-OPD **NOT_SUPPORTED**. No new method here.

**Question:** Is the ~22% H1 negativity an intrinsic property of source updates, or interaction noise between update \(A\) and probe \(B\)?

For each source update \(i\), sample \(M\) probes and estimate \(\mu_i\), \(\sigma_i\), \(\pi_i\), then ICC \(=\mathrm{Var}(a_i)/(\mathrm{Var}(a_i)+\mathrm{Var}(\epsilon_{ij}))\).

```bash
python -m opera.v16 diagnose-transport --smoke   # N=32 M=16 @ step 2000
python -m opera.v16 diagnose-transport           # N=64 M=16 × 4 ckpts
```
