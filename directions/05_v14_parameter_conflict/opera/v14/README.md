# V14 — Shared Parameter Realizability (exploratory)

V13 SCT Stage A: **NOT SUPPORTED**. Stage B locked. Do not train SCT.

This track tests whether H1 cross-slate harm tracks *neural realization conflict*:

\[
R_{\mathrm{param}}=\frac{\sum_i\|J_i p^\star-\delta_i\|_2^2}{\sum_i\|\delta_i\|_2^2}
\]

with \(p^\star\) the shared ridge-least-squares parameter update fit by CG+JVP/VJP.

Same reconstructed V12 H1 episodes. No new OPD training. No H1/H2 rerun.

```bash
python -m opera.v14 diagnose-realizability --root $V14_ROOT --v12-root $V12_ROOT --device cuda
```
