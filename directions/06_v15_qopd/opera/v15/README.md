# V15 — Functional-Equivalence OPD / Q-OPD

## Lineage

V12 H1 PASS (22% transport harm) → V13 SCT NOT_SUPPORTED → V14 R_param NULL → **V15**.

Thesis: OPD may realize the right local functional change with the wrong parameter realization.

Object: equivalence class \(\mathcal{E}_A=\{p:G_A p=\Delta_A\}\). Vanilla AdamW picks one member; Q-OPD would pick a low-collateral member. **Not** ideal-gradient cosine (Unmasking OPD). **Not** CSR keep/reweight.

## V15-A (now)

Reuse H1 episodes. Decompose \(p^{\mathrm{OPD}}=p^{\mathrm{eff}}+p^{\mathrm{null}}\) with \(G_A p^{\mathrm{null}}\approx 0\). Measure \(h^{\mathrm{null}}_{A\to B}\) vs \(\rho\). Prediction: \(\rho<0\Rightarrow h^{\mathrm{null}}<0\).

```bash
python -m opera.v15 diagnose-null --root $V15_ROOT --v12-root $V12_ROOT --device cuda
```

No Q-OPD training until this diagnostic supports the mechanism.
