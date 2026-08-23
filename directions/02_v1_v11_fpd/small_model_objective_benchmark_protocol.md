# Compact empirical OPD objective benchmark v11

**Protocol ID:** `paper1_compact_objective_benchmark_v11_20260816`  
**Status:** exploratory, prospectively frozen before the first run of this v11 family  
**Relationship to v1–v10:** new namespace. Completed v1–v8 and v10 runs are not overwritten.

## Why v10 is the wrong novelty

v10 excised a frozen-top-100 mined negative only when both \(d^+\) and \(d^-\)
were in the current top-32 and the teacher inverted them. That almost never
fired on the corpus where it was needed: NFCorpus repair ≈ 0.06, SciFact ≈ 0.12
(the wrong direction). nDCG was unchanged vs the PairMSE/v6 parents
(`repaired_frontier_opd` 0.298 / 0.704). The inversions the validity check
sees are not visible on the live slate given frozen-top-100 mining. Further
excision or residual swaps will not leave the Pareto edge.

## Frozen idea: certificate as write-enable

v6 already computes a per-query label-concordance gate \(\mu_q\in\{0,1\}\):
\(d^+\) is in the current top-32 and in the teacher’s top-10. v6 uses \(\mu_q\)
to mix the KD *target* and still writes PairMSE on uncertified queries. That
is the NFCorpus tax (0.309 → 0.298). v7/v8 write MarginMSE on those queries
and pay the SciFact tax (0.710 → 0.697).

v11 stops mixing targets and stops swapping KD families. \(\mu_q\) becomes a
**write-enable** on the supervised and KD terms:

- \(\mu_q=1\): ordinary supervised CE plus PairMSE to the chosen target;
- \(\mu_q=0\): both terms are zero; only the frozen-MiniLM anchor remains.

The teacher is still scored on the current top-32 and still charged 32 logical
scores. Uncertified queries are not distilled and are not contrastively
updated. This is not ADAM, not PCGrad, and not a hinge added to PairMSE.

## Frozen 2×2

| Arm | Uncertified queries | Certified KD target | Role |
|---|---|---|---|
| `initial_student` | — | — | Untouched starting point |
| `supervised_only` | always write \(L_{\mathrm{sup}}\) | none | No-teacher control |
| `static_forward_kl` | always write | listwise KL, frozen slate | Off-policy control |
| `opd_forward_kl` | always write | listwise KL, current slate | Standard OPD |
| `opd_margin_mse` | always write | teacher-top margins | Loose ordinary KD |
| `opd_pair_mse` | always write | PairMSE to \(t\) | Tight ordinary KD |
| `frontier_certified_opd` | always write | PairMSE to v6 \(t^\dagger\) | Always-write v6 replica |
| `certified_only_pair_mse` | **skip** | PairMSE to \(t\) | Isolates write-enable |
| `certified_only_frontier` | **skip** | PairMSE to \(\sigma^\star\) | Candidate method |

The certified projection is exactly v6: \(\sigma^\star\) is the 0.01-proximity
score-space projection of a virtual PairMSE step; encoder KD is
`PairMSE(s, stopgrad(σ*))` on write-enabled queries only.
`frontier_certified_opd` still uses \(t^\dagger=(1-\mu_q)t+\mu_q\sigma^\star\)
and always writes, so the 2×2 is `{always, certified-only} × {t, σ*}`.

All KD arms, including the certified-only pair, are charged 32 logical teacher
scores per update query per epoch. `supervised_only` still makes zero teacher
calls.

## Why this can leave the Pareto edge

- NFCorpus \(\mu\approx 0.15\). 85% of queries receive only the anchor, so the
  encoder should stay near the untouched 0.309 instead of taking the PairMSE
  tax. The 15% certified writes are the only teacher updates.
- SciFact \(\mu\approx 0.82\). 82% of queries still take the v6 certified
  path. Skipping the uncertified 18% removes the queries on which v7/v8 paid
  the MarginMSE tax. SciFact should stay near 0.710.

If the write rate does not separate the corpora (~0.15 vs ~0.82), the gate is
broken and this line stops. If it separates but NFCorpus still falls to 0.298,
the 15% certified writes are enough to impose the PairMSE tax and write-enable
is not sufficient.

## Frozen models, data, and parity

Unchanged from v6–v10. Student `sentence-transformers/all-MiniLM-L6-v2`
revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`; teacher
`cross-encoder/ms-marco-MiniLM-L6-v2` revision
`c5ee24cb16019beea0893ab7796b1df96625c6b8`. NFCorpus and SciFact train qrels
only, 60/20/20 partition, seeds `(13,17,23,29,31)`, two epochs, batch 16,
candidate 32, served 10, AdamW `2e-5`, supervised/KD/anchor `1.0/1.0/0.05`,
score-space \(\eta=1\), 8 projection steps of size 0.5, proximity `0.01`.
Official dev/test qrels are prohibited. This is not Jacobian FPD.

## Endpoints

Primary: held-out `nDCG@10`. Secondary: `Recall@100`, `MRR@10`, `MAP@100`,
budgets, mean \(\mu_q\), and mean write-enable rate.

`method_claim_eligible` still requires teacher validity on both corpora.

## Keep/iterate rule

- Mean write rate must be near the known gates (≈0.15 NFCorpus, ≈0.82 SciFact).
- `certified_only_pair_mse` must beat `opd_pair_mse` on NFCorpus.
- `certified_only_frontier` must hold SciFact at least at v6’s 0.710 and hold
  NFCorpus at least at MarginMSE 0.310.

Results: `/content/drive/MyDrive/OPD/paper1_routability/compact_objective_results/<protocol_hash>/<session_id>/`
