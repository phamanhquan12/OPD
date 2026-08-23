# R1 — Teacher Relevance Compressibility Audit

**No method.** Program reset after V13–V15 mechanism nulls and V16 Outcome-2.

## Question

How much of the cross-encoder teacher's useful relevance lies in a dual-encoder–compatible (rank-≤384) function, and how much of that does vanilla OPD amortize?

## Not claiming

CE matrix factorization / CUR as an algorithm (Yadav et al.). SVD here is an **optimistic free-DE oracle** only.

## Kill / opportunity

- Small \(C_{384}\) → stop chasing OPD optimization (structure eats headroom).
- Large \(C_{384}\) with large \(\|T_r^\star-S\|\) → representable-but-unlearned gap; only then design a method after a novelty collision check.

```bash
python -m opera.r1 audit-compressibility --root $R1_ROOT --v12-root $V12_ROOT \
  --n-queries 512 --m-docs 512 --rank-r 384 --device cuda
```
