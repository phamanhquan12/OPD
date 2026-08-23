# Shared `opera` runtime

This is the **one** copy of the MS MARCO helpers that every V12–R16 folder
used to duplicate:

- `opera/v12/` — corpus download, frozen index, teacher cache, train/eval
- `opera/code/` — `prep_data.py`, TREC/BEIR eval, encoding

Direction folders no longer wrap this tree. They only keep the unique package
for that proposal (`r16/`, `v13/`, …).

```bash
export PYTHONPATH="<repo>/directions/_shared:$PYTHONPATH"
python -m opera.v12 prepare-data --root $V12_ROOT
```

Unique packages (`opera.r16`, …) still live in the original workspace at
`On-Policy-Distill/opera/`, or as `r16/` inside `23_r16_direct_z/`.
