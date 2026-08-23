# Shared scripts (MS MARCO runtime)

This folder used to be imported as the Python package `opera`. It is now a
plain scripts directory. Put it on `PYTHONPATH` and import the packages inside:

- `v12/` — corpus download, frozen index, teacher cache, train/eval
- `code/` — `prep_data.py`, TREC/BEIR eval, encoding (`ce_score.py`)

```bash
export PYTHONPATH="$(python <repo>/directions/set_pythonpath.py)${PYTHONPATH:+:$PYTHONPATH}"
python -m v12 prepare-data --root $V12_ROOT
```

V15’s unique package is `qopd` (`python -m qopd`), not `v15`.

The live Colab workspace still uses `On-Policy-Distill/opera`. These snapshots
are what GitHub readers should run.
