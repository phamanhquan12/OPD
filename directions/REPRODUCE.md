# Reproduce from this snapshot

Weights and the 8.8M MS MARCO passages are **not** in git. They download at
run time (Hugging Face / BEIR / NIST). You need a GPU for training and for
cross-encoder scoring.

## 1. Install

```bash
pip install -r directions/requirements.txt
```

## 2. Put the code on PYTHONPATH

The shared helpers live in `directions/_shared/scripts/` (not a package named
`opera`). Each later direction is its own top-level package (`v12`, `qopd`,
`r16`, …).

```bash
# from the repo root
export PYTHONPATH="$(python directions/set_pythonpath.py)${PYTHONPATH:+:$PYTHONPATH}"
```

PowerShell:

```powershell
$env:PYTHONPATH = python directions\set_pythonpath.py
```

## 3. Shared MS MARCO prep (V12–R16)

```bash
export V12_ROOT=/path/to/writable/v12   # corpus, index, teacher cache
python -m v12 prepare-data --root $V12_ROOT
python -m v12 build-index --root $V12_ROOT
python -m v12 calibrate --root $V12_ROOT
```

Models: default pair is MiniLM query encoder + BGE-m3 teacher (`v12/config.py`).
R12–R16 switch the student to BGE-base and the teacher to MiniLM-L6 in that
round’s config.

## 4. Run one direction

Examples (see each folder’s README for the exact flags and scientific status):

```bash
python -m v12 test
python -m qopd diagnose-null --root $V15_ROOT --v12-root $V12_ROOT --device cuda
python -m r16 a0 --root $R16_ROOT --v12-root $V12_ROOT
```

Q-OPD training is locked (`python -m qopd train-qopd` exits). Do not reopen
killed methods on BGE-base × MiniLM-L6 Top-32.

## 5. Freshness (folder 01) and v1–v11 (folder 02)

These do **not** use `v12`. They have their own `scripts/` / single-file
benchmark. Older BEIR train helpers are in `01_freshness_opd/beir_helpers/`.

## Colab

Builders under each `colab/` pack **this snapshot** (`_shared/scripts` + sibling
packages). The author’s live VM still uses `On-Policy-Distill/opera`; do not
mix the two layouts in one kernel.
