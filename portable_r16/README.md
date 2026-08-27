# portable_r16

Standalone retrieval-lab package for R16 Direct-z plus ICRD / ADC-OPRD diagnostics.

## What you copy to a GPU SSH host

Only two files:

```text
Dockerfile
run.sh
```

`run.sh` **never builds**. It `docker pull`s the digest pinned inside `run.sh` and executes that image. The Dockerfile is there so a reviewer can see how the image was produced; the GPU host does not use it to build.

```bash
export DATA_DIR=/host/opd-data
export RUNS_DIR=/host/opd-runs
export CACHE_DIR=/host/opd-cache
export SCRATCH_DIR=/host/fast-local-disk
./run.sh doctor
./run.sh start --profile smoke --experiment r16_repro --run-id smoke1
```

H200 (same two files, later):

```bash
export OPD_EXECUTION_CONTEXT=host
export OPD_IMAGE='ghcr.io/phamanhquan12/opd-retrieval-lab@sha256:...'
./run.sh doctor
./run.sh start --profile full --experiment r16_repro --run-id full1
```

Vast can instead **boot the instance from that image**. Then you are already inside the container; do not nested-`docker`. `/opt/opd/run.sh inside start ...`

## Build the image (not on the GPU host)

```bash
./scripts/release_image.sh
```

That pushes `ghcr.io/phamanhquan12/opd-retrieval-lab:git-<sha>` and rewrites the digest in `run.sh`.

## Locks

BGE-base-en-v1.5 × MiniLM-L6, K=32. No AQR. No Qwen. No latent-R trainer from a failed diagnostic.
