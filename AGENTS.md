# Agent notes for this workspace

Cursor **canvases** (`*.canvas.tsx`) are IDE-only. They live outside the repo at

`C:\Users\ADMIN\.cursor\projects\d-OPD\canvases\`

Do **not** assume you can open them. The repo copies are in [`canvas_notes/`](canvas_notes/README.md). Start there (or [`README.md`](README.md)) for experimental status, numbers, and scientific locks.

Per-direction code snapshots (README + implementation, download, eval) are in [`directions/`](directions/README.md). To run them from a clone, see [`directions/REPRODUCE.md`](directions/REPRODUCE.md). The shared helpers are `directions/_shared/scripts` (`python -m v12`). V15’s package is `qopd` (`python -m qopd`).

Do not reopen killed/parked methods on BGE-base × MiniLM-L6 Top-32. Do not implement AQR until after a novelty check vs TOUR / ReFIT / TTT-Embed. Do not push unless the user asks.
