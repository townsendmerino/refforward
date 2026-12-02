# anchors/ — the Hugging Face side of every anchor

These Python scripts are the root of trust refforward is checked against. Each one loads a model with
PyTorch and Hugging Face transformers and writes the reference golden that a refforward anchor test
compares against (`testdata/*_golden.json`). The tiny-fixture scripts also build their random
checkpoint (`testdata/<family>-tiny/`).

They are not run routinely. Run one when an architecture must be re-anchored: when refforward's math
for that family changes in a way the anchor should re-confirm, when a fixture itself must change, or
when a new family is added. Consumers (goinfer, aikit) regenerate their goldens from refforward, not
from these scripts; the frozen fixtures and committed inputs files make that reproducible.

The scripts came from goinfer's `scripts/` when goinfer switched those goldens to refforward, and keep
their original names. Paths now point at this repository's `testdata/`; real checkpoints are read
from `~/models/`.

    python3 anchors/pin_llama_tiny.py      # needs torch and transformers
