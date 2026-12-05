# li3ps4-mlip

GNN interatomic potentials for Li–P–S (LiPS-25, PBEsol), with Li3PS4 as the science focus.

## Local
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python -m pytest -q
.venv/bin/python data/download_lips25.py            # local copy for smoke tests (gitignored)
.venv/bin/python -m mlip.train --config configs/schnet_smoke.yaml
```

## Modal
```
modal run modal_app.py::download_data                                  # LiPS-25 -> Volume lips-mlip
modal run --detach modal_app.py::train --config configs/schnet.yaml    # A100-40GB, 1 h cap
modal run --detach modal_app.py::train --config configs/nequip.yaml    # A100-40GB, 3 h cap
modal run modal_app.py::evaluate --config configs/schnet.yaml          # T4, 30 min cap -> results/<run>/eval_test.md
modal volume get lips-mlip runs/schnet/metrics.jsonl .
```

Li3PS4 subset = frames labelled `*li3ps4*` (Li48P16S63 supercell, Li3PS4 with one S vacancy)
plus crystalline frames with Li3PS4 stoichiometry or the same Li48P16S63 cell.
