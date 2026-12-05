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
modal run modal_app.py::evaluate --config configs/mace_ref.yaml        # published MACE (graph-pes image)
modal run modal_app.py::tasks --config configs/<run>.yaml              # LiPS-25 tasks 1-2, static (T4)
modal run --detach modal_app.py::md --config configs/<run>.yaml        # beta-Li3PS4 MD, 600/700/800 K in parallel (T4)
modal volume get lips-mlip runs/schnet/metrics.jsonl .
```

Li3PS4 subset = frames labelled `*li3ps4*` (Li48P16S63 supercell, Li3PS4 with one S vacancy)
plus crystalline frames with Li3PS4 stoichiometry or the same Li48P16S63 cell.

MACE reference: graph-pes pins e3nn==0.4.4, so it runs in a separate env (`.venv-mace` locally,
`mace_image` on Modal); `configs/mace_ref.yaml` = cutoff sweep, 6 A, repeat 1.

MD start: LiPS-25 has no 128-atom beta cell in train, so md.py replicates the lowest-energy
32-atom Pnma Li12P4S16 train frame (index 3410) 2x2x1 -> 128 atoms.
