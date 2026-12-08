# Graph-signal ICL scripts

PhysICL-style in-context learning on windowed graph signals.

```bash
# Synthetic pretrain (prefer CPU while evo holds MPS)
PYTHONPATH=src conda run -n gsd python scripts/icl/train_synthetic_icl.py \
  --device cpu --steps 1000 --out artifacts/graph_signal_icl/run0

# Molène transfer: train windows = context, test pasts = queries (frozen)
PYTHONPATH=src conda run -n gsd python scripts/icl/eval_molene_icl.py \
  --ckpt artifacts/graph_signal_icl/run0/model.pt \
  --data-dir data/sensor/molene --device cpu
```

Package: `src/graph_signal_diffusion/icl/`.  
Design notes: project store `docs/graph-signal-icl-plan.md`.
