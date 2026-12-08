# Graph-signal ICL scripts

PhysICL-style in-context learning on windowed graph signals.

```bash
# Synthetic pretrain (CPU; leave evo MPS alone)
PYTHONPATH=src conda run -n gsd python scripts/icl/train_synthetic_icl.py \
  --device cpu --steps 10000 --out artifacts/graph_signal_icl/pretrain_10k

# Structure-blind ablation
PYTHONPATH=src conda run -n gsd python scripts/icl/train_synthetic_icl.py \
  --device cpu --steps 10000 --no-gnn --out artifacts/graph_signal_icl/pretrain_10k_nognn

# Molène transfer in °C (498/51/126 windows; train=context, test=queries)
PYTHONPATH=src conda run -n gsd python scripts/icl/eval_molene_icl.py \
  --ckpt artifacts/graph_signal_icl/pretrain_10k_nognn/model.pt \
  --data-dir data/sensor/molene --device cpu \
  --k-list 1,4,8,16,32,64,498 \
  --out artifacts/graph_signal_icl/molene_eval_nognn.json
```

Package: `src/graph_signal_diffusion/icl/`.  
Results: project store `docs/graph-signal-icl-molene.md`.
