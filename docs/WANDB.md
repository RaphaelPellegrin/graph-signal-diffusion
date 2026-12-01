# Weights & Biases + Weave

Personal project: [raphaelpellegrin/Graph-signal-diffusion](https://wandb.ai/raphaelpellegrin/Graph-signal-diffusion)

## One-time setup

```bash
conda activate gsd
pip install -e .   # installs wandb + weave from pyproject.toml
wandb login        # paste key from https://wandb.ai/authorize
```

Or:

```bash
export WANDB_API_KEY=...   # never commit this
```

Default Hydra config (`conf/wandb/default.yaml`):

- `entity: raphaelpellegrin`
- `project: Graph-signal-diffusion`
- `enabled: false` (turn on with `wandb.enabled=true`)

## Training scripts

Synthetic temporal stitch logs by default:

```bash
PYTHONPATH=src python scripts/run_synthetic_temporal_stitch.py --device mps --wandb
# disable:
PYTHONPATH=src python scripts/run_synthetic_temporal_stitch.py --no-wandb
```

Logged: epoch losses (`train/joint_loss`, `train/h1_loss`), eval MAE/RMSE/CRPS/W2, plot images, run config.

Hydra train path:

```bash
python -m graph_signal_diffusion.cli.train wandb.enabled=true
```

## Weave

`weave` is installed for LLM / eval tracing (`weave.init("raphaelpellegrin/Graph-signal-diffusion")`). Diffusion training uses classic **WandB runs**, not Weave ops.
