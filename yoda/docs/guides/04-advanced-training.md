# Guide 04: Advanced Training

This guide covers multi-GPU, long runs, checkpointing, and logging for Yoda fine-tuning.

## Multi-GPU

Use PyTorch Lightning’s built-in strategies. From repo root:

```bash
# 4 GPUs, DDP
python yoda/scripts/train_yoda.py trainer.devices=4 trainer.strategy=ddp

# 2 GPUs, same node
python yoda/scripts/train_yoda.py trainer.devices=2 trainer.strategy=ddp
```

Adjust `training.batch_size` so that **global** batch size (per-step) is what you want (e.g. `batch_size=2` with 4 GPUs → effective batch 8). Check `training.num_workers` so dataloading doesn’t become a bottleneck.

## Long runs and checkpointing

- **Checkpoint dir**: Set in config, e.g. `training.checkpoint_dir` (or the key used in `finetune_dfot.yaml`). The script and Lightning callbacks write checkpoints there.
- **Resume**: Use Lightning’s `ckpt_path` when fitting:
  ```bash
  python yoda/scripts/train_yoda.py trainer.ckpt_path=/path/to/last.ckpt
  ```
  (Exact key may depend on how the script passes `ckpt_path` to `trainer.fit`; add it in `train_yoda.py` if not present.)
- **Saving**: The default callback typically saves by `val/loss_epoch` or similar. Adjust in the training config or in the script (ModelCheckpoint callback).

## EMA

If your training config enables EMA (exponential moving average of the DiT adapter), the EMA model can be used for validation or for exporting a smoother model. Check `training.ema` and related keys in `finetune_dfot.yaml`; the Lightning module may need to wrap the optimizer step with EMA update if not already done.

## Logging (W&B, TensorBoard)

- **Weights & Biases**: Set `training.wandb.project` (and optionally `entity`, `name`). The script should create a `WandbLogger` when wandb is enabled.
- **TensorBoard**: Logs are written to the path specified in the script (often under the run directory). View with `tensorboard --logdir <path>`.

Override from CLI, e.g.:

```bash
python yoda/scripts/train_yoda.py training.wandb.project=my_project training.wandb.name=run_1
```

## Large batch or OOM

- Reduce `dataset.resolution` or `dataset.num_frames`.
- Reduce `training.batch_size` (and compensate with more steps or gradient accumulation if you add it).
- Enable mixed precision if not already: e.g. `trainer.precision=16-mixed` or `bf16-mixed` (in script or config).

## Next

- **Guide 05** — Extending the implementation (new loss, schedule, history guidance, adapter).
- **DESIGN_DIFFUSION_FORCING.md** — Full extension design.
