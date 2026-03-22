# FAANTRA — AI Coding Agent Instructions

## Big Picture
- Purpose: Train and evaluate FAANTRA for ball action anticipation on SoccerNet BAS and BAA datasets.
- Core model: `FUTR` transformer with RegNetY backbone (`timm`), optional temporal shift (GSF/GSM) and SGP-Mixer encoder blocks.
- Heads: Decoder predicts `action` class logits and `offset` (frame index within anticipation window); optional `seg` past segmentation and `actionness` heads.
- Datasets: BAS (Action Spotting; anticipation synthesized) and BAA (native anticipation; fixed 5s window). Joint training can mix a secondary dataset.

## Architecture & Data Flow
- Entry points: [main.py](../main.py) trains, [test.py](../test.py) evaluates existing checkpoints.
- Config → args: [opts.py](../opts.py) `update_args()` maps JSON config to runtime `args` with validations and toggles.
- Dataset: [dataset/frame.py](../dataset/frame.py) `ActionSpotDataset` yields batches as `[features, past_label, future_offset, future_target, actionness]` via `my_collate()`.
- Model: [model/futr.py](../model/futr.py) encodes frames (RegNetY), optional `EDSGPMIXERLayers` temporal refinement, then transformer; decoder queries (`n_query`) produce action logits and offsets.
- Training: [train.py](../train.py) and [train_dual.py](../train_dual.py) compute CE/BCE + offset MSE; optional CALF matching aligns predictions to GT via Hungarian assignment.
- Evaluation: BAS via [eval.py](../eval.py), BAA via [eval_BAA.py](../eval_BAA.py); mAP computed with SoccerNet’s `average_mAP`.

## Critical Workflows
- Dataset setup (frames require `ffmpeg`):
  - BAA: [setup_dataset_BAA.py](../setup_dataset_BAA.py) downloads from HF, then exports frames. Example:
    - `python setup_dataset_BAA.py --download-key <NDA_KEY> --download-path ./data/soccernetballanticipation --frame-size 448p`
  - BAS: [setup_dataset_BAS.py](../setup_dataset_BAS.py) uses SoccerNet downloader:
    - `python setup_dataset_BAS.py --download-key <NDA_KEY> --download-path ./data/soccernetball --frame-size 448p`
- First run must “store” clip metadata, then “load”:
  - Set `store_mode: "store"` in config; run training once. Script exits after storing.
  - Switch to `store_mode: "load"` for subsequent runs.
- Training:
  - `python main.py config/SoccerNetBall/Base-Config-BAS.json <model_name>` (BAS)
  - `python main.py config/SoccerNetBall/Base-Config-BAA.json <model_name>` (BAA)
  - Resume: `--checkpoint-path <path>`; WandB resumes if run id present.
- Evaluation (existing checkpoint):
  - `python test.py config/SoccerNetBall/Base-Config-BAS.json <ckpt> <model_name> -s test`
  - For BAA challenge, pass `-s challenge` (predictions saved if path provided).

## Config Conventions (see [config/README.md](../config/README.md))
- Data dirs: `frame_dir`, `save_dir`, `store_dir`.
- Dataset: `dataset: "soccernetball" | "soccernetballanticipation"`.
- Clip/window: `clip_len` frames total; `obs_perc` list (training), `test_obs_perc` (eval), `pred_perc` anticipation fraction (BAS only). BAA uses fixed 5s prediction length.
- Model:
  - `feature_arch`: `rny002|004|006|008` with `_gsf` or `_gsm` temporal shift.
  - `temporal_arch`: `"ed_sgp_mixer" | "none"`; SGP params: `n_layers`, `sgp_ks`, `sgp_r`.
  - Transformer: `n_head`, `hidden_dim`, `n_encoder_layer`, `n_decoder_layer`; `n_query` = max actions per clip.
  - Optional masks: `mask_attn`, `mask_attn_window_src|tgt`.
- Tasks/toggles: `seg`, `anticipate`, `actionness`, `use_anchors`, `anticipate_background`.
- Loss/weights: `loss_func: "CE"|"BCE"|"smoothing"`, `class_weights`, `eos_weight`, `offset_loss_weight`.
- Matching: `CALF_matching` and `CALF_probability_matching` (probability-based CALF).
- Joint training: `use_jointtrain` + `jointtrain{dataset, frame_dir, store_dir, num_classes, class_weights, eos_weight}`.
- Training schedule: `learning_rate`, `warm_up_epochs`, `num_epochs`, `start_map_epoch`, `weight_decay`, `wandb_mode`.

## Project-Specific Patterns & Gotchas
- Padding: `pad_idx = 255` for labels/offsets; background index is `0`.
- EOS handling: In anticipation, EOS shares background index; with `actionness=True`, EOS class is removed and `target` values are shifted by `-1`.
- Anchors: Require `pred_len % n_query == 0`; offsets are per-anchor when `use_anchors`.
- Excluding classes: Only supported by pushing unwanted classes to the end of `data/<dataset>/class.txt`; do not reorder for challenge submissions.
- Metrical focus: Best checkpoint chosen by `tightV2` stable mAP; BAS `tightV2` averages selected classes, BAA’s `a_mAP_stable = a_mAP`.
- GPU: Defaults to CUDA and `nn.DataParallel`; use `--cpu` to force CPU.
- Stride/FPS: BAS uses `STRIDE_SNB=4` (6.25fps), BAA `STRIDE_SNBA=4`, base FPS is `25`.

## Useful File References
- Training: [main.py](../main.py), [train.py](../train.py), [train_dual.py](../train_dual.py)
- Model: [model/futr.py](../model/futr.py), [model/extras/transformer.py](../model/extras/transformer.py)
- Data: [dataset/datasets.py](../dataset/datasets.py), [dataset/frame.py](../dataset/frame.py)
- Eval: [eval.py](../eval.py), [eval_BAA.py](../eval_BAA.py)
- Configs: [config/SoccerNetBall](../config/SoccerNetBall)

## Example Dev Flow
1. Prepare frames using setup script (BAS or BAA).
2. Set paths and toggles in `Base-Config-*.json`; start with `store_mode: "store"` and run `main.py` once.
3. Switch to `store_mode: "load"`, train until `start_map_epoch` to track mAP and save best.
4. Evaluate with `test.py` on `val|test|challenge`; for BAA, predictions can be stored via `eval_BAA.py`.

## FGDebug Change Tagging Rule
- Every applied code/config/documentation change must include a sequential tag in the format `# fgdebug_<number>`.
- For this repository workflow, the current tag starts at `# fgdebug_01` and increments by one for each future change batch (`# fgdebug_02`, `# fgdebug_03`, ...).
- Each tagged change must be documented in `01_help.txt` with the same tag and a short description of what was changed.
- When editing JSON files where comments are not allowed, store tags in valid metadata fields.
- Do not overwrite previous fgdebug tags in JSON metadata.
- Keep historical tags and append new ones, for example with `"fgdebug_tags": ["# fgdebug_01", "# fgdebug_02"]` while updating `"fgdebug_tag_latest"` to the newest tag.

---
Questions or gaps? If any section is unclear (e.g., class exclusion, CALF usage, or joint-train heads), tell me which scenario you’re targeting and I’ll refine these notes.