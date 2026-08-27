# Training Plan

## Phase 1: Verify the Pipeline

Goal: prove that data loading, optimization, checkpoint saving, inference, and
the UI work.

```powershell
python train.py --epochs 1 --max-samples 12 --checkpoint checkpoints\smoke.pt
```

Success criteria:

- training and validation losses are finite;
- `checkpoints/smoke.pt` is created;
- `LocalChatbot` can load the checkpoint;
- generated text is expected to be poor at this stage.

## Phase 2: Establish a Baseline

Goal: train all starter examples and record repeatable results.

```powershell
python train.py --preset tiny --epochs 40 --batch-size 16
```

Before training, create 25 unseen evaluation prompts in a separate personal
document. Do not add them to training data yet.

Score each answer from 0 to 2:

- `0`: unusable or unrelated;
- `1`: partly useful but incorrect, repetitive, or unclear;
- `2`: correct and appropriately phrased.

Record the total score, common failure patterns, validation loss, and training
settings.

## Phase 3: Improve the Dataset

Goal: reach at least 500 clean examples for one narrow purpose.

For every weak evaluation answer:

1. Add several correct examples using different user wording.
2. Add contrast examples for common wrong behavior.
3. Remove contradictions and low-quality duplicates.
4. Keep answer style consistent.
5. Retrain from scratch and compare the same evaluation prompts.

Do not put the evaluation prompts into training data merely to improve the
score. That measures memorization rather than generalization.

## Phase 4: Add Multi-Turn Examples

Goal: teach references to recent messages.

Add records such as:

```json
{"messages":[
  {"role":"system","content":"You are Nova."},
  {"role":"user","content":"My project uses Python."},
  {"role":"assistant","content":"Understood."},
  {"role":"user","content":"What language did I mention?"},
  {"role":"assistant","content":"You mentioned Python."}
]}
```

The final assistant message remains the supervised target.

## Phase 5: Tune Training

Change one factor at a time:

- epochs;
- learning rate;
- batch size;
- dataset composition;
- sampling temperature.

Keep the setting that improves unseen evaluation, not merely training loss.
Use `--resume` for continued optimization, but periodically compare it with
fresh training from random initialization.

## Phase 6: Consider the Small Preset

Use the larger architecture only after the tiny model is limited by capacity
rather than data quality:

```powershell
python train.py --preset small --epochs 40 --batch-size 8
```

Compare both presets on the same evaluation set. Keep the tiny model if the
larger one does not produce a meaningful quality improvement.

## Long-Term Targets

Suggested milestones for a narrow chatbot:

| Milestone | Examples | Purpose |
|---|---:|---|
| Starter | 138 | Verify behavior and tooling |
| Focused | 500 | Learn one narrow assistant role |
| Strong narrow set | 2,000+ | Improve wording and coverage |
| Broader experiment | 10,000+ | Explore generalization limits |

Example counts alone do not guarantee quality. Accurate, varied, consistent
data is more valuable than large volumes of noisy text.
