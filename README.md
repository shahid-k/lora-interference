# lora-interference

Datasets, evaluation scripts, and Beam GPU setup for studying LoRA task interference on `mistralai/Mistral-7B-v0.3` across **GSM8K** (math reasoning) and **XSum** (single-sentence news summarization).

## Structure

- `scripts/prepare_data.py` — Downloads and formats `openai/gsm8k` (`main`) and `EdinburghNLP/xsum` into chat-formatted JSONL splits (`seed=42`, 5,000 train / 300 eval per task), plus a 50/50 interleaved multi-task training split (`5,000` samples total).
- `scripts/data/` — Prepared JSONL datasets:
  - `gsm8k_train.jsonl`, `gsm8k_eval.jsonl`
  - `xsum_train.jsonl`, `xsum_eval.jsonl`
  - `multitask_train.jsonl`
- `scripts/evaluate.py` — Evaluates `mistralai/Mistral-7B-v0.3` (4-bit NF4 quantization with optional PEFT LoRA adapter) on the GSM8K and XSum eval splits.
- `scripts/app.py` — Minimal Beam serverless GPU (`RTX4090`) smoke test running `nvidia-smi`.

## Usage

### Prepare datasets

```bash
cd scripts
python prepare_data.py
```

### Evaluate a model or LoRA adapter

```bash
cd scripts
python evaluate.py
```

### Beam GPU smoke test

```bash
cd scripts
python app.py
```
