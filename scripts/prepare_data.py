import json
import os
import random
from pathlib import Path
from datasets import load_dataset

# Configuration matching Track B (Mistral-7B on RTX 4090)
SEED = 42
TRAIN_SAMPLES_PER_TASK = 5000
EVAL_SAMPLES_PER_TASK = 300
OUTPUT_DIR = Path("data")

random.seed(SEED)

GSM8K_SYSTEM = (
    "You are a precise mathematical assistant. Solve the problem step by step, "
    "and end your final answer with '#### <number>'."
)

XSUM_SYSTEM = (
    "You are a concise summarization assistant. Summarize the following news "
    "article in a single, clear sentence."
)


def write_jsonl(records: list[dict], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(records):,} records -> {filepath}")


def format_gsm8k_record(example: dict) -> dict:
    return {
        "task": "gsm8k",
        "messages": [
            {"role": "system", "content": GSM8K_SYSTEM},
            {"role": "user", "content": example["question"].strip()},
            {"role": "assistant", "content": example["answer"].strip()},
        ],
    }


def format_xsum_record(example: dict) -> dict:
    return {
        "task": "xsum",
        "messages": [
            {"role": "system", "content": XSUM_SYSTEM},
            {"role": "user", "content": f"Article:\n{example['document'].strip()}"},
            {"role": "assistant", "content": example["summary"].strip()},
        ],
    }


def main():
    print("Loading GSM8K...")
    gsm8k_ds = load_dataset("openai/gsm8k", "main")
    gsm8k_train_raw = gsm8k_ds["train"].shuffle(seed=SEED).select(range(TRAIN_SAMPLES_PER_TASK))
    gsm8k_eval_raw = gsm8k_ds["test"].shuffle(seed=SEED).select(range(EVAL_SAMPLES_PER_TASK))

    gsm8k_train = [format_gsm8k_record(x) for x in gsm8k_train_raw]
    gsm8k_eval = [format_gsm8k_record(x) for x in gsm8k_eval_raw]

    print("Loading XSum...")
    # Using trust_remote_code=False with standard parquet mirror if needed;
    # EdinburghNLP/xsum works directly in modern datasets versions.
    xsum_ds = load_dataset("EdinburghNLP/xsum")
    xsum_train_raw = xsum_ds["train"].shuffle(seed=SEED).select(range(TRAIN_SAMPLES_PER_TASK))
    xsum_eval_raw = xsum_ds["test"].shuffle(seed=SEED).select(range(EVAL_SAMPLES_PER_TASK))

    xsum_train = [format_xsum_record(x) for x in xsum_train_raw]
    xsum_eval = [format_xsum_record(x) for x in xsum_eval_raw]

    # Build 50/50 interleaved multi-task training set (same total budget: 5,000 samples)
    half = TRAIN_SAMPLES_PER_TASK // 2
    multitask_train = gsm8k_train[:half] + xsum_train[:half]
    random.shuffle(multitask_train)

    # Save all splits
    write_jsonl(gsm8k_train, OUTPUT_DIR / "gsm8k_train.jsonl")
    write_jsonl(gsm8k_eval, OUTPUT_DIR / "gsm8k_eval.jsonl")
    write_jsonl(xsum_train, OUTPUT_DIR / "xsum_train.jsonl")
    write_jsonl(xsum_eval, OUTPUT_DIR / "xsum_eval.jsonl")
    write_jsonl(multitask_train, OUTPUT_DIR / "multitask_train.jsonl")

    print("\nData preparation complete.")


if __name__ == "__main__":
    main()