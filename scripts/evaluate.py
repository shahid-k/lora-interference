import argparse
import json
import re
import time
from pathlib import Path

import evaluate
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
GSM8K_EVAL_PATH = Path("data/gsm8k_eval.jsonl")
XSUM_EVAL_PATH = Path("data/xsum_eval.jsonl")
RESULTS_DIR = Path("eval_results")


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return records


def extract_gsm8k_number(text: str) -> str | None:
    """Extracts the final numeric answer after '####' or falls back to the last number."""
    # Primary: match '#### 1234' or '#### -1,234.5'
    match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if match:
        return match.group(1).replace(",", "").strip()

    # Fallback: grab the last number in the generated string
    numbers = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if numbers:
        return numbers[-1].replace(",", "").strip()
    return None


def load_model_and_tokenizer(base_model_id: str, adapter_path: str | None):
    print(f"Loading tokenizer & base model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.padding_side = "left"  # Required for batched causal LM generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
    )

    if adapter_path:
        print(f"Mounting LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def generate_batches(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
) -> list[str]:
    outputs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
        batch_prompts = prompts[i : i + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)

        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # Deterministic greedy decoding for reproducible scores
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Slice off the prompt tokens so we only decode the assistant's reply
        new_tokens = generated[:, input_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs.extend([text.strip() for text in decoded])

    return outputs


def format_prompt(tokenizer, messages: list[dict]) -> str:
    # Exclude the ground-truth assistant message (index -1)
    prompt_messages = messages[:-1]
    return tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate_gsm8k(model, tokenizer, records: list[dict], batch_size: int) -> dict:
    prompts = [format_prompt(tokenizer, r["messages"]) for r in records]
    targets = [r["messages"][-1]["content"] for r in records]

    t0 = time.time()
    preds = generate_batches(model, tokenizer, prompts, batch_size, max_new_tokens=384)
    elapsed = time.time() - t0

    correct = 0
    details = []
    for pred, target in zip(preds, targets):
        pred_num = extract_gsm8k_number(pred)
        gold_num = extract_gsm8k_number(target)
        is_correct = (pred_num is not None) and (pred_num == gold_num)
        if is_correct:
            correct += 1
        details.append(
            {
                "gold": gold_num,
                "pred": pred_num,
                "correct": is_correct,
                "raw_output": pred,
            }
        )

    accuracy = (correct / len(records)) * 100
    return {
        "exact_match_pct": round(accuracy, 2),
        "correct": correct,
        "total": len(records),
        "seconds": round(elapsed, 1),
        "samples": details,
    }


def evaluate_xsum(model, tokenizer, records: list[dict], batch_size: int) -> dict:
    prompts = [format_prompt(tokenizer, r["messages"]) for r in records]
    targets = [r["messages"][-1]["content"] for r in records]

    t0 = time.time()
    preds = generate_batches(model, tokenizer, prompts, batch_size, max_new_tokens=96)
    elapsed = time.time() - t0

    rouge = evaluate.load("rouge")
    scores = rouge.compute(predictions=preds, references=targets, use_stemmer=True)

    return {
        "rouge1": round(scores["rouge1"] * 100, 2),
        "rouge2": round(scores["rouge2"] * 100, 2),
        "rougeL": round(scores["rougeL"] * 100, 2),
        "total": len(records),
        "seconds": round(elapsed, 1),
        "samples": [
            {"gold": t, "pred": p} for t, p in zip(targets[:20], preds[:20])
        ],  # Save first 20 for quick qualitative inspection
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Mistral-7B LoRA adapters.")
    parser.add_argument("--name", required=True, help="Run label (e.g., base, gsm8k, joint)")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter folder (omit for base)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (8–16 works well on 5090)")
    parser.add_argument("--limit", type=int, default=None, help="Optional sample cap for smoke tests")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(BASE_MODEL_ID, args.adapter)

    gsm8k_records = load_jsonl(GSM8K_EVAL_PATH, limit=args.limit)
    xsum_records = load_jsonl(XSUM_EVAL_PATH, limit=args.limit)

    print(f"\n--- Evaluating {args.name} on GSM8K ({len(gsm8k_records)} samples) ---")
    gsm8k_res = evaluate_gsm8k(model, tokenizer, gsm8k_records, args.batch_size)
    print(f"GSM8K Exact Match: {gsm8k_res['exact_match_pct']}% ({gsm8k_res['correct']}/{gsm8k_res['total']}) in {gsm8k_res['seconds']}s")

    print(f"\n--- Evaluating {args.name} on XSum ({len(xsum_records)} samples) ---")
    xsum_res = evaluate_xsum(model, tokenizer, xsum_records, args.batch_size)
    print(f"XSum ROUGE-L: {xsum_res['rougeL']}% (R1: {xsum_res['rouge1']}%, R2: {xsum_res['rouge2']}%) in {xsum_res['seconds']}s")

    out_path = RESULTS_DIR / f"{args.name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"run": args.name, "adapter": args.adapter, "gsm8k": gsm8k_res, "xsum": xsum_res}, f, indent=2)
    print(f"\nSaved full results -> {out_path}")


if __name__ == "__main__":
    main()