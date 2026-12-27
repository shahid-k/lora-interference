import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"


def load_jsonl_dataset(data_path: str, tokenizer) -> Dataset:
    records = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                # Apply Mistral-Instruct's exact chat template to match run_eval.py
                text = tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                records.append({"text": text})
    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Mistral-7B-Instruct with QLoRA.")
    parser.add_argument("--data", required=True, help="Path to training JSONL file")
    parser.add_argument("--output", required=True, help="Directory to save the LoRA adapter")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (r)")
    parser.add_argument("--batch_size", type=int, default=8, help="Per-device batch size (8 fits easily on RTX 5090)")
    parser.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps (effective batch = 16)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    args = parser.parse_args()

    Path(args.output).mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {BASE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.padding_side = "right"  # Training requires right padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading and formatting dataset: {args.data}")
    train_dataset = load_jsonl_dataset(args.data, tokenizer)
    print(f"Loaded {len(train_dataset):,} training examples.")

    # 4-bit NF4 quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading base model: {BASE_MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2",
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA config targeting attention projections
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        bf16=True,                    # Native on RTX 5090 (Blackwell)
        optim="paged_adamw_8bit",
        logging_steps=25,
        save_strategy="no",           # Only save final adapter to save disk space
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        peft_config=lora_config,
        args=training_args,
    )

    print(f"Starting training -> saving adapter to {args.output}")
    trainer.train()

    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Finished! Adapter saved to {args.output}")


if __name__ == "__main__":
    main()