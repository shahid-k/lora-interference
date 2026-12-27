import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"


def main():
    parser = argparse.ArgumentParser(description="Merge two LoRA adapters using Linear and TIES.")
    parser.add_argument("--gsm8k", required=True, help="Path to GSM8K LoRA adapter")
    parser.add_argument("--xsum", required=True, help="Path to XSum LoRA adapter")
    parser.add_argument("--output_linear", required=True, help="Output dir for Linear merge")
    parser.add_argument("--output_ties", required=True, help="Output dir for TIES merge")
    parser.add_argument("--weights", nargs=2, type=float, default=[0.5, 0.5], help="Adapter weights (e.g. 0.5 0.5)")
    parser.add_argument("--density", type=float, default=0.5, help="Density threshold for TIES merge (0.0 to 1.0)")
    args = parser.parse_args()

    Path(args.output_linear).mkdir(parents=True, exist_ok=True)
    Path(args.output_ties).mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer & base model on CPU: {BASE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )

    print(f"Mounting adapters: gsm8k={args.gsm8k}, xsum={args.xsum}")
    model = PeftModel.from_pretrained(base_model, args.gsm8k, adapter_name="gsm8k")
    model.load_adapter(args.xsum, adapter_name="xsum")

    # 1. Linear Merge (weighted average of LoRA deltas)
    print(f"Creating Linear merge (weights={args.weights})...")
    model.add_weighted_adapter(
        adapters=["gsm8k", "xsum"],
        weights=args.weights,
        adapter_name="linear_merged",
        combination_type="linear",
    )
    model.set_adapter("linear_merged")
    model.save_pretrained(args.output_linear, selected_adapters=["linear_merged"])
    tokenizer.save_pretrained(args.output_linear)
    print(f"Saved Linear merge -> {args.output_linear}")

    # 2. TIES Merge (Trim, Elect Sign, Merge)
    print(f"Creating TIES merge (weights={args.weights}, density={args.density})...")
    model.add_weighted_adapter(
        adapters=["gsm8k", "xsum"],
        weights=args.weights,
        adapter_name="ties_merged",
        combination_type="ties",
        density=args.density,
    )
    model.set_adapter("ties_merged")
    model.save_pretrained(args.output_ties, selected_adapters=["ties_merged"])
    tokenizer.save_pretrained(args.output_ties)
    print(f"Saved TIES merge -> {args.output_ties}")


if __name__ == "__main__":
    main()