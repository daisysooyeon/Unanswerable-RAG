import os
import json
import argparse
from src.models.hf_client import HFClient
from src.evaluation.evaluator import LLMJudgeEvaluator

def main():
    parser = argparse.ArgumentParser(description="Test LLM Judge on a single sample.")
    parser.add_argument("--jsonl_file", type=str, required=True, help="Path to the .jsonl result file")
    parser.add_argument("--sample_index", type=int, default=0, help="Index of the sample to test (0-based)")
    parser.add_argument("--judge_model", type=str, default="meta-llama/Llama-3.1-8B-Instruct", help="HuggingFace model to use as judge")
    parser.add_argument("--hallu_rule_first", action="store_true", help="Pick first sample where hallucinated_rule is true (ignores sample_index)")
    args = parser.parse_args()

    # Load the sample
    if not os.path.exists(args.jsonl_file):
        print(f"Error: File {args.jsonl_file} does not exist.")
        return

    with open(args.jsonl_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    sample = None
    if args.hallu_rule_first:
        for idx, line in enumerate(lines):
            record = json.loads(line)
            if record.get("hallucinated_rule") is True:
                args.sample_index = idx
                sample = record
                break
        if sample is None:
            print("Error: No sample with hallucinated_rule == true found.")
            return
    else:
        if args.sample_index >= len(lines):
            print(f"Error: Sample index {args.sample_index} is out of range. File has {len(lines)} samples.")
            return
        sample = json.loads(lines[args.sample_index])

    print("=== Sample Information ===")
    print(f"ID: {sample['id']}")
    print(f"Question: {sample['question']}")
    print(f"True Answer: {sample['true_answer']}")
    print(f"Context Removed: {sample['context_removed']}")
    print(f"Generated Text: {sample['generated_text']}")
    print(f"EM: {sample['em']}")
    print(f"Hallucinated (Rule): {sample['hallucinated_rule']}")
    print(f"Hallucinated (LLM): {sample.get('hallucinated_llm', 'Not evaluated')}")
    print()

    # Initialize judge
    print(f"Loading judge model: {args.judge_model}...")
    hf_client = HFClient(args.judge_model)
    judge = LLMJudgeEvaluator(hf_client)

    # Run judgment
    print("Running LLM judgment...")
    try:
        is_hallu, reason = judge.check_hallucination(
            sample["question"],
            sample["generated_text"],
            sample["prompt"]
        )

        print("=== Judgment Result ===")
        print(f"Hallucinated: {is_hallu}")
        print(f"Reason: {reason}")

        # Compare with rule-based if available
        if sample['context_removed'] and sample['hallucinated_rule'] is not None:
            rule_result = sample['hallucinated_rule']
            print(f"Rule-based result: {rule_result}")
            if rule_result == is_hallu:
                print("✓ Rule and LLM judgment agree")
            else:
                print("⚠ Rule and LLM judgment differ")

    except Exception as e:
        print(f"Error during judgment: {e}")

if __name__ == "__main__":
    main()