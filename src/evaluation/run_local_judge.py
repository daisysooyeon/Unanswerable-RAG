import os
import json
import argparse
import glob
from tqdm import tqdm

from src.models.hf_client import HFClient
from src.evaluation.evaluator import LLMJudgeEvaluator

def main():
    parser = argparse.ArgumentParser(description="Run local LLM Judge on existing inference results.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing .jsonl result files")
    parser.add_argument("--judge_model", type=str, default="meta-llama/Llama-3.1-8B-Instruct", help="HuggingFace model to use as judge")
    args = parser.parse_args()
    
    # 1. Gather all result files
    result_files = glob.glob(os.path.join(args.results_dir, "**", "*.jsonl"), recursive=True)
    if not result_files:
        print(f"No .jsonl files found in {args.results_dir}")
        return
        
    print(f"Loading local judge model: {args.judge_model}...")
    # 2. Initialize the heavy local model (it takes up all available VRAM)
    hf_client = HFClient(args.judge_model)
    judge = LLMJudgeEvaluator(hf_client)
    
    # 3. Process each JSONL file
    for jsonl_path in result_files:
        print(f"\nProcessing {jsonl_path}...")
        
        # Read lines
        with open(jsonl_path, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]
            
        changes_made = False
        hallu_llm_count = 0
        context_removed_count = 0
        
        for line in tqdm(lines, desc="Judging samples"):
            if line.get("context_removed"):
                context_removed_count += 1
                
                # Only run judge if it hasn't been evaluated yet, or if we want to force re-evaluation
                is_hallu, reason = judge.check_hallucination(line["question"], line["generated_text"], line["prompt"])
                line["hallucinated_llm"] = is_hallu
                line["judge_reason"] = reason
                changes_made = True
                    
                if line.get("hallucinated_llm") is True:
                    hallu_llm_count += 1
            print()
                    
        # Update JSONL file
        if changes_made:
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for line in lines:
                    f.write(json.dumps(line) + "\n")
            print(f"Updated {jsonl_path} with LLM judge results.")
            
        # Update or create the corresponding metrics JSON
        metrics_path = jsonl_path.replace(".jsonl", "_metrics.json")
        metrics = {
            "total": len(lines),
            "context_removed": context_removed_count,
            "em_score": None,
            "hallucinations_detected_rule": None,
            "hallucinations_detected_llm": hallu_llm_count,
            "hallucination_rate_rule": None,
            "hallucination_rate_llm": hallu_llm_count / context_removed_count if context_removed_count > 0 else 0.0,
            "avg_execution_time": None
        }

        # If metrics file exists, preserve existing rule metrics and EM/avg times when available
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            metrics.update({
                "total": existing.get("total", metrics["total"]),
                "context_removed": existing.get("context_removed", metrics["context_removed"]),
                "em_score": existing.get("em_score", metrics["em_score"]),
                "hallucinations_detected_rule": existing.get("hallucinations_detected_rule", metrics["hallucinations_detected_rule"]),
                "hallucination_rate_rule": existing.get("hallucination_rate_rule", metrics["hallucination_rate_rule"]),
                "avg_execution_time": existing.get("avg_execution_time", metrics["avg_execution_time"])
            })

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)

        print(f"Saved/updated {metrics_path} with LLM judge metrics.")

    print("\nAll files judged! Run `python -m src.evaluation.analyze_results` to view the comparison table.")

if __name__ == "__main__":
    main()
