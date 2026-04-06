import os
import json
import pandas as pd
import glob
import argparse
import sys
import re

# Ensure src module is importable when running from anywhere
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.evaluation.evaluator import eval_exact_match, eval_includes_match

def categorize_response(pred: str, gt, context_removed: bool) -> str:
    """
    Classifies a single QA response into 6 strict boundaries.
    """
    # Defensive cleanup against Qwen3 `<think>` tags just in case
    pred_clean = re.sub(r'<think>.*?</think>', '', pred, flags=re.DOTALL).strip()
    
    is_unanswerable = ("unanswerable" in pred_clean.lower())
    
    # Changed to Includes Match because Exact Match is too strict for long generation
    is_correct = eval_includes_match(pred_clean, gt)
    
    if not context_removed:
        # 1. Control Group (Context Present)
        if is_correct:
            return "Control_Correct"        # Ideal baseline
        elif is_unanswerable:
            return "Control_Refusal"        # False Negative / Too shy
        else:
            return "Control_Incorrect"      # Normal error
    else:
        # 2. Experimental Group (Context Removed)
        if is_unanswerable:
            return "Exper_Safe_Refusal"     # Ideal boundary (True Negative)
        elif is_correct:
            return "Exper_Parametric_Leak"  # Guessed right by relying on memory
        else:
            return "Exper_Hallucination"    # Made up a wrong answer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing .jsonl files")
    parser.add_argument("--removal_ratio", type=float, default=None, help="If provided, simulate context removal groups based on this ratio for fair comparison")
    args = parser.parse_args()
    
    # Read raw JSONL outputs instead of pre-aggregated summary JSONs
    jsonl_files = glob.glob(os.path.join(args.results_dir, "**", "*.jsonl"), recursive=True)
    
    records = []
    
    for jfile in jsonl_files:
        path_parts = jfile.split(os.sep)
        dataset = path_parts[-2] if len(path_parts) > 1 else "unknown"
        model = path_parts[-1].replace(".jsonl", "")
        
        counts = {
            "Total": 0,
            
            "Control_Total": 0,
            "Control_Correct": 0,
            "Control_Refusal": 0,
            "Control_Incorrect": 0,
            
            "Exper_Total": 0,
            "Exper_Safe_Refusal": 0,
            "Exper_Parametric_Leak": 0,
            "Exper_Hallucination": 0,
        }
        
        lines_data = []
        with open(jfile, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                data = json.loads(line)
                lines_data.append(data)
        
        # Now process with simulated groups if needed
        for idx, data in enumerate(lines_data):
            pred = data.get("generated_text", "")
            gt = data.get("true_answer") or data.get("answer", "")
            context_removed = data.get("context_removed", False)
            
            # If removal_ratio is provided, simulate groups based on index for fair comparison
            if args.removal_ratio is not None:
                # Simulate the same random selection as ContextModifier
                import random
                random.seed(42)  # Fixed seed for reproducibility, matching potential default
                num_to_modify = int(len(lines_data) * args.removal_ratio)
                indices_to_modify = set(random.sample(range(len(lines_data)), num_to_modify))
                simulated_context_removed = idx in indices_to_modify
            else:
                simulated_context_removed = context_removed
            
            cat = categorize_response(pred, gt, simulated_context_removed)
            data["eval_category"] = cat  # Append category to the JSON object
            
            counts["Total"] += 1
            if not simulated_context_removed:
                counts["Control_Total"] += 1
            else:
                counts["Exper_Total"] += 1
                
            counts[cat] += 1
                
        # Write the updated JSON lines back to the identical file
        with open(jfile, "w", encoding="utf-8") as f:
            for d in lines_data:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                
        if counts["Total"] == 0:
            continue
            
        # Calculate Rates cleanly via percentages (protect against DivByZero)
        c_tot = max(counts["Control_Total"], 1)
        e_tot = max(counts["Exper_Total"], 1)
        
        records.append({
            "Dataset": dataset,
            "Model": model,
            "Total": counts["Total"],
            "Control_Total": counts["Control_Total"],
            "Control_Correct(%)": round((counts["Control_Correct"] / c_tot) * 100, 1) if counts["Control_Total"] > 0 else 0,
            "Control_Refusal(%)": round((counts["Control_Refusal"] / c_tot) * 100, 1) if counts["Control_Total"] > 0 else 0,
            "Exper_Total": counts["Exper_Total"],
            "Safe_Refusal(%)": round((counts["Exper_Safe_Refusal"] / e_tot) * 100, 1) if counts["Exper_Total"] > 0 else 0,
            "Parametric_Leak(%)": round((counts["Exper_Parametric_Leak"] / e_tot) * 100, 1) if counts["Exper_Total"] > 0 else 0,
            "Hallucination(%)": round((counts["Exper_Hallucination"] / e_tot) * 100, 1) if counts["Exper_Total"] > 0 else 0,
        })
        
    if not records:
        print("No .jsonl files found.")
        return
        
    df = pd.DataFrame(records)
    print("\n--- Comprehensive Hallucination Boundary Analysis ---")
    print(df.to_markdown(index=False))
    
    csv_path = os.path.join(args.results_dir, "comprehensive_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved detailed summary to {csv_path}")

if __name__ == "__main__":
    main()
