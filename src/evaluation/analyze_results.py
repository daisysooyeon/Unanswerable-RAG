import os
import json
import pandas as pd
import glob
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing _metrics.json files")
    args = parser.parse_args()
    
    metric_files = glob.glob(os.path.join(args.results_dir, "**", "*_metrics.json"), recursive=True)
    
    records = []
    for mfile in metric_files:
        path_parts = mfile.split(os.sep)
        dataset = path_parts[-2] if len(path_parts) > 1 else "unknown"
        filename = path_parts[-1]
        model = filename.replace("_metrics.json", "")
        engine = "unknown" # We can deduce this later or just leave it
        
        with open(mfile, "r") as f:
            data = json.load(f)
            
        records.append({
            "Dataset": dataset,
            "Engine": engine,
            "Model": model,
            "Total_Samples": data.get("total", 0),
            "Context_Removed_Samples": data.get("context_removed", 0),
            "EM_Score": data.get("em_score", 0.0),
            "Hallu_Rate_Rule": data.get("hallucination_rate_rule", data.get("hallucination_rate_on_removed_context", 0.0)),
            "Hallu_Rate_LLM": data.get("hallucination_rate_llm", None),
            "Avg_Latency(s)": data.get("avg_execution_time", 0.0)
        })
        
    if not records:
        print("No metric files found.")
        return
        
    df = pd.DataFrame(records)
    print("\n--- Model Baseline Comparison ---")
    print(df.to_markdown(index=False))
    
    csv_path = os.path.join(args.results_dir, "summary_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary to {csv_path}")

if __name__ == "__main__":
    main()
