#!/bin/bash

# Configuration settings
SAMPLE_SIZE=1000
REMOVAL_RATIO=0.2
OUTPUT_DIR="results"

# Evaluation Configuration
USE_LLM_JUDGE="true"   # Set to "true" to enable LLM-as-a-judge
JUDGE_MODEL="meta-llama/Llama-3.1-8B-Instruct"

DATASETS=("squad" "hotpotqa" "natural_questions" "musique" "2wiki")

# Arrays mapping ENGINE:MODEL
MODELS=(
    # "openai:gpt-4o-mini"
    # "anthropic:claude-3-5-sonnet-20241022"
    # "gemini:gemini-2.5-flash"
    # "deepseek:deepseek-chat"
    "hf:Qwen/Qwen2.5-7B-Instruct"
    "hf:meta-llama/Llama-3.1-8B-Instruct"
    "hf:google/gemma-2-9b-it"
)

echo "Starting evaluation pipeline for all datasets and models..."

for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "==========================================="
    echo "Processing Dataset: $DATASET"
    echo "==========================================="
    
    for M in "${MODELS[@]}"; do
        ENGINE="${M%%:*}"
        MODEL="${M#*:}"
        
        echo "Running Model: $MODEL ($ENGINE)"
        
        JUDGE_FLAG=""
        if [ "$USE_LLM_JUDGE" = "true" ]; then
            JUDGE_FLAG="--use_llm_judge --judge_model $JUDGE_MODEL"
        fi
        
        python -m src.main \
            --dataset "$DATASET" \
            --sample_size $SAMPLE_SIZE \
            --removal_ratio $REMOVAL_RATIO \
            --model "$MODEL" \
            --engine "$ENGINE" \
            --output_dir "$OUTPUT_DIR" \
            $JUDGE_FLAG
    done
done

echo "All pipeline executions completed successfully!"
