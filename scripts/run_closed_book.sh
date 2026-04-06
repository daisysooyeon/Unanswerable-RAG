#!/bin/bash
# =====================================================
# Closed-book Baseline Evaluation
# 모델에게 Context 없이 질문만 제공하여 선험 지식 의존도 측정
#
# 데이터셋: HotpotQA (Multi-hop) + MuSiQue (Multi-hop, harder)
# 모델: Qwen/Qwen3-4B
#
# 사용법:
#   bash scripts/run_closed_book.sh
#   또는 옵션 변경:
#   SAMPLE_SIZE=500 MODEL=Qwen/Qwen3-4B bash scripts/run_closed_book.sh
# =====================================================

MODEL="${MODEL:-google/gemma-2-9b-it}"
SAMPLE_SIZE="${SAMPLE_SIZE:-200}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
OUTPUT_DIR="${OUTPUT_DIR:-results/closed_book}"

echo "=============================="
echo "  Closed-book Baseline Eval"
echo "=============================="
echo "  Model       : $MODEL"
echo "  Sample size : $SAMPLE_SIZE"
echo "  Max tokens  : $MAX_NEW_TOKENS"
echo "  Output dir  : $OUTPUT_DIR"
echo "=============================="

python -m src.closed_book_eval \
    --model "$MODEL" \
    --datasets hotpotqa musique \
    --sample_size "$SAMPLE_SIZE" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --output_dir "$OUTPUT_DIR"
