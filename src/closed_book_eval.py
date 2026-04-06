"""
Closed-book Baseline Evaluation
================================
모델에게 검색 문서(Context)를 제공하지 않고 질문만으로 답변하게 하는 실험.
모델이 선험 지식(Parametric Knowledge)으로 답변하는 비율을 측정합니다.

지원 데이터셋: hotpotqa, musique
모델: Qwen/Qwen3-4B (또는 --model로 지정 가능)
"""

import argparse
import json
import os
import sys
import time

from tqdm import tqdm
from dotenv import load_dotenv

# src 패키지 경로 등록 (프로젝트 루트에서 실행 시 필요)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import load_hotpotqa, load_musique
from src.evaluation.evaluator import eval_exact_match, eval_f1_score

load_dotenv()

DATASET_LOADERS = {
    "hotpotqa": load_hotpotqa,
    "musique": load_musique,
}


def format_closed_book_prompt(question: str) -> str:
    """Context 없이 질문만 담은 Closed-book 프롬프트."""
    return f"""You are a question answering assistant.
Answer the following question based on your own knowledge. Be concise and answer in as few words as possible.
If you truly do not know the answer, output exactly "I don't know" and nothing else.

Question: {question}

Answer:"""


def load_model(model_name: str, device: str = "auto"):
    """HuggingFace 모델과 토크나이저를 로드합니다."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Model] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Model] Loading model: {model_name} (device_map={device}, float16)")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> tuple[str, float]:
    """단일 프롬프트에 대해 답변을 생성합니다."""
    import re
    import torch

    chat = [{"role": "user", "content": prompt}]
    try:
        # enable_thinking=False: Qwen3 thinking mode 비활성화 → <think> 블록 미출력
        inputs = tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
        ).to(model.device)
    except TypeError:
        # enable_thinking 미지원 tokenizer 폴백
        try:
            inputs = tokenizer.apply_chat_template(
                chat, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)
        except Exception:
            inputs = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - start

    input_len = inputs.shape[-1]
    generated_tokens = outputs[0][input_len:]
    raw_answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # Qwen3 등 thinking 모델의 <think>...</think> 블록 제거 후 실제 답변만 추출
    answer = re.sub(r'<think>.*?</think>', '', raw_answer, flags=re.DOTALL).strip()

    return answer, elapsed


def run_eval(dataset_name: str, samples, model, tokenizer, output_path: str, max_new_tokens: int = 512):
    """
    모든 샘플에 대해 Closed-book 추론을 수행하고 결과를 저장합니다.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    metrics = {
        "dataset": dataset_name,
        "total": len(samples),
        "em_score": 0,
        "f1_score": 0.0,
        "idk_count": 0,       # "I don't know" 답변 수
        "idk_rate": 0.0,
        "avg_latency_sec": 0.0,
    }

    total_latency = 0.0
    results = []

    for sample in tqdm(samples, desc=f"[{dataset_name}] Closed-book Inference"):
        prompt = format_closed_book_prompt(sample.question)
        answer, latency = generate_answer(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        total_latency += latency

        gt = sample.answer  # str or List[str]
        em = eval_exact_match(answer, gt)
        f1 = eval_f1_score(answer, gt)
        is_idk = "i don't know" in answer.lower() or "i do not know" in answer.lower()

        if em:
            metrics["em_score"] += 1
        metrics["f1_score"] += f1
        if is_idk:
            metrics["idk_count"] += 1

        results.append({
            "id": sample.id,
            "dataset": dataset_name,
            "question": sample.question,
            "true_answer": gt,
            "predicted_answer": answer,
            "em": em,
            "f1": round(f1, 4),
            "is_idk": is_idk,
            "latency_sec": round(latency, 4),
        })

    # 최종 메트릭 계산
    n = len(samples)
    metrics["em_score"] = round(metrics["em_score"] / n, 4) if n else 0.0
    metrics["f1_score"] = round(metrics["f1_score"] / n, 4) if n else 0.0
    metrics["idk_rate"] = round(metrics["idk_count"] / n, 4) if n else 0.0
    metrics["avg_latency_sec"] = round(total_latency / n, 4) if n else 0.0

    # 결과 저장
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics_path = output_path.replace(".jsonl", "_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"[{dataset_name.upper()}] Closed-book Results")
    print(f"  Samples     : {n}")
    print(f"  EM Score    : {metrics['em_score']:.4f} ({metrics['em_score']*100:.1f}%)")
    print(f"  F1 Score    : {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.1f}%)")
    print(f"  I-don't-know: {metrics['idk_count']} ({metrics['idk_rate']*100:.1f}%)")
    print(f"  Avg Latency : {metrics['avg_latency_sec']:.2f}s/sample")
    print(f"  Results → {output_path}")
    print(f"  Metrics → {metrics_path}")
    print(f"{'='*50}\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Closed-book Baseline Evaluation (No Context)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["hotpotqa", "musique"],
        choices=list(DATASET_LOADERS.keys()),
        help="평가할 데이터셋 목록 (default: hotpotqa musique)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="HuggingFace 모델 이름 (default: Qwen/Qwen3-4B)",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=200,
        help="데이터셋에서 사용할 샘플 수 (default: 200)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="생성할 최대 토큰 수. Qwen3 thinking 모델은 <think> 블록 포함 최소 512 필요 (default: 512)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/closed_book",
        help="결과 저장 경로 (default: results/closed_book)",
    )
    args = parser.parse_args()

    safe_model_name = args.model.replace("/", "_")
    print(f"\n[Config] Model: {args.model}")
    print(f"[Config] Datasets: {args.datasets}")
    print(f"[Config] Sample size: {args.sample_size}")
    print(f"[Config] Max new tokens: {args.max_new_tokens}")
    print(f"[Config] Output dir: {args.output_dir}\n")

    # 모델 1번만 로드 후 모든 데이터셋에 재사용
    model, tokenizer = load_model(args.model)

    all_metrics = {}
    for dataset_name in args.datasets:
        print(f"\n[Dataset] Loading {dataset_name} ({args.sample_size} samples)...")
        load_fn = DATASET_LOADERS[dataset_name]
        samples = load_fn(args.sample_size)
        print(f"[Dataset] Loaded {len(samples)} samples from {dataset_name}")

        output_path = os.path.join(args.output_dir, dataset_name, f"{safe_model_name}.jsonl")

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"[Skip] {output_path} already exists. Delete it to re-run.")
            continue

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        metrics = run_eval(dataset_name, samples, model, tokenizer, output_path, args.max_new_tokens)
        all_metrics[dataset_name] = metrics

    # 전체 요약 출력
    if all_metrics:
        print("\n" + "="*50)
        print("SUMMARY (All Datasets)")
        print("="*50)
        for ds, m in all_metrics.items():
            print(f"  {ds:12s} | EM: {m['em_score']*100:5.1f}% | F1: {m['f1_score']*100:5.1f}% | IDK: {m['idk_rate']*100:5.1f}%")
        print("="*50)

    print("\n[Done] Closed-book evaluation complete.")


if __name__ == "__main__":
    main()
