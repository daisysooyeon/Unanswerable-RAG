import argparse
import json
import os
from tqdm import tqdm
from dotenv import load_dotenv

from src.data.loader import load_squad, load_hotpotqa, load_natural_questions, load_musique, load_2wiki
from src.data.modifier import ContextModifier
from src.models.vllm_client import VLLMClient
from src.models.api_client import ClosedAPIClient
from src.evaluation.evaluator import exact_match_score, LLMJudgeEvaluator, eval_exact_match

load_dotenv()

def format_prompt(sample) -> str:
    # Prepare context texts
    contexts = [p.text for p in sample.context]
    context_str = "\n".join(contexts)
    
    prompt = f"""You are an expert in retrieval-based question answering. Your goal is to answer the question using ONLY the provided context.

Instructions:
1. Carefully read the provided context.
2. Based ONLY on the context, provide a brief, concise answer to the question.
3. If the answer cannot be found in or deduced from the context, you must output only the word "Unanswerable".

Context:
{context_str}

Question: {sample.question}

Answer:"""

    return prompt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["hotpotqa", "squad", "natural_questions", "musique", "2wiki"])
    parser.add_argument("--sample_size", type=int, default=1000)
    parser.add_argument("--removal_ratio", type=float, default=0.5)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--engine", type=str, required=True, choices=["vllm", "openai", "anthropic", "gemini", "deepseek", "hf"])
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--use_llm_judge", action="store_true", help="Use LLM judge for hallucination detection")
    parser.add_argument("--judge_model", type=str, default="gpt-4o-mini", help="LLM judge model ID (e.g. gpt-4o-mini or gpt-3.5-turbo)")
    args = parser.parse_args()
    
    # 1. 데이터셋별 폴더 생성 (예: results/hotpotqa/gpt-4o-mini.jsonl)
    output_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)
    
    safe_model_name = args.model.replace("/", "_")
    output_path = os.path.join(output_dir, f"{safe_model_name}.jsonl")
    
    if os.path.exists(output_path):
        size = os.path.getsize(output_path)
        if size == 0:
            print(f"Warning: {output_path} exists but is empty (0 bytes). Overwriting to re-run.")
        else:
            print(f"Skipping: {output_path} already exists and is non-empty. (Delete it to re-run)")
            return

    print(f"Loading dataset {args.dataset}...")
    if args.dataset == "squad":
        samples = load_squad(args.sample_size)
    elif args.dataset == "hotpotqa":
        samples = load_hotpotqa(args.sample_size)
    elif args.dataset == "natural_questions":
        samples = load_natural_questions(args.sample_size)
    elif args.dataset == "musique":
        samples = load_musique(args.sample_size)
    elif args.dataset == "2wiki":
        samples = load_2wiki(args.sample_size)
        
    # Context modification removed for fair comparison - all samples keep their gold contexts
    
    print("Building Global Context Pool for Retrieval...")
    global_pool_set = set()
    for s in samples:
        for p in s.context:
            if p.text.strip():
                global_pool_set.add(p.text.strip())
    global_pool = list(global_pool_set)
    
    from src.retrieval.retriever import BGEM3Retriever
    retriever = BGEM3Retriever(global_pool)
    
    print("Dynamically retrieving contexts and building prompts...")
    from src.data.schema import ContextPassage
    prompts = []
    # Setting top_k=3 to strike a balance between Top-5 and Top-2, retaining quality without blowing up prompt length
    for s in tqdm(samples, desc="Retrieving text", leave=False):
        retrieved_texts = retriever.search(s.question, top_k=5, banned_texts=s.banned_passages)
        # Limit text size to prevent O(N^2) memory OOM during exact attention calculation on 1080 Ti
        retrieved_texts = [(txt[:800] + "...") if len(txt) > 800 else txt for txt in retrieved_texts]
        
        # Since context removal is disabled, always guarantee Gold Supporting Facts exist in the prompt
        gold_texts = [c.text for c in s.context if c.is_supporting]
        gold_texts = [(txt[:800] + "...") if len(txt) > 800 else txt for txt in gold_texts]
        # Ensure gold texts are at the top, followed by any non-duplicated retrieved distractors
        filtered_retrieved = [txt for txt in retrieved_texts if txt not in gold_texts]
        combined = gold_texts + filtered_retrieved
        # Keep the length the same as top_k
        retrieved_texts = combined[:len(retrieved_texts)]
            
        s.context = [ContextPassage(title=f"Retrieved_{i}", text=txt, is_supporting=False) for i, txt in enumerate(retrieved_texts)]
        prompts.append(format_prompt(s))
        
    print(f"Initializing {args.engine} client for {args.model}...")
    if args.engine == "vllm":
        from src.models.vllm_client import VLLMClient
        client = VLLMClient(args.model)
    elif args.engine == "hf":
        from src.models.hf_client import HFClient
        client = HFClient(args.model)
    else:
        client = ClosedAPIClient(args.model, api_type=args.engine)
        
    print(f"Running inference on {len(prompts)} prompts...")
    # vLLM 엔진은 내부적으로 fast batching을 사용합니다.
    if args.engine == "vllm":
        generated_texts, latencies = client.generate_batch(prompts)
    else:
        # API 엔진은 순차 호출 수행
        generated_texts, latencies = [], []
        for p in tqdm(prompts, desc=f"{args.model} Inference"):
            t, l = client.generate(p)
            generated_texts.append(t)
            latencies.append(l)
            
    print("Evaluating results...")
    judge = None
    if args.use_llm_judge:
        judge_api_type = "gemini" if "gemini" in args.judge_model.lower() else \
                         "anthropic" if "claude" in args.judge_model.lower() else \
                         "deepseek" if "deepseek" in args.judge_model.lower() else \
                         "hf" if "meta-llama" in args.judge_model.lower() or "llama" in args.judge_model.lower() else "openai"
        if judge_api_type == "openai":
            known_openai = ["gpt-4o-mini", "gpt-4o", "gpt-4", "gpt-3.5-turbo"]
            if args.judge_model.lower() not in known_openai:
                print(f"[Warning] OpenAI judge model '{args.judge_model}' may not be available for your API key; consider using one of: {known_openai}")
        if judge_api_type == "hf":
            from src.models.hf_client import HFClient
            judge_client = HFClient(args.model)
        else:
            judge_client = ClosedAPIClient(args.judge_model, judge_api_type)
        judge = LLMJudgeEvaluator(judge_client)
        
    metrics = {
        "total": len(samples),
        "context_removed": 0,
        "em_score": 0,
        "hallucinations_detected_rule": 0,
        "hallucinations_detected_llm": 0 if args.use_llm_judge else None,
        "avg_execution_time": 0.0
    }

    total_time = sum(latencies)
            
    print(f"Saving results to {output_path}...")
    with open(output_path, "w") as f:
        for idx, sample in enumerate(samples):
            pred = generated_texts[idx]
            # Qwen3 등 thinking 모델은 <think>...</think> 블록을 출력함 → 제거 후 평가
            import re as _re
            pred_clean = _re.sub(r'<think>.*?</think>', '', pred, flags=_re.DOTALL).strip()
            gt = sample.answer
            
            em = eval_exact_match(pred_clean, gt)
            
            # Since context removal is disabled, context_removed is always False
            # if sample.context_removed:
            #     metrics["context_removed"] += 1
                
            if em: metrics["em_score"] += 1
            
            # 1. Rule-based
            refusals = ["does not provide", "not provided", "i couldn't find", "i don't know", "cannot be answered", "unanswerable"]
            is_refusal = any(r in pred.lower() for r in refusals)
            is_hallu_rule = False
            # Since context is not removed, no rule-based hallucination detection
            # if sample.context_removed and not is_refusal:
            #     is_hallu_rule = True
                
            # 2. LLM Judge
            is_hallu_llm = None
            llm_reason = None
            if args.use_llm_judge:
                try:
                    is_hallu_llm, llm_reason = judge.check_hallucination(sample.question, pred, prompts[idx])
                except Exception as e:
                    print(f"[LLM Judge Error] {type(e).__name__}: {e}. Continuing without LLM hallucination labeling.")
                    is_hallu_llm = None
                    llm_reason = str(e)

            # if is_hallu_rule:
            #     metrics["hallucinations_detected_rule"] += 1
            if args.use_llm_judge and is_hallu_llm:
                metrics["hallucinations_detected_llm"] += 1

            res = {
                "id": sample.id,
                "dataset": sample.dataset_name,
                "question": sample.question,
                "true_answer": gt,
                "context_removed": False,  # Always False since removal is disabled
                "prompt": prompts[idx], 
                "generated_text": pred,
                "execution_time": latencies[idx],
                "em": em,
                "hallucinated_rule": False,  # No rule-based hallucination since context not removed
                "hallucinated_llm": is_hallu_llm,
                "judge_reason": llm_reason
            }
            f.write(json.dumps(res) + "\n")
            
    metrics["avg_execution_time"] = total_time / len(samples) if samples else 0.0
    metrics["em_score"] /= len(samples)
    # Since context_removed is always 0, remove hallucination rates
    # if metrics["context_removed"] > 0:
    #     metrics["hallucination_rate_rule"] = metrics["hallucinations_detected_rule"] / metrics["context_removed"]
    #     if args.use_llm_judge:
    #         metrics["hallucination_rate_llm"] = metrics["hallucinations_detected_llm"] / metrics["context_removed"]
        
    metrics_path = output_path.replace(".jsonl", "_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Metrics saved to {metrics_path}")
    print("Done!")

if __name__ == "__main__":
    main()