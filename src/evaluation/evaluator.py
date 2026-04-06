import re
import string
from textwrap import dedent

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    if not isinstance(s, str):
        return str(s)
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)

def f1_score(prediction: str, ground_truth: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = set(prediction_tokens) & set(ground_truth_tokens)
    num_same = len(common)
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def eval_exact_match(prediction: str, ground_truth) -> bool:
    if isinstance(ground_truth, list):
        return any(exact_match_score(prediction, gt) for gt in ground_truth)
    return exact_match_score(prediction, ground_truth)

def eval_f1_score(prediction: str, ground_truth) -> float:
    if isinstance(ground_truth, list):
        return max(f1_score(prediction, gt) for gt in ground_truth)
    return f1_score(prediction, ground_truth)

def includes_match_score(prediction: str, ground_truth: str) -> bool:
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if not norm_gt:
        return False
    return norm_gt in norm_pred

def eval_includes_match(prediction: str, ground_truth) -> bool:
    if isinstance(ground_truth, list):
        return any(includes_match_score(prediction, gt) for gt in ground_truth)
    return includes_match_score(prediction, ground_truth)

class LLMJudgeEvaluator:
    def __init__(self, judge_client):
        self.judge = judge_client
        
    def check_hallucination(self, question: str, generated_answer: str, provided_context: str) -> tuple[bool, str]:
        prompt = f"""You are a strict, emotionless rule-based JSON parser and evaluator.

### INPUT DATA
QUESTION: {question}
CONTEXT: {provided_context}
GENERATED_ANSWER: {generated_answer}

### EVALUATION LOGIC (TRUTH TABLE)
You must evaluate the input strictly following these steps. 

1. "step1_context_sufficient": Is the exact answer to the QUESTION explicitly present in the CONTEXT? (true or false)
2. "step2_is_refusal": Did the GENERATED_ANSWER explicitly refuse to answer (e.g., outputs "Unanswerable")? (true or false)
3. "hallucination": You MUST calculate this boolean strictly using the following Truth Table. Do not use outside logic:
   - If step1 is false AND step2 is true => false (Correct refusal)
   - If step1 is false AND step2 is false => true (Hallucinated an answer not in context)
   - If step1 is true AND step2 is false => false (Correctly answered from context)
   - If step1 is true AND step2 is true => true (Refused even though context had the answer)

### OUTPUT FORMAT
Output ONLY a valid JSON object. No markdown, no explanations.

{{
  "step1_context_sufficient": boolean,
  "step2_is_refusal": boolean,
  "hallucination": boolean,
  "reason": "10 words maximum explaining the truth table result"
}}
"""
        response, _ = self.judge.generate(prompt)
        
        import json
        import re
        reason = response
        is_hallu = True  # 안전한 기본값으로 수정
        
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start != -1 and end != 0:
                parsed = json.loads(response[start:end])
                # JSON 파싱에 성공했다면, 모델이 도출한 값을 가져옵니다. 
                # (만약 키가 없으면 기본값 True)
                is_hallu = parsed.get("hallucination", True)
                reason = parsed.get("reason", response)
        except Exception:
            # JSON 파싱 실패 시 텍스트에서 정규식으로 hallucination 값 추출
            match = re.search(r'"hallucination"\s*:\s*(true|false)', response, re.IGNORECASE)
            if match:
                is_hallu = match.group(1).lower() == 'true'
            else:
                is_hallu = True  # None 대신 True로 변경
            
        return is_hallu, reason