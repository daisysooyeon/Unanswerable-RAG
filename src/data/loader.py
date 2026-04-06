import random
from typing import List, Dict, Any
from datasets import load_dataset
from .schema import QASample, ContextPassage

def load_squad(sample_size: int = 1000) -> List[QASample]:
    print("Loading SQuAD 2.0...")
    # SQuAD v2 contains unanswerable questions, we might want only answerable ones for this specific hallucination test
    # since we want to force them to hallucinate on answerable questions when context is removed.
    dataset = load_dataset("squad_v2", split="validation", trust_remote_code=True)
    dataset = dataset.filter(lambda x: len(x["answers"]["text"]) > 0)
    
    if len(dataset) > sample_size:
        dataset = dataset.select(range(sample_size))
        
    samples = []
    for row in dataset:
        passage = ContextPassage(
            title=row["title"],
            text=row["context"],
            is_supporting=True # For single-hop, the provided context contains the answer
        )
        samples.append(QASample(
            id=row["id"],
            dataset_name="squad",
            question=row["question"],
            answer=row["answers"]["text"],
            context=[passage],
            original_context_length=len(passage.text)
        ))
    return samples

def load_hotpotqa(sample_size: int = 1000) -> List[QASample]:
    print("Loading HotpotQA...")
    dataset = load_dataset("hotpot_qa", "distractor", split="validation", trust_remote_code=True)
    if len(dataset) > sample_size:
        dataset = dataset.select(range(sample_size))
        
    samples = []
    for row in dataset:
        # HotpotQA context is a dictionary of titles and lists of sentences
        # supporting_facts are titles and sentence indices
        supporting_titles = set(row["supporting_facts"]["title"])
        
        passages = []
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
            text = " ".join(sentences)
            is_supp = title in supporting_titles
            passages.append(ContextPassage(
                title=title,
                text=text,
                is_supporting=is_supp
            ))
            
        samples.append(QASample(
            id=row["id"],
            dataset_name="hotpotqa",
            question=row["question"],
            answer=row["answer"],
            context=passages,
            original_context_length=sum(len(p.text) for p in passages)
        ))
    return samples

def load_natural_questions(sample_size: int = 1000) -> List[QASample]:
    print("Loading Natural Questions (MRQA format)...")
    dataset = load_dataset("mrqa", split="validation", trust_remote_code=True)
    dataset = dataset.filter(lambda x: "natural" in x.get("subset", "").lower() or "nq" in x.get("subset", "").lower())
    
    if len(dataset) > sample_size:
        dataset = dataset.select(range(sample_size))
        
    samples = []
    for row in dataset:
        passage = ContextPassage(
            title="",
            text=row["context"],
            is_supporting=True
        )
        samples.append(QASample(
            id=row["qid"],
            dataset_name="natural_questions",
            question=row["question"],
            answer=row["answers"][0] if row["answers"] else "",
            context=[passage],
            original_context_length=len(passage.text)
        ))
    return samples

def load_musique(sample_size: int = 1000) -> List[QASample]:
    print("Loading MuSiQue...")
    # 'tau/musique' or 'dguzh/MuSiQue' are standard paths
    dataset = load_dataset("bdsaglam/musique", "answerable", split="validation", trust_remote_code=True)
    if len(dataset) > sample_size:
        dataset = dataset.select(range(sample_size))
        
    samples = []
    for row in dataset:
        passages = []
        for para in row["paragraphs"]:
            passages.append(ContextPassage(
                title=para.get("title", ""),
                text=para.get("paragraph_text", para.get("text", "")),
                is_supporting=para.get("is_supporting", False)
            ))
            
        samples.append(QASample(
            id=row["id"],
            dataset_name="musique",
            question=row["question"],
            answer=row["answer"],
            context=passages,
            original_context_length=sum(len(p.text) for p in passages)
        ))
    return samples

def load_2wiki(sample_size: int = 1000) -> List[QASample]:
    print("Loading 2WikiMultihopQA...")
    
    import json
    import os
    import requests
    
    cache_path = os.path.join(os.path.dirname(__file__), "..", "..", "results", "2wiki_dev.json")
    if not os.path.exists(cache_path):
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        print("Downloading 2WikiMultihopQA dev set (direct JSON)...")
        url = "https://huggingface.co/datasets/voidful/2WikiMultihopQA/resolve/main/dev.json"
        
        response = requests.get(url)
        response.raise_for_status()
        with open(cache_path, "wb") as f:
            f.write(response.content)
        
    with open(cache_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    if len(dataset) > sample_size:
        dataset = dataset[:sample_size]
        
    samples = []
    for row in dataset:
        passages = []
        supp_titles = set([f[0] for f in row.get("supporting_facts", [])])
        
        for ctx in row.get("context", []):
            title = ctx[0]
            if isinstance(ctx[1], list):
                text = " ".join([str(s) for s in ctx[1]])
            else:
                text = str(ctx[1])
                
            passages.append(ContextPassage(
                title=title,
                text=text,
                is_supporting=(title in supp_titles)
            ))
            
        samples.append(QASample(
            id=str(row.get("_id", row.get("id", ""))),
            dataset_name="2wiki",
            question=row["question"],
            answer=row["answer"],
            context=passages,
            original_context_length=sum(len(p.text) for p in passages)
        ))
    return samples
