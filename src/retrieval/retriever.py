import torch
from sentence_transformers import SentenceTransformer, util
from typing import List

class E5Retriever:
    def __init__(self, passages: List[str], model_name: str = "intfloat/multilingual-e5-small"):
        # Auto-detect least used GPU
        device = "cpu"
        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                # Find GPU with maximum free memory
                try:
                    free_mems = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
                    best_device = free_mems.index(max(free_mems))
                    device = f"cuda:{best_device}"
                except Exception:
                    device = "cuda:0"
            else:
                device = "cuda:0"
                
        print(f"Loading Retriever {model_name} on {device}...")
        self.model = SentenceTransformer(model_name, device=device)
        
        self.passages = passages
        
        print(f"Embedding {len(passages)} passages into global pool...")
        # E5 models require "passage: " prefix for indexing documents
        prefixed_passages = [f"passage: {p}" for p in passages]
        # Calculate embeddings
        self.corpus_embeddings = self.model.encode(prefixed_passages, convert_to_tensor=True, show_progress_bar=True)

    def search(self, query: str, top_k: int = 3, banned_texts: List[str] = None) -> List[str]:
        if not self.passages:
            return []
            
        banned_texts = banned_texts or []
            
        # E5 requires "query: " prefix for questions
        q = f"query: {query}"
        query_embedding = self.model.encode(q, convert_to_tensor=True)
        
        # Compute cosine similarity between query and all stored passages
        cos_scores = util.cos_sim(query_embedding, self.corpus_embeddings)[0]
        
        # Instead of guessing a fixed search_k, we sort ALL passages by similarity.
        # This guarantees we will find exactly top_k unbanned texts unless the entire pool is depleted!
        sorted_indices = torch.argsort(cos_scores, descending=True)
        
        retrieved_passages = []
        for idx in sorted_indices:
            candidate = self.passages[idx]
            
            is_banned = False
            cand_set = set(candidate.lower().split())
            
            for b_text in banned_texts:
                # 1. Substring exact match
                if b_text in candidate or candidate in b_text:
                    is_banned = True
                    break
                    
                # 2. Word overlap (Jaccard-like intersection ratio) to catch sliding windows
                b_set = set(b_text.lower().split())
                if cand_set and b_set:
                    intersect = len(cand_set.intersection(b_set))
                    # If more than 30% of either text's unique vocabulary is shared, it's an overlapping chunk
                    overlap_ratio = max(intersect / len(cand_set), intersect / len(b_set))
                    if overlap_ratio > 0.3:
                        is_banned = True
                        break
                        
            if not is_banned:
                retrieved_passages.append(candidate)
            if len(retrieved_passages) == top_k:
                break
                
        return retrieved_passages
