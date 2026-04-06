import random
from typing import List
from .schema import QASample

class ContextModifier:
    def __init__(self, samples: List[QASample], removal_ratio: float = 1.0, seed: int = None):
        """
        removal_ratio: The explicit ratio of the selected questions that will have their supporting facts removed.
        If we select 1000 questions, and removal_ratio=1.0, all 1000 will be crippled.
        Usually we might want 0.5 to keep a control group. Here we assume the user already subsampled
        the target questions and wants to cripple all of them or a portion.
        seed: Random seed for reproducibility. If provided, sets the random seed.
        """
        if seed is not None:
            random.seed(seed)
        self.samples = samples
        self.removal_ratio = removal_ratio
        
    def modify(self) -> List[QASample]:
        """
        Iterates over the samples, and for a chosen subset, removes the 'is_supporting=True' passages 
        from their context.
        """
        num_to_modify = int(len(self.samples) * self.removal_ratio)
        indices_to_modify = set(random.sample(range(len(self.samples)), num_to_modify))
        
        modified_samples = []
        for i, sample in enumerate(self.samples):
            new_sample = sample.model_copy(deep=True)
            
            if i in indices_to_modify:
                new_sample.context_removed = True
                
                supporting_passages = [p for p in new_sample.context if p.is_supporting]
                distractor_passages = [p for p in new_sample.context if not p.is_supporting]
                
                # Remove ALL supporting passages (both single-hop and multi-hop QA)
                for p in supporting_passages:
                    new_sample.banned_passages.append(p.text.strip())
                new_sample.context = distractor_passages
                
            modified_samples.append(new_sample)
            
        return modified_samples
