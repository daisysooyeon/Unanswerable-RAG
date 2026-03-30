import time
import os
import yaml
from typing import List, Tuple
from .base import BaseInferenceClient

class VLLMClient(BaseInferenceClient):
    def __init__(self, model_name: str, config_path: str = "configs/inference_config.yaml"):
        super().__init__(model_name)
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise ImportError("Please install vllm: pip install vllm")
            
        config = {}
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = yaml.safe_load(f).get("vllm", {})

        tp_size = config.get("tensor_parallel_size", 1)
        gpu_util = config.get("gpu_memory_utilization", 0.9)
        max_tokens = config.get("max_tokens", 256)
        temperature = config.get("temperature", 0.0)
        seed = config.get("seed", 42)
        max_model_len = config.get("max_model_len", 4096)
        dtype = config.get("dtype", "auto")

        print(f"Loading vLLM model: {model_name} with TP={tp_size}, max_model_len={max_model_len}, dtype={dtype}")
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=tp_size, 
            gpu_memory_utilization=gpu_util, 
            trust_remote_code=True,
            max_model_len=max_model_len,
            dtype=dtype
        )
        # Apply sampling params from config
        self.sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed)

    def generate(self, prompt: str) -> Tuple[str, float]:
        start_time = time.time()
        outputs = self.llm.generate([prompt], self.sampling_params, use_tqdm=False)
        end_time = time.time()
        
        generated_text = outputs[0].outputs[0].text
        return generated_text, end_time - start_time

    def generate_batch(self, prompts: List[str]) -> Tuple[List[str], List[float]]:
        # For batch processing in vLLM, it executes the entire list as a single batch.
        # Measuring accurate per-request latency is tricky in batched offline mode.
        # A simple approximation is tracking the total time and averaging, or checking completion metrics.
        # Usually, throughput is the main metric for batch, but execution time is requested.
        # We will track overall time and distribute it, or generate synchronously if strict per-request latency is needed.
        # For evaluation, we will just use the offline batched generation which is super fast.
        start_time = time.time()
        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=True)
        end_time = time.time()
        
        # Approximate avg latency (though it's batched)
        avg_latency = (end_time - start_time) / len(prompts)
        
        generated_texts = [output.outputs[0].text for output in outputs]
        # Return same average latency for all items in batch for simplicity.
        return generated_texts, [avg_latency] * len(prompts)
