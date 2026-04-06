import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple
from .base import BaseInferenceClient
import yaml

class HFClient(BaseInferenceClient):
    def __init__(self, model_name: str, config_path: str = "configs/inference_config.yaml"):
        super().__init__(model_name)
        with open(config_path, "r") as f:
            config = yaml.safe_load(f).get("hf", {})
            
        self.max_tokens = config.get("max_tokens", 512)
        self.temperature = config.get("temperature", 0.0)
        
        print(f"Loading HF model: {model_name} onto 2x GPUs via device_map='auto'...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16,  # 1080 Ti requires float16 (half)
            load_in_4bit=True,  # Enable 4-bit quantization for memory efficiency
            bnb_4bit_compute_dtype=torch.float16,
        )

    def generate(self, prompt: str) -> Tuple[str, float]:
        start_time = time.time()
        
        chat = [{"role": "user", "content": prompt}]
        try:
            # enable_thinking=False: Qwen3 thinking mode 비활성화 → <think> 블록 미출력
            inputs = self.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to(self.model.device)
        except TypeError:
            # enable_thinking 미지원 tokenizer (Qwen3 외 모델) 폴백
            try:
                inputs = self.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
            except Exception:
                inputs = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)
            
        gen_kwargs = {
            "max_new_tokens": self.max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if self.temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            
        outputs = self.model.generate(inputs, **gen_kwargs)
        
        input_length = inputs.shape[1]
        generated_tokens = outputs[0][input_length:]
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        end_time = time.time()
        return generated_text.strip(), end_time - start_time

    def generate_batch(self, prompts: List[str]) -> Tuple[List[str], List[float]]:
        start_time = time.time()
        
        # Prepare all inputs
        all_inputs = []
        for prompt in prompts:
            chat = [{"role": "user", "content": prompt}]
            try:
                inputs = self.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
            except TypeError:
                try:
                    inputs = self.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt")
                except Exception:
                    inputs = self.tokenizer(prompt, return_tensors="pt").input_ids
            all_inputs.append(inputs)
        
        # Pad to same length for batching
        max_len = max(inp.shape[1] for inp in all_inputs)
        padded_inputs = []
        attention_masks = []
        
        for inp in all_inputs:
            if inp.dim() == 1:
                inp = inp.unsqueeze(0)
            padding_needed = max_len - inp.shape[1]
            if padding_needed > 0:
                padded = torch.cat([inp, torch.full((1, padding_needed), self.tokenizer.pad_token_id, dtype=inp.dtype)], dim=1)
                mask = torch.cat([torch.ones_like(inp), torch.zeros(1, padding_needed, dtype=torch.long)], dim=1)
            else:
                padded = inp
                mask = torch.ones_like(inp)
            padded_inputs.append(padded)
            attention_masks.append(mask)
        
        # Stack into batch
        batch_inputs = torch.cat(padded_inputs, dim=0).to(self.model.device)
        batch_masks = torch.cat(attention_masks, dim=0).to(self.model.device)
        
        gen_kwargs = {
            "max_new_tokens": self.max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "attention_mask": batch_masks,
        }
        if self.temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            
        # Generate batch
        outputs = self.model.generate(batch_inputs, **gen_kwargs)
        
        # Decode each output
        texts = []
        for i, output in enumerate(outputs):
            input_length = batch_inputs[i].shape[0]
            # Find actual input length (before padding)
            actual_input_len = (batch_masks[i] == 1).sum().item()
            generated_tokens = output[actual_input_len:]
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            texts.append(generated_text.strip())
        
        end_time = time.time()
        total_time = end_time - start_time
        # Distribute total time across all prompts
        avg_time = total_time / len(prompts)
        latencies = [avg_time] * len(prompts)
        
        return texts, latencies
