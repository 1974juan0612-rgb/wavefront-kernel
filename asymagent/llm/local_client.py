import os
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalLLMClient:
    def __init__(self, config):
        self.config = config
        model_path = str(Path(config.llm_model).resolve())
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float32, device_map="cpu",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, messages, temperature=None, max_tokens=None):
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        temp = max(temperature if temperature is not None else self.config.temperature, 0.01)
        max_tok = max_tokens or self.config.max_tokens
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_tok,
                temperature=temp, do_sample=temp > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        full = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return full[len(self.tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)):].strip()

    def generate_n(self, messages, n, temperature=None, max_tokens=None):
        return [self.generate(messages, temperature, max_tokens) for _ in range(n)]

    def generate_with_logprobs(self, messages, max_tokens=None):
        return self.generate(messages, temperature=0.0, max_tokens=max_tokens), None

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))
