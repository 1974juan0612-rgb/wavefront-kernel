import json
import sys
from typing import Optional

from litellm import completion
from litellm.exceptions import APIError


class LLMClient:
    def __init__(self, config):
        self.config = config
        self.model = config.llm_model

    def _call(self, messages, temperature=None, max_tokens=None, n=1, logprobs=False):
        try:
            resp = completion(
                model=self.model,
                messages=messages,
                temperature=temperature or self.config.temperature,
                max_tokens=max_tokens or self.config.max_tokens,
                n=n,
                logprobs=logprobs,
                api_key=self.config.api_key,
                api_base=self.config.api_base,
            )
            return resp
        except APIError as e:
            print(f"[LLM Error] {e}", file=sys.stderr)
            return None

    def generate(self, messages, temperature=None, max_tokens=None):
        resp = self._call(messages, temperature, max_tokens, n=1)
        if resp is None or not resp.choices:
            return ""
        return resp.choices[0].message.content.strip()

    def generate_n(self, messages, n, temperature=None, max_tokens=None):
        t = temperature if temperature is not None else min(self.config.temperature + 0.1, 1.0)
        resp = self._call(messages, temperature=t, max_tokens=max_tokens, n=n)
        if resp is None or not resp.choices:
            return []
        return [c.message.content.strip() for c in resp.choices]

    def generate_with_logprobs(self, messages, max_tokens=None):
        resp = self._call(messages, temperature=0.0, max_tokens=max_tokens, n=1, logprobs=True)
        if resp is None or not resp.choices:
            return "", None

        choice = resp.choices[0]
        text = choice.message.content.strip()

        logprob_data = None
        if hasattr(choice, "logprobs") and choice.logprobs:
            logprob_data = choice.logprobs

        return text, logprob_data

    def count_tokens(self, text: str) -> int:
        try:
            from litellm import token_counter
            return token_counter(model=self.model, text=text)
        except Exception:
            return len(text.split()) * 2
