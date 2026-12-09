import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path


class ModelError(RuntimeError):
    pass


def parse_response(reply):
    """Read one JSON object or one object wrapped in a Markdown fence."""
    text = reply.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)

    def reject_constant(value):
        raise ValueError(f"invalid JSON number: {value}")

    try:
        parsed = json.loads(text, parse_constant=reject_constant)
    except ValueError as exc:
        raise ModelError(f"invalid JSON reply: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelError("the reply must be a JSON object")
    return parsed


class APIModel:
    def __init__(self, model, base_url, max_tokens, timeout=300):
        self.model = model
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.max_tokens = max_tokens
        self.timeout = timeout

    def __call__(self, messages):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("SCIAUDIT_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(body).encode("utf-8"), headers=headers
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                choice = json.load(response)["choices"][0]
            reply = choice["message"]["content"]
            if not isinstance(reply, str) or not reply:
                raise ModelError(f"empty model reply, finish reason: {choice.get('finish_reason')}")
            return reply
        except urllib.error.HTTPError as exc:
            raise ModelError(f"model endpoint returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            raise ModelError(f"invalid model response: {exc}") from exc


class LocalModel:
    def __init__(self, model_path, max_tokens):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = Path(model_path).expanduser().resolve(strict=True)
        self.torch = torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
        self.model.eval()
        self.max_tokens = max_tokens

    def __call__(self, messages):
        prefix = '{"verdict":"'
        text = self.tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": prefix}],
            tokenize=False,
            continue_final_message=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        prompt_length = inputs["input_ids"].shape[-1]
        limit = self.model.config.max_position_embeddings
        if prompt_length + self.max_tokens > limit:
            raise ModelError(f"context exceeds the model limit ({limit} tokens)")
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return prefix + self.tokenizer.decode(
            generated[0, prompt_length:], skip_special_tokens=True
        )
