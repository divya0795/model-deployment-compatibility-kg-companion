"""Shared local-LLM plumbing (Mac Studio, mlx-lm). Greedy decoding, fixed prompts, pinned models.

Both models were released before the cut-off T = 2026-01-01. The gpt-oss repo's pinned commit
(2026-03-19) adds only chat_template.jinja to the 2025-08-29 upload; the weights are unchanged.
"""
import json, re

MODELS = {
    "gpt-oss-20b": dict(repo="mlx-community/gpt-oss-20b-MXFP4-Q8",
                        sha="773a7da77e569019bb0fd17a554b263738d669a3", system="Reasoning: low"),
    "qwen3-14b": dict(repo="mlx-community/Qwen3-14B-4bit",
                      sha="a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4", system=None, no_think=True),
}


class LLM:
    def __init__(self, name, max_tokens=1024):
        from huggingface_hub import snapshot_download
        from mlx_lm import load
        self.name, self.cfg, self.max_tokens = name, MODELS[name], max_tokens
        path = snapshot_download(self.cfg["repo"], revision=self.cfg["sha"])
        self.model, self.tok = load(path)

    def __call__(self, user):
        from mlx_lm import generate
        msgs = ([{"role": "system", "content": self.cfg["system"]}] if self.cfg.get("system") else []) + \
               [{"role": "user", "content": user}]
        kw = dict(enable_thinking=False) if self.cfg.get("no_think") else {}
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        n_in = len(self.tok.encode(prompt))
        out = generate(self.model, self.tok, prompt=prompt, max_tokens=self.max_tokens, verbose=False)
        return out, n_in, len(self.tok.encode(out))


def final_text(out):
    """gpt-oss prints an analysis channel before the final one; keep the final answer only."""
    m = re.split(r"<\|channel\|>final<\|message\|>", out)
    return m[-1] if len(m) > 1 else re.sub(r"<think>.*?</think>", "", out, flags=re.S)


def last_json(text):
    text = final_text(text)
    for m in reversed(list(re.finditer(r"\{", text))):
        depth = 0
        for j in range(m.start(), len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                try:
                    return json.loads(text[m.start():j + 1])
                except json.JSONDecodeError:
                    break
    return None
