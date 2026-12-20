"""Run from the ComfyUI folder: python custom_nodes/ComfyUI-Stagehand/tests/test_encoders.py"""
import importlib
import os
import sys
import types

sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, os.getcwd())

import torch

import comfy.options
comfy.options.enable_args_parsing()
from comfy import sd1_clip
from comfy.text_encoders import krea2, moss_image, qwen35

package = types.ModuleType("moss_canvas_pkg")
package.__path__ = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["moss_canvas_pkg"] = package
N = importlib.import_module("moss_canvas_pkg.nodes")

PROMPT = '{"scene": "Caf\u00e9 at dusk", "a": "a woman in red", "b": "a man in blue"}'
WANTED = ["a woman in red", "a man in blue"]
SCENE = "Caf\u00e9 at dusk"


class OpenMOSSTokenizer(sd1_clip.SD1Tokenizer):
    """Behaves like the one of OpenMOSS's own nodes: the opening is fixed and there is no llama_template."""

    def __init__(self):
        super().__init__(name="qwen35_9b", tokenizer=lambda *a, **k: qwen35.Qwen35Tokenizer(*a, **k, embedding_size=4096, embedding_key="qwen35_9b"))

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        text = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n".format(text)
        return super().tokenize_with_weights(text, return_word_ids=return_word_ids, disable_weights=True, **kwargs)


class Clip:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def tokenize(self, text):
        self.tokens = self.tokenizer.tokenize_with_weights(text)
        return self.tokens

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, len(next(iter(tokens.values()))[0]), 4), {}]]


def span(text):
    start = len(PROMPT[:PROMPT.index(text)].encode("utf-8"))
    return start, start + len(text.encode("utf-8"))


def read(tokenizer):
    """The text that the ranges point at."""
    clip = Clip(tokenizer)
    boxes, scene = N._encode(clip, PROMPT, [span(t) for t in WANTED], span(SCENE))[0][1][N.KEY]
    ids = [t[0] for t in next(iter(clip.tokens.values()))[0]]
    inner = getattr(tokenizer, tokenizer.clip).tokenizer
    return [inner.decode(ids[a:b]) for a, b in (*boxes, scene)]


for name, tokenizer in (("ComfyUI MOSS-Image", moss_image.MOSSImageTokenizer()), ("OpenMOSS MOSS-Image", OpenMOSSTokenizer()), ("Krea 2", krea2.Krea2Tokenizer())):
    found = read(tokenizer)
    assert all(w in f and len(f) <= len(w) + 4 for w, f in zip(WANTED + [SCENE], found)), (name, found)
    print("ok,", name, found)

try:
    read(sd1_clip.SD1Tokenizer())
except ValueError as e:
    print("ok, wrong encoder:", e)
else:
    raise AssertionError("a wrong encoder must be refused")
