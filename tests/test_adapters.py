"""Checks that a LoRA applied at run time equals the same LoRA merged into the weights by ComfyUI.

Run from the ComfyUI folder: python custom_nodes/ComfyUI-Stagehand/tests/test_adapters.py a.safetensors b.safetensors
"""
import os
import sys

files = sys.argv[1:]
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, os.getcwd())

import torch

import comfy.options
comfy.options.enable_args_parsing()
import comfy.lora
import comfy.lora_convert
import comfy.utils

SIZES = {"q": (3072, 3072), "k": (3072, 3072), "v": (3072, 3072), "qkv": (9216, 3072), "o": (3072, 3072),
         "ffn_up_gate": (16384, 3072), "ffn_down": (3072, 8192)}

for path in files:
    key_map = {}
    for layer in (0, 20):
        for part, shape in SIZES.items():
            key = "layers.{}.proj.{}".format(layer, part)
            for name in (key, "diffusion_model." + key, "lora_unet_" + key.replace(".", "_")):
                key_map[name] = (key, shape)
    loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(path)), key_map, log_missing=False)
    assert loaded, "no Moss layers in " + path
    worst = 0
    for (key, shape), adapter in loaded.items():
        adapter.weights = [w.float() if isinstance(w, torch.Tensor) else w for w in adapter.weights]
        merged = adapter.calculate_weight(torch.zeros(shape), key, 1.0, 1.0, None, lambda a: a)
        x = torch.randn(1, 5, shape[1])
        adapter.multiplier, adapter.is_conv, adapter.conv_dim, adapter.kw_dict = 1.0, False, 0, {}
        want = x @ merged.T
        worst = max(worst, ((adapter.h(x, None) - want).norm() / want.norm()).item())
    print("{}: {} x{}, worst relative error {:.1e}".format(os.path.basename(path), type(adapter).__name__, len(loaded), worst))
    assert worst < 1e-4
