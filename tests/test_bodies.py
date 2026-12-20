"""Run from the ComfyUI folder: python custom_nodes/ComfyUI-Stagehand/tests/test_bodies.py"""
import importlib
import os
import sys
import types

sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, os.getcwd())

import torch

import comfy.options
comfy.options.enable_args_parsing()

package = types.ModuleType("moss_canvas_pkg")
package.__path__ = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["moss_canvas_pkg"] = package
B = importlib.import_module("moss_canvas_pkg.bodies")
R = importlib.import_module("moss_canvas_pkg.regions")


def test_balance():
    inside = torch.rand(2, 3, 32, 32)
    assert torch.equal(B.balance(inside), inside), "a normal picture stays as it is"
    out = B.balance(inside * 3 - 1)
    assert out[:, :, :8].clamp(0, 1).unique().numel() > 100 and (out < 0).float().mean() < 0.02
    print("ok, balance")


def test_clean():
    mask = torch.zeros(100, 100)
    mask[10:90, 20:60] = 1
    mask[40:43, 30:33] = 0  # pinhole
    mask[50:70, 35:50] = 0  # the gap between an arm and the body
    mask[5:7, 90:92] = 1  # speck
    mask[70:80, 70:85] = 1  # a hand behind someone
    out = B.clean(mask)
    assert out[41, 31] == 1 and out[60, 40] == 0 and out[6, 91] == 0 and out[75, 75] == 1
    assert B.clean(torch.zeros(8, 8)).sum() == 0
    print("ok, clean")


def test_trace():
    mask = torch.zeros(64, 64)
    mask[16:48, 8:24] = 1
    points = torch.tensor(B.trace(mask))
    assert points.amin(0).tolist() == [0.125, 0.25] and points.amax(0).tolist() == [0.375, 0.75]
    assert B.trace(torch.zeros(8, 8)) == []
    print("ok, trace")


def test_draft():
    guider = types.SimpleNamespace(inner_model=types.SimpleNamespace(model_sampling=types.SimpleNamespace(sigma_max=1.0)))
    layout = types.SimpleNamespace(boxes=[])
    seen = []

    def run(draft, sigmas, scan_step=2):
        regions = R.Regions(layout, 64, 64, [], 1.0, 0, scan_step, draft=draft)
        regions.outlines = ["last image"]
        seen.clear()

        def executor(g, s, *args):
            seen.append((len(s) - 1, regions.outlines))
            regions.outlines, regions.scanned = ["found"], {2}
            return len(s)
        return regions.sample(executor, guider, sigmas, "x")

    full = torch.linspace(1, 0, 9)
    assert run(True, full) == 9 and seen == [(2, None), (8, ["found"])]
    assert run(False, full) == 9 and seen == [(8, None)]
    assert run(True, full[4:]) == 5 and seen == [(4, None)], "no draft for the second half of a split render"
    assert run(True, full, 8) == 9 and seen == [(8, None)]
    print("ok, draft")


test_balance()
test_clean()
test_trace()
test_draft()
