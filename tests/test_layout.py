"""Run with: python tests/test_layout.py"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import layout as L


def box(x, y, w, h, **kw):
    return {"x": x, "y": y, "w": w, "h": h, "kind": "character", "caption": "c", **kw}


def test_prompt_and_mask_share_pixels():
    W, H = 1216, 832
    lay = L.parse({"boxes": [box(0.137, 0.21, 0.333, 0.6), box(0.5, 0, 0.5, 1)]})
    prompt, _, _ = L.build_prompt(lay, "scene", W, H)
    for i, item in enumerate(json.loads(prompt)["items"]):
        y0, x0, y1, x1 = item["bbox"]
        mask = L.box_coverage(lay.boxes[i], W, H, H, W)
        ys, xs = torch.nonzero(mask.amax(1)).flatten().tolist(), torch.nonzero(mask.amax(0)).flatten().tolist()
        assert (ys[0], xs[0], ys[-1] + 1, xs[-1] + 1) == (y0 + H // 2, x0 + W // 2, y1 + H // 2, x1 + W // 2)
        assert set(mask.unique().tolist()) == {0.0, 1.0}


def test_spans_cover_items():
    lay = L.parse({"boxes": [box(0, 0, .5, 1, caption='Zoë "quoted" 女孩\n x'), box(.5, 0, .5, 1)]})
    prompt, spans, scene = L.build_prompt(lay, "a café", 1024, 1024)
    raw, items = prompt.encode(), json.loads(prompt)["items"]
    assert [json.loads(raw[a:b]) for a, b in spans] == items
    assert json.loads(raw[scene[0]:scene[1]]) == {"canvas": "single", "caption": "a café"}


def test_front_box_wins_and_weights_never_stack():
    lora = [{"name": "a", "strength": 1}]
    lay = L.parse({"boxes": [box(0, 0, .75, 1, loras=lora), box(.5, 0, .5, 1, loras=lora)]})
    for soft in (0, 64):
        w, free = L.region_weights(lay, 1024, 1024, 64, 64, soft)
        assert torch.allclose(w.sum(0) + free, torch.ones(64, 64))
    w, _ = L.region_weights(lay, 1024, 1024, 64, 64)
    assert w[0, :, 32:].max() == 0 and w[1, :, 32:].min() == 1


def three(*pairs, **kw):
    lora = [{"name": "a", "strength": 1}]
    boxes = [box(0, 0, .5, 1, id="A", loras=lora), box(.25, 0, .5, 1, id="B", loras=lora), box(.25, 0, .25, 1, id="C", **{"loras": lora, **kw})]
    return L.parse({"boxes": boxes, "overlaps": [{"a": a, "b": b, "owner": o} for a, b, o in pairs]})


def test_chosen_owner_gets_the_overlap_and_blocks_the_other():
    two = lambda owner: L.parse({"boxes": [box(0, 0, .75, 1, id="A"), box(.5, 0, .5, 1, id="B")],
                                 "overlaps": [{"a": "A", "b": "B", "owner": owner}]})
    back, _ = L.region_weights(two("A"), 1024, 1024, 64, 64)
    assert back[0, :, 32:48].min() == 1 and back[1, :, 32:48].max() == 0 and back[1, :, 48:].min() == 1
    front, _ = L.region_weights(two("B"), 1024, 1024, 64, 64)
    assert front[0, :, 32:48].max() == 0 and front[1, :, 32:48].min() == 1
    gone, _ = L.region_weights(two("deleted"), 1024, 1024, 64, 64)  # falls back to the front box
    assert torch.equal(gone, front)


def test_three_boxes_always_share_out_everything():
    for pairs in ([], [("A", "C", "A")], [("A", "B", "A"), ("B", "C", "B"), ("A", "C", "C")]):
        for soft in (0, 64):
            w, free = L.region_weights(three(*pairs), 1024, 1024, 64, 64, soft)
            assert w.min() >= 0 and torch.allclose(w.sum(0) + free, torch.ones(64, 64), atol=1e-5), pairs


def test_plain_object_blocks_only_when_chosen():
    plain = dict(kind="object", loras=[])
    w, _ = L.region_weights(three(("A", "B", "A"), **plain), 1024, 1024, 64, 64)
    assert w[0, :, 16:32].min() == 1
    w, _ = L.region_weights(three(("A", "B", "A"), ("A", "C", "C"), ("B", "C", "C"), **plain), 1024, 1024, 64, 64)
    assert w[0, :, 16:32].max() == 0 and w[1, :, 16:32].max() == 0


def test_outlines_replace_boxes():
    lay = L.parse({"boxes": [box(0, 0, .75, 1, id="A"), box(.25, 0, .75, 1, id="B")], "overlaps": [{"a": "A", "b": "B", "owner": "B"}]})
    a, b = torch.zeros(64, 64), torch.zeros(64, 64)
    a[10:60, 5:40], b[10:60, 40:60] = 1, 1
    w, free = L.region_weights(lay, 1024, 1024, 64, 64, 0, {0: a, 1: b})
    assert torch.equal(w[0], a) and torch.equal(w[1], b) and torch.equal(free, 1 - a - b)
    # B was not found: it keeps its box, but not where A's body is
    w, _ = L.region_weights(lay, 1024, 1024, 64, 64, 0, {0: a})
    assert torch.equal(w[0], a) and w[1][a > 0].max() == 0 and w[1][0, 20] == 1


def test_box_numbers_count_disabled_boxes():
    lay = L.parse({"boxes": [box(0, 0, .5, 1, on=False), box(.5, 0, .5, 1, id="x")]})
    assert [(b.number, b.id) for b in lay.boxes] == [(2, "x")]


def test_plain_objects_do_not_cut_holes():
    lay = L.parse({"boxes": [box(0, 0, 1, 1, loras=[{"name": "a"}]), box(.4, .4, .2, .2, kind="object")]})
    assert L.region_weights(lay, 512, 512, 32, 32)[0][0].min() == 1


def test_krea_prompts():
    lay = L.parse({"boxes": [box(.6, 0, .4, 1, caption="Zoë"), box(0, .6, .25, .3, kind="object", caption="a dog"),
                             box(.3, 0, .4, .2, kind="text", caption="white", text='A "B"')]})
    prompt, spans, scene = L.build_prose(lay, " a café ")
    raw = prompt.encode()
    assert raw[slice(*scene)].decode() == "a café"
    assert [raw[a:b].decode() for a, b in spans] == ["On the right: Zoë", "At the bottom on the far left: a dog", 'At the top in the middle, the text "A "B"". white']
    prompt, spans, _ = L.build_tags(lay, "a café", 1000, 500)
    raw = prompt.encode()
    assert [raw[a:b].decode() for a, b in spans] == ["pe[600,0,1000,1000] Zoë", "o[0,600,250,900] a dog", 't[300,0,700,200]"A \\"B\\"" white']


def test_disabled_and_empty():
    lay = L.parse({"boxes": [box(0, 0, 1, 1, on=False), box(.5, .5, 0, .2)]})
    assert lay.boxes == [] and L.build_prompt(lay, " hi ", 512, 512)[0] == "hi"
    assert L.parse("").boxes == []


def test_token_ranges():
    assert L.token_ranges([3, 2, 4, 0, 1], 3, [(0, 2), (2, 7)]) == [(1, 2), (2, 5)]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
