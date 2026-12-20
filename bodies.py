"""Finds the people in a half-finished image, so LoRAs can follow bodies instead of boxes.

The model's own guess of the finished image is turned into a small preview the way ComfyUI draws its live
previews. That needs no VAE and is sharp enough for a person detector after a step or two. It runs on the CPU,
so it takes no video memory from the model.
"""
import os

import torch
import torch.nn.functional as F

import folder_paths

_detector = None


def find_detector():
    """A YOLO model that outlines people, from models/ultralytics; None when there is none."""
    for kind in ("segm", "bbox"):
        folder = os.path.join(folder_paths.models_dir, "ultralytics", kind)
        if os.path.isdir(folder):
            names = [n for n in sorted(os.listdir(folder)) if n.lower().startswith("person") and "seg" in n.lower() and n.lower().endswith(".pt")]
            if names:
                # x, l, m, s, n: the bigger the better
                return os.path.join(folder, min(names, key=lambda n: next((i for i, size in enumerate("xlmsn") if size + "-seg" in n.lower()), 9)))
    return None


def _detect(image):
    global _detector
    # ComfyUI samples in inference mode. Weights loaded there cannot be used outside of it, and ultralytics switches
    # modes depending on where it was first imported, so loading and running both happen in normal mode.
    with torch.inference_mode(False), torch.no_grad():
        if _detector is None:
            from ultralytics import YOLO
            _detector = YOLO(find_detector())
        return _detector.predict(image, conf=0.25, classes=[0], retina_masks=True, verbose=False, device="cpu")[0]


def preview(latent, latent_format):
    """Latent [batch, channels, rows, cols] to uint8 images [batch, height, width, rgb]."""
    latent = latent_format.process_out(latent).float().cpu()
    if latent.ndim == 5:  # video formats have a time axis, a picture is one frame
        latent = latent[:, :, 0]
    if latent_format.latent_rgb_factors_reshape is not None:
        latent = latent_format.latent_rgb_factors_reshape(latent)
    factors = torch.tensor(latent_format.latent_rgb_factors)
    image = torch.einsum("bchw,cr->brhw", latent, factors) + torch.tensor(latent_format.latent_rgb_factors_bias)[None, :, None, None]
    scale = max(1, round(1024 / max(image.shape[-2:])))
    image = F.interpolate((image + 1) / 2, scale_factor=scale, mode="bicubic").clamp(0, 1)
    return (image * 255).byte().movedim(1, -1)


def match(found, boxes):
    """Pairs of (person, box) with the best total overlap; both are lists of (x0, y0, x1, y1) as fractions."""
    from scipy.optimize import linear_sum_assignment
    if not found or not boxes:
        return []
    a, b = torch.tensor(found)[:, None], torch.tensor(boxes)[None]
    size = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0)
    both = size.prod(-1)
    iou = both / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - both)
    people, places = linear_sum_assignment(-iou.numpy())
    return [(int(p), int(q)) for p, q in zip(people, places) if iou[p, q] > 0.2]


def grow(covers):
    """Widen outlines by one token for hair and loose cloth, but never onto another person."""
    out = {}
    for i, cover in covers.items():
        others = sum((c for j, c in covers.items() if j != i), torch.zeros_like(cover)).clamp(max=1)
        out[i] = torch.maximum(cover, F.max_pool2d(cover[None, None], 3, 1, 1)[0, 0] * (1 - others))
    return out


def scan(latent, latent_format, layout, grid):
    """For every image of the batch: ({box: coverage [rows, cols]}, {box: outline points as fractions})."""
    wanted = [i for i, box in enumerate(layout.boxes) if box.kind == "character"]
    results = []
    for image in preview(latent, latent_format):
        found = _detect(image.numpy()[:, :, ::-1].copy())
        covers, lines = {}, {}
        if found.masks is not None:
            people = [tuple(float(v) for v in row) for row in found.boxes.xyxyn]
            for person, place in match(people, [layout.boxes[i].rect for i in wanted]):
                mask = found.masks.data[person].float().cpu()
                covers[wanted[place]] = F.adaptive_avg_pool2d(mask[None, None], grid)[0, 0]
                points = found.masks.xyn[person]
                lines[wanted[place]] = points[::max(1, len(points) // 120)].round(4).tolist()
        results.append((grow(covers), lines))
    return results
