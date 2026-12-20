"""Multi-prompt nodes: several pictures from one text, and a saver that keeps only each picture's own prompt.

Taken from ComfyUI-Asaghon-PromptList v1.3.0. The node ids differ, so both packs can be installed together.
"""

import copy
import datetime
import hashlib
import json
import os
import re

try:
    import numpy as np
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
except Exception:  # allows testing outside ComfyUI
    np = Image = PngInfo = None

try:
    import folder_paths  # ComfyUI
except Exception:  # allows testing outside ComfyUI
    folder_paths = None

SEPARATORS = ["--- line", "each line", "blank line"]


def _resolve_path(path):
    path = path.strip().strip('"').strip("'")
    if not path:
        return ""
    path = os.path.expanduser(path)
    if not os.path.isabs(path) and folder_paths is not None:
        path = os.path.join(folder_paths.get_input_directory(), path)
    return path


def split_prompts(text, separator):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if separator == "each line":
        parts = text.split("\n")
    elif separator == "blank line":
        parts = re.split(r"\n\s*\n", text)
    else:  # "--- line": a line containing only three or more dashes
        parts = re.split(r"^\s*-{3,}\s*$", text, flags=re.MULTILINE)
    return [p.strip() for p in parts if p.strip()]


class CanvasPromptList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts": ("STRING", {
                    "multiline": True,
                    "default": "first prompt\n---\nsecond prompt\n---\nthird prompt",
                    "tooltip": "Used when file_path is empty.",
                }),
                "file_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional .txt file. Relative paths are read from the ComfyUI input folder. Overrides the text box.",
                }),
                "separator": (SEPARATORS, {
                    "default": "--- line",
                    "tooltip": "'--- line' lets prompts span several paragraphs.",
                }),
            }
        }

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("prompt", "index", "total")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "run"
    CATEGORY = "Stagehand"

    @classmethod
    def IS_CHANGED(cls, prompts, file_path, separator):
        h = hashlib.sha256(f"{prompts}|{separator}".encode("utf-8"))
        path = _resolve_path(file_path)
        if path and os.path.isfile(path):
            with open(path, "rb") as f:
                h.update(f.read())
        else:
            h.update(path.encode("utf-8"))
        return h.hexdigest()

    def run(self, prompts, file_path, separator):
        path = _resolve_path(file_path)
        if path:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Prompt List: file not found: {path}")
            with open(path, "r", encoding="utf-8-sig") as f:
                source = f.read()
        else:
            source = prompts

        items = split_prompts(source, separator)
        if not items:
            raise ValueError("Prompt List: no prompts found.")

        total = len(items)
        print(f"[Prompt List] running all {total} prompts")
        return (items, list(range(total)), total)


SET_SLOTS = 4


def split_sets(text):
    """Sets are separated by a line of '===' (3+), prompts inside a set by '---'."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"^\s*={3,}\s*$", text, flags=re.MULTILINE)
    sets = []
    for b in blocks:
        if not b.strip():
            continue
        parts = [p.strip() for p in re.split(r"^\s*-{3,}\s*$", b, flags=re.MULTILINE)]
        while parts and not parts[-1]:
            parts.pop()
        if len(parts) > SET_SLOTS:
            raise ValueError(
                f"Prompt Set List: a set has {len(parts)} prompts, max is {SET_SLOTS}:\n{b.strip()[:200]}")
        sets.append(parts + [""] * (SET_SLOTS - len(parts)))
    return sets


class CanvasPromptSetList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_sets": ("STRING", {
                    "multiline": True,
                    "default": "main prompt 1\n---\ncharacter A 1\n---\ncharacter B 1\n---\ncharacter C 1\n"
                               "===\n"
                               "main prompt 2\n---\ncharacter A 2\n---\ncharacter B 2\n---\ncharacter C 2",
                    "tooltip": "'===' line between sets, '---' line between the prompts of a set. Used when file_path is empty.",
                }),
                "file_path": ("STRING", {
                    "default": "",
                    "tooltip": "Optional .txt file in the same format. Relative paths are read from the ComfyUI input folder.",
                }),
            }
        }

    RETURN_TYPES = ("STRING",) * SET_SLOTS + ("INT", "INT")
    RETURN_NAMES = tuple(f"prompt_{i + 1}" for i in range(SET_SLOTS)) + ("index", "total")
    OUTPUT_IS_LIST = (True,) * SET_SLOTS + (True, False)
    FUNCTION = "run"
    CATEGORY = "Stagehand"

    @classmethod
    def IS_CHANGED(cls, prompt_sets, file_path):
        return CanvasPromptList.IS_CHANGED(prompt_sets, file_path, "sets")

    def run(self, prompt_sets, file_path):
        path = _resolve_path(file_path)
        if path:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Prompt Set List: file not found: {path}")
            with open(path, "r", encoding="utf-8-sig") as f:
                source = f.read()
        else:
            source = prompt_sets

        sets = split_sets(source)
        if not sets:
            raise ValueError("Prompt Set List: no prompt sets found.")
        total = len(sets)

        chosen, idx = sets, list(range(total))
        print(f"[Prompt Set List] running all {total} sets")

        columns = [[s[k] for s in chosen] for k in range(SET_SLOTS)]
        return tuple(columns) + (idx, total)


# --------------------------------------------------------------------------
# Save Image: keep only this image's own prompt in the embedded metadata
# --------------------------------------------------------------------------

PROMPT_CLASSES = ("CanvasPromptList", "CanvasPromptSetList")


def _unwrap(x):
    """With INPUT_IS_LIST every input arrives as a list; hidden ones have one item."""
    if isinstance(x, list) and len(x) == 1:
        return x[0]
    return x


def _source_text(inputs, text_key):
    path = _resolve_path(inputs.get("file_path", "") or "") if isinstance(inputs.get("file_path", ""), str) else ""
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8-sig") as f:
            return f.read()
    return inputs.get(text_key)


def own_prompt_text(class_type, inputs, i):
    """Return the text of just item/set `i` for a prompt list node, or None."""
    if class_type == "CanvasPromptSetList":
        src = _source_text(inputs, "prompt_sets")
        if not isinstance(src, str):
            return None
        sets = split_sets(src)
        if not sets:
            return None
        parts = list(sets[i % len(sets)])
        while parts and not parts[-1]:
            parts.pop()
        return "\n---\n".join(parts)
    if class_type == "CanvasPromptList":
        src = _source_text(inputs, "prompts")
        sep = inputs.get("separator", SEPARATORS[0])
        if not isinstance(src, str) or not isinstance(sep, str):
            return None
        items = split_prompts(src, sep)
        if not items:
            return None
        return items[i % len(items)]
    return None


def _find_workflow_node(workflow, nid):
    """Find a node in a saved workflow. Ids inside subgraphs look like '70:93'
    (node 93 inside the subgraph used by node 70); nesting works the same way."""
    if not isinstance(workflow, dict):
        return None
    parts = str(nid).split(":")
    nodes = workflow.get("nodes", [])
    for depth, part in enumerate(parts):
        node = next((n for n in nodes if str(n.get("id")) == part), None)
        if node is None:
            return None
        if depth == len(parts) - 1:
            return node
        subgraphs = (workflow.get("definitions") or {}).get("subgraphs") or []
        sg = next((g for g in subgraphs if g.get("id") == node.get("type")), None)
        if sg is None:
            return None
        nodes = sg.get("nodes", [])
    return None


def _all_prompt_nodes(workflow):
    """Every prompt list node in a workflow, including those inside subgraph definitions."""
    found = []
    if not isinstance(workflow, dict):
        return found
    for n in workflow.get("nodes", []):
        if n.get("type") in PROMPT_CLASSES:
            found.append(str(n["id"]))
    for sg in (workflow.get("definitions") or {}).get("subgraphs") or []:
        for n in sg.get("nodes", []):
            if n.get("type") in PROMPT_CLASSES:
                found.append(str(n["id"]))
    return found


def _workflow_chain(workflow, nid):
    """[(node, its_subgraph_definition_or_None), ...] from the outermost node down to the
    target for an id like '70:93' (a plain id gives a single entry)."""
    chain = []
    if not isinstance(workflow, dict):
        return chain
    nodes = workflow.get("nodes", [])
    parts = str(nid).split(":")
    for depth, part in enumerate(parts):
        node = next((n for n in nodes if str(n.get("id")) == part), None)
        if node is None:
            return []
        sg = None
        if depth < len(parts) - 1:
            subgraphs = (workflow.get("definitions") or {}).get("subgraphs") or []
            sg = next((g for g in subgraphs if g.get("id") == node.get("type")), None)
            if sg is None:
                return []
            nodes = sg.get("nodes", [])
        chain.append((node, sg))
    return chain


def _set_widget_values(node, new_vals):
    """Write {widget_name: value} into a node's widgets_values (list) and widgets_values_named."""
    named = node.get("widgets_values_named")
    wv = node.get("widgets_values")
    for key, val in new_vals.items():
        if isinstance(named, dict) and key in named:
            pos = list(named.keys()).index(key)
            named[key] = val
            if isinstance(wv, list) and pos < len(wv):
                wv[pos] = val


def _propagate_to_subgraph_nodes(chain, values):
    """A subgraph can expose the inner node's widgets (e.g. 'Main Prompt', 'mode') as widgets of
    the subgraph node itself, and those outer values win when a workflow is loaded.
    Walk up the chain and overwrite every exposed copy."""
    for k in range(len(chain) - 2, -1, -1):
        outer, sgdef = chain[k]
        inner = chain[k + 1][0]
        sg_inputs = sgdef.get("inputs") or []
        links = {l.get("id"): l for l in (sgdef.get("links") or [])}
        new_vals = {}
        for inp in inner.get("inputs") or []:
            nm = inp.get("name")
            if inp.get("link") is None or nm not in values:
                continue
            lk = links.get(inp["link"])
            if lk and lk.get("origin_id") == -10 and lk.get("origin_slot", -1) < len(sg_inputs):
                new_vals[sg_inputs[lk["origin_slot"]]["name"]] = values[nm]
        if not new_vals:
            break
        _set_widget_values(outer, new_vals)
        values = new_vals


def rewrite_metadata(prompt, workflow, unique_id, i):
    """Return (prompt, workflow) copies where the prompt list node holds only item `i`."""
    prompt = copy.deepcopy(prompt) if prompt is not None else None
    workflow = copy.deepcopy(workflow) if workflow is not None else None

    targets = []
    if prompt and unique_id is not None:
        link = (prompt.get(str(unique_id)) or {}).get("inputs", {}).get("index")
        if isinstance(link, list) and link and str(link[0]) in prompt \
                and prompt[str(link[0])].get("class_type") in PROMPT_CLASSES:
            targets = [str(link[0])]
    if not targets and prompt:
        targets = [k for k, v in prompt.items() if v.get("class_type") in PROMPT_CLASSES]
    if not targets and workflow:
        targets = _all_prompt_nodes(workflow)

    for nid in targets:
        class_type = None
        inputs = None
        if prompt and nid in prompt:
            class_type = prompt[nid].get("class_type")
            inputs = prompt[nid].get("inputs", {})
        text = None
        if inputs is not None:
            text = own_prompt_text(class_type, inputs, i)
            if text is not None:
                text_key = "prompt_sets" if class_type == "CanvasPromptSetList" else "prompts"
                inputs[text_key] = text
                inputs["file_path"] = ""
        if workflow and text is not None:
            n = _find_workflow_node(workflow, nid)
            if n is None and ":" in nid:   # prompt id of a subgraph node whose definition lacks it
                n = _find_workflow_node(workflow, nid.split(":")[-1])
            wv = n.get("widgets_values") if n else None
            if isinstance(wv, list):
                named = n.get("widgets_values_named")
                if n.get("type") == "CanvasPromptSetList":
                    n["widgets_values"] = [text, ""]
                    new_named = {"prompt_sets": text, "file_path": ""}
                elif n.get("type") == "CanvasPromptList":
                    sep = wv[2] if len(wv) > 2 else SEPARATORS[0]
                    n["widgets_values"] = [text, "", sep]
                    new_named = {"prompts": text, "file_path": "", "separator": sep}
                else:
                    new_named = None
                # Newer ComfyUI frontends keep a named copy of the widget values and prefer
                # it over the positional list when loading, so trim it too.
                if isinstance(named, dict) and new_named:
                    for k_, v_ in new_named.items():
                        if k_ in named:
                            named[k_] = v_
                if new_named:
                    # also trim the copies exposed on the outside of a subgraph node
                    _propagate_to_subgraph_nodes(_workflow_chain(workflow, nid), dict(new_named))
    return prompt, workflow


def _format_date(fmt, now):
    """Same tokens as the ComfyUI frontend: yyyy yy MM M dd d hh h mm m ss s."""
    parts = {"d": now.day, "M": now.month, "h": now.hour, "m": now.minute, "s": now.second}

    def rep(m):
        t = m.group(0)
        if t == "yy":
            return str(now.year)[2:]
        if t == "yyyy":
            return str(now.year)
        if t[0] in parts:
            return str(parts[t[0]]).zfill(len(t))
        return t

    return re.sub(r"dd?|MM?|hh?|mm?|ss?|yyy?y?", rep, fmt)


def _widget_value(workflow, node_name, widget_name):
    """Look up %NodeName.widget% in the saved workflow (best effort)."""
    if not isinstance(workflow, dict):
        return None
    nodes = workflow.get("nodes", [])
    match = [n for n in nodes if (n.get("properties") or {}).get("Node name for S&R") == node_name]
    if not match:
        match = [n for n in nodes if n.get("title") == node_name]
    if not match:
        return None
    named = match[0].get("widgets_values_named")
    if isinstance(named, dict) and widget_name in named:
        return str(named[widget_name])
    return None


def expand_prefix(prefix, workflow=None, now=None):
    """The ComfyUI frontend only expands %date:...% for its own Save nodes, so do it here.
    Also removes characters Windows cannot use in file names (a ':' would otherwise make
    Windows write the image into a hidden alternate data stream)."""
    now = now or datetime.datetime.now()

    def rep(m):
        text = m.group(1)
        if text.startswith("date:"):
            return _format_date(text[5:], now)
        if "." in text:
            node_name, widget_name = text.split(".", 1)
            val = _widget_value(workflow, node_name, widget_name)
            if val is not None:
                return re.sub(r'[/?<>\\:*|"\x00-\x1f\x7f]', "_", val)
        return m.group(0)

    prefix = re.sub(r"%([^%]+)%", rep, prefix)
    return re.sub(r'[<>:"|?*\x00-\x1f]', "_", prefix)


class CanvasSaveImage:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to save."}),
                "index": ("INT", {
                    "forceInput": True,
                    "tooltip": "Connect the `index` output of the Prompt List / Prompt Set List node.",
                }),
                "filename_prefix": ("STRING", {
                    "default": "ComfyUI",
                    "tooltip": "Same as Save Image; may contain %date:yyyy-MM-dd% etc.",
                }),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "Stagehand"
    DESCRIPTION = "Saves images like Save Image, but each PNG embeds only its own prompt (set) instead of the whole prompt list."

    def save(self, images, index, filename_prefix, prompt=None, extra_pnginfo=None, unique_id=None):
        prefix = _unwrap(filename_prefix)
        if isinstance(prefix, list):
            prefix = prefix[0]
        prefix = str(prefix) + self.prefix_append
        prompt = _unwrap(prompt)
        extra = _unwrap(extra_pnginfo)
        uid = _unwrap(unique_id)
        indices = list(index) if isinstance(index, (list, tuple)) else [index]

        try:
            from comfy.cli_args import args
            write_meta = not args.disable_metadata
        except Exception:
            write_meta = True

        workflow_for_prefix = extra.get("workflow") if isinstance(extra, dict) else None
        prefix = expand_prefix(prefix, workflow_for_prefix)

        first = images[0]
        full_output_folder, filename, counter, subfolder, prefix = folder_paths.get_save_image_path(
            prefix, self.output_dir, first.shape[2], first.shape[1])

        results = []
        for j, batch in enumerate(images):
            idx = indices[j] if len(indices) == len(images) else indices[0]
            metadata = None
            if write_meta:
                workflow = extra.get("workflow") if isinstance(extra, dict) else None
                try:
                    own_prompt, own_workflow = rewrite_metadata(prompt, workflow, uid, int(idx))
                except Exception as e:  # never lose an image over metadata
                    print(f"[Canvas Save Image] could not trim metadata ({e}); saving full metadata")
                    own_prompt, own_workflow = prompt, workflow
                metadata = PngInfo()
                if own_prompt is not None:
                    metadata.add_text("prompt", json.dumps(own_prompt))
                if isinstance(extra, dict):
                    for key in extra:
                        value = own_workflow if key == "workflow" else extra[key]
                        metadata.add_text(key, json.dumps(value))

            for batch_number, image in enumerate(batch):
                arr = 255.0 * image.cpu().numpy()
                img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
                name = filename.replace("%batch_num%", str(batch_number))
                file = f"{name}_{counter:05}_.png"
                path = os.path.join(full_output_folder, file)
                img.save(path, pnginfo=metadata, compress_level=self.compress_level)
                if not os.path.isfile(path):
                    raise RuntimeError(f"Canvas Save Image: file was not written: {path}")
                print(f"[Canvas Save Image] saved {os.path.abspath(path)} ({os.path.getsize(path)} bytes, own prompt set #{int(idx) + 1})")
                results.append({"filename": file, "subfolder": subfolder, "type": self.type})
                counter += 1

        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {
    "CanvasPromptList": CanvasPromptList,
    "CanvasPromptSetList": CanvasPromptSetList,
    "CanvasSaveImage": CanvasSaveImage,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CanvasPromptList": "Canvas Prompt List",
    "CanvasPromptSetList": "Canvas Prompt Sets",
    "CanvasSaveImage": "Canvas Save Image (own prompt only)",
}
