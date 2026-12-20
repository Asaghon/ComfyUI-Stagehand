"""Lists the LoRAs for the picker, with the model each one was made for, and a workflow's last renders for the canvas."""
import asyncio
import json
import logging
import os
import re
import struct

from aiohttp import web

import folder_paths
from server import PromptServer

from . import results

_KINDS = {
    "moss": re.compile(r"(^|\.|_)layers[._]\d+[._]proj[._](q|k|v|qkv|o|ffn_up_gate|ffn_down)[._]"),
    "krea2": re.compile(r"blocks[._]\d+[._]attn[._](wq|wo|gate|to_gate)[._]"),
}
_seen = {}


def _kind(path):
    """Looks only at the file's header, and once per file version."""
    stamp = os.path.getmtime(path)
    if _seen.get(path, (None,))[0] != stamp:
        found = None
        try:
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                if size < 64 * 1024 * 1024:
                    keys = list(json.loads(f.read(size)))
                    found = next((kind for kind, pattern in _KINDS.items() if any(pattern.search(k) for k in keys)), None)
        except (OSError, ValueError, struct.error) as e:
            logging.warning("Canvas: could not read %s: %s", path, e)
        _seen[path] = (stamp, found)
    return _seen[path][1]


def _list():
    out = []
    for name in folder_paths.get_filename_list("loras"):
        path = folder_paths.get_full_path("loras", name)
        if path is not None:
            out.append({"name": name, "kind": _kind(path) if path.endswith(".safetensors") else None})
    return out


@PromptServer.instance.routes.get("/moss_canvas/loras")
async def loras(request):
    return web.json_response(await asyncio.get_running_loop().run_in_executor(None, _list))


@PromptServer.instance.routes.get("/moss_canvas/results")
async def last_results(request):
    return web.json_response(results.of(request.query.get("workflow")))
