"""Remembers which outlines belong to which render, so the canvas can show them again after its workflow was closed."""
from server import PromptServer

_outlines = {}  # {prompt id: {node id: {box id: points}}}


def _workflow(item):
    info = (item[3].get("extra_pnginfo") or {}) if len(item) > 3 else {}
    return (info.get("workflow") or {}).get("id")


def _running():
    items = PromptServer.instance.prompt_queue.get_current_queue_volatile()[0]
    return items[0] if items else None


def remember(node, outlines):
    """Called when a canvas runs, with nothing, and again with what each scan found. Returns the workflow's id."""
    item = _running()
    if item is None:
        return None
    _outlines.setdefault(item[1], {})[str(node)] = outlines
    while len(_outlines) > 200:
        _outlines.pop(next(iter(_outlines)))
    return _workflow(item)


def send(node, outlines):
    PromptServer.instance.send_sync("moss_canvas_outlines", {"node": node, "outlines": outlines, "workflow": remember(node, outlines)})


def of(workflow, limit=20):
    """The renders of a workflow, newest first: their last image per node, and the outlines of each canvas that ran."""
    queue = PromptServer.instance.prompt_queue
    with queue.mutex:
        renders = [(entry["prompt"], entry.get("outputs") or {}) for entry in queue.history.values()]
        renders += [(item, {}) for item in queue.currently_running.values()]
    found = []
    for item, outputs in reversed(renders):
        if _workflow(item) != workflow:
            continue
        images = {node: out["images"][-1] for node, out in outputs.items() if out.get("images")}
        found.append({"prompt": item[1], "images": images, "outlines": _outlines.get(item[1], {})})
        if len(found) == limit:
            break
    return found
