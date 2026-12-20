from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from . import prompts
from . import routes  # noqa: F401  (registers the LoRA list route)

NODE_CLASS_MAPPINGS.update(prompts.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(prompts.NODE_DISPLAY_NAME_MAPPINGS)

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
