import importlib.util, json, os

path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts.py")
spec = importlib.util.spec_from_file_location("prompts", path)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

TEXT = "scene 1\n---\na1\n---\nb1\n---\nc1\n===\nscene 2\n---\n\n---\nb2"


def test_sets():
    *cols, index, total = P.CanvasPromptSetList().run(TEXT, "")
    assert cols == [["scene 1", "scene 2"], ["a1", ""], ["b1", "b2"], ["c1", ""]]  # an empty part stays in its place
    assert (index, total) == ([0, 1], 2)


def test_too_many():
    try:
        P.split_sets("a\n---\nb\n---\nc\n---\nd\n---\ne")
    except ValueError:
        return
    raise AssertionError


def test_saved_prompt_is_only_its_own():
    prompt = {"1": {"class_type": "CanvasPromptSetList", "inputs": {"prompt_sets": TEXT, "file_path": ""}},
              "2": {"class_type": "CanvasSaveImage", "inputs": {"index": ["1", 4]}}}
    workflow = {"nodes": [{"id": 1, "type": "CanvasPromptSetList", "widgets_values": [TEXT, ""]}]}
    p, w = P.rewrite_metadata(prompt, workflow, "2", 1)
    assert p["1"]["inputs"]["prompt_sets"] == w["nodes"][0]["widgets_values"][0] == "scene 2\n---\n\n---\nb2"
    assert json.dumps(prompt).count("scene 1") == 1  # the original is untouched


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
