"""Run from the backend root. Set PYTHONPATH to include the backend and its src."""
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter


def measure(root):
    from em2mem.llm.openai_gpt import OpenAIModel

    model = OpenAIModel.__new__(OpenAIModel)
    model.max_size, model.quality = (512, 512), 85
    paths = sorted(root.glob("frame_*.jpg"))
    images = [str(paths[round(i * (len(paths) - 1) / 15)]) for i in range(0, 16, 2)]
    prompt = [dict(role="user", content=[dict(type="image", image=p) for p in images])]
    records = []
    for i in range(16):
        model.clear_cache()
        a = perf_counter()
        cold = model._preprocess_prompt(prompt)
        b = perf_counter()
        warm = model._preprocess_prompt(prompt)
        c = perf_counter()
        assert warm == cold and len(cold[0]["content"]) == 8
        assert all(x["type"] == "input_image" for x in cold[0]["content"])
        records.append([round((b - a) * 1000, 3), round((c - b) * 1000, 3)])
    return dict(median_ms=list(map(statistics.median, zip(*records))), runs=records)


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]))))
