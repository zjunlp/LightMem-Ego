"""CPU-only archive worker timings with real event payloads and synthetic event IDs/times."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from harnesses.em2mem_online.memory.short_term import MSTStore
from harnesses.em2mem_online.memory.short_term.refine_status import build_refined_ready_windows
from scripts.refine_mst_micro_events import is_auto_refine_eligible


def measure(source, count, repeats):
    with TemporaryDirectory() as directory:
        store = MSTStore(Path(directory))
        rows = [dict(source[i % len(source)], event_id=f"bench{i}", start_time=i * 5,
                     end_time=i * 5 + 5, status="refined", needs_refine=False) for i in range(count)]
        rows[-1]["status"] = "provisional"
        store.save_archive_events(rows)
        results = {}

        def check(name, before, after):
            times = {"before": [], "after": []}
            for i in range(repeats):
                outputs = {}
                for version, call in (("before", before), ("after", after))[::1 if i % 2 else -1]:
                    start = perf_counter()
                    outputs[version] = call()
                    times[version].append((perf_counter() - start) * 1000)
                assert outputs["before"] == outputs["after"]
            results[name] = {k: round(median(v), 3) for k, v in times.items()}

        check("pending", lambda: [e["event_id"] for e in store.load_archive_events()
                                  if is_auto_refine_eligible(e)][:4],
              lambda: store.pending_archive_ids(is_auto_refine_eligible, 4))
        check("windows", lambda: build_refined_ready_windows(store, events=store.load_archive_events())[0],
              lambda: build_refined_ready_windows(store)[0])
        return dict(events=count, bytes=store.archive_events_path.stat().st_size, repeats=repeats,
                    median_ms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.archive.read_text().splitlines()]
    print(json.dumps(measure(samples, args.count, args.repeats)))
