"""Held-back basketball sequences. No labels or images used for model selection."""

import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hoopsfresh_data import FPS, SPLIT, URL, fetch, index
from livehd_audit import save

ROOT = Path("results/hoopsnext")
IDS = tuple(i for i in range(1, 21) if i not in SPLIT)
COUNT = 90
PLAN = {
    "source": URL,
    "heldout": IDS,
    "first": 1,
    "last": COUNT,
    "regression": "all four prior LaSOT basketball test clips, 120 frames each",
    "fps_nominal": FPS,
    "scope": "Other 16 LaSOT basketball IDs, official train partition, unseen locally. Same source as regression. Third-party pretraining unknown.",
    "policy": "No frame exclusions. Use all clips, flag duplicate footage separately. Same visible-box and 32px rule as hoopsfresh. Dedicated detector with sport known, no target box hints. Compare with legacy hoop for both groups; locked before scoring. No tuning with either group.",
}


def stage():
    ROOT.mkdir(exist_ok=True)
    p = ROOT / "selection.json"
    if not p.exists():
        save(p, PLAN)
    assert json.loads(p.read_text()) == json.loads(json.dumps(PLAN))
    z = index()
    jobs = []
    for i in IDS:
        pre = f"basketball-{i}/"
        members = [
            pre + k
            for k in [
                "full_occlusion.txt",
                "groundtruth.txt",
                *(f"img/{j:08d}.jpg" for j in range(1, COUNT + 1)),
            ]
        ]
        for names in (
            [pre + "nlp.txt", pre + "out_of_view.txt"],
            *(members[j : j + 30] for j in range(0, len(members), 30)),
        ):
            jobs.append([z.getinfo(n) for n in names])
    assert sum(e.file_size for job in jobs for e in job) < 140_000_000

    def task(job):
        if all(
            (ROOT / e.filename).exists()
            and zlib.crc32((ROOT / e.filename).read_bytes()) == e.CRC
            for e in job
        ):
            return
        a = job[0].header_offset
        b = job[-1].header_offset + job[-1].compress_size + 512
        data = fetch(a, b)
        for e in job:
            pos = e.header_offset - a + 30 + len(e.filename)
            raw = data[pos : pos + e.file_size]
            assert e.compress_type == 0 and zlib.crc32(raw) == e.CRC
            p = ROOT / e.filename
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(raw)

    with ThreadPoolExecutor(6) as pool:
        tasks = [pool.submit(task, job) for job in jobs]
        for t in tasks:
            if t.exception():
                print(str(t.exception())[:80], flush=True)
    print("images", len(list(ROOT.glob("*/img/*.jpg"))))


if __name__ == "__main__":
    stage()
