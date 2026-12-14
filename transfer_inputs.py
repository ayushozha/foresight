"""Pinned RacketVision transfer splits. Stage only the video payloads before inference."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path("results/transfer")
REPO = "yanbing2/RacketVision"
REV = "4fe854bc8feb2cc136029a29e4654155072cf2ae"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"


def read(p):
    return json.loads(p.read_text())


def groups(info):
    test = set(info["splits"]["test"])
    rows = sorted(
        (v for v in info["clips"] if v["clip_uid"] in test), key=lambda v: v["clip_uid"]
    )
    if {v["clip_uid"] for v in rows} != test or len(test) != len(rows):
        raise ValueError("Missing or repeated test clip")
    first = []
    for sport in info["sports"]:
        seen = set()
        for v in rows:
            if v["sport"] == sport and v["match_id"] not in seen:
                first.append(v)
                seen.add(v["match_id"])
                if len(seen) == 5:
                    break
    return {"pilot": first, "remaining": [v for v in rows if v not in first]}


def fetch(name, path, meta):
    for attempt in range(5):
        try:
            if path.exists():
                data = path.read_bytes()
            else:
                response = requests.get(BASE + name, timeout=45)
                response.raise_for_status()
                data = response.content
            expected = meta[name]
            if len(data) != expected["size"]:
                raise ValueError("Truncated file: " + name)
            if expected.get("lfs"):
                signature = hashlib.sha256(data).hexdigest()
                expected_hash = expected["lfs"]["sha256"]
            else:
                signature = hashlib.sha1(
                    f"blob {len(data)}\0".encode() + data
                ).hexdigest()
                expected_hash = expected["blobId"]
            if signature != expected_hash:
                raise ValueError("Unexpected digest: " + name)
            if not path.exists():
                path.with_suffix(".tmp").write_bytes(data)
                path.with_suffix(".tmp").replace(path)
            return path
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def video(row):
    return ROOT / f"{row['clip_uid']}.mp4"


if __name__ == "__main__":
    response = requests.get(
        f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true",
        timeout=40,
    )
    response.raise_for_status()
    payload = response.json()
    assert payload["sha"] == REV
    meta = {v["rfilename"]: v for v in payload["siblings"]}
    info = read(ROOT / "info.json")
    plan = groups(info)
    refs = {}
    for batch in plan.values():
        for row in batch:
            for name in (
                row["video_file_path"],
                f"{row['sport']}/all/{row['match_id']}/csv/{row['round_id']}_ball.csv",
            ):
                refs[name] = meta[name]
    path = ROOT / "hashes.json"
    if not path.exists():
        path.write_text(json.dumps(refs, sort_keys=True))
    assert refs == read(path)

    def stage(v):
        return fetch(v["video_file_path"], video(v), refs)

    for key, batch in plan.items():
        with ThreadPoolExecutor(3) as pool:
            for i, target in enumerate(pool.map(stage, batch)):
                print(key, i + 1, target.name, flush=True)
