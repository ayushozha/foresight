"""Minimal client for FastPAN2 on Reactor's Generations API.

Follows docs.reactor.inc/preview/fast-pan2-8q4x2m (tutorial + API reference).
"""

import json
import mimetypes
import os
import time
from pathlib import Path

import requests

BASE = "https://api.reactor.inc"
MODEL = "reactor/fast-pan2"


def _headers():
    key = os.environ.get("REACTOR_API_KEY")
    if not key:
        raise RuntimeError("REACTOR_API_KEY is not set (put it in .env)")
    return {"Authorization": f"Bearer {key}"}


def upload(path) -> str:
    """Upload a still image, return its file_id."""
    path = Path(path)
    data = path.read_bytes()
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    created = requests.post(
        f"{BASE}/files",
        headers=_headers(),
        json={"name": path.name, "size": len(data), "mime_type": mime_type},
        timeout=30,
    )
    created.raise_for_status()
    file = created.json()
    put = requests.put(
        file["presigned_url"],
        headers={"Content-Type": mime_type},
        data=data,
        timeout=120,
    )
    put.raise_for_status()
    return file["file_id"]


def submit(
    prompt, seconds=5, seed=1000, starting_frame=None, prompt_mode="rewrite"
) -> dict:
    body = {
        "model": MODEL,
        "input": {
            "prompt": prompt,
            "seconds": int(seconds),
            "seed": int(seed),
            "prompt_mode": prompt_mode,
        },
    }
    if starting_frame:
        body["input"]["starting_frame"] = starting_frame
    r = requests.post(f"{BASE}/generations", headers=_headers(), json=body, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Create {r.status_code}: {r.text}")
    gen = r.json()
    print(f"[reactor] generation {gen['id']} queued")
    return gen


def wait_for(gen: dict, max_wait=600) -> dict:
    retry_after = 5.0
    start = time.time()
    while gen["status"] in ("queued", "running"):
        if time.time() - start > max_wait:
            raise TimeoutError(
                f"Generation {gen['id']} still {gen['status']} after {max_wait}s"
            )
        time.sleep(retry_after)
        r = requests.get(
            f"{BASE}/generations/{gen['id']}", headers=_headers(), timeout=30
        )
        retry_after = float(r.headers.get("Retry-After", 5))
        if r.status_code in (429, 503):
            continue
        r.raise_for_status()
        gen = r.json()
    if gen["status"] != "succeeded":
        raise RuntimeError(f"Generation {gen['id']} failed: {gen.get('error')}")
    return gen


def download(gen: dict, folder) -> Path:
    """Download output.mp4, last_frame.png, result.json into folder.
    Signed URLs expire after a few minutes, so re-poll once if a download fails."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        try:
            for f in gen["files"]:
                resp = requests.get(f["url"], timeout=120)
                resp.raise_for_status()
                (folder / f["name"]).write_bytes(resp.content)
            return folder
        except requests.HTTPError:
            if attempt:
                raise
            gen = requests.get(
                f"{BASE}/generations/{gen['id']}", headers=_headers(), timeout=30
            ).json()
    return folder


def read_clip(folder) -> dict:
    result = json.loads((Path(folder) / "result.json").read_text())
    msg = next(m for m in result["messages"] if m["type"] == "clip_generated")
    return msg["data"]["clip"]


def render(prompt, out_dir, seconds=5, seed=1000, start_image=None) -> dict:
    """Upload start image (optional), generate, wait, download. Returns clip info."""
    file_id = upload(start_image) if start_image else None
    gen = wait_for(submit(prompt, seconds=seconds, seed=seed, starting_frame=file_id))
    folder = download(gen, out_dir)
    clip = read_clip(folder)
    if clip.get("rewrite_status") == "fallback_raw":
        print(f"[reactor] warning: rewrite fell back ({clip.get('rewrite_reason')})")
    return {
        "folder": str(folder),
        "video": str(folder / "output.mp4"),
        "last_frame": str(folder / "last_frame.png"),
        "clip": clip,
    }
