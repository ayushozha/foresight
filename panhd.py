"""Generate original abstract ball clips with the public IFM/PAN2 Gradio Space."""

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

ROOT = Path("results/panhd")
SPACE = "https://akhaliq-pan2.hf.space"
MODEL = "IFM/PAN2"
FPS = 24


def caption():
    action = "<|Subject1|> travels right through the air, falls under gravity, bounces on the floor and continues right in smaller arcs."
    return {
        "video_style": "A single continuous sports motion study with realistic dynamics and no cuts.",
        "lighting": "Even soft daylight on a deep blue studio wall and flat navy court floor.",
        "perspective_view": "Fixed wide side view perpendicular to the direction of motion, with the full trajectory in frame.",
        "subjects_lifecycle": [
            {
                "subject_id": "<|Subject1|>",
                "display_name": "Orange ball",
                "subject_attribute": "One bright orange rubber practice ball with a smooth matte surface.",
            }
        ],
        "init_frame_visual_description": "An orange ball about one tenth of the frame height is airborne at upper left. A level navy floor spans the lower fifth of the image. The plain deep blue background has no other objects.",
        "events": [
            {
                "event_index": 0,
                "time_range_sec": "0 to 3",
                "event_description": "The ball moves left to right across the frame. Its shadow follows each bounce along the ground.",
                "camera_motion": [
                    {"time_range_sec": "0 to 3", "camera_motion": ["static"]}
                ],
                "contained_actions": [{"time_range_sec": "0 to 3", "action": action}],
            }
        ],
        "quality": {
            "video_quality": "Sharp ball edges and consistent natural motion.",
            "text_logos_overlays": None,
            "artifacts": None,
        },
    }


def run(seed=123):
    import cv2 as cv

    folder = ROOT / f"bounce-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    prompt = json.dumps(caption(), separators=(",", ":"))
    body = {"data": [prompt, None, "", 320, 576, 73, 50, 2.5, seed]}
    endpoint = SPACE + "/gradio_api/call/generate"
    request = folder / "request.json"
    if not request.exists():
        request.write_text(
            json.dumps(dict(endpoint=endpoint, model=MODEL, body=body), indent=2)
        )
    elif json.loads(request.read_text())["body"] != body:
        raise ValueError("Different inputs for same run")
    movie = folder / "output.mp4"
    if movie.exists():
        return movie
    receipt = folder / "event.json"
    if not receipt.exists():
        r = requests.post(endpoint, json=body, timeout=30)
        print("submission", r.status_code, r.text[:320], flush=True)
        r.raise_for_status()
        receipt.write_text(
            json.dumps({"event_id": r.json()["event_id"], "submitted": time.time()})
        )
    event = json.loads(receipt.read_text())
    response = requests.get(
        endpoint + "/" + event["event_id"], stream=True, timeout=390
    )
    response.raise_for_status()
    action = ""
    for line in response.iter_lines(chunk_size=1, decode_unicode=True):
        if line.startswith("event: "):
            action = line[7:].strip()
            print(action, flush=True)
        elif line.startswith("data: ") and action in ("error", "complete"):
            data = json.loads(line[6:])
            if action == "error":
                (folder / "error.json").write_text(json.dumps(data))
                raise RuntimeError(str(data)[:500])
            url = data[0]["video"]["url"]
            if (
                urlsplit(url).netloc != urlsplit(SPACE).netloc
                or urlsplit(url).scheme != "https"
            ):
                raise ValueError("Unexpected output host")
            output = requests.get(url, timeout=120)
            output.raise_for_status()
            tmp = folder / "received.mp4"
            tmp.write_bytes(output.content)
            video = cv.VideoCapture(str(tmp))
            assert video.get(cv.CAP_PROP_FRAME_COUNT) == body["data"][5]
            assert abs(video.get(cv.CAP_PROP_FPS) - FPS) < 0.01
            video.release()
            tmp.rename(movie)
            event.update(
                duration_s=time.time() - event["submitted"],
                sha256=hashlib.sha256(output.content).hexdigest(),
            )
            receipt.write_text(json.dumps(event, indent=2))
            return movie
    raise RuntimeError("Space returned no final event")


if __name__ == "__main__":
    print(run())
