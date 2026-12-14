"""One FastPAN2 run at the first linked ball per source, independent of scoring."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

import pan
from paired import DIR, sha, video


def run(data):
    i = data["id"]
    d = DIR / str(i)
    d.mkdir(exist_ok=True)
    row = next((r for r in data["rows"] if r["after"] and "linear" in r["after"]), None)
    if not row:
        return dict(clip=i, status="No linked ball")
    o = row["after"]
    v = video(i)
    v.set(1, row["frame"])
    ok, f = v.read()
    assert ok
    f = cv.resize(f, (1280, 720))
    x, y = round(o["x"]), round(o["y"])
    # Anonymize the context. Only a small patch of the candidate ball remains sharp.
    im = cv.GaussianBlur(f, (31, 31), 8)
    r = max(5, min(18, round(max(o["w"], o["h"]) * 0.72)))
    y0, y1 = max(0, y - r), min(720, y + r + 1)
    x0, x1 = max(0, x - r), min(1280, x + r + 1)
    im[y0:y1, x0:x1] = f[y0:y1, x0:x1]
    cv.imwrite(str(d / "input.png"), im)
    dx, dy = 2 * (np.array(o["linear"]) - [x, y])
    prompt = f"Fixed camera, continuous real-time {data['sport']} match. Follow the small ball at {x / 1280:.0%} from left, {y / 720:.0%} from top. It is already moving {abs(dx):.0f} pixels {'right' if dx > 0 else 'left'} and {abs(dy):.0f} pixels {'down' if dy > 0 else 'up'} per second on a 1280 by 720 field of view. Maintain speed, normal gravity and contacts. No slow motion or cuts."
    if not (d / "output.mp4").exists():
        if pan.balance() < 202.45:
            raise ValueError("Budget reserve")
        t = time.monotonic()
        pan.reactor.render(prompt, d, start_image=d / "input.png")
        (d / "meta.json").write_text(
            json.dumps(dict(prompt=prompt, seconds=time.monotonic() - t, seed=1000))
        )
    g = cv.VideoCapture(str(d / "output.mp4"))
    g.set(1, round(0.5 * g.get(5)))
    ok, f = g.read()
    assert ok
    f = cv.resize(f, (1280, 720))
    m = cv.matchTemplate(f, im[y0:y1, x0:x1], cv.TM_CCOEFF_NORMED)
    _, confidence, _, p = cv.minMaxLoc(m)
    loc = [p[0] + x - x0, p[1] + y - y0] if confidence >= 0.55 else None
    z = dict(
        clip=i,
        frame=row["frame"],
        position=loc,
        confidence=confidence,
        seconds=json.loads((d / "meta.json").read_text())["seconds"],
    )
    (d / "call.json").write_text(json.dumps(z))
    return z


if __name__ == "__main__":
    data = json.loads((DIR / "sealed.json").read_text())["data"]
    with ThreadPoolExecutor(2) as pool:
        out = list(pool.map(run, data))
    with (DIR / "world.json").open("x") as f:
        json.dump(out, f, indent=2)
    print(sha(DIR / "world.json"))
