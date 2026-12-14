import json
import time
from pathlib import Path

import cv2 as cv
from dotenv import load_dotenv

import reactor

load_dotenv(Path.home() / "Desktop/fixitall/backend/.env")


def balance():
    def get(p):
        r = reactor.requests.get(
            reactor.BASE + p, headers=reactor._headers(), timeout=15
        )
        r.raise_for_status()
        return r.json()

    accounts = get("/accounts")
    if len(accounts) != 1:
        raise ValueError("Check the Reactor account before running.")
    return float(get("/accounts/" + accounts[0]["id"] + "/credits")["balance_usd"])


def predict(path, frame, delta, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "output.mp4").exists():
        return
    before = balance()
    if before < 10:
        raise ValueError("Credit reserve reached")
    cap = cv.VideoCapture(str(path))
    for _ in range(frame + 1):
        ok, img = cap.read()
    if not ok:
        raise ValueError("Frame unavailable")
    cv.imwrite(str(out / "input.png"), img)
    x, y = delta
    prompt = f"Fixed sports camera. The white cue ball is already rolling {abs(x):.1f} units {'right' if x >= 0 else 'left'} for every {abs(y):.1f} units {'down' if y >= 0 else 'up'} in the image. Continue this pool shot with natural billiard physics. Other balls initially stationary. Preserve table, ball colors, pockets and camera angle. One unbroken real-time take. No further strokes."
    t = time.time()
    reactor.render(prompt, out, start_image=out / "input.png")
    stats = dict(
        frame=frame,
        prompt=prompt,
        seconds=round(time.time() - t, 2),
        before=before,
        after=balance(),
    )
    print(stats)
    (out / "run.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    print(balance())
