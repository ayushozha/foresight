import json
import time
from pathlib import Path

import cv2 as cv

from pan import balance, reactor


def run(n, j):
    path = Path("results") / ("cricket" + str(n))
    if (path / "output.mp4").exists():
        return
    path.mkdir(exist_ok=True)
    v = cv.VideoCapture("clips/cricket%d.mp4" % n)
    for _ in range(j + 1):
        ok, f = v.read()
    assert ok
    cv.imwrite(str(path / "input.png"), f)
    prompt = "Fixed wide sports broadcast. Cricket delivery in progress. The bowler has released the ball toward the batter at the far wicket. Continue the play from here, preserving all players, ball, stumps and the field. Natural cricket motion in real time, same camera without cuts."
    before = balance()
    if before < 10:
        raise ValueError()
    t = time.time()
    reactor.render(prompt, path, start_image=path / "input.png")
    (path / "run.json").write_text(
        json.dumps(
            dict(
                frame=j,
                prompt=prompt,
                seconds=time.time() - t,
                before=before,
                after=balance(),
            )
        )
    )


if __name__ == "__main__":
    for n, j in [(52, 64), (43, 37)]:
        run(n, j)
