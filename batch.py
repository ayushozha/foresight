import json

import pan
from engine import cv, np, setup


def simulate(name, r):
    m = setup(
        np.array(r["corners"]), "wide" if r["size"][0] > r["size"][1] else "long"
    )[0]
    a, b = cv.perspectiveTransform(
        np.float32([[r["start"], r["pt"]]]), np.linalg.inv(m)
    )[0]
    pan.predict("clips/" + name + ".mp4", r["frame"], b - a, "results/" + name)


if __name__ == "__main__":
    data = json.load(open("results/predictions.json"))
    budget = pan.balance()
    for n in [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 65, 75, 136]:
        if budget - pan.balance() > 0.8:
            break
        name = "new" + str(n)
        try:
            simulate(name, data[name])
        except Exception as e:
            print(type(e).__name__)
