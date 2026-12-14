from field import ROOT, Path, json, np, paths, sha

LOCK = "4b2481941c936fd6c6a412158e460d6b392c4799ec95782c56a9816b7c52c929"
NAMES = ["forecast", "repeat", "press", "switch"]


def audit():
    if sha(ROOT / "locked.json") != LOCK:
        raise ValueError("Prediction file changed")
    lock = json.loads((ROOT / "locked.json").read_text())
    labels = json.loads(Path("tennis_marks.json").read_text())
    errors = []
    for n, d in lock["test"].items():
        if sha(Path("clips/sport" + n + ".mp4")) != d["sha"]:
            raise ValueError("Source changed")
        for row, truth in zip(d["calls"], labels[n], strict=True):
            for player, z in enumerate(truth):
                errors.append(
                    dict(
                        clip=n,
                        player=player,
                        t=row["t"],
                        truth=z,
                        **{
                            m: float(np.linalg.norm(np.subtract(row[m][player], z)))
                            for m in ["student", "hold", "velocity"]
                        },
                    )
                )
    return dict(
        lock=LOCK, tolerance=lock["tolerance"], model=lock["model"], errors=errors
    )


if __name__ == "__main__":
    a = audit()
    for t in [0, 0.25, 0.5, 1]:
        for m in ("student", "hold", "velocity"):
            e = [x[m] for x in a["errors"] if not t or t == x["t"]]
            print(m, t, round(np.mean(e), 2), sum(i <= 8 for i in e), len(e))
    for n in NAMES:
        d = ROOT / n
        if not (d / "output.mp4").exists():
            continue
        rows = paths(d / "output.mp4")
        print(n, [sum(p is not None for p in row) for row in rows[::12]], rows[24][0])
        (d / "tracks.json").write_text(json.dumps(rows))


def soccer_review():
    path = ROOT / "forecast" / "tracks.json"
    if sha(path) != "4a305d427d9b300326a45a84af6fc9e245de86914d7671a53880a28fdf8fc177":
        raise ValueError("Soccer forecast changed")
    tracks = json.loads(path.read_text())
    rows = {}
    for j, marks in json.loads(Path("soccer_marks.json").read_text()).items():
        ref = [None if p is None else (np.array(p) * 1.6).tolist() for p in marks]

        def err(points):
            return [
                None
                if p is None or z is None
                else float(np.linalg.norm(np.subtract(p, z)))
                for p, z in zip(points, ref, strict=True)
            ]

        rows[j] = dict(ref=ref, pan=err(tracks[int(j)]), stationary=err(tracks[0]))
    return rows
