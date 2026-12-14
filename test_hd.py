from hd_branches import decision
from server import app


def test_missing_history():
    assert decision([]) is None
    assert decision([{"p": None}] * 3) is None
    r = {"p": [5, 10], "pred": [[1, 1], [2, 3], [3, 11]]}
    assert decision([r] * 3)["direction"] == "left and down"


def test_hd_assets():
    c = app.test_client()
    assert c.get("/hd").status_code == 200
    assert c.get("/hd/private").status_code == 404
    for k in ("real", "cross", "line", "cross-matched", "line-matched"):
        r = c.get("/hd/" + k, headers={"Range": "bytes=0-31"})
        assert r.status_code == 206 and b"ftyp" in r.data
    d = c.get("/hd/test").get_json()
    assert len({v["all"]["visible"] for v in d.values()}) == 1
