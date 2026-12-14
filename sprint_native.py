import ctypes as ct
import json
import subprocess
from functools import lru_cache
from time import perf_counter_ns

import numpy as np

from sprint_data import ROOT
from sprint_motion import forecast

LIB = ROOT / "project.so"


@lru_cache
def kernel(path=ROOT / "joint.json"):
    m = json.loads(path.read_text())
    w = np.column_stack([np.array(m["coef"]).reshape(len(m["steps"]), -1), m["camera"]])
    assert w.shape[1] == 23
    weight = (ct.c_double * w.size)(*w.ravel())
    fn = ct.CDLL(str(LIB.resolve())).project
    fn.argtypes = [ct.POINTER(ct.c_double)] * 3 + [ct.c_size_t]
    fn.restype = None
    return fn, weight, len(w)


def project(values, path=ROOT / "joint.json"):
    fn, w, n = kernel(path)
    x = (ct.c_double * 8)(*values)
    out = (ct.c_double * (2 * n))()
    fn(w, x, out, n)
    return np.array(out).reshape(-1, 2)


if __name__ == "__main__":
    subprocess.run(
        ["clang", "-O3", "-shared", "-fPIC", "sprint_kernel.c", "-o", str(LIB)],
        check=True,
    )
    fn, w, n = kernel()
    model = json.loads((ROOT / "joint.json").read_text())
    rng = np.random.default_rng(25)
    calls = []
    for _ in range(500):
        a, b, c = rng.uniform([0, 0], [512, 288], (3, 2))
        s, t = rng.normal(size=(2, 2))
        features = [*c, *(b - a - s), *(c - b - t), *((s + t) * 0.5)]
        np.testing.assert_allclose(
            project(features), forecast([a, b, c], [s, t], model), atol=1e-8
        )
        calls.append((ct.c_double * 8)(*features))
    out = (ct.c_double * (2 * n))()
    ns = []
    for _ in range(200):
        for inp in calls:
            start = perf_counter_ns()
            fn(w, inp, out, n)
            ns.append(perf_counter_ns() - start)
    print(np.percentile(ns, [50, 95, 99]))
    (ROOT / "speed.json").write_text(
        json.dumps(
            dict(
                timing_ns=np.percentile(ns, [50, 95, 99]).tolist(),
                n=len(ns),
                horizons=n,
            )
        )
    )
