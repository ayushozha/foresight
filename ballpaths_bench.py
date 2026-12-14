"""Compare all declared variants with the same windows and metrics as balltime."""

from unittest.mock import patch

import balltime_bench as bench
from ballpaths import OUT, VARIANTS, Paths

if __name__ == "__main__":
    with patch.object(bench, "model", Paths), patch.object(bench, "DEST", OUT):
        for name in VARIANTS:
            bench.run(name)
