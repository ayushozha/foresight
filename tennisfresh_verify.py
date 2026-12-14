"""Replay the original frozen scorer into memory and check its serialized report."""

import json
from unittest.mock import patch

import tennisfresh_score
from livehd_audit import digest
from tennisfresh_data import ROOT, read


def verify_report():
    report = ROOT / "report.json"
    if digest(tennisfresh_score.__file__) != read(report)["scorer"]:
        raise ValueError("Changed scoring script")
    with patch.object(tennisfresh_score, "put") as output:
        tennisfresh_score.score()
    output.assert_called_once()
    path, result = output.call_args.args
    if path != report or json.loads(json.dumps(result, allow_nan=False)) != read(report):
        raise ValueError("Scoring mismatch")
    print("All report fields verified")


if __name__ == "__main__":
    verify_report()
