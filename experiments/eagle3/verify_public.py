"""Verify the EAGLE-3 schedule and optional published aggregates, entirely offline.

Checks public metadata against the frozen protocol. Neither loads the private
input bundle nor claims to verify the correspondence of raw text to token IDs.
"""

import argparse
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from unittest.mock import patch

if __package__:
    from . import study
else:
    import study

# Hash of the canonical, sorted JSON object in the pre-execution protocol.
PROTOCOL_DIGEST = "5bea1c5e64ae37a14230a8fc5b9dabd6b1d1eaab74cf6f39e07c0e09ef85e72e"
REQUIRED = (
    "protocol.json",
    "engines.jsonl",
    "runtime.json",
    "measurements.jsonl",
    "warmups.jsonl",
)


def metadata():
    plan = json.loads(Path(__file__).with_name("protocol.json").read_text())
    study.require(study.digest(plan) == PROTOCOL_DIGEST, "Changed public protocol")
    study.require(
        study.sha_file(study.HERE) == plan["program_sha256"], "Changed study.py"
    )
    study.require(
        plan["bundle_sha256"] == study.BUNDLE_SHA, "Different frozen bundle reference"
    )
    records = {item["id"]: item for item in plan["inputs"]}
    study.require(
        len(records) == len(set(x["token_sha256"] for x in records.values())) == 26,
        "Expected 26 distinct inputs",
    )
    return plan, (plan["prepared_inputs"], records)


def public_plan():
    plan, source = metadata()
    # Only the frozen metadata is needed to rebuild the counterbalanced order.
    with patch.object(study, "read_inputs", return_value=source):
        recreated = study.plan(4, 24)
    study.require(
        recreated == plan, "Public metadata does not reproduce the original schedule"
    )
    return plan


def check_public_rows(root):
    runtime = json.loads((root / "runtime.json").read_text())
    study.require(
        runtime["environment"] == study.OFFLINE and runtime["files"] == study.FILES,
        "Runtime or asset lock drift",
    )
    study.require(
        runtime["packages"]["vllm"].split("+")[0] == "0.11.0"
        and runtime["packages"]["torch"].split("+")[0] == "2.8.0",
        "Unexpected engine packages",
    )
    study.require(
        re.fullmatch(
            r"(default|masked UUID|[0-9]+(,[0-9]+)*)", runtime["visible_devices"]
        ),
        "Review runtime identifiers before release",
    )
    expected = set(
        "pair period mode order id category position prompt_sha256 input_token_sha256 "
        "prompt_tokens output_tokens output_sha256 elapsed_ns finish time spec_counters".split()
    )
    for name in ("measurements.jsonl", "warmups.jsonl"):
        for line in (root / name).read_text().splitlines():
            row = json.loads(line)
            study.require(
                set(row) == expected, "Unexpected or missing public request fields"
            )
            study.require(
                type(row["elapsed_ns"]) is int and row["elapsed_ns"] > 0,
                "Invalid monotonic time",
            )
            counters = row["spec_counters"]
            if counters is not None:
                study.require(
                    set(counters)
                    == {"num_drafts", "num_draft_tokens", "num_accepted_tokens"}
                    and all(type(n) is int and n >= 0 for n in counters.values())
                    and counters["num_accepted_tokens"] <= counters["num_draft_tokens"],
                    "Inconsistent engine counters",
                )


def equivalent(recorded, computed):
    # Python 3.12 changed floating-point accumulation. Only roundoff is tolerated.
    if isinstance(computed, float):
        return type(recorded) is float and math.isclose(
            recorded, computed, rel_tol=1e-12, abs_tol=1e-15
        )
    if type(computed) is not type(recorded):
        return False
    if isinstance(computed, dict):
        return recorded.keys() == computed.keys() and all(
            equivalent(recorded[k], v) for k, v in computed.items()
        )
    if isinstance(computed, list):
        return len(recorded) == len(computed) and all(
            equivalent(a, b) for a, b in zip(recorded, computed)
        )
    return recorded == computed


def verify(root):
    root = Path(root)
    plan = public_plan()
    study.require(
        not (root / "failure.json").exists(),
        "Failed run cannot be published as complete",
    )
    study.require(
        json.loads((root / "protocol.json").read_text()) == plan,
        "Execution protocol differs from frozen plan",
    )
    check_public_rows(root)
    published = json.loads((root / "summary.json").read_text())
    _, source = metadata()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for name in REQUIRED:
            shutil.copyfile(root / name, scratch / name)
        with (
            patch.object(study, "read_inputs", return_value=source),
            redirect_stdout(io.StringIO()),
        ):
            study.analyze(scratch)
        rebuilt = json.loads((scratch / "summary.json").read_text())
    study.require(
        equivalent(published, rebuilt),
        "Published summary differs from recomputed measurements or file digests",
    )
    return rebuilt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence", type=Path, help="Directory containing full public EAGLE-3 results"
    )
    args = parser.parse_args()
    if args.evidence:
        result = verify(args.evidence)
        print(
            f"Verified {result['measured_requests']} recorded requests and the published summary."
        )
    else:
        protocol = public_plan()
        print(
            f"Verified the recorded plan for {protocol['measured_requests']} requests and {protocol['warmup_requests']} warmups."
        )
