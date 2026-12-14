"""Fetch only the published model artifacts, with explicit opt-in and SHA-256 verification."""
import argparse
import hashlib
import json
from pathlib import Path

from study import TARGET, DRAFT, validate_weights

MANIFEST = Path(__file__).resolve().parents[2] / "artifacts/paired-decoding-v2/environment/model-files.json"


def plan(root):
    rows = [row for row in json.loads(MANIFEST.read_text()) if row["id"] in (TARGET, DRAFT)]
    if not rows or {row["id"] for row in rows} != {TARGET, DRAFT}:
        raise ValueError("Expected target and head")
    for row in rows:
        name = row["file"]
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Unexpected artifact name")
        yield row, root / row["id"].split("/")[-1] / name


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--download", action="store_true", help="Enable public model downloads")
    options = cli.parse_args()
    expected = list(plan(options.cache))
    if not options.download:
        print(f"Plan only: {len(expected)} pinned files, {sum(r['size'] for r, _ in expected):,} bytes")
        return
    from huggingface_hub import hf_hub_download

    for row, path in expected:
        if not path.is_file():
            hf_hub_download(repo_id=row["id"], filename=path.name, revision=row["revision"],
                            local_dir=path.parent, token=False)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Unexpected file digest for {path.name}")
    validate_weights(options.cache / TARGET.split("/")[-1], options.cache / DRAFT.split("/")[-1])


if __name__ == "__main__":
    main()
