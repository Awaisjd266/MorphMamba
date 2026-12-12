"""Authenticated Zenodo DRAFT upload. Deliberately contains no publish action.

Read ZENODO_TOKEN only from the local environment. Do not put tokens in scripts,
command arguments, shell history, logs, source control or chat messages.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import requests


def upload(root: Path, archive: Path) -> dict:
    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        result = {
            "status": "READY_TO_UPLOAD",
            "reason": "Authenticated Zenodo session/token required",
            "archive": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": hashlib.file_digest(archive.open("rb"), "sha256").hexdigest(),
            "published": False,
            "doi": None,
        }
    else:
        session = requests.Session()
        session.headers.update({"Authorization": f"Bearer {token}", "User-Agent": "MorphMamba/0.1"})
        response = session.post("https://zenodo.org/api/deposit/depositions", json={}, timeout=60)
        response.raise_for_status()
        draft = response.json()
        # Save the ID immediately so interrupted uploads can be recovered without creating duplicates.
        checkpoint = {"status": "DRAFT_CREATED", "id": draft["id"], "links": draft["links"], "published": False}
        (root / "reports/release/zenodo_upload.json").write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
        metadata = json.loads((root / ".zenodo.json").read_text())
        response = session.put(
            f"https://zenodo.org/api/deposit/depositions/{draft['id']}", json={"metadata": metadata}, timeout=60
        )
        response.raise_for_status()
        bucket = draft["links"]["bucket"]
        if urlparse(bucket).scheme != "https" or urlparse(bucket).hostname != "zenodo.org":
            raise ValueError("Unexpected upload host; no credential forwarded")
        with archive.open("rb") as handle:
            response = session.put(bucket + "/" + archive.name, data=handle, timeout=600, allow_redirects=False)
        response.raise_for_status()
        response = session.get(f"https://zenodo.org/api/deposit/depositions/{draft['id']}/files", timeout=60)
        response.raise_for_status()
        files = response.json()
        remote = next(item for item in files if item["filename"] == archive.name)
        local_md5 = hashlib.file_digest(archive.open("rb"), "md5").hexdigest()  # nosec B324: upload integrity only
        remote_checksum = remote["checksum"].removeprefix("md5:")
        if int(remote["filesize"]) != archive.stat().st_size or remote_checksum != local_md5:
            raise ValueError("Zenodo remote size/checksum mismatch")
        result = {
            "status": "DRAFT_UPLOADED_VERIFIED",
            "id": draft["id"],
            "links": draft["links"],
            "filename": archive.name,
            "bytes": archive.stat().st_size,
            "md5": local_md5,
            "published": False,
            "doi": None,
            "publication": "Requires separate user review",
        }
    (root / "reports/release/zenodo_upload.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    existing = root / "reports/release/zenodo_upload.json"
    if existing.exists() and json.loads(existing.read_text()).get("id"):
        raise SystemExit("A draft ID already exists. Inspect that draft before creating any new deposit.")
    print(json.dumps(upload(root, args.archive), indent=2))
