"""Build software archive from an exact commit and verify every included file."""

import hashlib
import importlib.metadata
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = (
    ".venv/",
    "inputs/",
    "archive/",
    "cache/",
    "data/raw/",
    "data/processed/",
    "checkpoints/",
    "results/qualitative/",
    "results/overlays/",
    "logs/uploads/",
)


def main() -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()  # nosec B603,B607
    archive = ROOT / "release/archives/morphmamba-code-v0.1.0.zip"
    if archive.exists():
        raise FileExistsError("Archive exists; keep its checksum stable or explicitly archive it before rebuilding")
    subprocess.run(["git", "archive", "--format=zip", f"--output={archive}", commit], cwd=ROOT, check=True)  # nosec B603,B607
    entries = []
    with zipfile.ZipFile(archive) as package:
        for entry in package.infolist():
            if entry.is_dir():
                continue
            if entry.filename.startswith(FORBIDDEN) or entry.filename.endswith(
                (".pt", ".pth", ".mp4", ".docx", ".env")
            ):
                raise ValueError(f"Excluded file unexpectedly tracked: {entry.filename}")
            content = package.read(entry.filename)
            entries.append(
                {"path": entry.filename, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            )
    manifest = {
        "version": "0.1.0",
        "source_commit": commit,
        "source_branch": "codex/morphmamba-research-app",
        "repository": "https://github.com/Awaisjd266/MorphMamba",
        "utc": datetime.now(timezone.utc).isoformat(),
        "files": entries,
        "excluded": list(FORBIDDEN),
        "weights_and_datasets_included": False,
    }
    dependencies = {
        "schema": "MorphMamba dependency inventory v1 (not a standards-certified SBOM)",
        "packages": sorted(
            [{"name": d.metadata["Name"], "version": d.version} for d in importlib.metadata.distributions()],
            key=lambda d: d["name"].lower(),
        ),
    }
    manifests = ROOT / "release/manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    manifest_bytes = json.dumps(manifest, indent=2).encode()
    dependency_bytes = json.dumps(dependencies, indent=2).encode()
    (manifests / "SOFTWARE_MANIFEST.json").write_bytes(manifest_bytes)
    (manifests / "DEPENDENCIES.json").write_bytes(dependency_bytes)
    checksums = "".join(f"{item['sha256']}  {item['path']}\n" for item in entries)
    with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as package:
        package.writestr("SOFTWARE_MANIFEST.json", manifest_bytes)
        package.writestr("DEPENDENCIES.json", dependency_bytes)
        package.writestr("checksums.sha256", checksums)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
        for item in entries:
            assert hashlib.sha256(package.read(item["path"])).hexdigest() == item["sha256"]
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    (manifests / "checksums.sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    result = {
        "status": "ARCHIVE_VERIFIED",
        "archive": archive.name,
        "bytes": archive.stat().st_size,
        "sha256": digest,
        "source_commit": commit,
        "owned_files": len(entries),
        "datasets_included": False,
        "weights_included": False,
    }
    (ROOT / "reports/release/archive.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
