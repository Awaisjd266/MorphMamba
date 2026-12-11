"""Download original dataset sources and record provenance. No redistribution."""

import argparse
import json
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from morphmamba.datasets.data import sha256

SOURCES = {
    "CFD": (
        "https://github.com/cuilimeng/CrackForest-dataset",
        "https://codeload.github.com/cuilimeng/CrackForest-dataset/zip/refs/heads/master",
    ),
    "DeepCrack537": (
        "https://github.com/yhlleo/DeepCrack",
        "https://raw.githubusercontent.com/yhlleo/DeepCrack/master/dataset/DeepCrack.zip",
    ),
    "CRACK500": (
        "https://github.com/fyangneil/pavement-crack-detection",
        "https://www.kaggle.com/api/v1/datasets/download/pauldavid22/crack50020220509t090436z001",
    ),
}


def acquire(dataset: str, root: Path) -> dict:
    source, download = SOURCES[dataset]
    archive = root / "cache" / f"{dataset}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        request = urllib.request.Request(download, headers={"User-Agent": "MorphMamba-research/0.1"})
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as handle:  # nosec B310: fixed HTTPS sources
            size = int(response.headers.get("Content-Length", 0))
            if size and size * 3 > shutil.disk_usage(root).free:
                raise OSError("Insufficient disk for archive and extraction")
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        if not zipfile.is_zipfile(part):
            raise ValueError("Download is not ZIP; source may require interactive authentication")
        part.replace(archive)
    destination = (root / "data" / "raw" / dataset).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Unsafe ZIP member")
            if target.exists() or member.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    repo = source.removeprefix("https://github.com/")
    revision_request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/commits?per_page=1", headers={"User-Agent": "MorphMamba"}
    )
    with urllib.request.urlopen(revision_request, timeout=30) as response:  # nosec B310: GitHub HTTPS
        revision = json.load(response)[0]["sha"]
    info = {
        "dataset": dataset,
        "source": source,
        "download": download,
        "accessed_utc": datetime.now(timezone.utc).isoformat(),
        "repository_revision_observed": revision,
        "archive_sha256": sha256(archive),
        "archive_size": archive.stat().st_size,
        "files": sum(p.is_file() for p in destination.rglob("*")),
        "redistribution": "EXCLUDED; review original research terms before other uses",
    }
    if dataset == "CRACK500":
        info["provenance_note"] = (
            "User-specified Kaggle mirror; original repository supplies benchmark protocol, not archive identity"
        )
    (root / "reports" / "dataset_cards" / f"{dataset}_download.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*SOURCES, "all"), default="all")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for dataset in SOURCES if args.dataset == "all" else [args.dataset]:
        print(json.dumps(acquire(dataset, args.root.resolve())), flush=True)


if __name__ == "__main__":
    main()
