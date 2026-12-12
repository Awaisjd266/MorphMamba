"""Fetch pinned upstream sources and the required official SAM2 foundation weights.

Third-party checkouts and weights remain local and retain their own terms.
Install the comparison extra first. This does not download crack test weights.
"""

import hashlib
import json
import subprocess

import requests

from morphmamba.models.baselines import ROOT, SOURCES


def main():
    registry = json.loads((ROOT / "configs/baselines/registry.json").read_text())["models"]
    for model_id, (folder, url, _) in SOURCES.items():
        path = ROOT / "external" / folder
        revision = registry[model_id]["upstream_revision"]
        if not path.exists():
            subprocess.run(["git", "clone", "--no-checkout", url, str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise ValueError(f"Upstream checkout revision differs: {path}; expected {revision}")
        print(f"PINNED {model_id}: {revision}", flush=True)
    weights = ROOT / "cache/weights/sam2_hiera_large.pt"
    expected = registry["secrackseg"]["configuration"]["pretrained_sha256"]
    url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            partial = weights.with_suffix(".part")
            with partial.open("wb") as handle:
                for chunk in response.iter_content(8 * 1024 * 1024):
                    handle.write(chunk)
            if hashlib.file_digest(partial.open("rb"), "sha256").hexdigest() != expected:
                raise ValueError("Official foundation checkpoint SHA256 differs from the pinned manifest")
            partial.replace(weights)
    if hashlib.file_digest(weights.open("rb"), "sha256").hexdigest() != expected:
        raise ValueError("Foundation checkpoint hash changed")
    print("Verified pinned original SAM2 Hiera-L foundation checkpoint", flush=True)


if __name__ == "__main__":
    main()
