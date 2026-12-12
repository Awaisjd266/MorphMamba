"""Create only the user-approved MorphMamba repository using Git Credential Manager.

Credentials are captured in memory and never logged or written to files.
This script does not change credential settings or create access tokens.
"""

import json
import os
import subprocess
import urllib.error
import urllib.request


def create_repository() -> dict:
    result = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",  # nosec B603,B607
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
    )
    credential = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if not credential.get("password"):
        raise RuntimeError("Authenticate Git Credential Manager for GitHub locally first")
    headers = {
        "Authorization": "Bearer " + credential["password"],
        "Accept": "application/vnd.github+json",
        "User-Agent": "MorphMamba-release",
    }
    with urllib.request.urlopen(
        urllib.request.Request("https://api.github.com/user", headers=headers), timeout=30
    ) as response:  # nosec B310
        if json.load(response)["login"] != "Awaisjd266":
            raise ValueError("Credential account differs from the user-approved owner")
    url = "https://api.github.com/repos/Awaisjd266/MorphMamba"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:  # nosec B310
            repo = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise RuntimeError(f"GitHub repository check failed with HTTP {error.code}") from None
        body = json.dumps(
            {
                "name": "MorphMamba",
                "private": False,
                "auto_init": False,
                "description": "Morphology-guided convolutional and selective state space modeling for pavement crack segmentation. Research implementation.",
            }
        ).encode()
        try:
            request = urllib.request.Request(
                "https://api.github.com/user/repos", data=body, headers=headers, method="POST"
            )
            with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310
                repo = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"GitHub repository creation failed with HTTP {error.code}") from None
    return {
        "full_name": repo["full_name"],
        "url": repo["html_url"],
        "private": repo["private"],
        "clone_url": repo["clone_url"],
    }


if __name__ == "__main__":
    print(json.dumps(create_repository(), indent=2))
