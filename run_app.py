"""One-command, localhost-only Streamlit launcher."""

import socket
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    port = 8501
    while port < 8520:
        with socket.socket() as connection:
            try:
                connection.bind(("127.0.0.1", port))
                break
            except OSError:
                port += 1
    if port == 8520:
        raise SystemExit("No free localhost port between 8501 and 8519")
    print(f"MorphMamba URL: http://127.0.0.1:{port}", flush=True)
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(root / "app/streamlit_app.py"),  # nosec B603
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(port),
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=root,
        )
    )
