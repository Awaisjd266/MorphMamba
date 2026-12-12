"""Enforce the user's absolute wall-clock limit for registered run processes."""

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUDGET = ROOT / "reports/training/three_hour_budget.json"
REGISTRY = ROOT / "reports/training/three_hour_processes.json"


def main():
    budget = json.loads(BUDGET.read_text(encoding="utf-8-sig"))
    deadline = datetime.fromisoformat(budget["deadline_utc"]).timestamp()
    while time.time() < deadline:
        time.sleep(min(5, max(0, deadline - time.time())))
    registered = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else []
    stopped = []
    for entry in registered:
        pid = int(entry["pid"])
        marker = entry["marker"]
        if marker not in ("run_three_hour_training.py", "profile_cpu_scan.py"):
            raise ValueError("Unknown process marker")
        # Validate the command before taskkill; never kill a reused unrelated PID.
        command = (
            f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
            f"if ($p -and $p.CommandLine -like '*{marker}*') "
            f"{{ taskkill /PID {pid} /T /F }}"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        stopped.append({"pid": pid, "output": result.stdout, "error": result.stderr})
    budget.update(status="TIME_LIMIT_REACHED", ended_utc=datetime.now(timezone.utc).isoformat(), stopped=stopped)
    BUDGET.write_text(json.dumps(budget, indent=2))
    from run_three_hour_training import final_report

    final_report()


if __name__ == "__main__":
    main()
