"""Where a run comes from: the commit and the GitHub Actions run (editorial B3, E4).

Shared by the training and inference pipelines, so a model and each forecast can be
traced to the code that made them.
"""
from __future__ import annotations

import os
import subprocess


def git_sha() -> str:
    """Commit of the running code. Actions sets GITHUB_SHA; the Docker image has no .git."""
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def in_github_actions() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def github_run_url() -> str:
    """Link to the Actions run, or "" outside Actions."""
    if not (run_id := os.environ.get("GITHUB_RUN_ID")):
        return ""
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{run_id}"
