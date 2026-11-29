"""Tests for the commands that .github/workflows/release.yml runs.

The step that creates the tag is shell, so these tests run it with bash against a
stand-in for the gh CLI and check each case: no tag yet, the tag already on this
commit (a re-run of a failed release), the tag on another commit, and a refused call.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "release.yml"
SHA = "a" * 40
# FAKE_TAGGED is the commit the tag points to ("" means there is no tag yet), and
# FAKE_POST_RC is the exit code of the call that creates the tag. Like the real gh,
# a failed lookup prints the error body on stdout and exits 1.
FAKE_GH = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_LOG"
case "$2" in
  */commits/tags/*)
    if [ -n "$FAKE_TAGGED" ]; then echo "$FAKE_TAGGED"; exit 0; fi
    echo '{"message":"No commit found for SHA","status":"422"}'; exit 1 ;;
  */git/refs) exit "$FAKE_POST_RC" ;;
esac
exit 99
"""


def step(name_start: str) -> dict[str, Any]:
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["release"]["steps"]
    return next(s for s in steps if s.get("name", "").startswith(name_start))


def run_tag_step(tmp_path: Path, tagged: str, post_rc: int = 0) -> tuple[int, str, list[str]]:
    """Run the tag step as GitHub would (bash -e) and return its exit code, output and gh calls."""
    bash = shutil.which("bash")
    if bash is None or os.name == "nt":
        pytest.skip("needs bash on Linux or macOS")
    fake = tmp_path / "bin" / "gh"
    fake.parent.mkdir()
    fake.write_text(FAKE_GH, encoding="utf-8")
    fake.chmod(0o755)
    log = tmp_path / "gh.log"
    log.touch()
    env = {
        **os.environ,
        "PATH": f"{fake.parent}{os.pathsep}{os.environ.get('PATH', '')}",
        "FAKE_LOG": str(log),
        "FAKE_TAGGED": tagged,
        "FAKE_POST_RC": str(post_rc),
        "TAG": "v0.2.0",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_SHA": SHA,
    }
    script = step("Create the tag")["run"]
    result = subprocess.run(
        [bash, "-e", "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False
    )
    return result.returncode, result.stdout, log.read_text(encoding="utf-8").splitlines()


def test_the_check_reads_the_tag_after_the_end_of_options():
    """A tag typed as -h must be checked, and refused, rather than print the helper's usage."""
    assert 'release_notes.py -- "$TAG"' in step("Check the tag")["run"]


def test_only_manual_runs_create_the_tag():
    """A pushed tag already exists, so the step that creates one must not run for it."""
    assert step("Create the tag")["if"] == "github.event_name == 'workflow_dispatch'"


def test_creates_a_missing_tag_on_this_commit(tmp_path: Path):
    code, _, calls = run_tag_step(tmp_path, tagged="")
    assert code == 0
    assert calls[-1] == f"api repos/owner/repo/git/refs -f ref=refs/tags/v0.2.0 -f sha={SHA} --silent"


def test_keeps_a_tag_already_on_this_commit(tmp_path: Path):
    """Re-running a run whose release step failed must not get stuck on the tag it made."""
    code, out, calls = run_tag_step(tmp_path, tagged=SHA)
    assert code == 0
    assert "keeping it" in out
    assert len(calls) == 1  # looked up, not created again


def test_stops_on_a_tag_on_another_commit(tmp_path: Path):
    code, out, calls = run_tag_step(tmp_path, tagged="b" * 40)
    assert code == 1
    assert "Re-run all jobs" in out
    assert len(calls) == 1


def test_fails_when_the_tag_cannot_be_created(tmp_path: Path):
    code, _, calls = run_tag_step(tmp_path, tagged="", post_rc=1)
    assert code == 1
    assert len(calls) == 2
