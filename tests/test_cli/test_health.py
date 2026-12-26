"""Tests for the Rosetta 2 probe behind `news-tracker health`."""

import subprocess
from unittest.mock import patch

from src import cli


def _sysctl(stdout: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout)


def test_rosetta_translated_reads_proc_translated():
    with patch.object(cli.sys, "platform", "darwin"):
        with patch.object(cli.subprocess, "run", return_value=_sysctl("1\n")):
            assert cli._rosetta_translated() is True
        with patch.object(cli.subprocess, "run", return_value=_sysctl("0\n")):
            assert cli._rosetta_translated() is False
        # Intel Macs lack the OID; `sysctl -i` prints nothing.
        with patch.object(cli.subprocess, "run", return_value=_sysctl("")):
            assert cli._rosetta_translated() is False


def test_rosetta_translated_is_false_off_macos():
    with (
        patch.object(cli.sys, "platform", "linux"),
        patch.object(cli.subprocess, "run") as run,
    ):
        assert cli._rosetta_translated() is False
        run.assert_not_called()
