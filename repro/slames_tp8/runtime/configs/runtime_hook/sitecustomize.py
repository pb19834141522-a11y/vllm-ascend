"""Scope Triton's chip-identification command to a real, healthy board.

This runtime-only hook changes no model operators or reported device health.
All explicit health/usage/process queries pass through untouched. The affected
Triton helper only searches product text for 910_95/950; global `info` stalls
when touching the two Critical chips on this host.
"""
import subprocess


_original_run = subprocess.run


def _run_selected_chip(args, *positional, **kwargs):
    if args == ["npu-smi", "info"] and kwargs.get("timeout") == 100:
        args = ["npu-smi", "info", "-t", "board", "-i", "0", "-c", "0"]
    return _original_run(args, *positional, **kwargs)


subprocess.run = _run_selected_chip
