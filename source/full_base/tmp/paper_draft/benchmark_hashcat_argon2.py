"""Reproducible Hashcat 7.x Argon2id throughput runner for the three app profiles.

The reported value is Hashcat's steady-state device speed, not process wall time.
A nonzero exit status is expected because each run is stopped by ``--runtime``;
the runner therefore validates the emitted status JSON instead of the exit code.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path


PROFILES = {
    "private_photo_vault": {
        "phc": "$argon2id$v=19$m=65536,t=5,p=4$MDEyMzQ1Njc4OWFiY2RlZg$SxThA1szlOYPbx8SHzGC2OhsHPge8Igc3l4096QF9WA",
        "time_cost": 5,
        "memory_cost": 65536,
        "parallelism": 4,
    },
    "threema": {
        "phc": "$argon2id$v=19$m=131072,t=8,p=1$MDEyMzQ1Njc4OWFiY2RlZg$BSYf++UKG4aEn+YPMM4gd/XdFl/hRjdzuEe7AAeXt/0",
        "time_cost": 8,
        "memory_cost": 131072,
        "parallelism": 1,
    },
    "lunacam": {
        "phc": "$argon2id$v=19$m=65536,t=3,p=1$MDEyMzQ1Njc4OWFiY2RlZg$c1yAjEUbeOiPWk0Ox0F9RE5ZSSKigHrWbEm3ETJekYk",
        "time_cost": 3,
        "memory_cost": 65536,
        "parallelism": 1,
    },
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hashcat", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--runtime", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--kernel-accel", type=int)
    parser.add_argument("--mode", choices=(34000, 70000), type=int, default=34000)
    args = parser.parse_args()

    profile = PROFILES[args.profile]
    speeds: list[int] = []
    commands: list[list[str]] = []
    for _ in range(args.repeats):
        command = [
            str(args.hashcat.resolve()),
            "-m", str(args.mode), profile["phc"],
            "-a", "3", "?a?a?a?a?a?a?a?a",
            "--runtime", str(args.runtime),
            "--status", "--status-json", "--status-timer", str(args.runtime),
            "--potfile-disable", "--self-test-disable", "--backend-ignore-opencl",
            "-w", "3", "--quiet",
        ]
        if args.kernel_accel is not None:
            command.extend(["--kernel-accel", str(args.kernel_accel), "--force"])
        completed = subprocess.run(
            command,
            cwd=args.hashcat.resolve().parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        status_samples = re.findall(
            r'"progress"\s*:\s*\[(\d+)\s*,[^\]]+\].*?'
            r'"speed"\s*:\s*(\d+)',
            completed.stdout,
        )
        # The assimilation bridge may emit an initialization-only status with
        # progress=0 and a physically meaningless candidate-feed rate.  Keep
        # only samples measured after at least one Argon2 batch completed.
        matches = [speed for progress, speed in status_samples if int(progress) > 0]
        if not matches:
            raise RuntimeError(
                "Hashcat status JSON did not contain a device speed "
                f"(exit={completed.returncode})\n{completed.stdout}{completed.stderr}"
            )
        speeds.append(int(matches[-1]))
        commands.append(command)

    result = {
        "backend": f"hashcat_7_argon2_mode_{args.mode}",
        "profile": args.profile,
        "parameters": {key: profile[key] for key in ("time_cost", "memory_cost", "parallelism")},
        "runtime_seconds": args.runtime,
        "repeats": args.repeats,
        "kernel_accel": args.kernel_accel,
        "samples_hps": speeds,
        "median_hps": statistics.median(speeds),
        "measurement_boundary": "hashcat_reported_steady_state_device_speed",
        "command": commands[0],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
