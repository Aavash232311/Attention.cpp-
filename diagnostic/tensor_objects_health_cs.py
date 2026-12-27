#!/usr/bin/env python3
"""Run the C# leak diagnostic in three modes and plot VRAM, RAM and GC activity."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PROJECT = Path("/home/avash/Documents/cuda/src/ManagedEngine/ManagedEngineSln/ManagedEngineProj")
import os

DOTNET_DIR = Path.home() / ".dotnet"
os.environ["DOTNET_ROOT"] = str(DOTNET_DIR)
os.environ["PATH"] = f"{DOTNET_DIR}{os.pathsep}{os.environ['PATH']}"
MODES = ["none", "scope", "using"]
COLORS = {"none": "tab:blue", "scope": "tab:orange", "using": "tab:green"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=100)
    args = ap.parse_args()

    subprocess.run(["dotnet", "build", "-c", "Release",
                    "-p:StartupObject=ManagedEngineProj.LeakDiagnostic"],
                   cwd=PROJECT, check=True)

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    for mode in MODES:
        out = HERE / f"leak_{mode}.csv"
        out.unlink(missing_ok=True)
        code = subprocess.run(
            ["dotnet", "run", "-c", "Release", "--no-build", "--",
             "diag", mode, str(out), str(args.iterations)],
            cwd=PROJECT,
        ).returncode

        rows = list(csv.DictReader(out.open())) if out.exists() else []
        if not rows:
            print(f"[{mode}] no data (exit code {code})", file=sys.stderr)
            continue
        if any(int(r["vram_mib"]) < 0 for r in rows):
            print(f"[{mode}] nvidia-smi did not list the process; VRAM values are invalid")
            continue

        loop = [r for r in rows if r["phase"] != "after_gc"]
        x = [int(r["iteration"]) for r in loop]
        color = COLORS[mode]
        for ax, key in zip(axes, ["vram_mib", "rss_mib", "gc_count"]):
            ax.plot(x, [float(r[key]) for r in loop], label=mode, color=color)

        base = int(rows[0]["vram_mib"])
        peak = max(int(r["vram_mib"]) for r in rows)
        msg = f"[{mode}] exit={code} baseline={base} MiB peak={peak} MiB"
        if rows[-1]["phase"] == "after_gc":
            end = int(rows[-1]["vram_mib"])
            last_loop_vram = int(loop[-1]["vram_mib"])
            axes[0].plot(
                [x[-1], int(rows[-1]["iteration"])],
                [last_loop_vram, end],
                linestyle="--",
                color=color,
            )
            axes[0].scatter([x[-1]], [end], marker="x", s=80, color=color)
            msg += f" after_gc={end} MiB (retained {end - base} MiB)"
        else:
            msg += " (stopped early, possibly out of memory)"
        print(msg)

    for ax, title in zip(axes, ["VRAM (MiB), x = after forced GC", "Process RAM (MiB)", "GC count"]):
        ax.set_title(title)
        ax.grid(alpha=0.3)
        if ax.lines:
            ax.legend()
    axes[-1].set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(HERE / "leak_report.png", dpi=130)
    print(f"Plot saved to {HERE / 'leak_report.png'}")


if __name__ == "__main__":
    main()
