# -*- coding: utf-8 -*-
"""``python -m pymiediff``: version, devices, and where to start"""
import sys

import torch

import pymiediff


def _gb(n):
    return "unknown" if n is None else "{:.1f} GB".format(n / 1024**3)


def _cuda_free(i):
    try:
        return torch.cuda.mem_get_info(i)[0]
    except Exception:  # driver issues: still print the rest
        return None


def main():
    """Print the installation summary; returns the exit code."""
    print(
        "pymiediff {} (torch {}, Python {})".format(
            pymiediff.__version__, torch.__version__, sys.version.split()[0]
        )
    )
    print("  installed at {}".format(pymiediff.__path__[0]))
    print("  CPU: {} threads".format(torch.get_num_threads()))
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(
                "  CUDA {}: {}, {} free (use: pmd.Particle(..., device='cuda'))".format(
                    i, torch.cuda.get_device_name(i), _gb(_cuda_free(i))
                )
            )
    else:
        print("  CUDA: not available (computations run on the CPU)")
    try:
        import torchgdm

        print("  torchgdm {}: bridge pymiediff.helper.tg available".format(torchgdm.__version__))
    except ImportError:
        print("  torchgdm: not installed (optional, for pymiediff.helper.tg)")
    print()
    print("Start here:  python -m pymiediff.guide          (overview, a complete example, the traps)")
    print("Topics:      python -m pymiediff.guide topics")
    print("API:         python -m pymiediff.guide api pmd.Particle")
    return 0


if __name__ == "__main__":
    sys.exit(main())
