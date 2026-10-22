"""Use the unchanged owned-runtime implementation for isolated T029_r2.

The recovery plan reserves only the remaining per-card occupancy allowance;
the interrupted parent's history remains at its original path.
"""
from pathlib import Path
from src.t029 import runtime

runtime.OUT = Path(__file__).resolve().parents[2] / 'research/results/T029_r2'


if __name__ == '__main__':
    runtime.main()
