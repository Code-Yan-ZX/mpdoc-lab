"""Run the durable T053 standing judge (explicit command only)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.t053.judge import main


if __name__ == '__main__': main()
