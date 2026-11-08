"""Explicit T055 entry point; importing or --help never launches work."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.t055.study import main

if __name__=='__main__':main()
