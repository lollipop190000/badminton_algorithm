"""Root-runner adapter; original source remains in topic 15 code/."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from natural_transition import main

if __name__=='__main__':main()
