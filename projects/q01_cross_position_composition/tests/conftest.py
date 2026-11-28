import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
# repo root (for jspace / jlens) when run from ~/mechinterp
sys.path.insert(1, os.getcwd())
