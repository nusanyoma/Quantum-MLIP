"""Put ../lib on sys.path so ``import ani_transfer`` works from any cwd."""
import sys
import pathlib

_lib = pathlib.Path(__file__).resolve().parents[1] / "lib"
if str(_lib) not in sys.path:
    sys.path.insert(0, str(_lib))
