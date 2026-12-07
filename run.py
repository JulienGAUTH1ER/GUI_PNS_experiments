"""Launcher. Run with: python run.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pns_interface.main import main

if __name__ == "__main__":
    main()
