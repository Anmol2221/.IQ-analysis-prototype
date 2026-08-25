import sys
from pathlib import Path
import tkinter as tk

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from gui import SignalAnalyzerGUI


def main():
    root = tk.Tk()
    app = SignalAnalyzerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()