# src/inflation21/build.py
from pathlib import Path
import subprocess
from setuptools.command.build_py import build_py as _build_py


class BuildClassWithMake(_build_py):
    """Run `make clean && make` inside inflation21/class before normal build_py."""

    def run(self):
        print("Running make in inflation21/class...")
        class_dir = Path(__file__).parent / "class"

        # ----- your hand-typed commands ---------
        subprocess.check_call(["make", "clean"], cwd=class_dir)
        subprocess.check_call(["make"], cwd=class_dir)
        print("✓  CLASS made successfully")
        # ----------------------------------------

        # continue with the normal Python build
        super().run()

