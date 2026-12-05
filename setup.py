"""Check that the vendored SAM3 package data is present when building."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        vocabulary = Path(__file__).parent / "vendor/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
        if not vocabulary.is_file():
            raise FileNotFoundError(
                "Initialize SAM3 before building: git submodule update --init --recursive"
            )
        super().run()


setup(cmdclass={"build_py": BuildPy})
