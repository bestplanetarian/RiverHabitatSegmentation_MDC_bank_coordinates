from pathlib import Path
import os
import sys

from cffi import FFI


SOURCE_DIR = Path(__file__).resolve().parent


def _extra_compile_args():
    if sys.platform == "win32":
        return ["/O2"]
    return ["-O3", "-ffast-math"]


def compile_sniclib():
    os.chdir(SOURCE_DIR)

    ffibuilder = FFI()
    ffibuilder.cdef((SOURCE_DIR / "snic.h").read_text(encoding="utf-8"))

    ffibuilder.set_source(
        "_snic",
        '#include "snic.h"',
        sources=[str(SOURCE_DIR / "snic.c")],
        include_dirs=[str(SOURCE_DIR)],
        extra_compile_args=_extra_compile_args(),
    )

    ffibuilder.compile(verbose=True)


if __name__ == "__main__":
    compile_sniclib()
