# Prepended to model-written code. Libraries are imported first, then dangerous capabilities are disabled.
import math, cmath, fractions, decimal, statistics, itertools, functools, collections  # noqa
import numpy, numpy as np  # noqa
import scipy, scipy.constants, scipy.optimize, scipy.integrate, scipy.interpolate, scipy.special, scipy.stats  # noqa
import sympy, sympy as sp  # noqa
import builtins as _b, os as _os, sys as _s
_open = _b.open
def _safe_open(f, mode="r", *a, **k):
    if any(c in str(mode) for c in "wax+"):
        raise PermissionError("sandbox: file writes are disabled")
    return _open(f, mode, *a, **k)
_b.open = _safe_open
import io as _io
_io.open = _safe_open
def _blocked(*a, **k):
    raise PermissionError("sandbox: operation disabled")
for _n in ["system", "remove", "unlink", "rmdir", "removedirs", "rename", "replace", "mkdir", "makedirs", "kill",
           "popen", "startfile", "chmod", "chdir", "execv", "execve", "spawnl", "spawnv", "truncate", "symlink", "link"]:
    if hasattr(_os, _n):
        setattr(_os, _n, _blocked)
for _m in ["subprocess", "socket", "shutil", "ctypes", "multiprocessing", "urllib", "http", "requests", "asyncio", "tempfile"]:
    _s.modules[_m] = None
del _b, _os, _s, _n, _m, _io
