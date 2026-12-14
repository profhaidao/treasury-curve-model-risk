"""Shared fixtures: load the source modules by path (no package installation needed)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SRC / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='session')
def mc():
    return _load('monotone_convex')


@pytest.fixture(scope='session')
def cv():
    return _load('curve_validation')


@pytest.fixture(scope='session')
def px():
    return _load('paper_experiments')


@pytest.fixture(scope='session')
def panel(cv, tmp_path_factory):
    out = cv.Output(tmp_path_factory.mktemp('load'), [], [])
    wide, _ = cv.load_inputs(ROOT / 'data' / 'raw', '2026-10-08', out)
    return wide
