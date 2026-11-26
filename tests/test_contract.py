"""Contract checks that span files: one encode(), BLUE transpose round trip, imports, threads."""
import ast
import os
import subprocess
import sys

import numpy as np
import pytest

from tests.conftest import ROOT, import_or_skip

GROUP_DIR = os.path.join(ROOT, "agents", "Group004")


def py_files():
    for d, _, files in os.walk(GROUP_DIR):
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(d, f)


MODULES = sorted(
    "agents." + os.path.relpath(p, os.path.join(ROOT, "agents")).replace(os.sep, ".")[:-3]
    for p in py_files()
)
KNOWN_BROKEN = {
    "agents.Group004.inference": "imports bare 'trainer'/'mcts' and builds a Trainer at import",
    "agents.Group004.training.selfplay": "imports agents.GroupXYZ.game / mcts.search which do not exist",
    "agents.Group004.training.coach": "imports Arena, MCTS, training.Trainer, training.ReplayBuffer which do not exist",
}


@pytest.mark.parametrize("module", [
    pytest.param(m, marks=pytest.mark.xfail(strict=True, reason=KNOWN_BROKEN[m])) if m in KNOWN_BROKEN else m
    for m in MODULES
])
def test_module_imports_from_repo_root(module):
    r = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


def test_no_input_calls():
    for p in py_files():
        tree = ast.parse(open(p, encoding="utf-8").read())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "input"]
        assert not calls, p


@pytest.mark.xfail(strict=True, reason="the only encoder is inference.encode_board(game); contract wants exactly one encode(board, player)")
def test_exactly_one_encode():
    defs = []
    for p in py_files():
        for node in ast.walk(ast.parse(open(p, encoding="utf-8").read())):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("encode"):
                defs.append((p, node.name))
    assert [d[1] for d in defs] == ["encode"], defs


def _encode():
    return import_or_skip("agents.Group004.inference", names=("encode",)).encode


def test_encode_red_planes():
    encode = _encode()
    n = 5
    b = np.zeros((n, n), np.int8)
    b[1, 3], b[2, 0] = 1, 2
    x = np.asarray(encode(b, 1))
    assert x.shape == (3, n, n) and x.dtype == np.float32
    assert x[0, 1, 3] == 1 and x[1, 2, 0] == 1 and np.all(x[2] == 1)


def test_encode_blue_transposes():
    encode = _encode()
    n = 5
    b = np.zeros((n, n), np.int8)
    b[1, 3], b[2, 0] = 2, 1  # BLUE stone at (1,3), RED stone at (2,0)
    x = np.asarray(encode(b, 2))
    assert x[0, 3, 1] == 1 and x[0].sum() == 1  # own plane, transposed
    assert x[1, 0, 2] == 1 and x[1].sum() == 1
    assert np.all(x[2] == 1)


def test_policy_decodes_back_for_blue():
    inf = import_or_skip("agents.Group004.inference", names=("encode", "decode_policy"))
    n = 5
    p = np.zeros(n * n, np.float32)
    p[3 * n + 1] = 1.0  # mass at encoded (3, 1)
    out = np.asarray(inf.decode_policy(p, 2, n)).reshape(n, n)
    assert out[1, 3] == 1.0


@pytest.mark.xfail(strict=True, reason="nothing calls torch.set_num_threads; default can exceed the 8 CPUs given in marking")
def test_agent_sets_torch_threads():
    src = "".join(open(p, encoding="utf-8").read() for p in py_files())
    assert "set_num_threads" in src
