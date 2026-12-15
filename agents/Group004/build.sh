#!/bin/bash
# Builds agents/Group004/hexmcts<EXT_SUFFIX>.so from agents/Group004/cpp/*.cpp.
# Run from the repository root: bash agents/Group004/build.sh
set -e
DIR=agents/Group004
PY=${PYTHON:-python3}
EXT=$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYINC=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['include'])")


if INCLUDES=$("$PY" -m pybind11 --includes 2>/dev/null); then
    echo "pybind11: python package $("$PY" -m pybind11 --version)"
elif echo '#include <pybind11/pybind11.h>' | g++ -std=c++17 -I"$PYINC" -x c++ -fsyntax-only - 2>/dev/null; then
    INCLUDES="-I$PYINC"
    echo "pybind11: system headers"
else
    TMP=$(mktemp -d)
    trap 'rm -rf "$TMP"' EXIT
    "$PY" -m pip install --quiet --target "$TMP" pybind11
    INCLUDES="-I$PYINC -I$TMP/pybind11/include"
    echo "pybind11: downloaded to a temporary folder"
fi

g++ -O2 -std=c++17 -shared -fPIC -fvisibility=hidden -Wall -Wextra \
    $INCLUDES \
    -o "$DIR/hexmcts$EXT" "$DIR"/cpp/*.cpp
echo "built $DIR/hexmcts$EXT"