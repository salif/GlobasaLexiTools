#!/usr/bin/env bash
# Build the Rust extension rust/globasa_fast into the repo venv (called by ./setup.sh --fast and
# make -C print_script rust). Uses cargo from PATH (e.g. rustup); without one, the shared toolchain in
# ../.rust (rust/shared_toolchain.sh), installed on first use. Works from a conda shell too.
set -e
cd "$(dirname "$0")/.."
if ! command -v cargo >/dev/null 2>&1; then
    if ! rust/shared_toolchain.sh env >/dev/null 2>&1; then
        echo "cargo not found: installing the shared toolchain (rust/shared_toolchain.sh)"
        rust/shared_toolchain.sh install
    fi
    eval "$(rust/shared_toolchain.sh env)"
    echo "using the shared toolchain: $(cargo --version)"
fi
venv/bin/python -m pip install --quiet -r requirements-fast.txt
# always into the repo venv (maturin refuses VIRTUAL_ENV together with CONDA_PREFIX)
env -u CONDA_PREFIX VIRTUAL_ENV="$PWD/venv" venv/bin/maturin develop --release -m rust/globasa_fast/Cargo.toml
venv/bin/python -c "import globasa_fast" && echo "globasa_fast installed"
