#!/usr/bin/env bash
# Shared Rust toolchain next to the repo (../.rust), installed without root from the distribution's
# versioned packages (rustc-X.Y, cargo-X.Y, libstd-rust-X.Y[-dev]; Debian/Ubuntu/Mint with apt).
# For shells that cannot see ~/.cargo (e.g. a sandboxed assistant whose home is private): any shell
# that sees the repo's parent folder can use it.
#
#     rust/shared_toolchain.sh install     download and unpack (no root, ~110 MB)
#     eval "$(rust/shared_toolchain.sh env)"   put its cargo and rustc on PATH
#
# rayon needs Rust >= 1.80; RUST_VERSION picks the package version.
set -e
RUST_VERSION="${RUST_VERSION:-1.84}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SHARED="$(cd "$REPO/.." && pwd)/.rust"
LIB="$SHARED/root/usr/lib/rust-$RUST_VERSION"

case "$1" in
    install)
        command -v apt-get >/dev/null || { echo "apt-get not found: install Rust with rustup instead" >&2; exit 1; }
        mkdir -p "$SHARED/debs" "$SHARED/root"
        cd "$SHARED/debs"
        apt-get download "rustc-$RUST_VERSION" "cargo-$RUST_VERSION" "libstd-rust-$RUST_VERSION" \
            "libstd-rust-$RUST_VERSION-dev"
        for d in ./*.deb; do dpkg-deb -x "$d" "$SHARED/root"; done
        PATH="$LIB/bin:$PATH" LD_LIBRARY_PATH="$LIB/lib" "$LIB/bin/cargo" --version
        echo "shared Rust $RUST_VERSION installed in $SHARED"
        ;;
    env)
        [ -x "$LIB/bin/cargo" ] || { echo "no shared toolchain: rust/shared_toolchain.sh install" >&2; exit 1; }
        echo "export PATH=\"$LIB/bin:\$PATH\" CARGO_HOME=\"$SHARED/cargo-home\" LD_LIBRARY_PATH=\"$LIB/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\""
        ;;
    *)
        echo "usage: $0 install|env" >&2
        exit 2
        ;;
esac
