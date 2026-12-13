#!/bin/sh
# Project setup for macOS and Linux:  ./setup.sh
# Installs uv if needed, then the project's packages, then walks through the
# data, cleaning and checks (scripts/install.py). Safe to run again.
set -e
cd "$(dirname "$0")"

echo "== Installing uv and the project's packages =="
if ! command -v uv >/dev/null 2>&1; then
    for dir in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
        [ -x "$dir/uv" ] && PATH="$dir:$PATH"
    done
fi
if ! command -v uv >/dev/null 2>&1; then
    printf "  ? uv (the tool that installs Python and the packages) isn't installed. Install it now? [Y/n] "
    read -r answer || answer=""
    case "$answer" in
        [nN]*) echo "  See https://docs.astral.sh/uv/ to install it yourself, then run setup again."; exit 1 ;;
    esac
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
fi
echo "  [ok] $(uv --version)"

uv sync
exec uv run python scripts/install.py "$@"
