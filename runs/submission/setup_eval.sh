#!/usr/bin/env bash
# Sourced by eval.sh. Install an isolated evaluation stack without changing Halo's Python.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset UV_SYSTEM_PYTHON UV_BREAK_SYSTEM_PACKAGES VIRTUAL_ENV HALO_PI_STOCK
export PYTHONPATH="$PWD/recall_agent" HALO_PI_CONTEXT_WINDOW=65536 HALO_PI_MAX_OUTPUT_TOKENS=8192
export OPENAI_API_KEY=EMPTY
# Submission transport can strip the executable bits on the two Pi helpers.
chmod u+x pi-harness/bin/{sandbox,recall}
mode=$(pi-harness/bin/sandbox --probe)
if [[ "$mode" != landlock && "$mode" != uid-drop ]]; then
    echo "Pi requires Landlock or a dedicated Linux instance with uid-drop support." >&2
    exit 1
fi
inputs=(runs/submission/{setup_eval.sh,browser-recall.patch} recall_agent/{uv.lock,pyproject.toml}
        pi-harness/{package*.json,bin/*,extension/*.ts})
key=$(sha256sum "${inputs[@]}" | sha256sum | cut -c1-16)
deps="$PWD/.cache/recall-eval-$key"
export UV_PROJECT_ENVIRONMENT="$deps/venv" PI_NODE="$deps/node/bin/node"
export BROWSER_RECALL_DIR="$deps/browser-recall" PI_HARNESS_DIR="$deps/pi-harness"
export PATH="$deps/venv/bin:$deps/node/bin:$PATH"
export HALO_PLAYWRIGHT_MCP_DIR="$PI_HARNESS_DIR/node_modules/@playwright/mcp"

if [[ ! -f "$deps/ready" ]]; then
    mkdir -p "$deps/node" "$PI_HARNESS_DIR"
    curl -fsSL --retry 3 https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-x64.tar.xz -o "$deps/node.tar.xz"
    echo "680d3f30b24a7ff24b98db5e96f294c0070f8f9078df658da1bce1b9c9873c88  $deps/node.tar.xz" | sha256sum -c -
    tar -xJf "$deps/node.tar.xz" --strip-components=1 -C "$deps/node"
    uv sync --project recall_agent --frozen --extra test --python 3.12
    cp -R pi-harness/{package*.json,bin,extension} "$PI_HARNESS_DIR/"
    npm --prefix "$PI_HARNESS_DIR" ci --no-audit --no-fund
    rev=0d24bb2016ff540e73b07a04df03a187d325241a
    git init -q "$BROWSER_RECALL_DIR"
    git -C "$BROWSER_RECALL_DIR" fetch --depth 1 https://github.com/kdcyberdude/browser-recall.git "$rev"
    git -C "$BROWSER_RECALL_DIR" checkout --quiet --detach "$rev"
    patch="$PWD/runs/submission/browser-recall.patch"
    if ! git -C "$BROWSER_RECALL_DIR" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$BROWSER_RECALL_DIR" apply "$patch"
    fi
    # The Node archive includes matching headers for the native SQLite module.
    npm_config_nodedir="$deps/node" npm --prefix "$BROWSER_RECALL_DIR" ci --no-audit --no-fund
    python -m playwright install --only-shell chromium
    touch "$deps/ready"
fi

if [[ "$mode" == uid-drop ]]; then
    chmod 700 "$deps"
    # The episode uid must see only public runtime code, never the private checkout.
    PI_HARNESS_DIR="$PWD/pi-harness" python - <<'PY'
from recall_agent.harness.pi_agent import uid_drop_leaks
if uid_drop_leaks(65534):
    raise SystemExit("Use a private checkout and home on the dedicated uid-drop host. See runs/submission/README.txt.")
PY
    public="/opt/recall-runtime-$key"
    if [[ ! -x "$public/bin/node" ]]; then
        install -d -m 755 "$public/bin" "$public/node_modules"
        cp -R "$PI_HARNESS_DIR"/node_modules/{@playwright,playwright,playwright-core} "$public/node_modules/"
        chmod -R a+rX "$public/node_modules"
        install -m 755 "$PI_NODE" "$public/bin/node"
    fi
    export PI_NODE="$public/bin/node" HALO_PLAYWRIGHT_MCP_DIR="$public/node_modules/@playwright/mcp"
fi
