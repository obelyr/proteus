#!/usr/bin/env bash
# Reproducibly fetch the vendored forks at their pinned SHAs (see vendor/PINS.md).
# vendor/ is gitignored; run this after cloning Proteus, then `uv sync`.
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_TERMINAL_PROMPT=0

clone_pinned() {
  local url="$1" dir="$2" sha="$3"
  if [ -d "$dir/.git" ]; then echo "skip (exists): $dir"; return; fi
  echo "Cloning $url -> $dir @ $sha"
  git clone "$url" "$dir"
  git -C "$dir" checkout --quiet "$sha"
}

clone_pinned https://github.com/OpenHands/software-agent-sdk.git vendor/agent-sdk 1a923ac8031c6bdbdf7676eaa6b90b393f21fc52
clone_pinned https://github.com/anthropics/skills.git              vendor/skills    da20c92503b2e8ff1cf28ca81a0df4673debdbf7

# Outer-loop optimizer — needed only at Milestone F2. Uncomment then:
# clone_pinned https://github.com/stanford-iris-lab/meta-harness.git vendor/meta-harness 95175f70c758dd1145b395edfe8b67e6f9d80fbd

echo "Done. Next: uv sync   (add --extra ui for the chat UI at Phase B6)"
