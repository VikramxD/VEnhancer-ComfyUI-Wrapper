#!/usr/bin/env bash
# Copies the third-party skills into .claude/ from the commits below.
# To update: change a commit, run this from anywhere, read the diff, commit it.
set -euo pipefail

PSTACK_REPO=https://github.com/cursor/plugins
PSTACK_COMMIT=3f7f415a493a0d5d42c8a178469f0146e8e7f6a1
MATT_REPO=https://github.com/mattpocock/skills
MATT_COMMIT=688f28b1fffc493a91d0d92f4a41ec1a8a853194

PSTACK_SKILLS=(
  architect arena benchmark-checklist blast-radius correct create-verification-skill
  figure-it-out how in-your-own-words interrogate maintain-verification-skill
  no-comments poteto-mode recall reflect reframe sharpen show-me-your-work swarm
  technical-writing unslop why
)
MATT_SKILLS=(
  engineering/codebase-design engineering/diagnosing-bugs engineering/domain-modeling
  engineering/grill-with-docs engineering/implement engineering/implement-spec
  engineering/improve-codebase-architecture engineering/prototype engineering/research
  engineering/setup-matt-pocock-skills engineering/tdd engineering/to-spec
  engineering/to-tickets engineering/triage engineering/wayfinder
  productivity/grill-me productivity/grilling productivity/handoff
)

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

checkout() { # repo commit folder
  git init -q "$3"
  git -C "$3" fetch -q --depth 1 "$1" "$2"
  git -C "$3" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
copy_skill() { # source folder
  rm -rf "$here/skills/$(basename "$1")"
  cp -R "$1" "$here/skills/"
}

checkout "$PSTACK_REPO" "$PSTACK_COMMIT" "$tmp/pstack"
checkout "$MATT_REPO" "$MATT_COMMIT" "$tmp/matt"
mkdir -p "$here"/{skills,agents,docs/harness,licenses}

pstack="$tmp/pstack/harness/pstack/claude-code" # upstream's own Claude Code build
for skill in "${PSTACK_SKILLS[@]}"; do copy_skill "$pstack/skills/$skill"; done
for skill in "$pstack"/skills/principle-*; do copy_skill "$skill"; done
cp "$pstack"/agents/{poteto-agent,comment-sicko}.md "$here/agents/"
cp "$pstack/docs/harness/claude-code.md" "$here/docs/harness/"
cp "$pstack/LICENSE" "$here/licenses/pstack-LICENSE"

for skill in "${MATT_SKILLS[@]}"; do copy_skill "$tmp/matt/skills/$skill"; done
cp "$tmp/matt/LICENSE" "$here/licenses/mattpocock-skills-LICENSE"
