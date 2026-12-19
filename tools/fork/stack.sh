#!/bin/bash
# tools/fork/stack.sh [BASE [BRANCH]]: rebuild the stack branch (kob-stack) from BASE (origin/main): each pull request of
# tools/fork/stack.txt as its own merge commit, then our own commits that need them (kob-on-stack-base..kob-on-stack).
# A conflict stops it: resolve, git add, git commit, then the same command with CONTINUE=1. git rerere replays a resolution.
set -euo pipefail
base=${1:-origin/main} branch=${2:-kob-stack}
cd "$(git rev-parse --show-toplevel)"
git config rerere.enabled true
git config rerere.autoupdate true
list=$(git show "$base:tools/fork/stack.txt")
[ -n "${CONTINUE:-}" ] || git checkout -q -B "$branch" "$base"
while read -r n sha why; do
    [[ -z "$n" || "$n" == \#* ]] && continue
    git fetch -q --force upstream "pull/$n/head:refs/pr/$n"
    full=$(git rev-parse "$sha^{commit}")
    [ "$full" = "$(git rev-parse "refs/pr/$n")" ] || echo "note: #$n has moved past $sha"
    if git merge-base --is-ancestor "$full" HEAD; then echo "#$n: in"; continue; fi
    if ! git merge -q --no-ff -m "stack: upstream #$n ($sha): $why" "$full"; then
        if [ -z "$(git diff --name-only --diff-filter=U)" ]; then git commit -q --no-edit   # rerere resolved it
        else echo "#$n conflicts:"; git diff --name-only --diff-filter=U; exit 1; fi
    fi
    echo "#$n: merged"
done <<< "$list"
if [ -z "${CONTINUE:-}" ] && git rev-parse -q --verify kob-on-stack >/dev/null; then
    git cherry-pick kob-on-stack-base..kob-on-stack
fi
