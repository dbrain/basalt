#!/bin/bash
# tools/fork/stack.sh: the state of the upstream pull requests in tools/fork/stack.txt, on the checked-out branch. A line not
# merged yet is merged as one commit of its own; a conflict stops it: resolve, git commit, run it again (git rerere is on).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git config rerere.enabled true
git fetch -q upstream main
echo "upstream main: $(git rev-list --count HEAD..upstream/main) commits not in here"
while read -r n sha why; do
    [[ -z "$n" || "$n" == \#* ]] && continue
    git fetch -q --force upstream "pull/$n/head:refs/pr/$n"
    full=$(git rev-parse "$sha^{commit}") now=$(git rev-parse "refs/pr/$n") note=""
    [ "$full" = "$now" ] || note="; the PR has moved to $(git rev-parse --short "$now")"
    if [ -n "$(git log -1 --format=%h --grep="(#$n)" upstream/main)" ] || git merge-base --is-ancestor "$now" upstream/main; then
        echo "#$n: MERGED UPSTREAM, drop it: $why"; continue
    fi
    if git merge-base --is-ancestor "$full" HEAD; then echo "#$n: carried$note"; continue; fi
    git merge -q --no-ff -m "stack: upstream #$n ($sha): $why" "$full"
    echo "#$n: merged now$note"
done < tools/fork/stack.txt
