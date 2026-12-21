#!/usr/bin/env bash
# Applies to a git tree each patch that is not in it yet, in the order given.
#
#   scripts/apply-patches.sh TREE PATCH...
#
# A patch is in the tree when it reverses cleanly. But a later patch can change
# the lines beside an earlier one's (patches/fleet/0009 adds its RPC command
# right after the one 0006 added), and then the earlier patch no longer reverses
# although it is applied, and applying it again fails. So this remembers, in the
# tree's git directory, which patches it applied and the state it left the tree
# in (including untracked file contents). While the tree is still in that state
# matching patches are skipped; if patches were edited, reordered, or removed,
# the tree resets cleanly before re-applying; a tree edited manually since is
# checked patch by patch without clobbering user changes.
set -euo pipefail
tree=${1:?usage: apply-patches.sh TREE PATCH...}
shift
stamp="$(git -C "$tree" rev-parse --absolute-git-dir)/ps5lm-patches"
abspath() {
    printf '%s/%s\n' "$(cd -- "$(dirname -- "$1")" && pwd)" "$(basename -- "$1")"
}
state() {
    {
        git -C "$tree" status --porcelain
        git -C "$tree" diff
        while IFS= read -r -d '' f; do
            printf '%s\0' "$f"
            git -C "$tree" hash-object -- "$f"
        done < <(git -C "$tree" ls-files -z --others --exclude-standard)
    } | git hash-object --stdin
}
patches=()
desired=""
for patch in "$@"; do
    [ -e "$patch" ] || continue
    abs=$(abspath "$patch")
    patches+=("$abs")
    desired+="$(git hash-object "$abs")"$'\n'
done
desired_trimmed=${desired%$'\n'}
known=""
if [ -f "$stamp" ] && [ "$(head -n 1 "$stamp")" = "$(state)" ]; then
    known=$(tail -n +2 "$stamp")
    if [ "$known" = "$desired_trimmed" ]; then
        exit 0
    fi
    # Append-only growth keeps existing files and timestamps intact for Ninja;
    # any edit, reorder, or removal resets the pristine patched tree cleanly.
    if [ -n "$known" ] && [ "${desired_trimmed#"$known"$'\n'}" != "$desired_trimmed" ]; then
        :
    else
        rm -f "$stamp"
        git -C "$tree" reset -q --hard HEAD
        git -C "$tree" clean -q -fd
        known=""
    fi
fi
applied=""
for patch in "${patches[@]}"; do
    sum=$(git hash-object "$patch")
    if ! grep -qx "$sum" <<<"$known"; then
        git -C "$tree" apply --reverse --check "$patch" 2>/dev/null || git -C "$tree" apply "$patch"
    fi
    applied+="$sum"$'\n'
done
{ state; printf '%s' "$applied"; } > "$stamp"
