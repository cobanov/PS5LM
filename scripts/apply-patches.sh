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
# checked patch by patch without clobbering user changes. Such a tree is marked
# "edited" in the stamp: a reset would delete those edits, so when the patches
# change this stops and says so instead.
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
edited=""
stamped=""
[ ! -f "$stamp" ] || read -r stamped edited < "$stamp" || true  # an empty stamp is no stamp
if [ -n "$stamped" ] && [ "$stamped" = "$(state)" ]; then
    known=$(tail -n +2 "$stamp")
    if [ "$known" = "$desired_trimmed" ]; then
        exit 0
    fi
    # Append-only growth keeps existing files and timestamps intact for Ninja;
    # any edit, reorder, or removal resets the pristine patched tree cleanly.
    if [ -n "$known" ] && [ "${desired_trimmed#"$known"$'\n'}" != "$desired_trimmed" ]; then
        :
    elif [ -n "$edited" ]; then
        cat >&2 <<EOF
apply-patches: $tree was edited by hand and the patches changed since.
Applying them again would delete those edits, so nothing was changed. Save them first, for example:
  git -C "$tree" diff > edits.diff    # new files: git -C "$tree" status
then reset the tree and run this again:
  git -C "$tree" reset --hard && git -C "$tree" clean -fd
EOF
        exit 1
    else
        rm -f "$stamp"
        git -C "$tree" reset -q --hard HEAD
        git -C "$tree" clean -q -fd
        known=""
    fi
elif [ -n "$(git -C "$tree" status --porcelain)" ]; then
    edited=edited
else
    edited=""
fi
applied=""
for patch in "${patches[@]}"; do
    sum=$(git hash-object "$patch")
    if ! grep -qx "$sum" <<<"$known"; then
        git -C "$tree" apply --reverse --check "$patch" 2>/dev/null || git -C "$tree" apply "$patch"
    fi
    applied+="$sum"$'\n'
done
{ printf '%s%s\n' "$(state)" "${edited:+ $edited}"; printf '%s' "$applied"; } > "$stamp"
