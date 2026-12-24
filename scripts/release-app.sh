#!/usr/bin/env bash
# Packages the built app for a release: build/release/ps5lm-app-v<version>.zip
# holding the app's title folder (PPSA99575), plus its sha256. The version comes from
# ps5/app/version.hpp; the git tag is v<version>.
#
#   scripts/build-app.sh && scripts/release-app.sh
#
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
version=$(sed -n 's/^#define PS5LM_VERSION "\(.*\)"$/\1/p' "$root/ps5/app/version.hpp")
title=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["titleId"])' "$root/ps5/app/sce_sys/param.json")
app="$root/build/app-ps5/title/$title"
out="$root/build/release"
zip="$out/ps5lm-app-v$version.zip"

[ -f "$app/eboot.bin" ] || { echo "release-app: build it first (scripts/build-app.sh)" >&2; exit 1; }
grep -q "^## \[$version\]" "$root/CHANGELOG.md" || { echo "release-app: CHANGELOG.md has no [$version] entry" >&2; exit 1; }
# The console compares contentVersion (NN.NNN.NNN) to tell an installed copy is
# outdated: major+1, minor, patch, so 0.8.2 ships as 01.008.002.
IFS=. read -r major minor patch <<< "$version"
content=$(printf '%02d.%03d.%03d' $((major + 1)) "$minor" "$patch")
grep -q "\"contentVersion\": \"$content\"" "$root/ps5/app/sce_sys/param.json" ||
    { echo "release-app: set contentVersion to $content in ps5/app/sce_sys/param.json" >&2; exit 1; }
# Reject stale staging directories before replacing an existing archive.
cmp "$root/ps5/app/sce_sys/param.json" "$app/sce_sys/param.json" || {
    echo "release-app: staged param.json differs from source; rebuild the app" >&2; exit 1;
}
for file in eboot.bin sce_module/libc.prx; do
    [ -s "$app/$file" ] && [ -x "$app/$file" ] || {
        echo "release-app: missing or non-executable $file; rebuild the app" >&2; exit 1;
    }
done
mkdir -p "$out"
rm -f "$zip"
(cd "$(dirname "$app")" && zip -qr -X "$zip" "$title")
python3 - "$zip" "$title" <<'PY'
import stat, sys, zipfile

with zipfile.ZipFile(sys.argv[1]) as archive:
    for name in ("eboot.bin", "sce_module/libc.prx"):
        entry = archive.getinfo(f"{sys.argv[2]}/{name}")
        if stat.S_IMODE(entry.external_attr >> 16) != 0o755:
            raise SystemExit(f"release-app: expected mode 755 on {name}")
    corrupt = archive.testzip()
    if corrupt:
        raise SystemExit(f"release-app: corrupt file {corrupt}")
PY
(cd "$out" && sha256sum "$(basename "$zip")" > "$(basename "$zip").sha256")
echo "release-app: $zip ($(du -h "$zip" | cut -f1))"
cat "$zip.sha256"
