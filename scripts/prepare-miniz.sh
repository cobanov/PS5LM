#!/usr/bin/env bash
# Sourced by the PS5 build and its host tests. Only the ZIP reader is needed.
# SPDX-License-Identifier: GPL-3.0-or-later
miniz="$root/.deps/miniz-3.1.2"
miniz_flags=(-I "$miniz" -DMINIZ_NO_TIME -DMINIZ_NO_STDIO -DMINIZ_NO_DEFLATE_APIS -DMINIZ_NO_ZLIB_APIS)
mkdir -p "$miniz"
(
    cd "$miniz"
    if [[ ! -f miniz.zip ]]; then
        curl --proto '=https' -fsSL --max-time 60 --retry 2 -o miniz.part \
            https://github.com/richgel999/miniz/releases/download/3.1.2/miniz-3.1.2.zip
        mv miniz.part miniz.zip
    fi
    echo 'f0446d863f9c19926ad9483c523fdc42e42b8d4a6a431d27e09d49c79a140d9a  miniz.zip' | sha256sum -c --quiet
    unzip -oq miniz.zip miniz.c miniz.h LICENSE
)
