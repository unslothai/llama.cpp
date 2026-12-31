#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# git merge driver, set by additive_merge.merge_args(): %O %A %B %L %S %X %Y %P. Without marks in the file it is what git does itself.
if grep -qF 'SPDX-SnippetBegin' "$1" "$2" "$3"; then
    exec python3 "$(dirname "$0")/additive_merge.py" --driver "$@"
fi
git merge-file --diff-algorithm=histogram --marker-size="$4" -L "$6" -L "$5" -L "$7" "$2" "$1" "$3" 2> /dev/null
rc=$?
# git before 2.44 does not know the option
[ $rc != 129 ] || { git merge-file --marker-size="$4" -L "$6" -L "$5" -L "$7" "$2" "$1" "$3"; rc=$?; }
exit $rc
