#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# Usage: release_draft.sh TAG RUN_ID [WAIT_MIN [POLL_SEC]]   (needs GITHUB_REPOSITORY and GH_TOKEN)
# A draft is owned by the run in its body marker (the publish step writes it); a live owner's draft is waited on, not deleted (12-04: two runs of one tag each deleted the other's).
set -uo pipefail

tag="${1:?usage: release_draft.sh TAG RUN_ID [WAIT_MIN [POLL_SEC]]}"; run="${2:?usage: release_draft.sh TAG RUN_ID}"
wait_min="${3:-30}"; poll="${4:-60}"; repo="${GITHUB_REPOSITORY:?}"
. "$(dirname "${BASH_SOURCE[0]}")/net_retry.sh"
err="$(mktemp)"; trap 'rm -f "$err"' EXIT

if ! view="$(gh_retry release view "$tag" --repo "$repo" --json isDraft,body \
      --jq '[.isDraft, ((.body // "") | capture("<!-- unsloth-prebuilt-run: (?<id>[0-9]+) -->").id // "")] | @tsv' 2>"$err")"; then
  if grep -q 'release not found' "$err"; then
    echo create; exit 0
  fi
  echo "release_draft: could not read release $tag: $(tail -c 300 "$err" | tr '\n' ' ')" >&2
  exit 1
fi
draft="${view%%$'\t'*}"; owner="${view#*$'\t'}"
case "$draft" in
  false) echo "release_draft: $tag is already published" >&2; echo published; exit 0 ;;
  true) ;;
  *) echo "release_draft: unexpected release view output '$view'" >&2; exit 1 ;;
esac
if [ -z "$owner" ] || [ "$owner" = "$run" ]; then
  echo "release_draft: draft $tag is marked '${owner}' (this run: $run)" >&2
  echo delete; exit 0
fi

deadline=$(( $(date +%s) + wait_min * 60 ))
while :; do
  if status="$(gh_retry api "repos/$repo/actions/runs/$owner" --jq .status 2>"$err")"; then
    if [ "$status" = completed ]; then
      echo "release_draft: draft $tag belongs to run $owner, which has finished" >&2
      echo delete; exit 0
    fi
  elif grep -qE 'HTTP 404|Not Found' "$err"; then
    echo "release_draft: draft $tag belongs to run $owner, which no longer exists" >&2
    echo delete; exit 0
  else
    status="unknown ($(tail -c 160 "$err" | tr '\n' ' '))"
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "release_draft: draft $tag belongs to run $owner, still $status after ${wait_min} min; not deleting it" >&2
    exit 1
  fi
  echo "release_draft: draft $tag belongs to run $owner ($status); checking again in ${poll}s" >&2
  sleep "$poll"
done
