#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# The jobs of a workflow run's latest attempt, one per line: name<TAB>status<TAB>conclusion<TAB>id.
# Usage: run_jobs.sh RUN_ID [HEAD_SHA]   (needs GITHUB_REPOSITORY and GH_TOKEN with actions:read / checks:read)
# Reads the run's jobs endpoint. When that fails with anything but a definitive 4xx and HEAD_SHA is given,
# reads the head commit's check runs instead, keeping those of this run (details_url has /actions/runs/RUN_ID/)
# and the newest per name, since a rerun leaves the earlier attempt's check run in place. A check run's id is
# its job id and its name, status and conclusion match the job's. On 12-04 the jobs endpoint of a 61-job run
# answered HTTP 502 for over an hour while the check runs kept working (run 47230734467).
# Exit 0 on success, 1 when both endpoints failed, 3 when the jobs endpoint refused the request (400/401/404/410/422).
set -uo pipefail

run="${1:?usage: run_jobs.sh RUN_ID [HEAD_SHA]}"; sha="${2:-}"; repo="${GITHUB_REPOSITORY:?}"
err="$(mktemp)"; trap 'rm -f "$err"' EXIT

# lint:network-retry-allow every caller polls or loops on a failure (wait_for_jobs.sh, the retry workflow)
if out="$(gh api --paginate "repos/$repo/actions/runs/$run/jobs?per_page=100&filter=latest" \
      --jq '.jobs[] | [.name, .status, (.conclusion // "none"), (.id | tostring)] | @tsv' 2>"$err")"; then
  printf '%s\n' "$out"
  exit 0
fi
if grep -qE 'HTTP (400|401|404|410|422)\b' "$err"; then
  echo "jobs API refused the request: $(head -c 300 "$err" | tr '\n' ' ')" >&2
  exit 3
fi
if [ -z "$sha" ]; then
  echo "jobs API failed: $(head -c 200 "$err" | tr '\n' ' ')" >&2
  exit 1
fi
echo "jobs API failed ($(head -c 160 "$err" | tr '\n' ' ')); reading the check runs of ${sha:0:12} instead" >&2
# lint:network-retry-allow this is the fallback; the caller retries the whole call
if out="$(gh api --paginate "repos/$repo/commits/$sha/check-runs?per_page=100" \
      --jq ".check_runs[] | select((.details_url // \"\") | contains(\"/actions/runs/$run/\"))
            | [.name, .status, (.conclusion // \"none\"), (.id | tostring)] | @tsv" 2>>"$err")" && [ -n "$out" ]; then
  printf '%s\n' "$out" | sort -t$'\t' -k1,1 -k4,4nr | awk -F'\t' '!seen[$1]++'
  exit 0
fi
echo "check-runs API failed too: $(tail -c 200 "$err" | tr '\n' ' ')" >&2
exit 1
