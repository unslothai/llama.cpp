#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# Prune superseded ccache generations, and the caches of finished branches, from this
# repository's Actions cache.
#
# Entries are immutable, so every run writes a NEW cache per (backend, os, profile) and
# restore-keys returns only the newest match: older generations are landfill. At the repo limit
# GitHub evicts by its own LRU and can take a LIVE cache; a partial cache is worse than none
# (a cache capped to 30% of need hit 14.2% and cost a 204-minute build instead of 54).
#
# Runs after `resolve` and again after publish. One generation per prefix is safe at run start
# because the prefix restore only returns the newest entry; peak usage during a run is
# old + new. Keys that are not ccache-* are reported, never touched, unless their branch is finished.
#
# Finished branches: a run reads the caches of its own branch and of the default branch (a pull
# request also those of its base), nothing else. Once every pull request of a branch is closed and
# no run is left on it, its caches are dead weight that pushes the default branch's towards GitHub's
# LRU (2026-12-27: 235 of 285 entries, 80 of 102 GB, from five finished release branches). Kept in
# any doubt: the default branch, this run's own ref, an unfinished run, an open pull request from or
# into the branch, a branch that exists and never had a pull request, an API error.
#
# Usage: prune_ccache.sh [--keep N] [--limit-gb N] [--dry-run]
#   GH_TOKEN with actions:write and pull-requests:read on GITHUB_REPOSITORY; writes
#   GITHUB_STEP_SUMMARY if set.
set -euo pipefail

KEEP=1; LIMIT_GB=100; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --keep) KEEP="$2"; shift 2 ;;
    --limit-gb) LIMIT_GB="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$KEEP" in [1-9]|[1-9][0-9]) ;; *) echo "invalid --keep $KEEP" >&2; exit 2 ;; esac

# gh_retry: 3 retries, 15/30/60 s apart; a 404 on an already-deleted entry is answered at once.
# shellcheck source-path=SCRIPTDIR source=net_retry.sh
. "$(dirname "$(readlink -f "$0")")/net_retry.sh"

repo="${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
tmp="$(mktemp -d)"
all="$tmp/caches.tsv"
gh_retry api --paginate "repos/$repo/actions/caches?per_page=100" \
  -q '.actions_caches[] | "\(.id)\t\(.created_at)\t\(.size_in_bytes)\t\(.ref)\t\(.version)\t\(.key)"' > "$all" || true

gib() { awk -v b="${1:-0}" 'BEGIN { printf "%.1f", b / 1073741824 }'; }
total=$(awk -F'\t' '{s+=$3} END {printf "%d", s+0}' "$all")
cc_total=$(awk -F'\t' '$6 ~ /^ccache-/ {s+=$3} END {printf "%d", s+0}' "$all")
sc_total=$(awk -F'\t' '$6 !~ /^ccache-/ {s+=$3} END {printf "%d", s+0}' "$all")
sc_count=$(awk -F'\t' '$6 !~ /^ccache-/' "$all" | grep -c . || true)
echo "$(grep -c . "$all" || true) caches, $(gib "$total") GiB total: ccache $(gib "$cc_total") GiB, other (sccache etc.) $(gib "$sc_total") GiB in $sc_count entries"

freed=0
# drop ID SIZE LABEL: delete one entry, or say so in a dry run. </dev/null or gh eats the caller's
# loop input and the sweep stops after one.
drop() {
  if [ "$DRY" = 1 ]; then
    echo "would delete $1 ($(gib "$2") GiB) $3"
  elif ! gh_retry api -X DELETE "repos/$repo/actions/caches/$1" --silent < /dev/null 2>/dev/null; then
    return 1
  fi
  freed=$(( freed + $2 ))
}

# finished REF: 0 = nobody can read this ref's caches again, 1 = keep, 2 = GitHub did not answer.
finished() {
  local states name
  case "$1" in
    refs/pull/*)
      name="${1#refs/pull/}"
      states="$(gh_retry api "repos/$repo/pulls/${name%%/*}" -q .state < /dev/null)" || return 2
      [ "$states" = closed ] ;;
    refs/heads/*)
      name="${1#refs/heads/}"
      grep -qxF -- "$name" "$tmp/active" && return 1
      # -f, not a query string: a branch name may hold any of / # & +.
      states="$(gh_retry api -X GET "repos/$repo/pulls" -f state=open -f base="$name" -q '.[].state' < /dev/null)" || return 2
      [ -z "$states" ] || return 1
      states="$(gh_retry api -X GET "repos/$repo/pulls" -f state=all -f head="${repo%%/*}:$name" -q '.[].state' < /dev/null)" || return 2
      if [ -n "$states" ]; then ! grep -qx open <<< "$states"; return; fi
      # Never had a pull request: finished only when the branch itself is gone.
      states="$(gh_retry api -X GET "repos/$repo/git/matching-refs/heads/$name" -q '.[].ref' < /dev/null)" || return 2
      ! grep -qxF -- "$1" <<< "$states" ;;
    *) return 1 ;;
  esac
}

default="$(gh_retry api "repos/$repo" -q .default_branch)" || default=""
ok=1; : > "$tmp/active"; : > "$tmp/dead"
for s in in_progress queued waiting pending requested; do
  gh_retry api --paginate "repos/$repo/actions/runs?status=$s&per_page=100" -q '.workflow_runs[].head_branch' >> "$tmp/active" || ok=0
done
branches=0; branch_freed=0
if [ -n "$default" ] && [ "$ok" = 1 ]; then
  cut -f4 "$all" | sort -u > "$tmp/refs"
  while IFS= read -r ref; do
    case "$ref" in ""|"refs/heads/$default"|"${GITHUB_REF:-}") continue ;; esac
    finished "$ref" && rc=0 || rc=$?
    # Without an answer the remaining refs would each wait through the retries as well.
    if [ "$rc" = 2 ]; then echo "::warning::could not read the pull requests of $ref; finished branches are left for the next run"; break; fi
    [ "$rc" = 0 ] && printf '%s\n' "$ref" >> "$tmp/dead"
  done < "$tmp/refs"
else
  echo "::warning::could not read the default branch or the unfinished runs; finished branches are left for the next run"
fi
while IFS= read -r ref; do
  n=0; size0=$freed
  while IFS=$'\t' read -r id size key; do
    drop "$id" "$size" "$ref $key" && n=$(( n + 1 ))
  done < <(awk -F'\t' -v r="$ref" '$4 == r {print $1 "\t" $3 "\t" $6}' "$all")
  branches=$(( branches + 1 ))
  echo "finished branch ${ref#refs/heads/}: $n caches, $(gib $(( freed - size0 ))) GiB"
done < "$tmp/dead"
branch_freed=$freed

# Group by restore prefix: the key minus -<tag>- and -<run id>-<attempt>. The ROCm toolchain
# version stays in because the restore prefix has it: a rocm_version=latest dispatch before the
# weekly nightly would otherwise leave only a cache the weekly legs cannot restore (retired
# toolchains age out via GitHub's 7-day expiry). Per (ref, version) too: a branch cannot restore a sibling's cache.
grouped="$tmp/grouped.tsv"; : > "$grouped"
while IFS=$'\t' read -r id created size ref ver key; do
  [ -z "${id:-}" ] && continue
  case "$key" in ccache-*) ;; *) continue ;; esac
  grep -qxF -- "$ref" "$tmp/dead" && continue
  pre="$(printf '%s' "$key" | sed -E 's/-[0-9]+-[0-9]+$//; s/-b[0-9]+(-mix-[0-9a-f]+)?-?$//')"
  [ "$pre" = "$key" ] && continue
  printf '%s\t%s\t%s\t%s\n' "$ref|$ver|$pre" "$created" "$id" "$size" >> "$grouped"
done < "$all"
sort -t"$(printf '\t')" -k1,1 -k2,2r -o "$grouped" "$grouped"

prev=""; n=0; deleted=0
while IFS=$'\t' read -r pre created id size; do
  [ -z "${pre:-}" ] && continue
  if [ "$pre" != "$prev" ]; then prev="$pre"; n=1; else n=$(( n + 1 )); fi
  [ "$n" -le "$KEEP" ] && continue
  drop "$id" "$size" "${pre##*|}" && deleted=$(( deleted + 1 ))
done < "$grouped"

after=$(( total - freed ))
verb="pruned"; [ "$DRY" = 1 ] && verb="would prune"
echo "$verb $deleted superseded ccache generations and $branches finished branches, $(gib "$freed") GiB; $(gib "$after") GiB of $LIMIT_GB GB remains"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### ccache budget"
    echo ""
    echo "| metric | value |"
    echo "| --- | --- |"
    echo "| kept per prefix | $KEEP |"
    echo "| ccache generations $verb | $deleted |"
    echo "| finished branches $verb | $branches ($(gib "$branch_freed") GiB) |"
    echo "| freed | $(gib "$freed") GiB |"
    echo "| ccache before | $(gib "$cc_total") GiB |"
    echo "| sccache and other entries before | $(gib "$sc_total") GiB in $sc_count |"
    echo "| cache total after | $(gib "$after") GiB of $LIMIT_GB GB |"
  } >> "$GITHUB_STEP_SUMMARY"
fi
# 80% of the limit: above this the next generation lands on GitHub's LRU.
if [ "$after" -gt $(( LIMIT_GB * 1000000000 * 8 / 10 )) ]; then
  echo "::warning::cache total is $(gib "$after") GiB of the $LIMIT_GB GB repo limit; at the limit GitHub evicts by LRU and a partially evicted ccache collapses the hit rate. Raise the limit or shrink the CUDA max-size caps."
fi
