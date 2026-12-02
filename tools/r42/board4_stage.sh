#!/bin/bash
#==============================================================================
# R42 board4: staging list for the link-2 board round (image 7c148168..., 135 MHz). Run by the LEAD from the repository root.
#
#   board4_stage.sh                       print the staging plan (every file, its source, its destination on the FPGA host,
#                                         its sha256 as far as it is known) and check the local sources; touches nothing
#   board4_stage.sh --copy [--xclbin F] [--approval F]
#                                         copy the files below ~/r42/link2 through the helper `$S/fp` (the same way board_ab.sh
#                                         does). An existing remote file is never overwritten; every local source is verified
#                                         against its recorded sha256 before it is sent, every remote file after.
#   board4_stage.sh --verify              read-only: sha256 of the staged files on the host against the expected ones
#
# This script never calls the GB10 helper, never reads or prints a helper, and never touches the card. The two software
# trees and the registrations are staged by board_ab.sh (it refuses to overwrite); the commands are printed at the end.
#
# What goes where (FPGA host acf3019, user's home):
#   ~/r42/link2/tnca_u280.xclbin           the image (79,927,359 bytes). Source: --xclbin FILE (a copy of
#                                          x86 ~/r42link2/link2_135_aggr/xo/tnca_u280.xclbin; sha256 checked)
#   ~/r42/link2/reports/*                  the six raw post-route reports the clock evidence names (decompressed from
#                                          evidence/r42/board4/link2/reports/*.gz; sha256 = SHA256SUMS_decompressed)
#   ~/r42/link2/clock_review.json          review of timing/route/bus skew/xclbin metadata (derived, no exception)
#   ~/r42/link2/cdc_review.json            the CDC review file: produced by the lead (or the author) with
#                                          `board4_clock.py cdc-confirm` from the draft; this script does not make it
#   ~/r42/link2/xclbin_hbm_map.json        HBM map of the xclbin (identical to run 3 except image_sha256)
#   ~/r42/link2/image_source.json          build-ledger record (source tree vs git, v++ command line)
#   ~/r42/link2/author_approval.json       the author's approval record, filled by the lead with the author's own words:
#                                          --approval FILE (status accepted, image sha256 + uuid, author_decision non-empty)
#   created on the host by the post-load step of board_ab.py (never staged):
#   ~/r42/link2/board_clock_after_load.json, ~/r42/link2/qualified_clock.json
#==============================================================================
set -euo pipefail
S=${S:-/tmp/claude-1000/-home-ubuntu-TritonChip/3dd1d4a8-6f0c-47d5-bf28-f88428fc463d/scratchpad}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
E=$ROOT/evidence/r42/board4/link2
SHA=7c1481687d2a82c0d4da41619270e62539e980369a0a98c5ce33220f8d0fbff0
UUID=a87b5665-18d9-44ba-a18f-ffe04363ff7a
DEST='~/r42/link2'
REPORTS="timing.rpt route_status.rpt bus_skew.rpt cdc.rpt actual_cores.rpt failing_setup_all_groups.tsv"
MODE=print; XCLBIN=; APPROVAL=
while [ $# -gt 0 ]; do
    case "$1" in
        --copy) MODE=copy ;;
        --verify) MODE=verify ;;
        --xclbin) XCLBIN=${2:?file}; shift ;;
        --approval) APPROVAL=${2:?file}; shift ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done
fp() { "$S/fp" "$1" < /dev/null; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
die() { echo "board4_stage: $*" >&2; exit 3; }
TMP=$(mktemp -d "${TMPDIR:-/tmp}/board4stage.XXXXXX"); trap 'rm -rf "$TMP"' EXIT

# ---- local sources, verified ------------------------------------------------------------------------------------------
mkdir -p "$TMP/reports"
for f in timing.rpt cdc.rpt bus_skew.rpt; do gzip -dc "$E/reports/$f.gz" > "$TMP/reports/$f"; done
for f in route_status.rpt actual_cores.rpt failing_setup_all_groups.tsv; do cp "$E/reports/$f" "$TMP/reports/$f"; done
for f in $REPORTS; do
    want=$(grep -E "  $f\$" "$E/reports/SHA256SUMS_decompressed" | head -1 | cut -d' ' -f1)
    [ -n "$want" ] && [ "$(sha "$TMP/reports/$f")" = "$want" ] || die "raw report $f differs from SHA256SUMS_decompressed"
done
for f in clock_review.json xclbin_hbm_map.json image_source.json; do [ -f "$E/$f" ] || die "missing $E/$f"; done
CDC=$E/cdc_review.json
declare -A WANT
WANT[tnca_u280.xclbin]=$SHA
for f in $REPORTS; do WANT[reports/$f]=$(sha "$TMP/reports/$f"); done
for f in clock_review.json xclbin_hbm_map.json image_source.json; do WANT[$f]=$(sha "$E/$f"); done
[ -f "$CDC" ] && WANT[cdc_review.json]=$(sha "$CDC")

print_plan() {
    echo "image      $SHA (UUID $UUID), 135 MHz"
    echo "dest       $DEST on the FPGA host"
    for k in $(printf '%s\n' "${!WANT[@]}" | sort); do printf '  %-44s %s\n' "$DEST/$k" "${WANT[$k]}"; done
    printf '  %-44s %s\n' "$DEST/author_approval.json" "(lead: the author's own words; --approval FILE)"
    [ -f "$CDC" ] || echo "  NOT YET: $CDC -- make it from the draft (lead or author):"
    [ -f "$CDC" ] || echo "    python3 tools/r42/board4_clock.py cdc-confirm --draft evidence/r42/board4/link2/cdc_review.draft.json --by 'WHO, WHEN, WHY' --out evidence/r42/board4/link2/cdc_review.json"
    C4=$(git -C "$ROOT" rev-parse -q --verify R42-board4-sw 2>/dev/null || echo '<commit of R42-board4-sw>')
    G=$(git -C "$ROOT" rev-parse -q --verify R42-board4 2>/dev/null || echo '<guard commit>')
    cat <<EOF

software trees and registrations (board_ab.sh; each refuses to overwrite and prints the tree identity):
  tools/r42/board_ab.sh stage $C4 src_int4        # measured tree C4 = 44070eb0 + python/tnca/operating_clock.py (src_int3 stays)
  tools/r42/board_ab.sh stage <GUARD> src_guard4    # the guard commit named in spec/r42/board/ab-int4/queue.json registration.guard.commit
                                                    # (R42-board4 is now $G; stage the commit the registration names)
  python3 tools/r42/board_ab.py register --name ab-int4 --commit $C4 --src-dir src_int4 --image r42-link2 \\
          --derived-from 44070eb0 --guard-commit <GUARD>
  python3 tools/r42/board_ab.py register --name xl-cand4 --commit $C4 --src-dir src_int4 --image r42-link2 --suite xl \\
          --derived-from 44070eb0 --guard-commit <GUARD>
  then commit + push the two registrations to origin/R42, then: board_ab.sh check ab-int4 ; board_ab.sh launch ab-int4
EOF
}

case $MODE in
print)
    print_plan
    ;;
copy)
    [ -n "$XCLBIN" ] || die "--xclbin FILE is required (a copy of the link-2 xclbin)"
    [ "$(sha "$XCLBIN")" = "$SHA" ] || die "$XCLBIN is not the link-2 xclbin"
    [ -f "$CDC" ] || die "cdc_review.json is missing; see the plan (print mode)"
    python3 - "$CDC" "$SHA" <<'PY' || die "cdc_review.json is not a confirmed review of this image"
import json, sys
d = json.load(open(sys.argv[1]))
assert d['status'] == 'pass' and d['image_sha256'] == sys.argv[2] and d['reviewed_critical'] and d.get('confirmed_by')
PY
    if [ -n "$APPROVAL" ]; then
        python3 - "$APPROVAL" "$SHA" "$UUID" <<'PY' || die "approval record does not cover this image or has no author_decision"
import json, sys
d = json.load(open(sys.argv[1]))
assert d['status'] == 'accepted' and d['image_sha256'] == sys.argv[2] and d['image_uuid'] == sys.argv[3] and d['author_decision']
PY
    fi
    fp "mkdir -p $DEST/reports"
    send() {   # SRC DESTNAME
        fp "test ! -e $DEST/$2" || die "$DEST/$2 exists; staged files are never overwritten"
        "$S/fp" "cat > $DEST/$2.tmp && mv $DEST/$2.tmp $DEST/$2" < "$1"
    }
    for f in $REPORTS; do send "$TMP/reports/$f" "reports/$f"; done
    for f in clock_review.json xclbin_hbm_map.json image_source.json; do send "$E/$f" "$f"; done
    send "$CDC" cdc_review.json
    [ -n "$APPROVAL" ] && send "$APPROVAL" author_approval.json
    send "$XCLBIN" tnca_u280.xclbin
    echo "copied; verify with: $0 --verify"
    ;;
verify)
    fp "cd $DEST && sha256sum tnca_u280.xclbin reports/* clock_review.json cdc_review.json xclbin_hbm_map.json image_source.json author_approval.json 2>&1" \
        | while read -r digest name; do
            want=${WANT[$name]:-}
            if [ "$name" = author_approval.json ]; then echo "  $name $digest (author's record: compare with the lead's file)"
            elif [ "$digest" = "$want" ]; then echo "  OK   $name"
            else echo "  DIFF $name host=$digest expected=${want:-<none>}"; fi
        done
    ;;
esac
