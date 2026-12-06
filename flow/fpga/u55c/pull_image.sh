#!/bin/bash
# pull_image.sh NAME: have the U55C card host fetch NAME.xclbin from a link host's outbox, in one login.
#
# Runs on the operator's machine. The card host opens the connection to the link host itself (it can reach the
# link hosts; they cannot reach it), and the operator's machine only starts it. See README.md here.
#
# Authentication: the pull key, which the link host accepts only for pull_serve.sh. Its private half stays on
# this machine: a temporary agent holding only that key is forwarded to the card host for this one login and
# stopped when the script ends. The link host's ed25519 host key is checked against LINK_HOSTKEY and pinned in
# a file of the kit, not in the card host account's ~/.ssh.
#
# Settings come from the environment or from $U55C_PULL_ENV (default ~/.config/tritonchip/u55c_pull.env), never
# from the repository; pull.env.example lists them.
#
# Before: the image is in the outbox on the link host as NAME.xclbin (a hard link is enough).
# After:  $CARD_ROOT/image/NAME.xclbin on the card host, sha256 checked against the link host's file.
set -u
N=${1:?name of the image in the outbox, without .xclbin}
CONF=${U55C_PULL_ENV:-$HOME/.config/tritonchip/u55c_pull.env}
[ -f "$CONF" ] && . "$CONF"
: "${CARD_HOST:?ssh destination of the card host}" "${CARD_ROOT:?directory of the kit on the card host}"
: "${LINK_DEST:?user@host of the link host, as the card host reaches it}" "${LINK_HOSTKEY:?SHA256 fingerprint of its ed25519 host key}"
: "${PULL_KEY:?private key file of the pull key}"
LINK_PORT=${LINK_PORT:-22}

ok() { [[ $2 =~ $3 ]] || { echo "pull_image.sh: bad $1" >&2; exit 2; }; }
ok NAME "$N" '^[A-Za-z0-9._-]+$'
ok CARD_ROOT "$CARD_ROOT" '^/[A-Za-z0-9._/-]+$'
ok LINK_DEST "$LINK_DEST" '^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+$'
ok LINK_PORT "$LINK_PORT" '^[0-9]+$'
ok LINK_HOSTKEY "$LINK_HOSTKEY" '^SHA256:[A-Za-z0-9+/]+$'

S=$(mktemp -d) || exit 1
eval "$(ssh-agent -a "$S/a")" > /dev/null
trap 'ssh-agent -k > /dev/null 2>&1; rm -rf "$S"' EXIT
ssh-add -q "$PULL_KEY" || exit 1

ssh -o BatchMode=yes -o ConnectTimeout=25 -o ForwardAgent="$S/a" "$CARD_HOST" \
    "N=$N R=$CARD_ROOT L=$LINK_DEST P=$LINK_PORT FP=$LINK_HOSTKEY bash -s" <<'EOF'
set -u
KH=$R/kit/known_hosts_link
cd "$R" || exit 9
if [ ! -s "$KH" ] || [ "$(ssh-keygen -lf "$KH" | awk '{print $2}')" != "$FP" ]; then
    ssh-keyscan -T 8 -t ed25519 -p "$P" "${L#*@}" 2> /dev/null > "$KH.new"
    [ "$(ssh-keygen -lf "$KH.new" | awk '{print $2}')" = "$FP" ] || { rm -f "$KH.new"; echo "the link host's key is not the one configured"; exit 8; }
    mv "$KH.new" "$KH"
fi
# -n: without it this ssh would read the rest of this script from stdin.
H="ssh -n -p $P -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$KH -o GlobalKnownHostsFile=/dev/null -o ConnectTimeout=20 $L"
want=$($H sha "$N.xclbin" | cut -c1-64)
[ ${#want} -eq 64 ] || { echo "no $N.xclbin in the outbox"; $H list; exit 3; }
mkdir -p image
if [ -f "image/$N.xclbin" ] && [ "$(sha256sum "image/$N.xclbin" | cut -c1-64)" = "$want" ]; then
    echo "image/$N.xclbin already has sha256 $want"; exit 0
fi
t0=$(date +%s.%N)
$H get "$N.xclbin" > "image/$N.xclbin.part" || { echo "transfer failed"; rm -f "image/$N.xclbin.part"; exit 4; }
t1=$(date +%s.%N)
got=$(sha256sum "image/$N.xclbin.part" | cut -c1-64)
[ "$got" = "$want" ] || { echo "sha256 differs: got $got, want $want"; rm -f "image/$N.xclbin.part"; exit 5; }
chmod 600 "image/$N.xclbin.part" && mv "image/$N.xclbin.part" "image/$N.xclbin"
python3 -c "import os; s = os.path.getsize('image/$N.xclbin'); d = $t1 - $t0; print('pulled %d bytes in %.1f s = %.2f MB/s' % (s, d, s / d / 1e6))"
echo "image/$N.xclbin sha256 $want"
EOF
