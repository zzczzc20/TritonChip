#!/bin/sh
# pull_serve.sh: the forced command of the U55C pull key on a link host (see README.md here).
#
# A login with that key can list the outbox next to this script, hash one of its files, or send one of its
# files, and nothing else:
#     list | sha NAME | get NAME
# NAME is reduced to its last path component, so nothing outside the outbox can be named. Every request is
# refused after the date in pull.expires (YYYYMMDD, next to this script), and refused if that file is missing.
H=$(cd "$(dirname "$0")" && pwd)
D=$H/outbox
E=$(cat "$H/pull.expires" 2> /dev/null)
case "$E" in
  [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]) ;;
  *) echo "pull.expires is missing or not YYYYMMDD" >&2; exit 3 ;;
esac
[ "$(date +%Y%m%d)" -le "$E" ] || { echo "pull key expired $E" >&2; exit 3; }
set -f
set -- $SSH_ORIGINAL_COMMAND
n=$(basename -- "${2:-.}")
case "$1" in
  list) cd "$D" && ls -l ;;
  sha)  [ -f "$D/$n" ] && cd "$D" && sha256sum -- "$n" ;;
  get)  [ -f "$D/$n" ] && exec cat -- "$D/$n" ;;
  *)    echo "usage: list | sha NAME | get NAME" >&2; exit 2 ;;
esac
