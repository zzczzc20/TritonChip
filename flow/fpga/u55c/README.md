# Getting a U55C image to the card

The U55C card host only loads and measures; images are linked on the link hosts. The card host sits in a lab
network: it can open connections to the link hosts, they cannot open one to it, and an upload from the operator's
machine through the lab's VPN runs at about 16 KB/s (about 40 minutes for one compressed image). So the card host
**pulls** the image from the link host.

| path | one image (79.9 MB) | measured |
|---|---|---|
| operator's machine -> VPN -> card host, rsync, xz-compressed to 37 MB | about 40 min | 2026-12-04 |
| card host <- link host's outbox, `pull_image.sh` | 15.0 s and 16.6 s (4.8-5.3 MB/s) | 2026-12-05 |

Both pulls gave the link host's sha256, which is also that of the copy uploaded the slow way.

## The pieces

- `pull_serve.sh`, on the link host: the forced command of a dedicated key, the *pull key*. A login with that key
  can `list` the outbox next to the script, `sha NAME` one of its files or `get NAME` it, and nothing else: no
  shell, no other file (NAME is reduced to its last path component), no terminal, no forwarding. It refuses every
  request after the date in `pull.expires` and when that file is missing.
- `pull_image.sh NAME`, on the operator's machine: one login to the card host, which checks the link host's host
  key, asks for the hash, fetches `NAME.xclbin` unless the same file is already there, checks its sha256 and moves
  it to `image/NAME.xclbin` in the kit's directory. The login ends when the script does.
- `pull.env.example`: the settings `pull_image.sh` reads (card host, kit directory, link host, its port and host
  key fingerprint, the key file). The filled-in copy lives outside the repository.

The private half of the pull key never leaves the operator's machine and nothing is stored in the card host's
shared account: `pull_image.sh` starts a temporary `ssh-agent` holding only that key, forwards it for the one
login, and stops it. The link host's host key is pinned in `kit/known_hosts_link` of our directory there.

## Setting it up on a link host

```sh
# on the operator's machine: a key used for nothing else
ssh-keygen -t ed25519 -N '' -C u55c-pull -f ~/.ssh/u55c_pull_ed25519

# on the link host, in a directory of your own
mkdir -p <dir>/outbox && cp pull_serve.sh <dir>/ && chmod 755 <dir>/pull_serve.sh
echo YYYYMMDD > <dir>/pull.expires          # the last day the key works
# append to ~/.ssh/authorized_keys (keep a backup of it first):
restrict,command="<dir>/pull_serve.sh" ssh-ed25519 AAAA... u55c-pull
```

`restrict` needs OpenSSH 7.2 or later; older servers take `no-port-forwarding,no-agent-forwarding,
no-X11-forwarding,no-pty,no-user-rc` in its place. OpenSSH's own `expiry-time` option needs 7.7, which is why the
date is checked by the script.

Check from the operator's machine that the key does nothing else: a login asking for any other command gets the
usage line, `get ../<file>` gets nothing, and `-t` (terminal) and `-L` (port forwarding) are refused.

## Using it

```sh
# on the link host: put the image in the outbox (a hard link costs no space)
ln build100/xo/tnca_u55c.xclbin <dir>/outbox/hpc.xclbin

# on the operator's machine
flow/fpga/u55c/pull_image.sh hpc
```

Then load it with `program.sh` on the card host as before. An image linked on a host the card host cannot reach,
or that has no pull key, is first copied into an outbox that has one.
