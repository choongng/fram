#!/usr/bin/env bash
# Prepare a Debian or Ubuntu machine for `tau --workspace sandbox`: install
# rootless Podman and gVisor, and the runtime Tau runs each sandbox with.
#
# Run it as root from a checkout of Tau:
#
#   sudo deploy/setup-gvisor-host.sh
#
# It changes only what is missing or out of date, so it can be run again. It
# does not build the workload image, which is your own account's to build,
# into its own image store; it prints how at the end.
set -euo pipefail

# Root's, in directories root's alone: Tau refuses a runtime its account could
# change. The wrapper runs /usr/bin/runsc.
RUNTIME=/usr/local/libexec/fram/runsc-fram
SOURCE=$(cd "$(dirname "$0")/.." && pwd)

step() { printf '\n== %s\n' "$*"; }
die() { printf 'setup-gvisor-host: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run as root (sudo $0)"
[ -r /etc/debian_version ] || die "this script knows Debian and Ubuntu only"
[ -d /run/systemd/system ] || die "this host does not run systemd"
[ -f "$SOURCE/deploy/runsc-fram" ] || die "$SOURCE is not a checkout of Tau"

step "packages: Podman, and what the runtime needs"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# uidmap gives each account its own range of user ids, for rootless
# containers; dbus-user-session lets the runtime place each sandbox in a
# systemd scope of the account's own, which carries its limits; jq reads the
# limits.
apt-get install -y -qq ca-certificates curl gpg podman uidmap fuse-overlayfs \
  dbus-user-session jq >/dev/null
podman --version
podman_version=$(podman version --format '{{.Client.Version}}')
printf '4.3.0\n%s\n' "$podman_version" | sort -V -C \
  || die "Podman $podman_version is too old: the sandbox needs 4.3 or later"
[ "$(stat -fc %T /sys/fs/cgroup)" = cgroup2fs ] \
  || die "this host does not use cgroup v2, which rootless limits need"

step "gVisor (runsc), from gVisor's own apt repository"
# The key gVisor's packages are signed with. A key fetched, or one already
# here, is used only if it is this one key and no other.
keyring=/usr/share/keyrings/gvisor-archive-keyring.gpg
GVISOR_KEY=6F1DF85E3A71C24918E727D56FC6D554E32BD943
key_is_gvisors() {
  [ "$(gpg --show-keys --with-colons "$1" 2>/dev/null | awk -F: '$1 == "fpr" { print $10 }')" \
    = "$GVISOR_KEY" ]
}
if [ ! -s "$keyring" ]; then
  fetched=$(mktemp)
  trap 'rm -f "$fetched"' EXIT
  curl -fsSL https://gvisor.dev/archive.key | gpg --batch --yes --dearmor -o "$fetched"
  key_is_gvisors "$fetched" \
    || die "the key from gvisor.dev is not gVisor's ($GVISOR_KEY); not installing it"
  install -o root -g root -m 644 "$fetched" "$keyring"
fi
key_is_gvisors "$keyring" \
  || die "$keyring holds something other than gVisor's key ($GVISOR_KEY) alone"
echo "deb [arch=$(dpkg --print-architecture) signed-by=$keyring]" \
  "https://storage.googleapis.com/gvisor/releases release main" \
  >/etc/apt/sources.list.d/gvisor.list
apt-get update -qq
apt-get install -y -qq runsc >/dev/null
[ -x /usr/bin/runsc ] || die "runsc is not at /usr/bin/runsc, where $RUNTIME runs it"
runsc --version | head -1

step "the runtime, $RUNTIME"
# A wrapper around runsc that lets each sandbox make the socket Tau reaches it
# by (--host-uds=create), and holds it to its memory, CPU and process limits;
# deploy/runsc-fram says how.
# A /usr/local/libexec that is there already is left as it is; the check
# below says if Tau would refuse it.
[ -d /usr/local/libexec ] || install -d -o root -g root -m 755 /usr/local/libexec
install -d -o root -g root -m 755 "$(dirname "$RUNTIME")"
install -o root -g root -m 755 "$SOURCE/deploy/runsc-fram" "$RUNTIME.new"
mv -f "$RUNTIME.new" "$RUNTIME"
# Tau refuses it unless every directory above it is root's and writable by
# root alone (an old /usr/local is group staff's, and writable by it).
dir=$(dirname "$RUNTIME")
while :; do
  read -r owner mode < <(stat -c '%u %a' "$dir")
  [ "$owner" = 0 ] && [ $((8#$mode & 8#022)) = 0 ] \
    || die "$dir is not root's alone (owner $owner, mode $mode), so Tau would refuse $RUNTIME"
  [ "$dir" = / ] && break
  dir=$(dirname "$dir")
done

user=${SUDO_USER:-}
if [ -n "$user" ] && [ "$user" != root ]; then
  step "rootless Podman for $user"
  # Rootless Podman maps a container's users to a range of the host's that is
  # the account's alone; a desktop install gives one to each user it makes.
  grep -q "^$user:" /etc/subuid && grep -q "^$user:" /etc/subgid \
    || die "$user has no subordinate id range in /etc/subuid and /etc/subgid: add one" \
      "(usermod --add-subuids 100000-165535 --add-subgids 100000-165535 $user)"
fi

cat <<DONE

Done. Now, as your own account, not root, build the workload image. Its Python
must be the one Tau runs on (tau's error says which, if they differ); for 3.13:

  podman build --build-arg PYTHON=3.13 \\
    -t localhost/fram-workload:3.13 $SOURCE/deploy/workload

and start Tau with its tools in a sandbox:

  tau --workspace sandbox
DONE
