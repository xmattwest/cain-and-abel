# pod_ssh.sh: shared SSH settings for talking to a cain-and-abel pod.
# Ported and adapted from:
#   ../scale-invariance/scripts/lib/pod_ssh.sh @ 6b04994
#   sha256: 3583dcc6da53490f3fe471d371bc897c98a7e20371de79a8a55f945d8d2991f2
#
# Uses isolated CA_ environment variables, ca- pod names, and dedicated local
# tunnel ports 18300 + slot so sibling repos are never disturbed.

CA_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -n "${CA_SSH_KEY:-}" ]; then
  :
elif [ -f "$HOME/.ssh/scale-invariance_ed25519" ]; then
  CA_SSH_KEY="$HOME/.ssh/scale-invariance_ed25519"
else
  CA_SSH_KEY="$HOME/.ssh/id_ed25519"
fi

ca_set_slot() {
  local s="${1:-0}"
  [[ "$s" =~ ^[0-9]$ ]] || { printf 'slot must be 0..9\n' >&2; return 2; }
  CA_SLOT="$s"; export CA_SLOT
  if [ "$s" = 0 ]; then
    CA_SESSION="$CA_ROOT_DIR/logs/pod_session.env"; CA_STOPFILE="$CA_ROOT_DIR/logs/pod_session.stop"
  else
    CA_SESSION="$CA_ROOT_DIR/logs/pod_session.$s.env"; CA_STOPFILE="$CA_ROOT_DIR/logs/pod_session.$s.stop"
  fi
  CA_SLOTFILE="$CA_ROOT_DIR/logs/pod_slot.$s"
  CA_TUNNEL_PORT=$((18300 + s))
}
ca_set_slot "${CA_SLOT:-0}"

ca_load_session() {
  [ -f "$CA_SESSION" ] || return 1
  # shellcheck disable=SC1090
  . "$CA_SESSION"
  [ -n "${SSH_HOST:-}" ] && [ -n "${SSH_PORT:-}" ] && [ -f "${KNOWN_HOSTS:-/nonexistent}" ]
}

ca_ssh_opts() {
  CA_SSH_OPTS=(-F /dev/null -i "$CA_SSH_KEY" -o IdentitiesOnly=yes -o IdentityAgent=none
    -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$KNOWN_HOSTS"
    -o GlobalKnownHostsFile=/dev/null -o ForwardAgent=no -o ForwardX11=no
    -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4
    -o LogLevel=ERROR -p "$SSH_PORT")
}

ca_ssh() {
  ca_ssh_opts
  perl -e 'alarm shift; exec @ARGV' 120 ssh "${CA_SSH_OPTS[@]}" "root@$SSH_HOST" "$@"
}
