#!/bin/bash
# boot_interp.sh: start-up script of a cain-and-abel INTERP pod.
#
# Ported and adapted from:
#   ../scale-invariance/scripts/pod/boot_interp.sh @ 6b04994
#   sha256: e5367b99c51494948dd2ff30c5149d3e631f6554483fcf0ac3d3f6110b8ef988
#
# Uses isolated CA_ environment variables and /run/ca + /var/log/ca paths.
# Self-deletes via RunPod API when CA_LIFETIME_S expires or /run/ca/delete_now appears.

set +x +v +a
set -uo pipefail
umask 022
export LC_ALL=C
PATH="$PATH:/usr/sbin:/sbin"

R="${CA_ROOT:-}"
RUN="$R/run/ca"
LOGDIR="$R/var/log/ca"
SSHDIR="$R/etc/ssh"
MODELS="$R/models"
CODE="$R/workspace"
TICK="${CA_TICK_S:-5}"
RETRY="${CA_RETRY_S:-60}"
re_secs='^[0-9]{1,4}(\.[0-9]{1,3})?$'
[[ "$TICK" =~ $re_secs ]] || TICK=5
[[ "$RETRY" =~ $re_secs ]] || RETRY=60
readonly API="https://api.runpod.io/v2"

log() {
  printf '[ca-boot] %s\n' "$*"
  [ -d "$LOGDIR" ] && printf '[ca-boot] %s\n' "$*" >> "$LOGDIR/boot.log"
  return 0
}

POD_KEY="${RUNPOD_API_KEY:-}"
unset RUNPOD_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN

die_early() { log "BOOT_FAILED $*"; log "cannot self-delete; the laptop must delete this pod"; exit 1; }

MODE="${CA_MODE:-}"
case "$MODE" in interp|probe) ;; *) die_early "CA_MODE must be interp or probe" ;; esac
LIFETIME="${CA_LIFETIME_S:-}"
re_int='^[0-9]+$'
if ! [[ "$LIFETIME" =~ $re_int ]] || [ "$LIFETIME" -lt 1 ] || [ "$LIFETIME" -gt 21600 ]; then
  die_early "CA_LIFETIME_S must be 1..21600"
fi
POD_ID="${RUNPOD_POD_ID:-}"
re_id='^[A-Za-z0-9]{1,64}$'
[[ "$POD_ID" =~ $re_id ]] || die_early "RUNPOD_POD_ID missing or malformed"
[ -n "$POD_KEY" ] || die_early "RUNPOD_API_KEY (pod-scoped) missing"

mkdir -p "$RUN" "$LOGDIR" || die_early "cannot create $RUN"
rm -f "$RUN/delete_now"

self_delete() {
  printf 'Authorization: Bearer %s\n' "$POD_KEY" |
    curl -q -sS --proto '=https' --tlsv1.2 --connect-timeout 10 --max-time 30 \
      -o /dev/null -w '%{http_code}' -X DELETE -H @- "$API/pods/$POD_ID" 2>/dev/null
}

watchdog() {
  local end reason code now
  log "watchdog started: lifetime $LIFETIME s"
  end=$(( $(date +%s) + LIFETIME ))
  while :; do
    now="$(date +%s)"
    if [ "$now" -ge "$end" ]; then reason="lifetime of $LIFETIME s reached"; break; fi
    if [ -e "$RUN/delete_now" ]; then reason="delete requested"; break; fi
    sleep "$TICK"
  done
  log "WATCHDOG $reason; deleting this pod"
  while :; do
    code="$(self_delete)" || true
    case "$code" in
      200|204) log "SELF_DELETE ok (HTTP $code)"; exit 0 ;;
      *)       log "SELF_DELETE FAILED (HTTP ${code:-none}); retrying in $RETRY s" ;;
    esac
    sleep "$RETRY"
  done
}

watchdog &
WD_PID=$!
sleep 0.2

fail() {
  log "BOOT_FAILED $*"
  printf 'boot failed\n' > "$RUN/delete_now"
  wait "$WD_PID"
  exit 1
}

sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
bytes_of() { wc -c < "$1" | tr -d ' '; }

# --- 2. SSH: one key, fresh host key ----------------------------------------
FPR="${CA_SSH_KEY_FPR:-}"
KEY="${PUBLIC_KEY:-}"
re_key='^ssh-ed25519 [A-Za-z0-9+/]+={0,2}( [A-Za-z0-9._@-]{1,64})?$'
[ "$(printf '%s' "$KEY" | grep -c .)" = "1" ] || fail "PUBLIC_KEY must hold exactly one key"
[[ "$KEY" =~ $re_key ]] || fail "PUBLIC_KEY is not a single ssh-ed25519 key"
re_fpr='^SHA256:[A-Za-z0-9+/]{43}$'
[[ "$FPR" =~ $re_fpr ]] || fail "CA_SSH_KEY_FPR malformed"

mkdir -p "$SSHDIR" || fail "cannot create $SSHDIR"
log "installing openssh-server"
DEBIAN_FRONTEND=noninteractive apt-get update -qq > "$LOGDIR/apt.log" 2>&1 &&
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends openssh-server \
    >> "$LOGDIR/apt.log" 2>&1 || fail "apt-get could not install openssh-server"

AUTH="$SSHDIR/ca_authorized_keys"
printf '%s\n' "$KEY" > "$RUN/key.pub"
got="$(ssh-keygen -lf "$RUN/key.pub" 2>/dev/null | cut -d' ' -f2)"
[ "$got" = "$FPR" ] || fail "PUBLIC_KEY fingerprint does not match CA_SSH_KEY_FPR"
printf 'restrict,port-forwarding,permitopen="127.0.0.1:8000" %s\n' "$KEY" > "$AUTH" || fail "cannot write $AUTH"
chmod 644 "$AUTH"

HOSTKEY="$SSHDIR/ca_host_ed25519_key"
rm -f "$HOSTKEY" "$HOSTKEY.pub"
ssh-keygen -q -t ed25519 -N '' -C ca-pod-host -f "$HOSTKEY" >/dev/null 2>&1 || fail "cannot make host key"

CONF="$SSHDIR/ca_sshd_config"
cat > "$CONF" <<EOF || fail "cannot write $CONF"
Port 22
ListenAddress 0.0.0.0
HostKey $HOSTKEY
PidFile $RUN/sshd.pid
AuthorizedKeysFile $AUTH
AuthorizedKeysCommand none
AuthorizedPrincipalsFile none
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitEmptyPasswords no
HostbasedAuthentication no
UsePAM no
PermitRootLogin prohibit-password
AllowUsers root
StrictModes yes
AllowAgentForwarding no
AllowTcpForwarding local
PermitOpen 127.0.0.1:8000
GatewayPorts no
X11Forwarding no
PermitTunnel no
PermitUserEnvironment no
MaxAuthTries 3
LoginGraceTime 20
ClientAliveInterval 30
ClientAliveCountMax 4
LogLevel VERBOSE
EOF
mkdir -p "$R/run/sshd"
SSHD_BIN="$(command -v sshd)"
"$SSHD_BIN" -t -f "$CONF" > "$LOGDIR/sshd_test.log" 2>&1 || fail "sshd rejected its config"
"$SSHD_BIN" -f "$CONF" -E "$LOGDIR/sshd.log" || fail "sshd did not start"
log "SSH_HOST_KEY $(cut -d' ' -f1,2 "$HOSTKEY.pub")"
log "SSH_READY (key $FPR only)"
log "GPU: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -4 | tr '\n' ';' || echo unknown)"

if [ "$MODE" = probe ]; then
  log "PROBE_READY"
  wait "$WD_PID"
  exit 0
fi

# --- 3. Weights: download at pinned commit, verify SHA-256 ------------------
NAME="${CA_MODEL_NAME:-}"; REPO="${CA_MODEL_REPO:-}"; REV="${CA_MODEL_REV:-}"
re_name='^[a-z0-9][a-z0-9._-]{0,63}$'
re_repo='^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$'
re_rev='^[0-9a-f]{40}$'
[[ "$NAME" =~ $re_name ]] || fail "CA_MODEL_NAME malformed"
[[ "$REPO" =~ $re_repo ]] || fail "CA_MODEL_REPO malformed"
[[ "$REV" =~ $re_rev ]] || fail "CA_MODEL_REV must be a 40-character commit"

MAN="$RUN/manifest.tsv"
printf '%s' "${CA_MANIFEST_B64:-}" | base64 -d > "$MAN" 2>/dev/null || fail "CA_MANIFEST_B64 is not base64"
[ "$(sha256_of "$MAN")" = "${CA_MANIFEST_SHA256:-}" ] || fail "manifest does not match CA_MANIFEST_SHA256"

DIR="$MODELS/$NAME"
mkdir -p "$DIR" || fail "cannot create $DIR"
re_path='^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$'
re_sha='^[0-9a-f]{64}$'
n=0; total=0
TAB="$(printf '\t')"
while IFS="$TAB" read -r path size sha src extra; do
  case "$path" in ''|'#'*) continue ;; esac
  [[ "$path" =~ $re_path ]] || fail "manifest: bad path"
  [[ "$size" =~ $re_int ]] || fail "manifest: bad size for $path"
  [[ "$sha" =~ $re_sha ]] || fail "manifest: bad sha256 for $path"
  dest="$DIR/$path"
  mkdir -p "$(dirname "$dest")" || fail "cannot create folder for $path"
  ok=0
  for try in 1 2 3; do
    rm -f "$dest.part"
    if curl -q -sS --fail -L --proto '=https' --proto-redir '=https' --max-redirs 5 --tlsv1.2 \
         --connect-timeout 20 --max-time 3600 -o "$dest.part" \
         "https://huggingface.co/$REPO/resolve/$REV/$path" 2>> "$LOGDIR/download.log"; then
      if [ "$(bytes_of "$dest.part")" = "$size" ] && [ "$(sha256_of "$dest.part")" = "$sha" ]; then
        mv "$dest.part" "$dest" && ok=1 && break
      fi
      log "WEIGHTS_MISMATCH $path (try $try)"
    else
      log "download failed: $path (try $try)"
    fi
  done
  [ "$ok" = 1 ] || fail "WEIGHTS_BAD $path"
  n=$((n + 1)); total=$((total + size))
done < "$MAN"
[ "$n" -gt 0 ] || fail "manifest lists no files"
log "WEIGHTS_OK files=$n bytes=$total manifest=$(sha256_of "$MAN")"

# --- 3b. Unpack cain-and-abel code ------------------------------------------
CODE_TGZ="$RUN/interp_code.tgz"
printf '%s' "${CA_INTERP_B64:-}" | base64 -d > "$CODE_TGZ" 2>/dev/null || fail "CA_INTERP_B64 is not base64"
[ "$(sha256_of "$CODE_TGZ")" = "${CA_INTERP_SHA256:-}" ] || fail "interp code does not match CA_INTERP_SHA256"
mkdir -p "$CODE" || fail "cannot create $CODE"
tar -xzf "$CODE_TGZ" -C "$CODE" 2>> "$LOGDIR/interp.log" || fail "cannot unpack interp code"
log "INTERP_CODE_OK sha=$(sha256_of "$CODE_TGZ")"

log "INTERP_READY_FOR_SSH"
wait "$WD_PID"
