#!/bin/bash
# launch_pod.sh: start one cain-and-abel RunPod pod, supervise it, and always delete it.
#
# Ported and adapted from:
#   ../scale-invariance/scripts/launch_pod.sh @ 6b04994
#   sha256: 828afe20e9077848580a12ea54becf34a65d8286916e620ed76e3f7e69fb42c8
#
# ISOLATION:
#   - CA_ environment variables, ca- pod names, tunnel ports 18300 + slot.
#   - Local logs/budget.tsv enforcing config/budget.json ($30.00 hard cap, D5).
#   - Keychain service: CA_KEYCHAIN_SERVICE (default: scale-invariance-runpod-write per D8).
#   - Dry run unless --confirm-cost X.XX repeats the exact worst-case cost.
#   - Optional --offline-price X.XX allows $0 offline budget/pack verification without API calls.

set +x +v +a
set -uo pipefail
umask 077
export LC_ALL=C
unset SSLKEYLOGFILE

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
. "$HERE/lib/pod_ssh.sh"
. "$HERE/lib/pack_interp.sh"

readonly API="https://api.runpod.io/v2"
readonly PULL_ALLOWANCE_MIN=20
readonly KEYCHAIN_SERVICE="${CA_KEYCHAIN_SERVICE:-scale-invariance-runpod-write}"
readonly KEY_FILE="${CA_RUNPOD_KEY_FILE:-/etc/afriat/runpod.key}"
LEDGER="$ROOT/logs/budget.tsv"

MODE=""; SLOT="${CA_SLOT:-0}"; MODEL="gemma-4-31b-it"; LIFETIME_MIN="40"
GPU_ID="NVIDIA H100 80GB HBM3"; DISK_GB=""; CONFIRM=""; BY_TAG=0; DC="us"; OFFLINE_PRICE=""
EXFIL_AZURE=0; AZ_ACCOUNT="${CA_AZURE_STORAGE_ACCOUNT:-stafriat5e1ae527}"; AZ_CONTAINER="${CA_AZURE_CONTAINER:-afriat-runs}"
AZ_PREFIX="${CA_AZURE_PREFIX:-cain-and-abel}"
RUN_SCRIPT="pilot"; START_FIXTURE="0"; END_FIXTURE="10"; THINK_MODES="off,on"; EPISODES_LOCAL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift ;;
    --dc) DC="${2:-}"; shift ;;
    --model) MODEL="${2:-}"; shift ;;
    --lifetime-min) LIFETIME_MIN="${2:-}"; shift ;;
    --gpu-id) GPU_ID="${2:-}"; shift ;;
    --disk-gb) DISK_GB="${2:-}"; shift ;;
    --confirm-cost) CONFIRM="${2:-}"; shift ;;
    --image-by-tag) BY_TAG=1 ;;
    --slot) SLOT="${2:-}"; shift ;;
    --offline-price) OFFLINE_PRICE="${2:-}"; shift ;;
    --exfil-azure) EXFIL_AZURE=1 ;;
    --az-account) AZ_ACCOUNT="${2:-}"; shift ;;
    --az-container) AZ_CONTAINER="${2:-}"; shift ;;
    --script) RUN_SCRIPT="${2:-}"; shift ;;
    --start-fixture) START_FIXTURE="${2:-}"; shift ;;
    --end-fixture) END_FIXTURE="${2:-}"; shift ;;
    --modes) THINK_MODES="${2:-}"; shift ;;
    --episodes-local) EPISODES_LOCAL="${2:-}"; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) printf 'unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '%s\n' "$*"; }
die() { local c="$1"; shift; printf 'STOP: %s\n' "$*" >&2; exit "$c"; }
sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
for t in curl jq ssh ssh-keygen python3 perl; do
  command -v "$t" >/dev/null 2>&1 || die 2 "$t not found"
done
case "$MODE" in probe|interp) ;; *) die 2 "--mode probe|interp" ;; esac
[[ "$LIFETIME_MIN" =~ ^[0-9]+$ ]] && [ "$LIFETIME_MIN" -ge 5 ] && [ "$LIFETIME_MIN" -le 360 ] ||
  die 2 "--lifetime-min must be 5..360"
ca_set_slot "$SLOT" 2>/dev/null || die 2 "--slot must be 0..9"
[[ "$DC" =~ ^(us|any|[A-Z0-9-]+(,[A-Z0-9-]+)*)$ ]] || die 2 "--dc must be us, any, or comma-separated IDs"
if [ -n "$EPISODES_LOCAL" ]; then
  [ -f "$EPISODES_LOCAL" ] || die 2 "--episodes-local file not found: $EPISODES_LOCAL"
fi
if [ "$RUN_SCRIPT" = "phase5_microscope" ] && [ -z "$EPISODES_LOCAL" ]; then
  die 2 "--script phase5_microscope requires --episodes-local <path>"
fi
STOPFILE="$CA_STOPFILE"
mkdir -p "$ROOT/logs"

port_busy() { python3 -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1', int(sys.argv[1]))) == 0 else 1)" "$1"; }
live_claims() {
  local f pid name worst
  for f in "$ROOT"/logs/pod_slot.*; do
    [ -f "$f" ] || continue
    [ "$f" = "$CA_SLOTFILE" ] && [ "${NAME:-}" != "" ] && continue
    read -r pid name worst < "$f" || continue
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && printf '%s %s\n' "$name" "$worst"
  done
}

BUDGET_USD="$(jq -r '.total_usd' "$ROOT/config/budget.json" 2>/dev/null)"
[[ "$BUDGET_USD" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die 2 "config/budget.json: no valid total_usd"
BUDGET_USD="$(printf '%.2f' "$BUDGET_USD")"

T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

PINS="$ROOT/config/pins.json"
DIGEST="$(jq -r '.vllm_image.index_digest' "$PINS")"
[[ "$DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] || die 2 "pins.json: bad image digest"
IMAGE="vllm/vllm-openai@$DIGEST"
[ "$BY_TAG" = 1 ] && IMAGE="$(jq -r '.vllm_image.tag' "$PINS")"
BOOT="$HERE/pod/boot_interp.sh"
bash -n "$BOOT" || die 2 "boot_interp.sh has a syntax error"

if [ "$MODE" = interp ]; then
  REPO="$(jq -r --arg m "$MODEL" '.models[] | select(.name == $m) | .repo' "$PINS")"
  REV="$(jq -r --arg m "$MODEL" '.models[] | select(.name == $m) | .revision' "$PINS")"
  [ -n "$REPO" ] && [ -n "$REV" ] || die 2 "--model must be in config/pins.json"
  MAN="$ROOT/config/manifests/$MODEL.tsv"
  [ -f "$MAN" ] || die 2 "no manifest for $MODEL"
  WEIGHT_BYTES="$(awk -F'\t' '!/^#/ && NF>=3 {s+=$2} END {printf "%.0f", s}' "$MAN")"
  [ -n "$DISK_GB" ] || DISK_GB="$(awk -v b="$WEIGHT_BYTES" 'BEGIN {printf "%d", b/1e9*1.15 + 40}')"
  TAG="$(printf '%s' "$MODEL" | tr -cd 'a-z0-9' | cut -c1-12)"
else
  MODEL="none"; [ -n "$DISK_GB" ] || DISK_GB=30; TAG="probe"
fi
[[ "$DISK_GB" =~ ^[0-9]+$ ]] && [ "$DISK_GB" -ge 10 ] && [ "$DISK_GB" -le 400 ] || die 2 "--disk-gb must be 10..400"

PUB="$CA_SSH_KEY.pub"
if [ -n "$OFFLINE_PRICE" ]; then
  PUBKEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOFFLINEDRYRUNKEYPLACEHOLDER0000000000000000 offline-dry-run"
  FPR="SHA256:0000000000000000000000000000000000000000000"
else
  [ -f "$CA_SSH_KEY" ] && [ -f "$PUB" ] || die 2 "SSH key missing ($CA_SSH_KEY)"
  PUBKEY="$(cat "$PUB")"
  FPR="$(ssh-keygen -lf "$PUB" | cut -d' ' -f2)"
fi

build_create() {
  ENVJSON="$(jq -n --arg mode "$MODE" --arg life "$((LIFETIME_MIN * 60))" --arg pk "$PUBKEY" --arg fpr "$FPR" \
    '{CA_MODE: $mode, CA_LIFETIME_S: $life, PUBLIC_KEY: $pk, CA_SSH_KEY_FPR: $fpr}')"
  if [ "$MODE" = interp ]; then
    CODE_TGZ="$T/interp_code.tgz"
    [ -s "$CODE_TGZ" ] || pack_interp_code "$ROOT" "$CODE_TGZ" || die 2 "could not pack interp code"
    [ "$(wc -c < "$CODE_TGZ")" -lt 400000 ] || die 2 "interp code tar over 400 KB"
    STUB_TGZ="$T/interp_stub.tgz"
    if [ ! -s "$STUB_TGZ" ]; then
      mkdir -p "$T/stub_dir"
      printf 'ready\n' > "$T/stub_dir/.ca_boot_ready"
      ( cd "$T/stub_dir" && COPYFILE_DISABLE=1 tar -czf "$STUB_TGZ" .ca_boot_ready )
    fi
    ENVJSON="$(printf '%s' "$ENVJSON" | jq --arg n "$MODEL" --arg r "$REPO" --arg v "$REV" \
      --arg b "$(base64 < "$MAN" | tr -d '\n')" --arg s "$(sha256_of "$MAN")" \
      --arg cb "$(base64 < "$STUB_TGZ" | tr -d '\n')" --arg cs "$(sha256_of "$STUB_TGZ")" \
      '. + {CA_MODEL_NAME: $n, CA_MODEL_REPO: $r, CA_MODEL_REV: $v, CA_MANIFEST_B64: $b, CA_MANIFEST_SHA256: $s, CA_INTERP_B64: $cb, CA_INTERP_SHA256: $cs}')"
  fi
  jq -n --arg name "$1" --arg image "$IMAGE" --arg gpu "$GPU_ID" --argjson disk "$DISK_GB" \
    --rawfile boot "$BOOT" --argjson env "$ENVJSON" --argjson dcs "${DCJSON:-[]}" \
    '{name: $name, image: $image, cloud: "SECURE",
      gpu: {id: $gpu, count: 1, minCudaVersion: "12.4"},
      ports: ["22/tcp"], disk: $disk, startSsh: false, startJupyter: false,
      entrypoint: ["/bin/bash", "-c"], cmd: [$boot], env: $env}
     + (if ($dcs | length) > 0 then {dataCenterIds: $dcs} else {} end)' > "$T/create.json"
}

DCJSON="[]"; DC_SHOW="any (scheduler chooses)"; STOCK="offline-dry-run"; N="0"
if [ -n "$OFFLINE_PRICE" ]; then
  [ -z "$CONFIRM" ] || die 2 "--offline-price is for dry-run only; cannot combine with --confirm-cost"
  PRICE="$OFFLINE_PRICE"
  DC_SHOW="offline-dry-run (--dc $DC)"
else
  if command -v security >/dev/null 2>&1; then
    RP_KEY="$(security find-generic-password -s "$KEYCHAIN_SERVICE" -a "${USER:-$(id -un)}" -w 2>/dev/null)" ||
      die 2 "no write key in macOS Keychain (service $KEYCHAIN_SERVICE)"
  elif [ -r "$KEY_FILE" ]; then
    RP_KEY="$(tr -d '\r\n' < "$KEY_FILE")"
  else
    die 2 "no macOS Keychain and cannot read $KEY_FILE"
  fi
  [ -n "$RP_KEY" ] || die 2 "write key is empty"
  rp() {
    local m="$1" p="$2" out="$3" body="${4:-}" code
    if [ -n "$body" ]; then
      code="$(printf 'Authorization: Bearer %s\n' "$RP_KEY" | curl -q -sS --proto '=https' --tlsv1.2 \
        --connect-timeout 10 --max-time 60 -o "$out" -w '%{http_code}' -X "$m" -H @- \
        -H 'Content-Type: application/json' --data-binary @"$body" "$API$p" 2>/dev/null)"
    else
      code="$(printf 'Authorization: Bearer %s\n' "$RP_KEY" | curl -q -sS --proto '=https' --tlsv1.2 \
        --connect-timeout 10 --max-time 60 -o "$out" -w '%{http_code}' -X "$m" -H @- "$API$p" 2>/dev/null)"
    fi
    printf '%s' "${code:-000}"
  }
  rp_get() {
    local code i
    for i in 1 2 3; do
      code="$(rp GET "$1" "$2")"
      case "$code" in 000|429|5??) sleep 3 ;; *) break ;; esac
    done
    printf '%s' "$code"
  }
  our_pods() {
    local code known
    code="$(rp_get /pods "$T/pods.json")"
    [ "$code" = 200 ] || { printf 'ERR'; return; }
    known="$(live_claims | cut -d' ' -f1 | jq -R . | jq -s .)"
    jq --argjson k "$known" '[(.pods // .)[] | select((.name // "") | startswith("ca-")) | select(.name as $n | $k | index($n) | not)] | length' "$T/pods.json"
  }
  if [ "$DC" != any ]; then
    code="$(rp_get "/catalog/datacenters?include=GPU_AVAILABILITY" "$T/dcs.json")"
    [ "$code" = 200 ] || die 3 "data center catalog: HTTP $code"
    STOCKED="$(jq -c --arg g "$GPU_ID" '[(.dataCenters // .)[] | select([(.gpuAvailability // [])[] | .id] | index($g)) | {id, region}]' "$T/dcs.json")"
    if [ "$DC" = us ]; then
      DCJSON="$(printf '%s' "$STOCKED" | jq -c '[.[] | select(.region == "NORTH_AMERICA") | .id] | sort')"
    else
      DCJSON="$(printf '%s' "$DC" | jq -R -c 'split(",")')"
    fi
    [ "$(printf '%s' "$DCJSON" | jq 'length')" -gt 0 ] || die 3 "no DC in --dc $DC lists $GPU_ID; try --dc any"
    DC_SHOW="$(printf '%s' "$DCJSON" | jq -r 'join(", ")') (--dc $DC)"
  fi
  code="$(rp_get "/catalog/gpus?include=AVAILABILITY&product=POD" "$T/gpus.json")"
  [ "$code" = 200 ] || die 3 "GPU catalog: HTTP $code"
  PRICE="$(jq -r --arg g "$GPU_ID" '[(if type=="array" then . else (.gpus // .data // .items) end)[] | select(.id == $g)][0].price.secure // empty' "$T/gpus.json")"
  STOCK="$(jq -r --arg g "$GPU_ID" '[(if type=="array" then . else (.gpus // .data // .items) end)[] | select(.id == $g)][0].availability // "?"' "$T/gpus.json")"
  [[ "$PRICE" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v p="$PRICE" 'BEGIN {exit !(p > 0)}' || die 3 "no Secure Cloud price for \"$GPU_ID\""
  N="$(our_pods)"
  [ "$N" = ERR ] && die 3 "could not list pods; not launching"
fi

build_create "ca-$TAG-$(date -u +%Y%m%dT%H%M%SZ)-0000"
CREATE_BYTES="$(wc -c < "$T/create.json" | tr -d ' ')"
[ "$CREATE_BYTES" -lt 100000 ] || die 2 "create request is $CREATE_BYTES bytes (limit 100000)"

WORST="$(awk -v p="$PRICE" -v l="$LIFETIME_MIN" -v a="$PULL_ALLOWANCE_MIN" -v d="$DISK_GB" \
  'BEGIN { h = (l + a) / 60; c = p * h + d * 0.10 / 730 * h; printf "%.2f", int(c * 100 + 0.999999) / 100 }')"
COMMITTED="0.00"
if [ -f "$LEDGER" ]; then
  COMMITTED="$(awk -F'\t' 'NR > 1 { s += ($5 == "closed" ? $4 : $3) } END { printf "%.2f", s + 0 }' "$LEDGER")"
fi
RESERVED="$(live_claims | awk '{s += $2} END {printf "%.2f", s + 0}')"
COMMITTED="$(awk -v a="$COMMITTED" -v b="$RESERVED" 'BEGIN {printf "%.2f", a + b}')"
AFTER="$(awk -v a="$COMMITTED" -v b="$WORST" 'BEGIN {printf "%.2f", a + b}')"

say "Cain-and-Abel Launch Plan ($MODE)"
say "  model:          $MODEL"
say "  GPU:            $GPU_ID, Secure Cloud, \$$PRICE/hr (stock: $STOCK)"
say "  data centers:   $DC_SHOW"
say "  image:          $IMAGE"
say "  keychain/key:   $KEYCHAIN_SERVICE (Linux fallback: $KEY_FILE)"
[ "$EXFIL_AZURE" = 1 ] && say "  azure exfil:    $AZ_ACCOUNT/$AZ_CONTAINER/$AZ_PREFIX/ (24/7 ca-* reaper compatible)"
[ -n "$EPISODES_LOCAL" ] && say "  episodes file:  $EPISODES_LOCAL -> /workspace/input_episodes.jsonl"
say "  lifetime:       $LIFETIME_MIN min (+ $PULL_ALLOWANCE_MIN min pull allowance)"
say "  container disk: $DISK_GB GB"
[ "$MODE" = interp ] && say "  create payload: $CREATE_BYTES bytes (limit 100000)"
say "  worst case:     \$$WORST"
say "  budget cap:     \$$COMMITTED used + \$$WORST = \$$AFTER of \$$BUDGET_USD (config/budget.json)"
say "  slot / port:    slot $SLOT (tunnel 127.0.0.1:$CA_TUNNEL_PORT -> pod 127.0.0.1:8000)"
say "  ca- pods now:   $N"

[ "$N" = 0 ] || die 4 "an unaccounted ca- pod exists; delete it before launching another"
awk -v a="$AFTER" -v b="$BUDGET_USD" 'BEGIN {exit !(a <= b)}' ||
  die 4 "REFUSED: worst-case total \$$AFTER exceeds hard project cap \$$BUDGET_USD (D5)"

if [ "$CONFIRM" != "$WORST" ]; then
  say ""
  say "Dry run: nothing created. To launch, add:  --confirm-cost $WORST"
  rm -rf "$T"
  exit 0
fi

# --- Live launch & guaranteed teardown --------------------------------------
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RAND="$(od -An -N2 -tx1 /dev/urandom | tr -d ' \n')"
NAME="ca-$TAG-$STAMP-$RAND"
DETAILS="$ROOT/logs/launch_$NAME.details"
BOOTLOG="$ROOT/logs/launch_$NAME.bootlog"
: > "$DETAILS"
detail() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" >> "$DETAILS"; }

POD_ID=""; TUNNEL_PID=""; CREATE_SENT=0; TORN=0; CREATE_T=0; GONE=0
DEADLINE=0; SSH_HOST=""; SSH_PORT=""; KNOWN_HOSTS=""

teardown() {
  [ "$TORN" = 1 ] && return
  TORN=1
  trap '' INT TERM HUP
  say ""
  say "Teardown ($NAME)"
  if [ -n "$TUNNEL_PID" ]; then kill "$TUNNEL_PID" 2>/dev/null; wait "$TUNNEL_PID" 2>/dev/null; fi
  if [ -z "$POD_ID" ] && [ "$CREATE_SENT" = 1 ]; then
    local j
    for j in 1 2 3 4 5 6; do
      if [ "$(rp_get /pods "$T/pods.json")" = 200 ]; then
        POD_ID="$(jq -r --arg n "$NAME" '[(.pods // .)[] | select(.name == $n)][0].id // empty' "$T/pods.json")"
      fi
      [ -n "$POD_ID" ] && break
      sleep 10
    done
  fi
  if [ -n "$POD_ID" ]; then
    local i code
    for i in 1 2 3 4 5 6; do
      code="$(rp DELETE "/pods/$POD_ID" "$T/del.json")"
      detail "DELETE try $i: HTTP $code"
      code="$(rp_get "/pods/$POD_ID" "$T/pod.json")"
      if [ "$code" = 404 ] || [ "$(jq -r '.status // empty' "$T/pod.json" 2>/dev/null)" = TERMINATED ]; then GONE=1; break; fi
      sleep $((i * 5))
    done
  elif [ "$CREATE_SENT" = 1 ]; then
    GONE=1
  fi
  local left; left="$(our_pods)"
  if [ "$CREATE_SENT" = 1 ]; then
    local now charged status
    now="$(date +%s)"
    charged="$(awk -v p="$PRICE" -v s="$(( now - CREATE_T ))" 'BEGIN {printf "%.2f", int(p * s / 3600 * 100 + 0.999999) / 100}')"
    status=closed; [ "$GONE" = 1 ] || status=UNCONFIRMED
    [ -f "$LEDGER" ] || printf 'utc\tpod_name\tworst_usd\testimate_usd\tstatus\n' > "$LEDGER"
    printf '%s\t%s\t%s\t%s\t%s\n' "$STAMP" "$NAME" "$WORST" "$charged" "$status" >> "$LEDGER"
    say "  estimated cost: \$$charged (status=$status)"
  fi
  rm -f "$CA_SESSION" "$STOPFILE" "$CA_SLOTFILE"
  rm -rf "$T"
  if [ "$GONE" = 1 ] && [ "$left" = 0 ]; then
    say "  pod deleted; ca- pods left: 0"
  else
    say "  WARNING: could not confirm pod deletion (ca- pods left: $left). Check RunPod console!"
    exit 9
  fi
}
trap teardown EXIT
trap 'say "(interrupted)"; exit 130' INT TERM HUP
printf '%s %s %s\n' "$$" "$NAME" "$WORST" > "$CA_SLOTFILE"

build_create "$NAME"
say ""
say "Creating pod $NAME (once; never retried)"
CREATE_SENT=1
CREATE_T="$(date +%s)"
DEADLINE=$(( CREATE_T + LIFETIME_MIN * 60 ))
code="$(rp POST /pods "$T/created.json" "$T/create.json")"
case "$code" in
  201|200) POD_ID="$(jq -r '.id // empty' "$T/created.json")"; [ -n "$POD_ID" ] || die 5 "no pod ID in reply" ;;
  *) die 5 "POST /pods failed (HTTP $code); teardown will check for orphan pod" ;;
esac
detail "pod id $POD_ID"
say "  created; waiting for RUNNING + SSH"

past_deadline() { [ "$(date +%s)" -ge "$DEADLINE" ]; }
while :; do
  past_deadline && die 6 "lifetime reached while waiting for pod"
  code="$(rp_get "/pods/$POD_ID" "$T/pod.json")"
  if [ "$code" = 200 ]; then
    st="$(jq -r '.status // "?"' "$T/pod.json")"
    case "$st" in EXITED|ERROR|TERMINATED) die 6 "pod is $st" ;; esac
    hp="$(jq -r '(.ssh.direct // empty | "\(.host) \(.port)"), ((.runtime.ports // [])[] | select(.private == 22) | "\(.ip) \(.public)")' "$T/pod.json" 2>/dev/null | head -1)"
    if [ "$st" = RUNNING ] && [ -n "$hp" ]; then SSH_HOST="${hp% *}"; SSH_PORT="${hp#* }"; break; fi
  fi
  sleep 10
done

fetch_log() {
  printf 'Authorization: Bearer %s\n' "$RP_KEY" | curl -q -sS --proto '=https' --tlsv1.2 \
    --connect-timeout 10 --max-time 10 -o "$T/sse.txt" -H @- -H 'Accept: text/event-stream' \
    "$API/pods/$POD_ID/logs?source=container&tail=5000" 2>/dev/null
  grep '^data:' "$T/sse.txt" 2>/dev/null | sed 's/^data: *//' | jq -r '.line // empty' 2>/dev/null > "$T/log.txt"
  [ -s "$T/log.txt" ] && cp "$T/log.txt" "$BOOTLOG"
  return 0
}
marker() { grep -F "[ca-boot] $1" "$BOOTLOG" 2>/dev/null | tail -1; }

HK=""
while :; do
  past_deadline && die 6 "lifetime reached waiting for SSH host key"
  fetch_log
  f="$(marker "BOOT_FAILED")"; [ -n "$f" ] && die 6 "boot failed: ${f#*BOOT_FAILED }"
  HK="$(marker "SSH_HOST_KEY ssh-ed25519 " | sed 's/.*SSH_HOST_KEY //')"
  [ -n "$HK" ] && [ -n "$(marker SSH_READY)" ] && break
  sleep 10
done
KNOWN_HOSTS="$ROOT/logs/known_hosts_$NAME"
printf '[%s]:%s %s\n' "$SSH_HOST" "$SSH_PORT" "$HK" > "$KNOWN_HOSTS"
{ printf 'POD_ID=%q\nPOD_NAME=%q\nMODE=%q\nMODEL=%q\n' "$POD_ID" "$NAME" "$MODE" "$MODEL"
  printf 'SSH_HOST=%q\nSSH_PORT=%q\nKNOWN_HOSTS=%q\n' "$SSH_HOST" "$SSH_PORT" "$KNOWN_HOSTS"; } > "$CA_SESSION"
say "  SSH ready and host key pinned"

if [ "$MODE" = interp ]; then
  while :; do
    past_deadline && die 6 "lifetime reached waiting for weights/code"
    fetch_log
    f="$(marker "BOOT_FAILED")"; [ -n "$f" ] && die 6 "boot failed: ${f#*BOOT_FAILED }"
    [ -n "$(marker INTERP_READY_FOR_SSH)" ] && break
    sleep 15
  done
  say "  weights verified & ready; uploading packed interp code ($(wc -c < "$CODE_TGZ" | tr -d ' ') bytes) to /workspace"
  ca_ssh "tar -xzf - -C /workspace" < "$CODE_TGZ" || die 6 "failed to upload interp_code.tgz to pod"

  # Upload model-specific locked afriat basis_vectors.npz if available, else afriat_concepts.jsonl for on-pod extraction
  BASIS_SRC=""
  for cand in \
    "$ROOT/assets/basis_${MODEL}.npz" \
    "$ROOT/../afriat/runs/${MODEL}_20261114T152233Z/basis_vectors.npz" \
    "$ROOT/assets/basis_vectors.npz"; do
    if [ -f "$cand" ]; then
      if [ "$cand" = "$ROOT/assets/basis_vectors.npz" ] && [ "$MODEL" != "gemma-4-31b-it" ]; then
        continue
      fi
      BASIS_SRC="$cand"
      break
    fi
  done
  BASIS_FLAG=""
  if [ -n "$BASIS_SRC" ]; then
    say "  uploading locked basis ($BASIS_SRC) to pod"
    ca_ssh "cat > /workspace/basis_vectors.npz" < "$BASIS_SRC" || die 6 "failed to upload basis_vectors.npz to pod"
    BASIS_FLAG="--basis-npz /workspace/basis_vectors.npz"
  else
    [ -f "$ROOT/stimuli/afriat_concepts.jsonl" ] || die 6 "no locked basis for $MODEL and missing stimuli/afriat_concepts.jsonl"
    say "  uploading stimuli/afriat_concepts.jsonl for on-pod basis extraction ($MODEL)"
    ca_ssh "mkdir -p /workspace/stimuli && cat > /workspace/stimuli/afriat_concepts.jsonl" < "$ROOT/stimuli/afriat_concepts.jsonl" || die 6 "failed to upload afriat_concepts.jsonl"
  fi
  if [ -n "$EPISODES_LOCAL" ]; then
    say "  uploading episodes ($EPISODES_LOCAL) to /workspace/input_episodes.jsonl"
    ca_ssh "cat > /workspace/input_episodes.jsonl" < "$EPISODES_LOCAL" || die 6 "failed to upload $EPISODES_LOCAL to pod"
  fi

  if [ "$EXFIL_AZURE" = 1 ]; then
    command -v az >/dev/null 2>&1 || die 6 "az CLI required for --exfil-azure"
    SAS_EXP_UTC="$(python3 - "$LIFETIME_MIN" <<'PY'
import datetime, sys
mins = int(sys.argv[1]) + 45
print((datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=mins)).strftime("%Y-%m-%dT%H:%M:%SZ"))
PY
    )"
    AZ_SAS="$(az storage container generate-sas --account-name "$AZ_ACCOUNT" --name "$AZ_CONTAINER" \
      --permissions cw --expiry "$SAS_EXP_UTC" --auth-mode login --as-user -o tsv 2>/dev/null)" ||
      die 6 "failed to mint Azure User Delegation SAS"
    RUN_PREFIX="${AZ_PREFIX}/runs/${MODEL}_${STAMP}"
    ca_ssh "cat > /run/ca/exfil_env && chmod 600 /run/ca/exfil_env" <<EOF
EXFIL_CONTAINER_URL="https://${AZ_ACCOUNT}.blob.core.windows.net/${AZ_CONTAINER}"
EXFIL_SAS="${AZ_SAS}"
EXFIL_PREFIX="${RUN_PREFIX}"
EXFIL_OUT_DIR="/workspace/out"
EOF
    if [ "$RUN_SCRIPT" = "phase5_microscope" ]; then
      POD_CMD="python3 /workspace/scripts/interp/run_phase5_microscope.py --model-name ${MODEL} --model-dir /models/${MODEL} --manifest /run/ca/manifest.tsv ${BASIS_FLAG} --concepts-jsonl /workspace/stimuli/afriat_concepts.jsonl --episodes-jsonl /workspace/input_episodes.jsonl --out-dir /workspace/out"
    elif [ "$RUN_SCRIPT" = "phase5_boundary" ]; then
      POD_CMD="python3 /workspace/scripts/interp/run_phase5_boundary.py --model-name ${MODEL} --model-dir /models/${MODEL} --manifest /run/ca/manifest.tsv ${BASIS_FLAG} --concepts-jsonl /workspace/stimuli/afriat_concepts.jsonl --out-dir /workspace/out --start-fixture ${START_FIXTURE} --end-fixture ${END_FIXTURE}"
    elif [ "$RUN_SCRIPT" = "phase5_step4_steer" ]; then
      POD_CMD="python3 /workspace/scripts/interp/run_phase5_step4_steer.py --model-name ${MODEL} --model-dir /models/${MODEL} --manifest /run/ca/manifest.tsv ${BASIS_FLAG} --out-dir /workspace/out --n-fixtures 5"
    elif [ "$RUN_SCRIPT" = "phase4" ]; then
      POD_CMD="python3 /workspace/scripts/interp/run_phase4_paired.py --model-name ${MODEL} --model-dir /models/${MODEL} --manifest /run/ca/manifest.tsv ${BASIS_FLAG} --concepts-jsonl /workspace/stimuli/afriat_concepts.jsonl --out-dir /workspace/out --start-fixture ${START_FIXTURE} --end-fixture ${END_FIXTURE} --modes ${THINK_MODES}"
    elif [ "$RUN_SCRIPT" = "phase3" ]; then
      POD_CMD="python3 /workspace/scripts/interp/run_phase3.py --model-dir /models/${MODEL} --manifest /run/ca/manifest.tsv --basis-npz /workspace/basis_vectors.npz --out-dir /workspace/out --start-fixture ${START_FIXTURE} --end-fixture ${END_FIXTURE}"
    elif [ "$RUN_SCRIPT" = "phase3b" ]; then
      POD_CMD="python3 /workspace/scripts/interp/run_phase3b_steer.py --model-dir /models/${MODEL} --manifest /run/ca/manifest.tsv --basis-npz /workspace/basis_vectors.npz --out-dir /workspace/out --n-fixtures 10"
    else
      POD_CMD="python3 /workspace/scripts/interp/run_pilot.py --model-dir /models/${MODEL} --manifest /run/ca/manifest.tsv --basis-npz /workspace/basis_vectors.npz --out-dir /workspace/out --n-fixtures 4"
    fi
    say "  launching autonomous ${RUN_SCRIPT} runner with Azure Blob exfil -> $RUN_PREFIX"
    ca_ssh "chmod +x /workspace/scripts/pod/run_autonomous_exfil.sh && \
      nohup /workspace/scripts/pod/run_autonomous_exfil.sh \
        env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
        ${POD_CMD} </dev/null >/dev/null 2>&1 &"
    say "  autonomous pilot running; waiting for pod self-delete or deadline"
    while :; do
      past_deadline && { say "  lifetime reached"; break; }
      code="$(rp_get "/pods/$POD_ID" "$T/pod.json")"
      if [ "$code" = 404 ] || [ "$(jq -r '.status // empty' "$T/pod.json" 2>/dev/null)" = TERMINATED ]; then
        GONE=1; say "  pod self-deleted after Azure exfil"; break
      fi
      sleep 15
    done
    exit 0
  fi
fi

ca_ssh_opts
perl -e 'alarm shift; exec @ARGV' $(( DEADLINE - $(date +%s) )) \
  ssh "${CA_SSH_OPTS[@]}" -N -o ExitOnForwardFailure=yes \
  -L "127.0.0.1:$CA_TUNNEL_PORT:127.0.0.1:8000" "root@$SSH_HOST" &
TUNNEL_PID=$!
say "SESSION_READY (slot $SLOT, tunnel 127.0.0.1:$CA_TUNNEL_PORT). Stop with: touch logs/${STOPFILE##*/}"
while :; do
  [ -e "$STOPFILE" ] && { say "  stop requested"; break; }
  past_deadline && { say "  lifetime reached"; break; }
  kill -0 "$TUNNEL_PID" 2>/dev/null || { say "  SSH tunnel closed"; break; }
  sleep 5
done
fetch_log
exit 0
