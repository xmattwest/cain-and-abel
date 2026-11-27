#!/bin/bash
# run_autonomous_exfil.sh (POD-SIDE):
# Ported and adapted from ../afriat/scripts/pod/run_autonomous_exfil.sh.
#
# Wraps the pod runner command (`"$@"`), streams live status + logs + final
# `results.tgz` + `var_log_ca.tgz` directly to Azure Blob Storage using a
# short-lived write-only (`sp=cw`) User Delegation SAS in `/run/ca/exfil_env`,
# and triggers `/run/ca/delete_now` for immediate pod self-deletion.

set +x +v +a
set -uo pipefail
export LC_ALL=C

EXFIL_ENV="/run/ca/exfil_env"
LOGDIR="/var/log/ca"
mkdir -p "$LOGDIR"

log_ex() { printf '[ca-exfil] %s %s\n' "$(date -u +%H:%M:%SZ)" "$*" >> "$LOGDIR/exfil.log"; }

[ -f "$EXFIL_ENV" ] || { log_ex "ERROR: missing $EXFIL_ENV"; exit 2; }
# shellcheck disable=SC1090
. "$EXFIL_ENV"

: "${EXFIL_CONTAINER_URL:?}"
: "${EXFIL_SAS:?}"
: "${EXFIL_PREFIX:?}"
: "${EXFIL_OUT_DIR:?}"

az_put_file() {
  local local_path="$1" remote_name="$2" ctype="${3:-application/octet-stream}" try code
  [ -f "$local_path" ] || return 1
  for try in 1 2 3 4; do
    code="$(
      printf 'url = "%s/%s/%s?%s"\n' "$EXFIL_CONTAINER_URL" "$EXFIL_PREFIX" "$remote_name" "$EXFIL_SAS" |
        curl -q -sS --proto '=https' --tlsv1.2 --connect-timeout 15 --max-time 300 \
          -o /dev/null -w '%{http_code}' -X PUT \
          -H "x-ms-blob-type: BlockBlob" \
          -H "Content-Type: $ctype" \
          --data-binary @"$local_path" \
          --config - 2>/dev/null
    )" || true
    case "$code" in
      200|201) return 0 ;;
      *) log_ex "PUT $remote_name try=$try HTTP=${code:-000}"; sleep $((try * 3)) ;;
    esac
  done
  return 1
}

write_status_json() {
  local state="$1" rc="$2" res_ok="$3" res_sha="$4" msg="$5" tmp="/run/ca/status_payload.json"
  python3 - "$tmp" "$state" "$rc" "$res_ok" "$res_sha" "$msg" "$STARTED_UTC" "$EXFIL_PREFIX" <<'PY'
import datetime, json, sys
out_p, state, rc, res_ok, res_sha, msg, started, prefix = sys.argv[1:9]
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
payload = {
    "state": state, "prefix": prefix, "started_utc": started, "updated_utc": now,
    "exit_code": int(rc), "results_uploaded": bool(int(res_ok)),
    "results_tgz_sha256": res_sha, "note": msg,
}
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
PY
  az_put_file "$tmp" "status.json" "application/json" || log_ex "WARN: failed to PUT status.json ($state)"
}

STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
log_ex "Autonomous exfil starting prefix=$EXFIL_PREFIX"
write_status_json "running" 0 0 "" "job started on pod"

heartbeat_loop() {
  local last_ep_bytes=0 cur_bytes=0 ep_file=""
  while :; do
    sleep 25
    [ -f "/run/ca/job_done_flag" ] && break
    if [ -s "$LOGDIR/pilot.log" ]; then
      tail -c 65536 "$LOGDIR/pilot.log" > /run/ca/live_tail.log 2>/dev/null &&
        az_put_file /run/ca/live_tail.log "live_tail.log" "text/plain; charset=utf-8" || true
    fi
    # Incrementally checkpoint episodes JSONL / microscope traces whenever new records are flushed
    for cand in \
      "$EXFIL_OUT_DIR/phase5_boundary_episodes.jsonl" \
      "$EXFIL_OUT_DIR/phase5_step4_steer.jsonl" \
      "$EXFIL_OUT_DIR/microscope_traces.json" \
      "$EXFIL_OUT_DIR/phase4_episodes.jsonl" \
      "$EXFIL_OUT_DIR/phase3b_steer_episodes.jsonl" \
      "$EXFIL_OUT_DIR/phase3_episodes.jsonl" \
      "$EXFIL_OUT_DIR/pilot_episodes.jsonl"; do
      if [ -s "$cand" ]; then
        ep_file="$cand"
        cur_bytes="$(wc -c < "$ep_file" | tr -d ' ')"
        if [ "$cur_bytes" -ne "$last_ep_bytes" ]; then
          local ctype="application/x-ndjson"
          case "$ep_file" in *.json) ctype="application/json" ;; esac
          cp "$ep_file" /run/ca/ckpt_episodes.jsonl 2>/dev/null &&
            az_put_file /run/ca/ckpt_episodes.jsonl "checkpoint_$(basename "$ep_file")" "$ctype" &&
            last_ep_bytes="$cur_bytes" || true
        fi
        break
      fi
    done
    write_status_json "running" 0 0 "" "heartbeat"
  done
}

rm -f /run/ca/job_done_flag
heartbeat_loop &
HB_PID=$!

"$@" > "$LOGDIR/pilot.log" 2>&1
JOB_RC=$?

touch /run/ca/job_done_flag
kill "$HB_PID" 2>/dev/null || true
wait "$HB_PID" 2>/dev/null || true

RES_UPLOADED=0
RES_SHA=""
if [ -d "$EXFIL_OUT_DIR" ] && [ "$(ls -A "$EXFIL_OUT_DIR" 2>/dev/null | wc -l)" -gt 0 ]; then
  if tar -C "$EXFIL_OUT_DIR" -czf /tmp/ca_results.tgz . 2>>"$LOGDIR/exfil.log"; then
    RES_SHA="$(sha256sum /tmp/ca_results.tgz 2>/dev/null | cut -d' ' -f1 || shasum -a 256 /tmp/ca_results.tgz | cut -d' ' -f1)"
    if az_put_file /tmp/ca_results.tgz "results.tgz" "application/gzip"; then
      RES_UPLOADED=1
      log_ex "Uploaded results.tgz (sha256=$RES_SHA)"
    fi
    rm -f /tmp/ca_results.tgz
  fi
fi

if tar -C "$LOGDIR" -czf /tmp/ca_var_log.tgz . 2>/dev/null; then
  az_put_file /tmp/ca_var_log.tgz "var_log_ca.tgz" "application/gzip" || true
  rm -f /tmp/ca_var_log.tgz
fi

if [ "$JOB_RC" = 0 ] && [ "$RES_UPLOADED" = 1 ]; then
  write_status_json "succeeded" 0 1 "$RES_SHA" "completed and exfiltrated cleanly"
else
  write_status_json "failed" "$JOB_RC" "$RES_UPLOADED" "$RES_SHA" "job exited rc=$JOB_RC res_uploaded=$RES_UPLOADED"
fi

rm -f "$EXFIL_ENV" /run/ca/live_tail.log /run/ca/status_payload.json
log_ex "Triggering immediate pod self-delete (rc=$JOB_RC)"
printf 'autonomous-exfil-done rc=%s\n' "$JOB_RC" > /run/ca/delete_now
exit "$JOB_RC"
