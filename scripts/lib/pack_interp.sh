# pack_interp.sh: pack the pod-side cain-and-abel code & stimuli as one tar.gz (<100 KB).
# Ported and adapted from:
#   ../scale-invariance/scripts/lib/pack_interp.sh @ 6b04994

pack_interp_code() {
  local root="$1" out="$2"
  local tar_extra=()
  if [ "$(uname -s)" = "Darwin" ]; then
    tar_extra=(--no-mac-metadata --no-xattrs --no-fflags)
  fi
  ( cd "$root" && COPYFILE_DISABLE=1 tar --numeric-owner ${tar_extra[@]+"${tar_extra[@]}"} \
      --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
      -czf "$out" \
      src/cain_abel \
      scripts/interp \
      scripts/pod/run_autonomous_exfil.sh \
      config/ladder.json \
      config/pins.json \
      stimuli/self_distress_pairs.jsonl \
      stimuli/eval_awareness_pairs.jsonl )
}
