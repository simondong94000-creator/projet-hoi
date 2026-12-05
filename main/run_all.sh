#!/usr/bin/env bash
# Run the whole pipeline, each step in its own environment.
#
#   bash main/run_all.sh                          # every video, every step, skips what is already done
#   bash main/run_all.sh easy_01 hard_02          # only these videos
#   bash main/run_all.sh --from 3                 # start at step 3 (1 masks, 2 geometry, 3 hand, 4 object mesh, 5 object pose, 6 hand-object, 7 export)
#   bash main/run_all.sh --only 2                 # only step 2
#   bash main/run_all.sh --force easy_01          # recompute even if the outputs exist
#   nohup bash run_all.sh > run_all.log 2>&1 &   # in the background
#
# Environments (created by setup_pod.sh and setup_sam3d.sh):
#   steps 1-2  /root/venv          (SAM3, MoGe)
#   step 3     /root/venv_haptic   (HaPTIC)
#   step 4     conda sam3d-objects (SAM 3D Objects)
#   step 5     /root/venv          (object pose tracking, plain torch)
#   step 6     /root/venv_haptic   (hand-object optimisation: contact + penetration, needs smplx)
#   step 7     /root/venv_haptic   (export to results/, needs smplx)
# Paths: Runpod by default. On another machine (AWS, GCP, ...), before running:
#   export HOI_HOME=$HOME                 # where the venvs, miniforge and caches go (Runpod: /root)
#   export HOI_STORE=/data/hoi_data       # persistent folder: data, work, weights (Runpod: /workspace/hoi_data)
HOI_HOME="${HOI_HOME:-/root}"
HOI_STORE="${HOI_STORE:-/workspace/hoi_data}"
SUDO=""; [ "$(id -u)" != 0 ] && SUDO=sudo
set -e
cd "$(dirname "$0")/.."            # repository root (main/ is inside it)
# Runpod sets HF_HOME=/workspace/.cache/huggingface; downloads there end up truncated (0-byte
# sam3.pt). Keep the Hugging Face cache on the local disk.
export HF_HOME=$HOI_HOME/.cache/huggingface
# the unpacked SAM 3D env lost its CA bundle (CERTIFICATE_VERIFY_FAILED when downloading weights):
# point every step to the pod's system bundle
if [ -f /etc/ssl/certs/ca-certificates.crt ]; then
  export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
fi
FROM=1; ONLY=""; FORCE=0; VIDEOS=()
while [ $# -gt 0 ]; do
  case $1 in
    --from) FROM=$2; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) VIDEOS+=("$1"); shift ;;
  esac
done
[ ${#VIDEOS[@]} -eq 0 ] && VIDEOS=($(ls -d data/*/frames 2> /dev/null | cut -d/ -f2 | grep -v '^extreme'))
[ ${#VIDEOS[@]} -eq 0 ] && { echo "no video in data/*/frames (run tools/extract_frames.py)"; exit 1; }

say() { echo -e "\n=== $(date +%H:%M) $1"; }
want() { [ -n "$ONLY" ] && [ "$ONLY" = "$1" ] && return 0; [ -z "$ONLY" ] && [ "$1" -ge "$FROM" ]; }

# videos of this step whose output file is missing (all of them with --force)
todo() {
  local out=$1 v list=()
  for v in "${VIDEOS[@]}"; do
    local f="work/$v/$out"
    # the export is cheap and must follow any change upstream: always redo it
    if [ $FORCE = 1 ] || [ "$out" = "RESULT" ] || [ ! -f "$f" ]; then list+=("$v"); fi
  done
  echo "${list[@]}"
}

run_step() {   # run_step <number> <name> <output file> <python> <script>
  local n=$1 name=$2 out=$3 py=$4 script=$5
  want "$n" || return 0
  local vids; vids=$(todo "$out")
  if [ -z "$vids" ]; then say "step $n $name: already done for ${VIDEOS[*]}"; return 0; fi
  [ -x "$py" ] || { echo "!! $py not found: run the setup script for step $n"; exit 1; }
  say "step $n $name: $vids"
  # an active conda env exports CC/CXX = conda's compiler, which cannot see /usr/include:
  # Triton (MoGe, SAM3) then fails to build its CUDA helper. Run each step with a clean env.
  # SAM 3D (conda env) needs CONDA_PREFIX = its own env (it sets CUDA_HOME from it)
  local prefix=""
  case $py in */miniforge3/envs/*) prefix="CONDA_PREFIX=$(dirname "$(dirname "$py")")" ;; esac
  env -u CC -u CXX -u CFLAGS -u CXXFLAGS -u LDFLAGS -u CPPFLAGS -u CONDA_PREFIX $prefix \
      PATH="$(dirname "$py"):/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin" \
      "$py" "$script" --videos $vids
}

run_step 1 masks      masks.npz         $HOI_HOME/venv/bin/python        main/s1_masks.py
run_step 2 geometry   depth.npy         $HOI_HOME/venv/bin/python        main/s2_geometry.py
run_step 3 hand       hand.npz          $HOI_HOME/venv_haptic/bin/python main/s3_hand.py
run_step 4 object     object_mesh.ply   $HOI_HOME/miniforge3/envs/sam3d-objects/bin/python main/s4a_object_mesh.py
run_step 5 objpose    object_pose.npz   $HOI_HOME/venv/bin/python        main/s4b_object_pose.py
run_step 6 handobj    hand_object.npz   $HOI_HOME/venv_haptic/bin/python main/s5_hand_object.py
run_step 7 export     RESULT            $HOI_HOME/venv_haptic/bin/python main/s6_export.py

say "summary"
for v in "${VIDEOS[@]}"; do
  line="  $v:"
  for f in masks.npz depth.npy hand.npz object_mesh.ply object_pose.npz; do
    [ -f "work/$v/$f" ] && line="$line  $f" || line="$line  (no $f)"
  done
  echo "$line"
done
