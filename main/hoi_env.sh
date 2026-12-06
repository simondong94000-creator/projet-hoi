# Settings shared by the shell scripts of main/ (run_all.sh, setup_pod.sh, setup_sam3d.sh).
# Source it from the repository root (`source main/hoi_env.sh`), do not run it.
#
# Paths: Runpod by default. On another machine (AWS, GCP, ...), before running a script:
#   export HOI_HOME=$HOME                 # where the venvs, miniforge and caches go (Runpod: /root)
#   export HOI_STORE=/data/hoi_data       # persistent folder: data, work, weights (Runpod: /workspace/hoi_data)
HOI_HOME="${HOI_HOME:-/root}"
HOI_STORE="${HOI_STORE:-/workspace/hoi_data}"
SUDO=""
if [ "$(id -u)" != 0 ]; then SUDO=sudo; fi
export UV_CACHE_DIR=$HOI_HOME/.cache/uv

# Python environments (created by setup_pod.sh and setup_sam3d.sh)
VENV_MAIN=$HOI_HOME/venv                                 # SAM3, MoGe, object pose tracking
VENV_HAPTIC=$HOI_HOME/venv_haptic                        # HaPTIC, smplx (hand, hand-object, export)
ENV_SAM3D=$HOI_HOME/miniforge3/envs/sam3d-objects        # SAM 3D Objects (conda)

# Timestamped step title in the logs
say() { echo -e "\n=== $(date +%H:%M) $1"; }

# The unpacked SAM 3D env loses its CA bundle (CERTIFICATE_VERIFY_FAILED when downloading weights
# or with pip): use the system bundle instead.
use_system_certs() {
  local ca=/etc/ssl/certs/ca-certificates.crt
  if [ -f "$ca" ]; then
    export SSL_CERT_FILE=$ca PIP_CERT=$ca REQUESTS_CA_BUNDLE=$ca
  fi
}

# uv on the PATH, installed if missing
ensure_uv() {
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
}

# External code at the exact commit our results were made with. In the git repository the
# submodules pin the same commits; main.zip alone does not carry them, so clone if missing,
# then always check out the pinned commit (a no-op when it is already there).
clone_at() {   # clone_at <url> <folder> <commit>
  [ -e "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
  git -C "$2" submodule update -q --init --recursive
}
