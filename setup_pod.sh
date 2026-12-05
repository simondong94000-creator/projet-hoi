#!/usr/bin/env bash
# Rebuild everything that lives in /root (erased when the pod stops) from GitHub + /workspace.
#
#   cd /root/projet-hoi && bash setup_pod.sh            # main env + HaPTIC env + links
#   bash setup_pod.sh --skip-haptic                      # only the SAM3/MoGe env + links
#
# Expects the heavy files in /workspace/hoi_data (kept across restarts):
#   data/  work/  haptic_output/{output,_DATA}  mano/MANO_RIGHT.pkl
# Paths: Runpod by default. On another machine (AWS, GCP, ...), before running:
#   export HOI_HOME=$HOME                 # where the venvs, miniforge and caches go (Runpod: /root)
#   export HOI_STORE=/data/hoi_data       # persistent folder: data, work, weights (Runpod: /workspace/hoi_data)
HOI_HOME="${HOI_HOME:-/root}"
HOI_STORE="${HOI_STORE:-/workspace/hoi_data}"
SUDO=""; [ "$(id -u)" != 0 ] && SUDO=sudo
set -e
cd "$(dirname "$0")"
REPO=$(pwd)
STORE="$HOI_STORE"
SKIP_HAPTIC=0; [ "$1" = "--skip-haptic" ] && SKIP_HAPTIC=1
export UV_CACHE_DIR=$HOI_HOME/.cache/uv
grep -q UV_CACHE_DIR ~/.bashrc || echo "export UV_CACHE_DIR=$HOI_HOME/.cache/uv" >> ~/.bashrc
say() { echo -e "\n=== $1"; }

say "system packages"
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq wget git unzip libegl1 libgl1 libgles2 libglib2.0-0 > /dev/null

say "uv"
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
grep -q UV_CACHE_DIR ~/.bashrc || echo "export UV_CACHE_DIR=$HOI_HOME/.cache/uv" >> ~/.bashrc

say "external code (submodules)"
git submodule update --init --recursive || true
clone_if_missing() { [ -d "$2/.git" ] || [ -f "$2/.git" ] || git clone "$1" "$2"; }
clone_if_missing https://github.com/facebookresearch/sam3 submodules/sam3
clone_if_missing https://github.com/microsoft/MoGe submodules/MoGe
clone_if_missing https://github.com/judyye/haptic submodules/haptic

say "links to the persistent storage ($STORE)"
mkdir -p "$STORE/data" "$STORE/work"
for d in data work; do
  if [ -L "$d" ]; then :; elif [ -e "$d" ]; then echo "!! $d exists as a real folder, left untouched"; else ln -s "$STORE/$d" "$d"; fi
done
for d in output _DATA; do
  [ -e "submodules/haptic/$d" ] || ln -s "$STORE/haptic_output/$d" "submodules/haptic/$d"
done
mkdir -p mano_models
[ -e mano_models/MANO_RIGHT.pkl ] || ln -s "$STORE/mano/MANO_RIGHT.pkl" mano_models/MANO_RIGHT.pkl

say "environment 1: SAM3 + MoGe ($HOI_HOME/venv)"
[ -x $HOI_HOME/venv/bin/python ] || uv venv --python 3.12 $HOI_HOME/venv
# sam3 pins numpy<2 and MoGe-3 needs numpy>=2: one resolve fails, so install them one after
# the other (the last one wins numpy>=2; sam3 runs fine with it, as in steps 1-2)
VIRTUAL_ENV=$HOI_HOME/venv uv pip install -q -e submodules/sam3
# imported by sam3 but missing from its required dependencies
VIRTUAL_ENV=$HOI_HOME/venv uv pip install -q einops pycocotools psutil pandas scikit-image scikit-learn decord matplotlib
VIRTUAL_ENV=$HOI_HOME/venv uv pip install -q -e submodules/MoGe pyyaml opencv-python-headless scipy trimesh "setuptools<81"   # sam3 imports pkg_resources
# pin torch (and with it Triton 3.5): the newest Triton (3.9) cannot compile MoGe's FlexGEMM kernels
# ("Cannot bitcast pointer between different address spaces")
VIRTUAL_ENV=$HOI_HOME/venv uv pip install -q --torch-backend=cu128 torch==2.9.1 torchvision==0.24.1 triton==3.5.1
rm -rf ~/.triton/cache
$HOI_HOME/venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'torch does not see the GPU'"

if [ $SKIP_HAPTIC = 0 ]; then
  say "environment 2: HaPTIC ($HOI_HOME/venv_haptic)"
  [ -x $HOI_HOME/venv_haptic/bin/python ] || uv venv --python 3.10 $HOI_HOME/venv_haptic
  export VIRTUAL_ENV=$HOI_HOME/venv_haptic
  uv pip install -q torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
  uv pip install -q pytorch3d --find-links https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt211/download.html
  grep -v -E "detectron2|mmcv|xtcocotools|chumpy" submodules/haptic/requirements.txt > /tmp/req_haptic.txt
  uv pip install -q -r /tmp/req_haptic.txt
  uv pip install -q pip "setuptools<81" wheel pyyaml scipy imageio-ffmpeg matplotlib einops trimesh smplx
  uv pip install -q --no-build-isolation "git+https://github.com/mattloper/chumpy"
  unset VIRTUAL_ENV
fi

say "checks"
ok() { [ -e "$1" ] && echo "  ok      $1" || echo "  MISSING $1   <- $2"; }
ok data/ "videos: download them again into $STORE/data"
ok mano_models/MANO_RIGHT.pkl "runpodctl send it from the Mac into $STORE/mano/"
ok submodules/haptic/output/release/mix_all/checkpoints/last.ckpt "HaPTIC model: see docs/setup_haptic.md"
ok submodules/haptic/_DATA/data/mano/MANO_RIGHT.pkl "cp $STORE/mano/MANO_RIGHT.pkl $STORE/haptic_output/_DATA/data/mano/"
ls "$STORE/work" 2>/dev/null | sed 's/^/  results kept for: /'
grep -q "HF_HOME=$HOI_HOME/.cache/huggingface" ~/.bashrc || echo "export HF_HOME=$HOI_HOME/.cache/huggingface" >> ~/.bashrc
echo -e "\nDone. Remaining by hand:"
echo "  1. Hugging Face login (SAM3 weights):"
echo "     export HF_HOME=$HOI_HOME/.cache/huggingface"
echo "     $HOI_HOME/venv/bin/python -c 'from huggingface_hub import login; login()'"
echo "  2. step 4a: nohup bash setup_sam3d.sh > setup_sam3d.log 2>&1 &"
