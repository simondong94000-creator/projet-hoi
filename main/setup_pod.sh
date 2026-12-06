#!/usr/bin/env bash
# Rebuild everything that lives in /root (erased when the pod stops) from GitHub + /workspace.
#
#   cd /root/projet-hoi && bash main/setup_pod.sh       # main env + HaPTIC env + links
#   bash main/setup_pod.sh --skip-haptic                 # only the SAM3/MoGe env + links
#
# Expects the heavy files in /workspace/hoi_data (kept across restarts):
#   data/  work/  haptic_output/{output,_DATA}  mano/MANO_RIGHT.pkl
# Machine other than Runpod: see HOI_HOME / HOI_STORE in main/hoi_env.sh.
cd "$(dirname "$0")/.."            # repository root (main/ is inside it)
source main/hoi_env.sh
set -e
SKIP_HAPTIC=0; [ "$1" = "--skip-haptic" ] && SKIP_HAPTIC=1
# append a line to ~/.bashrc unless it is already there
add_to_bashrc() { grep -qxF "$1" ~/.bashrc 2> /dev/null || echo "$1" >> ~/.bashrc; }
add_to_bashrc "export UV_CACHE_DIR=$UV_CACHE_DIR"

say "system packages"
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq wget git unzip libegl1 libgl1 libgles2 libglib2.0-0 > /dev/null

say "uv"
ensure_uv

say "external code (pinned commits)"
git submodule update --init --recursive || true
clone_at https://github.com/facebookresearch/sam3 submodules/sam3 31cb7e624e4fe95301b1be1d4e809111593d2e45
clone_at https://github.com/microsoft/MoGe submodules/MoGe 74fbce054ebed49800de42d0ad0e83495065719a
clone_at https://github.com/judyye/haptic submodules/haptic f9362c1bdf2c1ea2bfa695be2d4e6f362371e7df

say "links to the persistent storage ($HOI_STORE)"
mkdir -p "$HOI_STORE/data" "$HOI_STORE/work"
for d in data work; do
  if [ -L "$d" ]; then :; elif [ -e "$d" ]; then echo "!! $d exists as a real folder, left untouched"; else ln -s "$HOI_STORE/$d" "$d"; fi
done
# HaPTIC weights and data; on a new machine the folders start empty and HaPTIC's own download
# script (main/README.md) fills them through the links
for d in output _DATA; do
  mkdir -p "$HOI_STORE/haptic_output/$d"
  [ -e "submodules/haptic/$d" ] || [ -L "submodules/haptic/$d" ] || ln -s "$HOI_STORE/haptic_output/$d" "submodules/haptic/$d"
done
mkdir -p mano_models
[ -e mano_models/MANO_RIGHT.pkl ] || [ -L mano_models/MANO_RIGHT.pkl ] || ln -s "$HOI_STORE/mano/MANO_RIGHT.pkl" mano_models/MANO_RIGHT.pkl

say "environment 1: SAM3 + MoGe ($VENV_MAIN)"
[ -x $VENV_MAIN/bin/python ] || uv venv --python 3.12 $VENV_MAIN
export VIRTUAL_ENV=$VENV_MAIN
# sam3 pins numpy<2 and MoGe-3 needs numpy>=2: one resolve fails, so install them one after
# the other (the last one wins numpy>=2; sam3 runs fine with it, as in steps 1-2)
uv pip install -q -e submodules/sam3
# imported by sam3 but missing from its required dependencies
uv pip install -q einops pycocotools psutil pandas scikit-image scikit-learn decord matplotlib
uv pip install -q -e submodules/MoGe pyyaml opencv-python-headless scipy trimesh "setuptools<81"   # sam3 imports pkg_resources
# pin torch (and with it Triton 3.5): the newest Triton (3.9) cannot compile MoGe's FlexGEMM kernels
# ("Cannot bitcast pointer between different address spaces")
uv pip install -q --torch-backend=cu128 torch==2.9.1 torchvision==0.24.1 triton==3.5.1
unset VIRTUAL_ENV
rm -rf ~/.triton/cache
$VENV_MAIN/bin/python -c "import torch; assert torch.cuda.is_available(), 'torch does not see the GPU'"

if [ $SKIP_HAPTIC = 0 ]; then
  say "environment 2: HaPTIC ($VENV_HAPTIC)"
  [ -x $VENV_HAPTIC/bin/python ] || uv venv --python 3.10 $VENV_HAPTIC
  export VIRTUAL_ENV=$VENV_HAPTIC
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
ok data/ "videos: download them again into $HOI_STORE/data"
ok mano_models/MANO_RIGHT.pkl "runpodctl send it from the Mac into $HOI_STORE/mano/"
ok submodules/haptic/output/release/mix_all/checkpoints/last.ckpt "HaPTIC model: see main/README.md"
ok submodules/haptic/_DATA/data/mano/MANO_RIGHT.pkl "cp $HOI_STORE/mano/MANO_RIGHT.pkl $HOI_STORE/haptic_output/_DATA/data/mano/"
ls "$HOI_STORE/work" 2>/dev/null | sed 's/^/  results kept for: /'
add_to_bashrc "export HF_HOME=$HOI_HOME/.cache/huggingface"
echo -e "\nDone. Remaining by hand:"
echo "  1. Hugging Face login (SAM3 weights):"
echo "     export HF_HOME=$HOI_HOME/.cache/huggingface"
echo "     $VENV_MAIN/bin/python -c 'from huggingface_hub import login; login()'"
echo "  2. step 4a: nohup bash main/setup_sam3d.sh > setup_sam3d.log 2>&1 &"
