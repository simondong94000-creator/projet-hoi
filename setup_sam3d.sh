#!/usr/bin/env bash
# SAM 3D Objects environment (step 4a), resumable and saved for the next pod restarts.
#
#   cd /root/projet-hoi
#   nohup bash setup_sam3d.sh > setup_sam3d.log 2>&1 &     # keeps running if you close the browser
#   tail -f setup_sam3d.log                                # follow it (Ctrl+C only stops the display)
#
# First time: full install (long: pytorch3d compiles), then the finished environment is saved as
# one file in /workspace. Next times: that file is unpacked in a few minutes, nothing is rebuilt.
# Re-running after a crash skips the steps that are already done.
# Before the first run: request access on https://huggingface.co/facebook/sam-3d-objects and log in
#   python3 -c "from huggingface_hub import login; login()"   (or put the token in HF_TOKEN)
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
PACK=$STORE/envs/sam3d-objects.tar
ENV=$HOI_HOME/miniforge3/envs/sam3d-objects
SDIR=$REPO/submodules/sam-3d-objects
export UV_CACHE_DIR=$HOI_HOME/.cache/uv
# compiling pytorch3d/CUDA code runs one compiler per core, each using 1-3 GB of RAM: on a pod
# that exhausts the memory (OOM). Limit the parallel jobs (override: MAX_JOBS=2 bash setup_sam3d.sh)
export MAX_JOBS=${MAX_JOBS:-4}
# SAM 3D needs exactly torch 2.5.1 and numpy<2 (kaolin): forbid later installs from replacing them
printf "torch==2.5.1\ntorchvision==0.20.1\ntorchaudio==2.5.1\nnumpy<2\nsetuptools<81\nhuggingface_hub<1.0\n" > $HOI_HOME/sam3d_constraints.txt
export PIP_CONSTRAINT=$HOI_HOME/sam3d_constraints.txt
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu121"   # no pypi.ngc.nvidia.com (unreachable)
say() { echo -e "\n=== $(date +%H:%M) $1"; }
has() { "$ENV/bin/python" -c "import $1" 2> /dev/null; }

say "code"
[ -e "$SDIR/.git" ] || git clone https://github.com/facebookresearch/sam-3d-objects "$SDIR"

say "miniforge"
if [ ! -x $HOI_HOME/miniforge3/bin/conda ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p $HOI_HOME/miniforge3
fi
source $HOI_HOME/miniforge3/bin/activate
export PATH="$HOME/.local/bin:$PATH"
command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }

if [ ! -x "$ENV/bin/python" ] && [ -f "$PACK" ]; then
  say "FAST PATH: unpacking the saved environment $PACK"
  mkdir -p "$ENV" && tar -xf "$PACK" -C "$ENV"
  "$ENV/bin/conda-unpack"
fi

[ -x "$ENV/bin/python" ] || { say "conda environment (official file)"; mamba env create -f "$SDIR/environments/default.yml"; }
conda activate "$ENV"          # by path: works even if conda does not list the env by name
cd "$SDIR"
# the unpacked env can lose its CA bundle: pip then fails with CERTIFICATE_VERIFY_FAILED.
# Use the system bundle of the pod.
if [ -f /etc/ssl/certs/ca-certificates.crt ]; then
  export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
         REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
fi
# the sam3d_objects package itself (not kept in the saved file): its build backend (hatchling)
# is not in the env, so instead of "pip install -e ." put the source folder on the import path
SITE=$("$ENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
echo "$SDIR" > "$SITE/sam3d_objects_src.pth"

has torch && "$ENV/bin/python" -c "import torch; assert torch.__version__.startswith('2.5.1')" || {
  say "torch 2.5.1 (before the rest: auto_gptq needs it to build)"
  uv pip install --python "$ENV/bin/python" torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
      --index-url https://download.pytorch.org/whl/cu121; }
# --no-deps: its own dependencies (peft, ...) would pull the newest torch; [dev] installs them pinned
has auto_gptq || { say "auto_gptq"; BUILD_CUDA_EXT=0 pip install --no-build-isolation --no-deps auto_gptq==0.7.1; }
# uv instead of pip for the two big requirement sets: pip backtracks through every version
# (e.g. ~30 huggingface_hub 1.x releases) for many minutes; uv resolves them in seconds
# nvidia-pyindex only rewrites pip's config to add pypi.ngc.nvidia.com (unreachable here) and
# fails to build under uv: drop it with an override whose marker never matches
echo 'nvidia-pyindex ; sys_platform == "never"' > $HOI_HOME/sam3d_overrides.txt
UVP="uv pip install --python $ENV/bin/python --constraint $HOI_HOME/sam3d_constraints.txt --override $HOI_HOME/sam3d_overrides.txt --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu121"
[ -f "$ENV/.done_dev" ] || { say "requirements [dev] (uv)"; $UVP -e '.[dev]' && touch "$ENV/.done_dev"; }
pip config unset global.extra-index-url 2> /dev/null || true        # nvidia-pyindex re-adds ngc
has pytorch3d || { say "pytorch3d (compiles, 10-30 min, MAX_JOBS=$MAX_JOBS)"; pip install -e '.[p3d]'; }
# check the packages themselves, not a marker file: kaolin must come from NVIDIA's wheel page
# (the PyPI "kaolin" is an empty placeholder)
KAOLIN_LINKS=https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html
has kaolin || { say "kaolin 0.17.0 (prebuilt wheel)"; pip install kaolin==0.17.0 -f $KAOLIN_LINKS; }   # with its deps; PIP_CONSTRAINT keeps torch/numpy
# gsplat imports torch in its setup.py: build it with pip WITHOUT isolation (sees our torch).
# BUILD_NO_CUDA=1: no CUDA compile now, gsplat compiles its kernels on first use (JIT)
GSPLAT="gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7"
has gsplat || { say "gsplat"; BUILD_NO_CUDA=1 pip install --no-build-isolation --no-deps "$GSPLAT"; }
# rest of requirements.inference.txt, named directly: '-e .[inference]' would make uv rebuild gsplat
has gradio && has seaborn || { say "seaborn + gradio (uv)"; $UVP seaborn==0.13.2 gradio==5.49.0; }
[ -f "$ENV/.done_hydra" ] || { say "hydra patch"; ./patching/hydra && touch "$ENV/.done_hydra"; }
pip install -q "setuptools<81" pyyaml trimesh scikit-image fast-simplification scipy \
    "huggingface_hub[cli]<1.0" hf_transfer conda-pack   # Runpod sets HF_HUB_ENABLE_HF_TRANSFER=1

say "numpy < 2 (kaolin is compiled against numpy 1)"
python -c "import numpy, sys; sys.exit(int(numpy.__version__ >= '2'))" \
  || pip install "numpy<2" opencv-python==4.9.0.80
# removing opencv-python-headless also deletes the shared cv2/ folder: reinstall opencv-python after
pip uninstall -y -q opencv-python-headless 2> /dev/null || true
has cv2 || pip install --force-reinstall --no-deps opencv-python==4.9.0.80
say "import check (before saving anything)"
python -c "import torch, pytorch3d, kaolin, numpy; print('torch', torch.__version__, '| numpy', numpy.__version__, '| GPU', torch.cuda.is_available())"

say "freeing the download caches (the container disk is small)"
pip cache purge > /dev/null 2>&1 || true
conda clean -a -y > /dev/null 2>&1 || true
rm -rf $HOI_HOME/.cache/uv

say "weights (once, into $STORE)"
if [ ! -f "$STORE/sam3d-download/checkpoints/pipeline.yaml" ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/sam-3d-objects', repo_type='model', local_dir='$STORE/sam3d-download', max_workers=1)"
fi
mkdir -p checkpoints && ln -sfn "$STORE/sam3d-download/checkpoints" checkpoints/hf

if [ ! -f "$PACK" ]; then
  say "saving the finished environment to $PACK (for the next restarts)"
  mkdir -p "$STORE/envs"
  # conda-pack writes to /tmp then moves the file with its timestamps, which /workspace refuses:
  # pack locally, then a plain cp (no metadata) to /workspace
  "$ENV/bin/conda-pack" -p "$ENV" --format tar --ignore-editable-packages --ignore-missing-files -o $HOI_HOME/sam3d-objects.tar
  cp $HOI_HOME/sam3d-objects.tar "$PACK.part" && mv "$PACK.part" "$PACK" && rm -f $HOI_HOME/sam3d-objects.tar
fi

say "check"
ls checkpoints/hf/pipeline.yaml
echo -e "\nDONE. Use it with:\n  source $HOI_HOME/miniforge3/bin/activate && conda activate sam3d-objects\n  python main/s4a_object_mesh.py --videos easy_01"
