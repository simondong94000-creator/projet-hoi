# HaPTIC environment (step 3)

HaPTIC needs Python 3.10 and torch 2.1 (cu121), which clash with the SAM3/MoGe environment,
so it gets its own venv. We skip its detector (detectron2 + ViTPose): our hand boxes come from
the SAM3 hand masks.

```bash
cd /root/projet-hoi            # or /workspace/projet-hoi
export UV_CACHE_DIR=/root/.cache/uv

# 1. code (as a git submodule, README §submodules)
git submodule add https://github.com/judyye/haptic submodules/haptic

# 2. separate environment
uv venv --python 3.10 /root/venv_haptic
source /root/venv_haptic/bin/activate
uv pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install pytorch3d --find-links https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt211/download.html
grep -v -E "detectron2|mmcv|xtcocotools|chumpy" submodules/haptic/requirements.txt > /tmp/req_haptic.txt
uv pip install -r /tmp/req_haptic.txt
uv pip install setuptools wheel && uv pip install --no-build-isolation "git+https://github.com/mattloper/chumpy"
uv pip install pyyaml scipy imageio-ffmpeg

# 3. pretrained model (-> submodules/haptic/output/release/mix_all/)
cd submodules/haptic && bash scripts/dl_model.sh && cd ../..

# 4. MANO for HaPTIC's own MANO layer: s3_hand.py tells you the exact path it expects
#    if the file is missing; copy mano_models/MANO_RIGHT.pkl there.
```

Check: `python -c "import torch, pytorch3d, xformers; print(torch.cuda.is_available())"` -> True
