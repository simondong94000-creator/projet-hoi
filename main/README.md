# main/ — hand-object reconstruction pipeline

**One entry point, one configuration** ([config.yaml](config.yaml)) for every video. From the repository root:

```bash
bash main/run_all.sh                      # every video in data/, every step; skips what is already done
bash main/run_all.sh --force easy_01      # recompute one video
```

It extracts the frames of the videos of `data/` that have none yet ([extract_frames.py](extract_frames.py),
README §3), runs the steps below, each in its own Python environment, and writes
`results/<video_id>.json`, `results/<video_id>.glb` and `results/results.zip`.
Other options (`--from N`, `--only N`): see the top of [run_all.sh](run_all.sh).

## Setup

The models need three environments that cannot be merged (different Python / torch versions).
Paths are in [hoi_env.sh](hoi_env.sh): Runpod by default; on another machine set `HOI_HOME` (venvs,
caches) and `HOI_STORE` (persistent data) first.

| Environment | Created by | Used by |
|---|---|---|
| `$HOI_HOME/venv` (Python 3.12, torch 2.9) | `bash main/setup_pod.sh` | steps 1, 2, 5 (SAM3, MoGe) |
| `$HOI_HOME/venv_haptic` (Python 3.10, torch 2.1) | `bash main/setup_pod.sh` | steps 3, 6, 7 (HaPTIC, smplx) |
| `$HOI_HOME/miniforge3/envs/sam3d-objects` (conda, torch 2.5.1) | `bash main/setup_sam3d.sh` | step 4 (SAM 3D Objects) |

The setup scripts check out the external code (SAM3, MoGe, HaPTIC, SAM 3D Objects) at the exact
commits our results were made with, the same ones as the git submodules of the repository.

Files to add by hand (`main/setup_pod.sh` lists what is missing at the end):

* `mano_models/MANO_RIGHT.pkl` (README §2), and a copy at `submodules/haptic/_DATA/data/mano/MANO_RIGHT.pkl`
  for HaPTIC's own MANO layer;
* HaPTIC weights: `cd submodules/haptic && bash scripts/dl_model.sh`
  (-> `output/release/mix_all/checkpoints/last.ckpt`);
* Hugging Face login with access to the SAM3 and SAM 3D Objects weights
  (request it on <https://huggingface.co/facebook/sam-3d-objects>).

## Steps

| # | File | Environment | Output in `work/<video_id>/` |
|---|---|---|---|
| 1 | [s1_masks.py](s1_masks.py) | venv | `masks.npz`: hand and object masks (SAM3, point prompts) |
| 2 | [s2_geometry.py](s2_geometry.py) | venv | `depth.npy`, `intrinsics.json`: metric depth and one camera K per video (MoGe) |
| 3 | [s3_hand.py](s3_hand.py) | venv_haptic | `hand.npz`: MANO hand trajectory (HaPTIC) |
| 4 | [s4a_object_mesh.py](s4a_object_mesh.py) | sam3d-objects | `object_mesh.ply`, `object_anchor.json`: metric object mesh (SAM 3D on one anchor frame) |
| 5 | [s4b_object_pose.py](s4b_object_pose.py) | venv | `object_pose.npz`: object pose per frame (render-and-compare tracking) |
| 6 | [s5_hand_object.py](s5_hand_object.py) | venv_haptic | `hand_object.npz`: hand-object refinement (contact, penetration) |
| 7 | [s6_export.py](s6_export.py) | venv_haptic | `results/`: JSON + GLB, format checks like the grader, `results.zip` |

Each file starts with a docstring that explains what the step does and why. A step can also be
run alone in its environment, e.g. `python main/s1_masks.py --videos easy_01`.
Shared code: [common.py](common.py) (config, paths, loading), [mesh_utils.py](mesh_utils.py),
[mano_utils.py](mano_utils.py) (MANO with the course settings), [track_filter.py](track_filter.py)
(smoothing and gap filling over time).

## Manual inputs (allowed by README §4)

[prompts.json](prompts.json) is the only per-video input: the SAM3 point prompts (frame, positive and
negative points for the hand and the object) and, optionally, `sam3d_frame`, the frame given to
SAM 3D. Every parameter is in [config.yaml](config.yaml), shared by all videos.

## Reproducibility

Random seeds come from `config.yaml` (`seed`, `object.sam3d_seed`), and step 4 runs SAM 3D with
deterministic torch settings.
