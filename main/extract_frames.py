"""Extract the frames of every video in data/ into data/<video_id>/frames/{t:06d}.jpg (README §3).

    python main/extract_frames.py              # every video file in data/
    python main/extract_frames.py --overwrite  # re-extract even if frames/ already exists

main/run_all.sh runs it when a video of data/ has no frames/ folder yet.
"""
import argparse
import glob
import os

import cv2

DATA_DIR = "data"
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV")

# expected frame counts (README §3, after the Nov 16 swap of normal_02 / hard_02)
EXPECTED = {"easy_01": 131, "easy_02": 451, "normal_01": 321,
            "normal_02": 331, "hard_01": 601, "hard_02": 481}


def extract(video_path, out_dir, quality=95):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    t = 0
    while True:
        ok, frame = cap.read()          # frame is BGR, which is what cv2.imwrite expects
        if not ok:
            break
        cv2.imwrite(os.path.join(out_dir, f"{t:06d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
        t += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return t, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # data/ is at the repository root

    videos = sorted(p for p in glob.glob(os.path.join(DATA_DIR, "*")) if p.endswith(VIDEO_EXTS))
    if not videos:
        print(f"no video found in {DATA_DIR}/")
    for path in videos:
        video_id = os.path.splitext(os.path.basename(path))[0]
        out_dir = os.path.join(DATA_DIR, video_id, "frames")
        if os.path.isdir(out_dir) and os.listdir(out_dir) and not args.overwrite:
            print(f"{video_id}: frames/ already exists, skipped (use --overwrite)")
            continue
        n, fps = extract(path, out_dir)
        exp = EXPECTED.get(video_id)
        status = "OK" if exp is None or n == exp else f"MISMATCH (expected {exp})"
        print(f"{video_id}: {n} frames at {fps:.1f} fps -> {out_dir}  {status}")


if __name__ == "__main__":
    main()
