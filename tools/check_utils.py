"""Shared helpers for the tools/check_*.py scripts: access to the pipeline modules (main/),
loading a video's files, and drawing on frames (BGR, OpenCV)."""
import argparse
import os
import sys

import cv2
import numpy as np

# the modules of main/ are importable whatever the current folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "main"))
import common  # noqa: E402

WHITE, RED, GREEN = (255, 255, 255), (0, 0, 255), (0, 127, 0)


def video_parser(doc):
    """Argument parser with the required --video_id option."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video_id", required=True)
    return ap


def open_video(video_id):
    """Config, work/<video_id>/ folder, K matrix and frame paths of the video."""
    cfg = common.load_config()
    wd = common.work_dir(cfg, video_id)
    return cfg, wd, common.load_intrinsics(wd), common.frame_paths(cfg, video_id)


def tint(img, mask, bgr):
    """Colour the mask pixels: half the image, plus the bgr colour."""
    img[mask] = (0.5 * img[mask] + bgr).astype(np.uint8)


def outline(img, mask, bgr=RED):
    """Outer contour of the mask, 2 pixels thick."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, bgr, 2)


def label(img, text, y=30, scale=0.8, bgr=WHITE):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, bgr, 2)
