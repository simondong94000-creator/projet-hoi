"""Click SAM3 point prompts on a frame and save them into main/prompts.json.
Runs on your laptop (needs a screen), not on the GPU server.

    python tools/pick_prompts.py --video_id easy_01 --frame 0

In the window:
    h / o        choose the target: hand or object
    left click   point (positive by default)
    n            switch positive / negative mode (negative = something that is NOT the target)
    right click  negative point (same as n + left click)
    u            undo the last point
    s            save to main/prompts.json and quit
    q            quit without saving
Clicks for the chosen frame replace earlier clicks for that frame and target.
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
from PIL import Image

PROMPTS = "main/prompts.json"
COLORS = {"hand": "cyan", "object": "lime"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_id", required=True)
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()

    img = Image.open(f"data/{args.video_id}/frames/{args.frame:06d}.jpg")
    clicks = {"hand": [], "object": []}             # (x, y, label)
    state = {"target": "hand", "save": False, "negative": False}

    fig, ax = plt.subplots(figsize=(12, 8))

    def redraw():
        ax.clear()
        ax.imshow(img)
        for tgt, pts in clicks.items():
            for x, y, lab in pts:
                ax.scatter([x], [y], s=120, c=COLORS[tgt], marker="*" if lab else "x",
                           edgecolors="black")
        mode = "NEGATIVE (x)" if state["negative"] else "positive (*)"
        ax.set_title(f"{args.video_id} frame {args.frame} | target = {state['target'].upper()} "
                     f"| click = {mode}\nh/o target, n +/- mode, u undo, s save, q quit")
        fig.canvas.draw_idle()

    def on_click(e):
        if e.inaxes != ax or e.button not in (1, 3):
            return
        positive = e.button == 1 and not state["negative"]
        clicks[state["target"]].append((round(e.xdata, 1), round(e.ydata, 1), 1 if positive else 0))
        redraw()

    def on_key(e):
        if e.key in ("h", "o"):
            state["target"] = "hand" if e.key == "h" else "object"
        elif e.key == "n":
            state["negative"] = not state["negative"]
        elif e.key == "u" and clicks[state["target"]]:
            clicks[state["target"]].pop()
        elif e.key == "s":
            state["save"] = True
            plt.close(fig)
            return
        elif e.key == "q":
            plt.close(fig)
            return
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()

    if not state["save"]:
        print("not saved")
        return
    data = json.load(open(PROMPTS)) if os.path.exists(PROMPTS) else {}
    entries = data.setdefault(args.video_id, {}).setdefault("sam3", [])
    for tgt, pts in clicks.items():
        if not pts:
            continue
        entries[:] = [p for p in entries if not (p["frame"] == args.frame and p["target"] == tgt)]
        entries.append({"frame": args.frame, "target": tgt,
                        "points": [[x, y] for x, y, _ in pts], "labels": [l for _, _, l in pts]})
    with open(PROMPTS, "w") as f:
        json.dump(data, f, indent=1)
    print(f"saved {sum(len(v) for v in clicks.values())} clicks for {args.video_id} frame {args.frame}")


if __name__ == "__main__":
    main()