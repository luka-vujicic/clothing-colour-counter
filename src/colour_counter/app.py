"""
Live counter: detect and track people with YOLOv8-pose + ByteTrack, read the colour of each
person's torso, and log every newly counted person to a CSV file.

    colour-counter --source 0                              # webcam
    colour-counter --source http://192.168.0.12:8080/video # phone IP-camera app
    colour-counter --source walkway.mp4 --no-realtime      # every frame of a recording
"""

import argparse
import time

import cv2

from .colours import SWATCH_BGR, classify_shirt_color
from .logger import ColourVoteLogger
from .stream import LatestFrameStream
from .torso import crop, torso_box

PERSON_CLASS = 0  # COCO


def draw_person(frame, box, torso, track_id, status, confirmed):
    x1, y1, x2, y2 = box
    colour = (0, 220, 0) if confirmed else (0, 165, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    if torso is not None:
        cv2.rectangle(frame, torso[:2], torso[2:], (255, 0, 0), 1)
    label = f"ID {track_id} | {status}"
    cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    if confirmed:
        cv2.rectangle(frame, (x2 - 18, y1 + 4), (x2 - 4, y1 + 18), SWATCH_BGR.get(status, (0, 0, 0)), -1)


def process_frame(model, frame, logger, conf=0.35):
    """Runs tracking on one frame, updates the logger and draws the overlay in place."""
    result = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[PERSON_CLASS],
                         conf=conf, verbose=False)[0]
    if result.boxes is None or result.boxes.id is None or result.keypoints is None:
        return 0
    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    ids = result.boxes.id.cpu().numpy().astype(int)
    kp_xy = result.keypoints.xy.cpu().numpy()
    kp_conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else [None] * len(ids)
    for box, track_id, xy, kc in zip(boxes, ids, kp_xy, kp_conf):
        tbox = torso_box(xy, frame.shape, kc)
        colour = classify_shirt_color(crop(frame, tbox))
        status, confirmed = logger.update(track_id, colour)
        draw_person(frame, box, tbox, track_id, status, confirmed)
    return len(ids)


def draw_summary(frame, logger, fps):
    counts = logger.counts()
    text = f"Trial {logger.trial_id} | counted: {sum(counts.values())} | {fps:4.1f} fps"
    cv2.putText(frame, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    x = 15
    for name, n in counts.most_common():
        cv2.rectangle(frame, (x, 45), (x + 18, 63), SWATCH_BGR.get(name, (0, 0, 0)), -1)
        cv2.putText(frame, str(n), (x + 22, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        x += 60


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count people by shirt/jacket colour.")
    parser.add_argument("--source", default="0", help="webcam index, video file or stream URL")
    parser.add_argument("--model", default="yolov8n-pose.pt", help="any Ultralytics pose model")
    parser.add_argument("--log", default="colour_log.csv", help="CSV file that counted people are appended to")
    parser.add_argument("--votes", type=int, default=10, help="readings needed before a person is counted")
    parser.add_argument("--conf", type=float, default=0.35, help="person detection confidence")
    parser.add_argument("--no-realtime", action="store_true", help="process every frame (for video files)")
    parser.add_argument("--no-show", action="store_true", help="don't open a window")
    args = parser.parse_args(argv)

    from ultralytics import YOLO  # imported here so the rest of the package works without it

    model = YOLO(args.model)
    logger = ColourVoteLogger(args.log, required_votes=args.votes)
    stream = LatestFrameStream(args.source, realtime=not args.no_realtime).start()
    print(f"Trial {logger.trial_id}: reading {args.source}, logging to {args.log}. Press q to stop.")

    last, fps = time.perf_counter(), 0.0
    try:
        while True:
            ok, frame = stream.read()
            if not ok:
                break
            process_frame(model, frame, logger, args.conf)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            draw_summary(frame, logger, fps)
            if not args.no_show:
                cv2.imshow("Clothing colour counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stream.stop()
        cv2.destroyAllWindows()
    counts = logger.counts()
    print(f"Trial {logger.trial_id} finished: {sum(counts.values())} people counted {dict(counts)}")


if __name__ == "__main__":
    main()
