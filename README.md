# Clothing Colour Counter

![tests](https://github.com/luka-vujicic/clothing-colour-counter/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Counts the people walking past a camera and records the colour of each person's shirt or jacket.
I built it to count people on campus from a phone streaming video over Wi-Fi. It works with any webcam,
video file or IP-camera URL.

Each person is counted **once**: they're tracked across frames, their torso colour is read on several
frames, and the majority vote is logged.

## Pipeline

```mermaid
flowchart LR
    src[Webcam / phone stream / video] --> yolo[YOLOv8-pose<br/>person + 17 keypoints]
    yolo --> bt[ByteTrack<br/>stable track IDs]
    bt --> torso[Torso crop<br/>shoulders + hips, shrunk 20%]
    torso --> col[Per-pixel HSV vote<br/>-> colour name]
    col --> vote[Majority over N frames<br/>per track ID]
    vote --> csv[(colour_log.csv)]
    csv --> rep[colour-report<br/>table + bar chart]
```

| Step | Why it's done this way |
|---|---|
| **Pose instead of plain detection** | Shoulder and hip keypoints give the torso directly, so the colour isn't polluted by hair, trousers or background. Keypoints with low confidence are skipped. |
| **Shrinking the torso box by 20%** | Keeps arms and the background between the arms out of the crop. |
| **Per-pixel colour vote** | Every pixel gets a colour from an HSV table and the biggest share wins. Averaging hues would break for red, which sits at both ends of the hue axis (0 and 179): the mean lands near cyan. Prints and logos also don't flip the result. |
| **Achromatic colours first** | A dark or washed-out pixel has no meaningful hue, so black / white / gray are decided on brightness and saturation before any hue range is checked. |
| **Majority vote over 10 frames** | One frame can be wrong because of a shadow or motion blur; the track ID lets several readings be combined. |
| **Latest-frame reader thread** | Network streams buffer frames; reading in a background thread and keeping only the newest frame keeps the display live. |

## Quick start

```bash
git clone https://github.com/luka-vujicic/clothing-colour-counter.git
cd clothing-colour-counter
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

colour-counter --source 0                               # webcam
colour-counter --source http://192.168.0.12:8080/video  # phone IP-camera app
colour-counter --source walkway.mp4 --no-realtime       # process every frame of a recording
```

`yolov8n-pose.pt` is downloaded by Ultralytics on the first run. Press `q` to stop.

| Option | Default | |
|---|---|---|
| `--source` | `0` | webcam index, video file or stream URL |
| `--model` | `yolov8n-pose.pt` | any Ultralytics pose model (`yolov8s-pose.pt` is more accurate, slower) |
| `--votes` | `10` | colour readings needed before a person is counted |
| `--conf` | `0.35` | person detection confidence |
| `--log` | `colour_log.csv` | output file; each run is a new *trial* |
| `--no-realtime` | off | process every frame instead of only the newest |
| `--no-show` | off | run without a window |

## Results

Every counted person becomes one CSV row:

```
trial_id,timestamp,track_id,shirt_color
1,2026-04-17 23:18:40,1,white
1,2026-04-17 23:19:02,3,black
```

`colour-report` turns the log into a table per trial and an optional chart:

```bash
colour-report colour_log.csv --chart colours.png
```
```
trial  black  white  total
-----  -----  -----  -----
    1      1      1      2
  all      1      1      2
```

## Privacy

Only the colour name, a timestamp and the tracker's temporary numeric ID are written to disk. No
images, faces or other personal features are stored, and IDs are not linked between runs. If you
record in a public space, check the local rules first (in the EU, GDPR applies to video of people).

## Tests

```bash
pip install -e ".[dev]"
pytest
```

20 tests cover the colour classifier (all colours, the red wrap-around, logos), torso cropping and
keypoint rejection, vote counting and trial numbering, the report, and the video reader. They run without
a model or camera.

## Limitations

- Colour names come from fixed HSV ranges, so strong coloured lighting (sunset, LED signs) shifts results.
- People who stay hidden behind others for a long time may get a new track ID and be counted twice.
- Patterned clothes are labelled by their dominant colour.

## License

MIT, see [LICENSE](LICENSE).
