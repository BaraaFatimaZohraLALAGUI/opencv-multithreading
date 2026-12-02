# opencv-multithreading

Real-time person detection over several surveillance cameras at once, built with
OpenCV and YOLO. The goal of this project was to find out how to keep a
multi-camera pipeline real-time on a single machine, so the same pipeline is
implemented three times: **sequentially**, with **threads** and with
**processes**.

It was first developed on a 4-channel CCTV system (RTSP). It now runs on two
local cameras, a PC webcam and a phone camera (DroidCam). The CCTV code is
kept, commented out, in [`cameras.py`](cameras.py).

## How it works

Running a detector on every frame of every camera is expensive and most of
the time nothing happens. The pipeline therefore uses cheap **background
subtraction** to find *where* and *on which camera* something moves, and runs
**YOLO only on that region**.

```mermaid
flowchart LR
    subgraph per camera
        A[read_cam] -->|frames| B[bg_subtract<br/>Mixture of Gaussians]
    end
    B -->|foreground masks| C[bound_white_space<br/>select channel + motion box]
    A -.->|frame of the selected channel| C
    C -->|cropped region| D[detection<br/>YOLO, class 'person']
    D --> E[display<br/>mosaic]
    B --> E
    A --> E
```

1. **Capture** (`read_cam`): one producer per camera. Buffers are small
   (5 frames) and drop old frames, so a slow stage causes dropped frames, not latency.
2. **Background subtraction** (`bg_subtract`): `cv2.bgsegm` Mixture of Gaussians
   (`history=200, nmixtures=3, backgroundRatio=0.95`) gives a foreground mask for
   each camera. The top 80 px are cropped first because the CCTV burns a clock
   into the image, and the ticking seconds would count as motion.
3. **Channel selection** (`bound_white_space`): the amount of motion in a channel
   is the number of foreground pixels. The channel with the most motion is
   selected if it is above `COUNT_THRESHOLD`. To avoid flickering between
   cameras, the focus only switches when another channel has
   `FRAME_SWITCH_THRESHOLD` times more motion than the current one (hysteresis).
   The bounding rectangle of the mask (`cv2.boundingRect`) gives the region of
   interest.
4. **Detection** (`detection` + `yolo_api.detect`): YOLO (YOLOv9-tiny by default)
   runs on that region only and keeps the `person` boxes above `DETECTION_THRESHOLD`.
5. **Display**: one window with three rows:
   - row 1: the live frame of every camera
   - row 2: the foreground mask of every camera
   - row 3: the selected camera with the YOLO boxes, and its mask with the motion box

## The three implementations

| File | Concurrency | Notes |
|---|---|---|
| [`seq.py`](seq.py) | none: one loop runs every stage in turn | baseline, simplest to read |
| [`multi_threading.py`](multi_threading.py) | one thread per stage and per camera, `deque` buffers + locks | stages overlap in time; all threads share one interpreter (OpenCV and PyTorch release the GIL inside their C++ code, the Python glue does not) |
| [`multi_processing.py`](multi_processing.py) | one process per stage and per camera | true parallelism; most complete version |

In the multiprocessing version, several processes need the *same* frame: the
background subtraction, the channel selection and the display. A
`multiprocessing.Queue` can only `get()` (pop) an item, not read it.
[`quueuue.py`](quueuue.py) adds `RetrievalQueues`, a queue paired with a
`Manager().list()` mirror, so a process can peek at the oldest item with
`q[0]` without removing it.

## Project structure

```
cameras.py            video sources: PC webcam + phone (CCTV code kept, commented out)
seq.py                sequential pipeline
multi_threading.py    threaded pipeline
multi_processing.py   multiprocess pipeline
quueuue.py            RetrievalQueues: multiprocessing queue that can be peeked
yolo_api.py           YOLO loading (cached) and person detection in a region
models/yolov9t.pt     YOLOv9-tiny weights
```

## Installation

Python 3.10 to 3.12.

```bash
conda create -n opencv-multithreading python=3.11
conda activate opencv-multithreading
pip install -r requirements.txt
```

`cv2.bgsegm` only exists in **opencv-contrib-python**. If you get
`AttributeError: module 'cv2' has no attribute 'bgsegm'`, another package
installed the plain `opencv-python` over it:

```bash
pip uninstall -y opencv-python opencv-contrib-python
pip install opencv-contrib-python
```

## Choosing the cameras

The cameras are set at the top of [`cameras.py`](cameras.py):

| Channel | Source | Setting |
|---|---|---|
| 1 | PC webcam | `PC_CAMERA_INDEX = 0` |
| 2 | phone running [DroidCam](https://www.dev47apps.com/) | `PHONE_URL = "http://10.69.185.54:4747/video"` |

Open DroidCam on the phone (PC and phone on the same Wi-Fi) and put the IP and
port it shows in `PHONE_URL`. `PHONE_URL` accepts anything OpenCV can open, so
a video file path also works. Both images are resized to 640x480 so they can
be tiled together.

To go back to the CCTV, uncomment the CCTV block in `cameras.py` (and the
`get_vcap` line in `open_channel`), then set the recorder IP and credentials.

## Running

Run any of the three versions from the repository folder; press **q** in the
window to quit.

```bash
python seq.py
python multi_threading.py
python multi_processing.py
```

On Windows, `multi_processing.py` needs a few seconds before the window appears,
because each process starts its own Python interpreter and imports PyTorch.

## Parameters

Set at the top of each script:

| Name | Default | Meaning |
|---|---|---|
| `COUNT_THRESHOLD` | 100 | minimum foreground pixels for a channel to be considered moving |
| `FRAME_SWITCH_THRESHOLD` | 2 (processes), 1.5 (others) | ratio of motion needed to switch to another channel |
| `DETECTION_THRESHOLD` | 0.60 | minimum YOLO confidence |
| `RECT_COLOR` | red / blue | color of the person boxes (BGR) |
| model | `'YOLOv9 Tiny'` | any key of `models` in `yolo_api.py`; missing official weights are downloaded by Ultralytics |

## Limitations

- The bounding box covers *all* moving pixels of the selected camera, so two
  people far apart give one large region, and mask noise can enlarge it.
- In `multi_processing.py`, each peek (`q[0]`) copies a whole frame through
  the Manager process. This is the main cost of the multiprocess version, and
  shared memory would be the next step.
- The 80 px clock crop is also applied to the local cameras, where it is not needed.
- Windows is the main target (`cv2.CAP_DSHOW` for the webcam). `Queue.qsize()`,
  used by `RetrievalQueues`, is not implemented on macOS.
