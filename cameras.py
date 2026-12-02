"""Video sources shared by the three pipelines (seq, multi_threading, multi_processing).

The project was first developed on a 4-channel CCTV recorder (RTSP). It now
runs on two local cameras instead:

* channel 1: the PC webcam
* channel 2: a phone camera streamed with the DroidCam app

The original CCTV code is kept below, commented out.
"""

import cv2 as cv

PC_CAMERA_INDEX = 0                               # OpenCV index of the PC webcam
PHONE_URL = "http://10.69.185.54:4747/video"      # DroidCam stream: IP and port shown in the app
LOCAL_FRAME_SIZE = (640, 480)  # (width, height): the two cameras have different resolutions, so both are resized to this

NUM_CHANNELS = 2  # PC webcam + phone (the CCTV had 4 channels)


# ---------------------------------------------------------------------------
# CCTV (original setup, replaced by the local cameras)
# ---------------------------------------------------------------------------
# import os
#
# NUM_CHANNELS = 4
#
# def get_vcap(channel):
#     ip = "10.1.67.111"
#     RTSP_PORT = "554"
#     USER = "admin"
#     PASS = "<password>"
#     RTSP_LINK = f"rtsp://{USER}:{PASS}@{ip}:{RTSP_PORT}/cam/realmonitor?channel={channel}&subtype=0"
#     os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp"
#     return cv.VideoCapture(RTSP_LINK, cv.CAP_FFMPEG)


def get_local_vcap(channel):
    """Open a local camera: channel 1 is the PC webcam, channel 2 the phone (DroidCam)."""
    if channel == 1:
        return cv.VideoCapture(PC_CAMERA_INDEX, cv.CAP_DSHOW)  # DirectShow opens Windows webcams much faster
    # 3 s timeouts: an unreachable phone fails after 3 s instead of 30 s (the FFmpeg default)
    return cv.VideoCapture(PHONE_URL, cv.CAP_FFMPEG, [cv.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv.CAP_PROP_READ_TIMEOUT_MSEC, 3000])


def open_channel(channel):
    """Open channel `channel` (1-based)."""
    vcap = get_local_vcap(channel)
    # vcap = get_vcap(channel)  # CCTV
    if not vcap.isOpened():
        source = f"PC camera {PC_CAMERA_INDEX}" if channel == 1 else f"{PHONE_URL}, is DroidCam open on the phone?"
        print(f"[cameras] Could not open channel {channel} ({source}).")
    return vcap


def prepare_frame(frame):
    """Resize every frame to LOCAL_FRAME_SIZE so the two cameras can be tiled together."""
    return cv.resize(frame, LOCAL_FRAME_SIZE)
