"""Multi-camera person detection, sequential baseline.

First version of the pipeline: every stage runs one after the other in a
single loop, which is simple but slow (each step waits for the previous one,
including the camera reads). It is the reference for `multi_threading.py`
and `multi_processing.py`.

One iteration of the loop:
    1. read one frame from every channel
    2. background subtraction (Mixture of Gaussians) on every channel
    3. pick the channel with the most motion and the bounding box of that motion
    4. YOLO person detection inside that box
    5. show the mosaic: frames / masks / selected channel

Press `q` in the window to stop.
"""

import cv2 as cv
import numpy as np
from collections import deque
import imutils
from yolo_api import detect
from cameras import NUM_CHANNELS, LOCAL_FRAME_SIZE, open_channel, prepare_frame

COUNT_THRESHOLD = 100         # minimum number of foreground pixels for a channel to count as "moving"
FRAME_SWITCH_THRESHOLD = 1.5  # another channel needs this many times more motion to take the focus
DETECTION_THRESHOLD = 0.60    # minimum YOLO confidence for a person
RECT_COLOR = (255, 0, 0)
SELECTED = NUM_CHANNELS       # index of the extra buffer holding the selected channel

vcaps = [open_channel(channel=i+1) for i in range(NUM_CHANNELS)]
bg_substractors = [cv.bgsegm.createBackgroundSubtractorMOG(history=200, nmixtures=3, backgroundRatio=0.95, noiseSigma=10) for _ in range(NUM_CHANNELS)]

# Frame size: every frame is resized to LOCAL_FRAME_SIZE
FRAME_W, FRAME_H = LOCAL_FRAME_SIZE
# FRAME_W, FRAME_H = int(vcaps[0].get(cv.CAP_PROP_FRAME_WIDTH)), int(vcaps[0].get(cv.CAP_PROP_FRAME_HEIGHT))  # CCTV

# White spacers / placeholders used to build the mosaic (the "2" versions are 80 px shorter: clock cropped)
SPACE_COL = np.ones((FRAME_H, 20, 3), dtype=np.uint8) * 255
SPACE_COL2 = np.ones((FRAME_H - 80, 20, 3), dtype=np.uint8) * 255
SPACE_ROW = np.ones((20, FRAME_W * NUM_CHANNELS + 20 * NUM_CHANNELS, 3), dtype=np.uint8) * 255
SPACE = np.ones((FRAME_H, FRAME_W, 3), dtype=np.uint8) * 255
SPACE2 = np.ones((FRAME_H - 80, FRAME_W, 3), dtype=np.uint8) * 255

frames_buffer = [deque(maxlen=5) for _ in range(NUM_CHANNELS + 1)]
fgMasks_buffer = [deque(maxlen=5) for _ in range(NUM_CHANNELS + 1)]
bounding_queue = deque(maxlen=5)

prv_max_idx = -1

def read_cam(channel):
    """Read one frame from a channel into its buffer."""
    ret, frame = vcaps[channel].read()
    if ret:
        frames_buffer[channel].append(prepare_frame(frame))

def bg_subtract(channel):
    """Foreground mask of the oldest buffered frame of a channel (clock area cropped)."""
    if len(frames_buffer[channel]) > 0:
        fgmask = bg_substractors[channel].apply(frames_buffer[channel][0][80:, :, :])
        fgMasks_buffer[channel].append(fgmask)

def bound_white_space():
    """Select the channel with the most motion (with hysteresis) and the bounding box of that motion."""
    global bounding_queue
    global prv_max_idx

    if all(len(fgMasks_buffer[i]) > 0 for i in range(NUM_CHANNELS)):
        masks = [fgMasks_buffer[i][0] for i in range(NUM_CHANNELS)]
        ch_counts = [np.count_nonzero(masks[i]) for i in range(NUM_CHANNELS)]
        current_max_idx = np.argmax(ch_counts)

        if ch_counts[current_max_idx] > COUNT_THRESHOLD:
            if prv_max_idx == -1 or (current_max_idx != prv_max_idx and ch_counts[current_max_idx] >= FRAME_SWITCH_THRESHOLD * ch_counts[prv_max_idx]):
                prv_max_idx = current_max_idx

            x, y, w, h = cv.boundingRect(masks[prv_max_idx])
            bounded_rect = frames_buffer[prv_max_idx][0][y:y+h, x:x+w]
            bounding_queue.append(bounded_rect)
            frames_buffer[SELECTED].append(frames_buffer[prv_max_idx][0])
            cv.rectangle(cv.cvtColor(masks[prv_max_idx], cv.COLOR_GRAY2BGR), (x, y), (x+w, y+h), (0, 255, 0), 2)
            fgMasks_buffer[SELECTED].append(masks[prv_max_idx])

def detection():
    """Run YOLO on the latest motion region (the crop is already done, so the region is the whole crop)."""
    if len(bounding_queue) > 0:
        bounded_rect = bounding_queue.popleft()
        h, w = bounded_rect.shape[:2]
        detect(0, 0, w, h, bounded_rect, model_name='YOLOv9 Tiny', detection_threshold=DETECTION_THRESHOLD, rect_color=RECT_COLOR)

try:
    while True:
        # Reading frames from all cameras
        for i in range(NUM_CHANNELS):
            read_cam(i)

        # Performing background subtraction
        for i in range(NUM_CHANNELS):
            bg_subtract(i)

        # Bounding and switching
        bound_white_space()

        # Object detection
        detection()

        all_frames_ready = all(len(frames_buffer[i]) > 0 for i in range(NUM_CHANNELS))
        all_fgMasks_ready = all(len(fgMasks_buffer[i]) > 0 for i in range(NUM_CHANNELS))

        if not (all_frames_ready and all_fgMasks_ready):
            continue

        # Combine frames and background masks for display
        combined_frame = np.hstack([np.hstack(( SPACE_COL, frames_buffer[i].popleft())) if len(frames_buffer[i]) != 0  else np.hstack(( SPACE_COL, SPACE)) for i in range(NUM_CHANNELS)])
        combined_bg = np.hstack([np.hstack(( SPACE_COL2, cv.cvtColor(fgMasks_buffer[i].popleft(), cv.COLOR_GRAY2BGR))) if len(fgMasks_buffer[i]) != 0 else np.hstack(( SPACE_COL2, SPACE2)) for i in range(NUM_CHANNELS)])
        # Row 3: selected frame and its mask (labelled with the channel number), centred with white tiles
        side = [SPACE_COL2, SPACE2] * ((NUM_CHANNELS - 2) // 2)
        bounded_frame = np.hstack(side + [SPACE_COL2, frames_buffer[SELECTED].popleft()[80:, :, :] if len(frames_buffer[SELECTED]) != 0 else SPACE2, SPACE_COL2, cv.cvtColor(cv.putText(fgMasks_buffer[SELECTED].popleft() if len(fgMasks_buffer[SELECTED]) != 0 else SPACE2, f'Ch {prv_max_idx + 1}', fontFace=cv.FONT_HERSHEY_DUPLEX, fontScale=2, color=(255, 255, 255), bottomLeftOrigin=False,  org=(FRAME_W - 200, 80), thickness=2, lineType=cv.LINE_AA), cv.COLOR_GRAY2BGR) if len(fgMasks_buffer[SELECTED]) != 0 else SPACE2] + side)
        big_frame = np.vstack(( SPACE_ROW, combined_frame, SPACE_ROW, combined_bg, SPACE_ROW, bounded_frame))
        cv.imshow('Multi-Channel Video Feed', imutils.resize(big_frame, width=1550))

        if cv.waitKey(20) & 0xFF == ord('q'):
            break

finally:
    for vcap in vcaps:
        vcap.release()
    cv.destroyAllWindows()
