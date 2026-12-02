"""Multi-camera person detection, one OS process per pipeline stage.

This is the most complete of the three versions (see also `seq.py` and
`multi_threading.py`). Every stage runs in its own process so that the camera
reads, the background subtraction and the YOLO inference run truly in parallel
(no GIL).

Pipeline (N = NUM_CHANNELS)::

    read_cam x N ──► frames_queues[i] ──► bg_subtract x N ──► fgMasks_queues[i]
                                                                   │
                         bound_white_space  ◄──────────────────────┘
                         (picks the channel with the most motion and
                          its bounding box)
                                   │ cropped_queue
                                   ▼
                              detection  (YOLO, persons only)
                                   │ bound_fr_fg
                                   ▼
                     main process: builds the mosaic and shows it

Display (one window):
    row 1: live frame of every channel
    row 2: foreground mask of every channel
    row 3: the selected channel with the YOLO boxes, and its mask with the motion box

Press `q` in the window to stop.
"""

import numpy as np
import cv2 as cv
import imutils
import multiprocessing
import time
from yolo_api import detect
from quueuue import RetrievalQueues
from cameras import NUM_CHANNELS, open_channel, prepare_frame

COUNT_THRESHOLD = 100        # minimum number of foreground pixels for a channel to count as "moving"
FRAME_SWITCH_THRESHOLD = 2   # another channel must have this many times more motion to take the focus (avoids flickering)
DETECTION_THRESHOLD = 0.60   # minimum YOLO confidence for a person
RECT_COLOR = (0, 0, 255)     # BGR color for detection rectangle
CLOCK_HEIGHT = 80            # the CCTV burns a clock in the top 80 px of each frame; it is cropped before background subtraction
SPACE_COL = 20               # white gap between tiles (px)
SPACE_ROW = 20
NUM_ROWS = 3
PADDING = 20


'''
the issues:
    - multiprocessing queues are not subscriptable
    - I cannot get an element without popping it from the queue
    - sol: rewrite the queue class by adding a get attribute method
    https://stackoverflow.com/questions/55721325/how-to-extract-multiprocessing-queue-elements-without-removing
    https://github.com/python/cpython/blob/main/Lib/multiprocessing/queues.py

'''


def read_cam(channel, frame_queue, stop_event):
    """Producer: read frames from one channel and push them into `frame_queue`.

    The queue drops frames when full, so a slow consumer never makes the camera lag behind.
    """
    vcap = open_channel(channel)
    # vcap = cv.VideoCapture(0, cv.CAP_DSHOW)
    while not stop_event.is_set():
        ret, frame = vcap.read()
        if ret:
            frame_queue.put(prepare_frame(frame))
        else:
            print(f"Channel {channel} failed to capture frame.")
            break
    vcap.release()


def bg_subtract(frames_queue, fgMasks_queue, stop_event):
    """Compute the foreground mask of the newest frame of one channel (Mixture of Gaussians).

    The frame is only peeked (`frames_queue[0]`), not removed, because the
    display also needs it. The clock area is cropped first so the ticking
    seconds are not detected as motion.
    """
    bg_subtractor = cv.bgsegm.createBackgroundSubtractorMOG(history=200, nmixtures=3, backgroundRatio=0.95, noiseSigma=10)
    while not stop_event.is_set():
        if frames_queue.qsize()>0:
            try:
                frame = frames_queue[0][80:, :, :]
            except IndexError:  # the display took the frame between qsize() and [0]
                continue
            fgmask = bg_subtractor.apply(frame)
            fgMasks_queue.put(fgmask)


def bound_white_space(frames_queues, fgMasks_queues, bound_fr_fg, cropped_queue, x, y, w, h, stop_event):
    """Choose which channel to focus on, and where the motion is in it.

    The motion of a channel is the number of white pixels in its mask. The
    channel with the most motion is selected, but the focus only switches away
    from the current channel when the new one has FRAME_SWITCH_THRESHOLD times
    more motion (hysteresis). The bounding rectangle of the selected mask is
    sent with the frame to `detection`, and the mask with that rectangle drawn
    on it is sent to the display.
    """
    prv_max_idx = -1
    while not stop_event.is_set():
        if all(fgMasks_queues[i].qsize() > 0 for i in range(1, NUM_CHANNELS + 1)):
            try:
                masks = [fgMasks_queues[i][0] for i in range(1, NUM_CHANNELS + 1)]
            except IndexError:  # the display took a mask between qsize() and [0]
                continue
            ch_counts = [np.count_nonzero(masks[i]) for i in range(NUM_CHANNELS)]
            current_max_idx = np.argmax(ch_counts)

            if ch_counts[current_max_idx] > COUNT_THRESHOLD:
                if prv_max_idx == -1 or ch_counts[prv_max_idx] < COUNT_THRESHOLD or (current_max_idx != prv_max_idx and ch_counts[current_max_idx] >= FRAME_SWITCH_THRESHOLD * ch_counts[prv_max_idx]):
                    prv_max_idx = current_max_idx

                x, y, w, h = cv.boundingRect(masks[prv_max_idx])
                try:
                    cropped_queue.put((x, y, w, h, frames_queues[prv_max_idx + 1][0][80:, :, :]))
                    bound_fr_fg[1].put(cv.rectangle(cv.cvtColor(fgMasks_queues[prv_max_idx + 1][0], cv.COLOR_GRAY2BGR), (x, y), (x + w, y + h), (0, 255, 0), 2))
                except IndexError:  # same race: the display emptied the queue meanwhile
                    continue

            # else:
            #     bound_fr_fg[0] = np.ones_like (frames_queues[1][0][80:, :, :], dtype=np.uint8) * 255
            #     bound_fr_fg[1] = np.ones_like (frames_queues[1][0][80:, :, :], dtype=np.uint8) * 255


def detection(cropped_queue, bound_fr_fg, x, y, w, h, stop_event):
    """Run YOLO only inside the motion rectangle and send the annotated frame to the display.

    Restricting inference to the moving region is cheaper than running it on
    every channel, and avoids detections on static parts of the scene.
    """
    while not stop_event.is_set():
        if not cropped_queue.empty():
            x, y, w, h, frame = cropped_queue.get()
            people_found, frame = detect(x, y, w, h, frame, model_name='YOLOv9 Tiny', detection_threshold=DETECTION_THRESHOLD, rect_color=RECT_COLOR)
            bound_fr_fg[0].put(frame)
            print(people_found)

if __name__ == '__main__':
    manager = multiprocessing.Manager()

    frames_queues = {i: RetrievalQueues(maxsize=5) for i in range(1, NUM_CHANNELS + 1)}
    fgMasks_queues = {i: RetrievalQueues(maxsize=5) for i in range(1, NUM_CHANNELS + 1)}

    cropped_queue = multiprocessing.Queue(maxsize=5)
    bound_fr_fg = {0: RetrievalQueues(maxsize=5), 1: RetrievalQueues(maxsize=10)}  # 0: frame with YOLO boxes, 1: mask with motion box

    stop_event = multiprocessing.Event()
    processes = []
    x, y, w, h = 0, 0, 0, 0

    # Start camera reading processes
    for i in range(1, NUM_CHANNELS + 1):
        process = multiprocessing.Process(target=read_cam, args=(i, frames_queues[i], stop_event))
        processes.append(process)
        process.start()

    while len(frames_queues) < NUM_CHANNELS:
        time.sleep(1)

    # Get frame dimensions from the first channel's frame
    while (frames_queues[1].qsize () == 0):
        pass
    height, width = frames_queues[1][0].shape[:2]

    # White canvas for the 3-row mosaic (rows 2 and 3 are CLOCK_HEIGHT shorter because of the crop)
    display_frame = np.ones((height * NUM_ROWS + SPACE_ROW * (NUM_ROWS - 1) - CLOCK_HEIGHT * (NUM_ROWS - 1),
                             width * NUM_CHANNELS + SPACE_COL * (NUM_CHANNELS - 1), 3), dtype=np.uint8) * 255

    # Launch background subtraction processes
    for i in range(1, NUM_CHANNELS + 1):
        process = multiprocessing.Process(target=bg_subtract, args=(frames_queues[i], fgMasks_queues[i], stop_event))
        processes.append(process)
        process.start()

    process_bound = multiprocessing.Process(target=bound_white_space, args=(frames_queues, fgMasks_queues, bound_fr_fg, cropped_queue, x, y, w, h, stop_event))
    processes.append(process_bound)
    process_bound.start()

    process_detect = multiprocessing.Process(target=detection, args=(cropped_queue, bound_fr_fg, x, y, w, h, stop_event))
    processes.append(process_detect)
    process_detect.start()

    # Display loop: consumes the frames and masks and draws the mosaic
    while True:
        if all(i in frames_queues and i in fgMasks_queues for i in range(1, NUM_CHANNELS + 1)):
            try:
                for i in range(1, NUM_CHANNELS + 1):
                    x0 = (i - 1) * (width + SPACE_COL)  # left edge of channel i's column
                    display_frame[0:height, x0:x0 + width, :] = frames_queues[i].get()
                    display_frame[height + SPACE_ROW:height * 2 + SPACE_ROW - CLOCK_HEIGHT, x0:x0 + width, :] = cv.cvtColor(fgMasks_queues[i].get(), cv.COLOR_GRAY2BGR)

                if bound_fr_fg[0].qsize() > 0 and bound_fr_fg[1].qsize() > 0:
                    print ('----------------------------------------------------- bounded frame')
                    # Bottom row: the two bounded tiles, centred (columns 2-3 with 4 channels, 1-2 with 2)
                    x0 = (NUM_CHANNELS - 2) // 2 * (width + SPACE_COL)
                    x1 = x0 + width + SPACE_COL
                    display_frame[height * 2 + SPACE_ROW * 2 - CLOCK_HEIGHT:height * 3 + SPACE_ROW * 2 - CLOCK_HEIGHT * 2, x0:x0 + width, :] = bound_fr_fg[0].get()
                    display_frame[height * 2 + SPACE_ROW * 2 - CLOCK_HEIGHT:height * 3 + SPACE_ROW * 2 - CLOCK_HEIGHT * 2, x1:x1 + width, :] = bound_fr_fg[1].get()
            except Exception as e:
                print(f"Error displaying frame: {e}")
                continue

            cv.imshow("Frame", imutils.resize(display_frame, width=1550))

            if cv.waitKey(1) & 0xFF == ord('q'):
                break

    # Cleanup
    stop_event.set()
    for process in processes:
        process.join(timeout=5)
        if process.is_alive():  # a process with unflushed items in a multiprocessing.Queue can block join() forever
            process.terminate()
    stop_event.clear()

    cv.destroyAllWindows()
