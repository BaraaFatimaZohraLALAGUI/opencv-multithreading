"""A multiprocessing queue whose items can also be read without removing them.

`multiprocessing.Queue` only allows `get()`, which pops the item. In the
pipeline, the same frame is needed by several processes (background
subtraction, the bounding step and the display), so they must be able to
*peek* at the oldest item. `RetrievalQueues` keeps a shared copy of the items
in a `Manager().list()` next to the real queue:

* `q[0]`        reads the oldest item without removing it
* `q.get()`     pops it from both the queue and the list
* `q.put(item)` adds it to both (and drops it silently when the queue is full)

The two containers are updated one after the other, not atomically, so a
reader can still see `qsize() > 0` and then get an `IndexError` on `q[0]` if
another process popped the item in between. The callers catch that case.

References:
    https://stackoverflow.com/questions/55721325/how-to-extract-multiprocessing-queue-elements-without-removing
    https://github.com/python/cpython/blob/main/Lib/multiprocessing/queues.py
"""

import multiprocessing as mp
from typing import Any

class RetrievalQueues:
    def __init__(self, maxsize: int = 0, ctx: Any = None) -> None:
        if ctx is None:
            ctx = mp.get_context()
        self.maxsize = maxsize
        self.queue = ctx.Queue(maxsize)
        self.list = mp.Manager().list ()  # shared mirror of the queue, readable by index

    def __getitem__(self, key):
            """Read an item without removing it (`q[0]` is the oldest)."""
            # print('HERE -----------', len(self.list))
            return self.list[key]
        # else:
        #     raise IndexError("Index out of range")

    def get(self, block=True, timeout=None):
        """Pop the oldest item (blocks like `multiprocessing.Queue.get`)."""
        item = self.queue.get(block, timeout)
        del self.list[0]
        return item

    def put(self, item):
        """Add an item, or drop it if the queue is full so producers never block."""
        if self.queue.qsize() < self.maxsize:
            # Append to the list first: once qsize() > 0, the item must already be readable with [0]
            self.list.append(item)
            self.queue.put(item)


    def qsize(self):
        """Approximate number of items (`Queue.qsize()` is not implemented on macOS)."""
        return self.queue.qsize()
