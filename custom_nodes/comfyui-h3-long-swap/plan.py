"""Chunk layout and run storage for H3 Long Swap. Pure numpy, no ComfyUI imports.

H3 renders 17k + 5 frames per clip (5 frames, then 17 per latent group), so the
chunk length and the carried-over prefix both sit on that grid. A prefix on the
grid lines up with whole latent steps, which is what lets the swap keep those
frames exactly and continue from them.
"""

import json
import math
import os
import re

import numpy as np

FPS = 24
GRID = 17
GRID_BASE = 5


def snap_up(frames):
    """Smallest 17k + 5 that is >= frames (and >= 5)."""
    frames = max(GRID_BASE, int(frames))
    return frames + (GRID_BASE - frames % GRID) % GRID


def snap_down(frames):
    """Largest 17k + 5 that is <= frames, or 0 below 5."""
    frames = int(frames)
    if frames < GRID_BASE:
        return 0
    return GRID_BASE + ((frames - GRID_BASE) // GRID) * GRID


def chunk_layout(total, chunk_seconds, overlap_frames):
    """Where every chunk starts and from which frame it generates.

    Returns dict(length, overlap, starts, froms). Chunk k covers frames
    starts[k] .. starts[k] + length; its first froms[k] frames are copied
    from the chunks before it, the rest are newly swapped. The last chunk is
    pulled back to end on the last frame, so its prefix can be longer.
    """
    total = int(total)
    if total < GRID_BASE:
        raise ValueError("H3 Long Swap: the video is %d frames; it needs at "
                         "least %d (about 0.2 s)." % (total, GRID_BASE))
    length = snap_up(round(float(chunk_seconds) * FPS))
    if length > total:
        length = snap_down(total)
    overlap = snap_down(overlap_frames) or GRID_BASE
    # at least one new latent group per chunk, or it never moves forward
    overlap = min(overlap, length - GRID)
    if overlap < GRID_BASE:
        # chunk too short to carry anything over: a single chunk only
        overlap = 0
    if length >= total or overlap == 0:
        if length < total:
            raise ValueError("H3 Long Swap: chunks of %d frames are too short "
                             "to carry frames over. Use at least 1 second."
                             % length)
        return {"length": length, "overlap": overlap, "starts": [0], "froms": [0]}
    step = length - overlap
    count = 1 + int(math.ceil((total - length) / float(step)))
    starts = [min(k * step, total - length) for k in range(count)]
    froms = [0]
    for k in range(1, count):
        prev_end = starts[k - 1] + length
        carried = prev_end - starts[k]      # == overlap, except the pulled-back last chunk
        # on the grid, so the kept frames are whole latent steps
        froms.append(snap_down(carried))
    return {"length": length, "overlap": overlap, "starts": starts, "froms": froms}


def safe_run_name(name):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._")
    return name or "long_swap"


class RunStore:
    """Chunk files for one run, under <output>/h3_long_swap/<run name>/."""

    def __init__(self, root, run_name):
        self.name = safe_run_name(run_name)
        self.dir = os.path.join(root, "h3_long_swap", self.name)

    def chunk_path(self, k):
        return os.path.join(self.dir, "chunk_%03d.npy" % k)

    def has_chunk(self, k):
        return os.path.isfile(self.chunk_path(k))

    def load_chunk(self, k, mmap=True):
        return np.load(self.chunk_path(k), mmap_mode="r" if mmap else None)

    def save_chunk(self, k, frames_u8):
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.chunk_path(k) + ".tmp.npy"
        np.save(tmp, np.ascontiguousarray(frames_u8))
        os.replace(tmp, self.chunk_path(k))

    @property
    def plan_path(self):
        return os.path.join(self.dir, "plan.json")

    def read_plan(self):
        if not os.path.isfile(self.plan_path):
            return None
        with open(self.plan_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def write_plan(self, plan):
        os.makedirs(self.dir, exist_ok=True)
        with open(self.plan_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2)

    def bind(self, plan):
        """Store the plan on the first chunk; refuse a different video or
        different settings under the same run name later."""
        stored = self.read_plan()
        keys = ("fingerprint", "total", "height", "width", "length", "starts", "froms")
        if stored is None:
            self.write_plan(plan)
            return plan
        if any(stored.get(k) != plan.get(k) for k in keys):
            raise ValueError(
                "H3 Long Swap: run '%s' was started with a different video or "
                "different chunk settings. Type a new run name to start fresh, "
                "or put the old video and settings back to finish it." % self.name)
        return stored

    def next_missing(self, count):
        for k in range(count):
            if not self.has_chunk(k):
                return k
        return None

    def join(self, plan):
        """All chunks as one uint8 array [total, H, W, 3]."""
        total, h, w = plan["total"], plan["height"], plan["width"]
        out = np.empty((total, h, w, 3), dtype=np.uint8)
        for k, (start, frm) in enumerate(zip(plan["starts"], plan["froms"])):
            chunk = self.load_chunk(k)
            out[start + frm:start + plan["length"]] = chunk[frm:]
        return out


def carried_prefix(store, plan, k):
    """The first froms[k] frames of chunk k, cut from chunk k-1's output."""
    frm = plan["froms"][k]
    offset = plan["starts"][k] - plan["starts"][k - 1]
    prev = store.load_chunk(k - 1)
    prefix = np.array(prev[offset:offset + frm])
    if prefix.shape[0] != frm:
        raise ValueError("H3 Long Swap: chunk %d's file is shorter than "
                         "expected; delete it and run that chunk again." % (k - 1))
    return prefix
