"""H3 Long Swap: run a masked character swap over a long video in short chunks.

One Queue = one chunk. Each chunk after the first starts with the last frames
of the chunk before it (already swapped), and the swap only regenerates the
frames after that prefix, so the new chunk continues the same people. When the
last chunk is saved, the chunks are joined and the full original sound is laid
back under them.

Press Queue once with Batch count = the chunk count the status line shows.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
