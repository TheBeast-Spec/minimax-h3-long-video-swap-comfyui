"""ComfyUI nodes for H3 Long Swap. Layout and storage live in plan.py."""

import hashlib
import io
import logging
import os
from fractions import Fraction

import av
import numpy as np
import torch
import torch.nn.functional as F

import folder_paths
from comfy_execution.graph_utils import ExecutionBlocker

from .plan import FPS, RunStore, carried_prefix, chunk_layout, safe_run_name


def inside_output(path):
    """Resolved path, refused unless it sits inside ComfyUI's output folder (a shared
    workflow must not read or write files anywhere else)."""
    root = os.path.realpath(folder_paths.get_output_directory())
    real = os.path.realpath(path)
    if os.path.commonpath([root, real]) != root:
        raise ValueError("H3 Long Swap: %s is outside the ComfyUI output folder." % path)
    return real

_LOG = logging.getLogger("h3_long_swap")

SOURCE = "LONGSWAP_SOURCE"
PLAN = "LONGSWAP_PLAN"


# -- decoding -----------------------------------------------------------------

def _audio_stream(container):
    for stream in container.streams.audio:
        if stream.codec_context is not None:
            return stream
    return None


def fit_long_side(width, height, max_size):
    """(w, h) with the long side at most max_size, both even. 0 = unchanged."""
    if not max_size or max(width, height) <= max_size:
        return width, height
    s = float(max_size) / max(width, height)
    return max(2, int(round(width * s / 2.0)) * 2), max(2, int(round(height * s / 2.0)) * 2)


def decode_video(video, max_size=0, meta=None):
    """Frames as uint8 [N, H, W, 3] at 24 fps, plus the soundtrack.

    Frames are picked by time (the last source frame at or before each
    1/24 s tick), so 25, 30 or 60 fps sources come out at 24 fps without
    changing their length. With max_size, each frame is shrunk (lanczos) as
    it is decoded, so a 4K source never sits in memory at full size.
    """
    src = video if isinstance(video, str) else video.get_stream_source()
    if isinstance(src, io.BytesIO):
        src.seek(0)
    frames, audio_parts = [], []
    sample_rate = None
    step = 1.0 / FPS
    with av.open(src) as container:
        vstream = container.streams.video[0]
        astream = _audio_stream(container)
        rate = float(vstream.average_rate or vstream.guessed_rate or FPS)
        resampler = av.audio.resampler.AudioResampler(format="fltp") if astream else None
        streams = [vstream] + ([astream] if astream else [])
        out_w, out_h = fit_long_side(vstream.codec_context.width,
                                     vstream.codec_context.height, max_size)
        resize = (out_w, out_h) != (vstream.codec_context.width, vstream.codec_context.height)
        if meta is not None:
            meta["source_size"] = (vstream.codec_context.width, vstream.codec_context.height)
        t0 = None
        next_t = None
        prev = None
        last_t = None
        count = 0
        for packet in container.demux(*streams):
            for frame in packet.decode():
                if packet.stream.type == "video":
                    t = float(frame.time) if frame.time is not None else count / rate
                    count += 1
                    if t0 is None:
                        t0 = next_t = t
                    while prev is not None and next_t < t - 1e-6:
                        frames.append(prev)
                        next_t = t0 + len(frames) * step
                    if resize:
                        prev = frame.reformat(width=out_w, height=out_h, format="rgb24",
                                              interpolation="LANCZOS").to_ndarray()
                    else:
                        prev = frame.to_ndarray(format="rgb24")
                    last_t = t
                elif packet.stream.type == "audio":
                    sample_rate = astream.sample_rate
                    for part in resampler.resample(frame):
                        audio_parts.append(part.to_ndarray())
        if prev is None:
            raise ValueError("H3 Long Swap: no frames could be read from this video.")
        end_t = last_t + 1.0 / rate
        while next_t < end_t - 1e-6:
            frames.append(prev)
            next_t = t0 + len(frames) * step
    array = np.stack(frames)
    del frames
    if audio_parts:
        waveform = torch.from_numpy(np.concatenate(audio_parts, axis=1).astype(np.float32))
    else:
        sample_rate = 44100
        waveform = torch.zeros(2, 0)
    # pad or cut the sound to exactly the picture's length
    need = int(round(array.shape[0] / FPS * sample_rate))
    if waveform.shape[1] < need:
        waveform = F.pad(waveform, (0, need - waveform.shape[1]))
    waveform = waveform[:, :need]
    return array, {"waveform": waveform.unsqueeze(0), "sample_rate": int(sample_rate)}


def iter_frames(video, width=None, height=None):
    """The picture only, one 24 fps frame at a time, picked by time exactly as
    decode_video picks them. With width/height each frame is resized (lanczos)
    as it is decoded, so a 4K original never has to sit in memory at once."""
    src = video if isinstance(video, str) else video.get_stream_source()
    if isinstance(src, io.BytesIO):
        src.seek(0)
    step = 1.0 / FPS
    with av.open(src) as container:
        vstream = container.streams.video[0]
        rate = float(vstream.average_rate or vstream.guessed_rate or FPS)
        size = (vstream.codec_context.width, vstream.codec_context.height)
        resize = width is not None and (width, height) != size
        t0 = next_t = prev = last_t = None
        count = sent = 0
        for frame in container.decode(vstream):
            t = float(frame.time) if frame.time is not None else count / rate
            count += 1
            if t0 is None:
                t0 = next_t = t
            while prev is not None and next_t < t - 1e-6:
                yield prev
                sent += 1
                next_t = t0 + sent * step
            if resize:
                prev = frame.reformat(width=width, height=height, format="rgb24",
                                      interpolation="LANCZOS").to_ndarray()
            else:
                prev = frame.to_ndarray(format="rgb24")
            last_t = t
        if prev is None:
            return
        end_t = last_t + 1.0 / rate
        while next_t < end_t - 1e-6:
            yield prev
            sent += 1
            next_t = t0 + sent * step


def fingerprint(frames):
    h = hashlib.sha1(str(frames.shape).encode())
    for i in range(0, frames.shape[0], max(1, frames.shape[0] // 8)):
        h.update(np.ascontiguousarray(frames[i, ::16, ::16]).tobytes())
    return h.hexdigest()[:16]


def to_float(frames_u8):
    return torch.from_numpy(np.ascontiguousarray(frames_u8)).float().div_(255.0)


def to_u8(images):
    out = np.empty(tuple(images.shape[:3]) + (3,), dtype=np.uint8)
    for i in range(0, images.shape[0], 32):
        part = images[i:i + 32, ..., :3].clamp(0, 1).mul(255).round()
        out[i:i + 32] = part.to(torch.uint8).cpu().numpy()
    return out


def scaled(frames_u8, scale):
    """Float frames at `scale` size, built a few frames at a time."""
    n, h, w, _ = frames_u8.shape
    # even sizes: the SAM3 preview encodes with x264, which refuses odd ones
    th = max(16, int(round(h * scale / 2)) * 2)
    tw = max(16, int(round(w * scale / 2)) * 2)
    if (th, tw) == (h, w):
        return to_float(frames_u8)
    out = torch.empty((n, th, tw, 3), dtype=torch.float32)
    for i in range(0, n, 32):
        part = to_float(frames_u8[i:i + 32]).movedim(-1, 1)
        out[i:i + 32] = F.interpolate(part, size=(th, tw), mode="area").movedim(1, -1)
    return out


class Mp4Writer:
    """H.264 + AAC, the way ComfyUI's own Save Video muxes. Frames are added
    in pieces, so a long 4K video never has to sit in memory at once."""

    def __init__(self, path, width, height, audio, crf=17):
        self.path, self.audio = path, audio
        self.h2, self.w2 = height - height % 2, width - width % 2   # yuv420 needs even sizes
        self.count = 0
        self.out = av.open(path, mode="w")
        self.vstream = self.out.add_stream("libx264", rate=Fraction(FPS, 1))
        self.vstream.width, self.vstream.height = self.w2, self.h2
        self.vstream.pix_fmt = "yuv420p"
        self.vstream.options = {"crf": str(crf), "preset": "medium"}
        self.astream = None
        if audio is not None and audio["waveform"].shape[-1] > 0:
            self.layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(
                audio["waveform"].shape[1], "stereo")
            self.astream = self.out.add_stream("aac", rate=int(audio["sample_rate"]),
                                               layout=self.layout)

    def add(self, frames_u8):
        for i in range(frames_u8.shape[0]):
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(frames_u8[i, :self.h2, :self.w2]), format="rgb24")
            self.out.mux(self.vstream.encode(frame))
        self.count += frames_u8.shape[0]

    def close(self):
        self.out.mux(self.vstream.encode(None))
        if self.astream is not None:
            sr = int(self.audio["sample_rate"])
            waveform = self.audio["waveform"][0, :, :int(round(self.count / FPS * sr))]
            frame = av.AudioFrame.from_ndarray(
                waveform.float().contiguous().numpy(), format="fltp", layout=self.layout)
            frame.sample_rate = sr
            self.out.mux(self.astream.encode(frame))
            self.out.mux(self.astream.encode(None))
        self.out.close()

    def abort(self):
        try:
            self.out.close()
        except Exception:
            pass


def write_mp4(path, frames_u8, audio):
    n, h, w, _ = frames_u8.shape
    writer = Mp4Writer(path, w, h, audio)
    try:
        writer.add(frames_u8)
    except BaseException:
        writer.abort()
        raise
    writer.close()


def next_free_name(out_dir, base):
    n = 1
    while os.path.exists(os.path.join(out_dir, "%s_%05d.mp4" % (base, n))):
        n += 1
    return "%s_%05d.mp4" % (base, n)


def run_store(run_name):
    return RunStore(folder_paths.get_output_directory(), run_name)


# -- nodes --------------------------------------------------------------------

class H3LongSwapLoad:
    """Reads the whole video once. ComfyUI keeps the result between Queues, so
    tracking runs once for the whole video and every chunk reuses it."""

    CATEGORY = "H3 Long Swap"
    FUNCTION = "load"
    RETURN_TYPES = (SOURCE, "IMAGE", "STRING")
    RETURN_NAMES = ("source", "tracking frames", "info")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",),
            "tracking_scale": ("FLOAT", {
                "default": 0.5, "min": 0.25, "max": 1.0, "step": 0.05,
                "tooltip": "Size of the copy SAM3 tracks on. 0.5 keeps a 30 s "
                           "720p video at about 2 GB of memory. Use 1.0 for "
                           "short clips or when small hands are missed."}),
            "max_size": ("INT", {
                "default": 1280, "min": 0, "max": 4096, "step": 16,
                "tooltip": "Longest side the swap works at. A bigger video is "
                           "shrunk as it loads: 1280 = 720p. A 30 s 4K clip at "
                           "full size fills about 18 GB of RAM and crashes on "
                           "32 GB. Upscale to 4K at the end. 0 = keep the "
                           "original size."}),
        }}

    def load(self, video, tracking_scale, max_size=1280):
        meta = {}
        frames, audio = decode_video(video, max_size, meta)
        n, h, w, _ = frames.shape
        ow, oh = meta.get("source_size", (w, h))
        # the original stays on disk; the upscale re-reads it at full size
        source = {"frames": frames, "audio": audio, "total": n, "height": h,
                  "width": w, "fingerprint": fingerprint(frames),
                  "video": video, "original_size": (ow, oh)}
        shrunk = "" if (ow, oh) == (w, h) else " (shrunk from %dx%d)" % (ow, oh)
        info = "%d frames (%.2f s) at %dx%d%s, 24 fps%s" % (
            n, n / FPS, w, h, shrunk,
            "" if audio["waveform"].abs().max() > 0 else ", no sound")
        _LOG.info("H3 Long Swap: loaded %s", info)
        return (source, scaled(frames, tracking_scale), info)


class H3LongSwapChunk:
    """Picks the next unfinished chunk and hands its frames to the swaps."""

    CATEGORY = "H3 Long Swap"
    FUNCTION = "chunk"
    RETURN_TYPES = ("IMAGE", "IMAGE", "AUDIO", "INT", PLAN, "STRING")
    RETURN_NAMES = ("frames in", "original", "audio", "from frame", "plan", "status")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source": (SOURCE,),
            "chunk_seconds": ("FLOAT", {
                "default": 3.0, "min": 1.0, "max": 15.0, "step": 0.25,
                "tooltip": "Length of each chunk: as long as your card renders "
                           "in one go. Rounded up to H3's frame grid "
                           "(3 s = 73 frames)."}),
            "overlap_frames": ("INT", {
                "default": 22, "min": 5, "max": 56, "step": 1,
                "tooltip": "Frames carried over from the chunk before, so the "
                           "next one continues the same people and motion. "
                           "Rounded down to 5, 22, 39 or 56 (H3's frame grid). "
                           "22 is a good default; 39 for fast moves."}),
            "run_name": ("STRING", {
                "default": "long_swap",
                "tooltip": "Chunks are saved under output/h3_long_swap/<run "
                           "name>. Use a new name for a new video or new "
                           "pictures; an unfinished run picks up where it "
                           "stopped."}),
            "chunk": ("INT", {
                "default": -1, "min": -1, "max": 9999,
                "tooltip": "-1 = the next unfinished chunk (normal). A number "
                           "re-renders that one chunk."}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # the chunk to run depends on what is on disk, so read it every Queue
        return float("nan")

    def chunk(self, source, chunk_seconds, overlap_frames, run_name, chunk):
        total = source["total"]
        layout = chunk_layout(total, chunk_seconds, overlap_frames)
        count = len(layout["starts"])
        store = run_store(run_name)
        plan = {"fingerprint": source["fingerprint"], "total": total,
                "height": source["height"], "width": source["width"],
                "fps": FPS, "count": count, **layout}
        plan = store.bind(plan)
        if chunk < 0:
            k = store.next_missing(count)
            if k is None:
                raise ValueError(
                    "H3 Long Swap: all %d chunks of '%s' are done; the joined "
                    "video is in output/video/h3_long_swap. To swap again, "
                    "type a new run name." % (count, store.name))
        else:
            k = int(chunk)
            if k >= count:
                raise ValueError("H3 Long Swap: this run has chunks 0 to %d."
                                 % (count - 1))
            if k > 0 and not store.has_chunk(k - 1):
                raise ValueError("H3 Long Swap: chunk %d needs chunk %d first."
                                 % (k, k - 1))
        start, length, frm = layout["starts"][k], layout["length"], layout["froms"][k]
        original = source["frames"][start:start + length]
        frames_in = original
        if k > 0:
            frames_in = original.copy()
            frames_in[:frm] = carried_prefix(store, plan, k)
        audio = source["audio"]
        sr = audio["sample_rate"]
        a0, a1 = int(round(start / FPS * sr)), int(round((start + length) / FPS * sr))
        clip_audio = {"waveform": audio["waveform"][..., a0:a1].clone(), "sample_rate": sr}
        if clip_audio["waveform"].shape[-1] < a1 - a0:
            clip_audio["waveform"] = F.pad(clip_audio["waveform"],
                                           (0, a1 - a0 - clip_audio["waveform"].shape[-1]))
        done = sum(store.has_chunk(i) for i in range(count))
        status = ("Chunk %d of %d · frames %d-%d of %d · keeps the first %d\n"
                  "Batch count %d runs the whole video (%d left after this one).\n"
                  "Run folder: output/h3_long_swap/%s" % (
                      k + 1, count, start, start + length - 1, total, frm,
                      count, count - done - 1, store.name))
        _LOG.info("H3 Long Swap: %s", status.replace("\n", " | "))
        run = dict(plan, chunk=k, run=store.name)
        return (to_float(frames_in), to_float(original), clip_audio, frm, run, status)


class H3LongSwapSliceTrack:
    """The chunk's part of a whole-video SAM3 track, at full picture size."""

    CATEGORY = "H3 Long Swap"
    FUNCTION = "slice"
    RETURN_TYPES = ("SAM3_TRACK_DATA",)
    RETURN_NAMES = ("track_data",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"track_data": ("SAM3_TRACK_DATA",), "plan": (PLAN,)}}

    def slice(self, track_data, plan):
        k = plan["chunk"]
        start, length = plan["starts"][k], plan["length"]
        out = dict(track_data)
        packed = track_data.get("packed_masks")
        if packed is not None:
            if packed.shape[0] != plan["total"]:
                raise ValueError("H3 Long Swap: the track has %d frames but the "
                                 "video has %d. Track the 'tracking frames' "
                                 "output of H3 Long Swap Load." % (
                                     packed.shape[0], plan["total"]))
            out["packed_masks"] = packed[start:start + length].clone()
        out["n_frames"] = length
        # masks are drawn at this size; tracking ran on a smaller copy
        out["orig_size"] = (plan["height"], plan["width"])
        return (out,)


class H3LongSwapSave:
    """Saves the chunk. After the last one, joins every chunk and writes the
    full video with the original sound. 'joined video' only fires after the
    last chunk, so an upscale wired to it is skipped on every other chunk."""

    CATEGORY = "H3 Long Swap"
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "frames": ("IMAGE",),
            "plan": (PLAN,),
            "source": (SOURCE,),
            "filename_prefix": ("STRING", {"default": "h3_long_swap"}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("status", "joined video")

    def save(self, frames, plan, source, filename_prefix):
        k, length = plan["chunk"], plan["length"]
        expect = (length, plan["height"], plan["width"])
        if tuple(frames.shape[:3]) != expect:
            raise ValueError("H3 Long Swap: the swap returned %s frames at "
                             "%sx%s; this chunk needs %d at %dx%d." % (
                                 frames.shape[0], frames.shape[2], frames.shape[1],
                                 length, plan["width"], plan["height"]))
        store = RunStore(folder_paths.get_output_directory(), plan["run"])
        store.save_chunk(k, to_u8(frames))
        missing = [i for i in range(plan["count"]) if not store.has_chunk(i)]
        if missing:
            status = "Saved chunk %d of %d. %d to go." % (k + 1, plan["count"], len(missing))
            return {"ui": {"text": (status,)}, "result": (status, ExecutionBlocker(None))}
        joined = store.join(plan)
        out_dir = os.path.join(folder_paths.get_output_directory(), "video", "h3_long_swap")
        os.makedirs(out_dir, exist_ok=True)
        name = next_free_name(out_dir, "%s_%s" % (safe_run_name(filename_prefix), plan["run"]))
        path = inside_output(os.path.join(out_dir, name))
        write_mp4(path, joined, source["audio"])
        del joined
        status = "All %d chunks done. Joined video: output/video/h3_long_swap/%s" % (
            plan["count"], name)
        _LOG.info("H3 Long Swap: %s", status)
        preview = [{"filename": name, "subfolder": "video/h3_long_swap", "type": "output"}]
        return {"ui": {"text": (status,), "images": preview, "animated": (True,)},
                "result": (status, path)}


# -- upscale ------------------------------------------------------------------

UPSCALE_MODELS = {
    "x2 (tuned for H3)": ("relayvsr_x2_lightx2v_int8_convrot.safetensors",
                          "relayvsr_flash_vae_x2_fp32.safetensors"),
    "x4": ("relayvsr_x4_int8_convrot.safetensors",
           "relayvsr_flash_vae_x4_fp32.safetensors"),
}
SIZES = ("4K", "model size (x2 / x4)", "off")
PREROLL = 15     # one RelayVSR keyframe step, decoded and dropped, so slices join cleanly


def fit_4k(width, height):
    """Long side 3840 (3840x2160 or 2160x3840), short side to scale, even."""
    if width >= height:
        tw, th = 3840, height * 3840.0 / width
    else:
        tw, th = width * 3840.0 / height, 3840
    return int(round(tw / 2.0)) * 2, int(round(th / 2.0)) * 2


def lanczos(frames_u8, width, height):
    from PIL import Image
    if frames_u8.shape[1:3] == (height, width):
        return frames_u8
    out = np.empty((frames_u8.shape[0], height, width, 3), dtype=np.uint8)
    for i in range(frames_u8.shape[0]):
        out[i] = np.asarray(Image.fromarray(frames_u8[i]).resize((width, height), Image.LANCZOS))
    return out


def slice_windows(total, slice_frames, preroll=PREROLL):
    """(decode_from, keep_from, end) for each slice: frames decode_from..end go
    through RelayVSR, frames keep_from..end are written."""
    out = []
    for keep in range(0, total, slice_frames):
        out.append((max(0, keep - preroll), keep, min(total, keep + slice_frames)))
    return out


def relayvsr(model, vae, images, detail):
    """One pass of the RelayVSR template: conditioning, 1 step at cfg 1, VSR Decode."""
    import nodes as comfy_nodes
    from comfy.ldm.wan import model_vsr
    import comfy.model_management as mm
    diffusion_model = model.model.diffusion_model
    keyframes = model_vsr.relay_keyframes(images.shape[0])
    positive = [[diffusion_model.positive_conditioning.unsqueeze(0).clone(),
                 {"lq_images": images[keyframes]}]]
    size = model_vsr.relay_latent_size(images.shape[1], images.shape[2],
                                       diffusion_model.latent_stride)
    latent = torch.zeros([1, model.model.latent_format.latent_channels, len(keyframes), *size],
                         device=mm.intermediate_device())
    samples = comfy_nodes.common_ksampler(model, 0, 1, 1.0, "euler", "simple", positive,
                                          positive, {"samples": latent}, denoise=1.0)[0]
    decoded = vae.decode(samples["samples"], vae_options={"lq_images": images, "detail": detail})
    return decoded.reshape(-1, *decoded.shape[-3:])


OUTSIDE = ("original video", "upscaled")


def swap_masks(swapped, original, threshold=60, context=2):
    """uint8 [N, H, W], 255 where the swap changed the picture, with a soft
    edge. Specks from compression are dropped, each frame takes the union of
    its +-context neighbours so the edge doesn't shimmer, and the area is
    grown ~12 px (at 720p) so hair and fast hands stay inside it."""
    n, h, w, _ = swapped.shape
    s = h / 720.0
    speck = max(3, int(round(5 * s))) | 1
    grow = max(2, int(round(12 * s)))
    feather = max(3, int(round(15 * s))) | 1
    out = np.empty((n, h, w), dtype=np.uint8)
    for i in range(0, n, 32):
        a, b = max(0, i - context), min(n, i + 32 + context)
        diff = np.abs(swapped[a:b].astype(np.int16) - original[a:b].astype(np.int16)).sum(-1)
        t = torch.from_numpy(diff > threshold).float().unsqueeze(1)
        del diff
        t = -F.max_pool2d(-t, speck, 1, speck // 2)          # open: drop specks
        t = F.max_pool2d(t, speck, 1, speck // 2)
        t = F.max_pool3d(t.squeeze(1)[None, None], (2 * context + 1, 1, 1), 1,
                         (context, 0, 0))[0, 0]               # union over neighbours
        t = grow_masks(t, grow).unsqueeze(1)
        t = F.avg_pool2d(t, feather, 1, feather // 2, count_include_pad=False)
        keep = min(32, n - i)
        out[i:i + keep] = t[i - a:i - a + keep, 0].mul(255).round().to(torch.uint8).numpy()
    return out


def paste_over_original(upscaled, originals, masks, width, height):
    """Original-video pixels everywhere except the soft swap area."""
    out = np.empty_like(upscaled)
    for i in range(upscaled.shape[0]):
        m = torch.from_numpy(masks[i]).float().div_(255.0)[None, None]
        m = F.interpolate(m, size=(height, width), mode="bilinear",
                          align_corners=False)[0, 0].unsqueeze(-1)
        o = torch.from_numpy(originals[i]).float()
        o.lerp_(torch.from_numpy(upscaled[i]).float(), m)
        out[i] = o.round_().clamp_(0, 255).to(torch.uint8).numpy()
    return out


class H3LongSwapUpscale:
    """Upscales the joined video with RelayVSR a few seconds at a time and
    writes straight to disk, so a long video fits in memory. Runs only after
    the last chunk."""

    CATEGORY = "H3 Long Swap"
    FUNCTION = "upscale"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "joined_video": ("STRING", {"forceInput": True}),
            "size": (list(SIZES), {
                "default": "4K",
                "tooltip": "4K = 3840 on the long side (2160x3840 for vertical). "
                           "model size = exactly x2 or x4. off = skip."}),
            "model": (list(UPSCALE_MODELS), {
                "default": "x2 (tuned for H3)",
                "tooltip": "x2 was retrained by LightX2V for H3 output; 4K then "
                           "adds a lanczos step. x4 is the original model."}),
            "slice_seconds": ("FLOAT", {
                "default": 5.0, "min": 1.0, "max": 30.0, "step": 0.5,
                "tooltip": "How much video goes through RelayVSR at once. Lower "
                           "it if the upscale runs out of memory."}),
            "detail": ("FLOAT", {
                "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "How much of RelayVSR's added detail is kept. 1 = all."}),
            "outside_swap": (list(OUTSIDE), {
                "default": "original video",
                "tooltip": "original video = everything the swap didn't change "
                           "(background, other people) comes from your original "
                           "file at full size, so a 4K source stays native 4K. "
                           "Only the swapped people are upscaled. Needs 'source' "
                           "wired from Load. upscaled = the whole frame is "
                           "upscaled."}),
        }, "optional": {
            "source": (SOURCE, {"tooltip": "Wire from Load (source)."}),
        }}

    def upscale(self, joined_video, size, model, slice_seconds, detail,
                outside_swap="original video", source=None):
        import nodes as comfy_nodes
        import comfy.model_management as mm
        import comfy.utils
        if size == "off":
            status = "Upscale is off."
            return {"ui": {"text": (status,)}, "result": (status,)}
        unet_name, vae_name = UPSCALE_MODELS[model]
        for folder, name in (("diffusion_models", unet_name), ("vae", vae_name)):
            if folder_paths.get_full_path(folder, name) is None:
                raise ValueError("H3 Long Swap upscale: %s is missing from models/%s. "
                                 "Download it from huggingface.co/Comfy-Org/RelayVSR."
                                 % (name, folder))
        joined_video = inside_output(joined_video)
        frames, audio = decode_video(joined_video)
        n, h, w, _ = frames.shape
        unet = comfy_nodes.UNETLoader().load_unet(unet_name, "default")[0]
        vae = comfy_nodes.VAELoader().load_vae(vae_name)[0]
        factor = 16 // unet.model.diffusion_model.latent_stride
        tw, th = fit_4k(w * factor, h * factor) if size == "4K" else (w * factor, h * factor)
        stem = os.path.splitext(os.path.basename(joined_video))[0]
        out_dir = os.path.dirname(joined_video)
        tag = "%s_%s" % (stem, "4k" if size == "4K" else "x%d" % factor)
        name = tag + ".mp4"
        if os.path.exists(os.path.join(out_dir, name)):
            name = next_free_name(out_dir, tag)
        path = inside_output(os.path.join(out_dir, name))
        tmp = path + ".part.mp4"
        masks, originals, outside_note = None, None, ""
        if outside_swap == "original video":
            reason = self._original_problem(source, frames)
            if reason:
                outside_note = " Whole frame upscaled: %s" % reason
            else:
                masks = swap_masks(frames, source["frames"])
                originals = iter_frames(source["video"], tw, th)
                outside_note = " Outside the swap: original %dx%d video." % source["original_size"]
        windows = slice_windows(n, max(1, int(round(slice_seconds * FPS))))
        pbar = comfy.utils.ProgressBar(len(windows))
        writer = Mp4Writer(tmp, tw, th, audio, crf=16)
        last = None
        try:
            for start, keep, end in windows:
                mm.throw_exception_if_processing_interrupted()
                out = relayvsr(unet, vae, to_float(frames[start:end]), detail)
                piece = lanczos(to_u8(out[keep - start:]), tw, th)
                del out
                if masks is not None:
                    batch = []
                    for _ in range(end - keep):
                        last = next(originals, last)
                        batch.append(last)
                    piece = paste_over_original(piece, batch, masks[keep:end], tw, th)
                writer.add(piece)
                pbar.update(1)
        except BaseException:
            writer.abort()
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        writer.close()
        os.replace(tmp, path)
        rel = os.path.relpath(out_dir, folder_paths.get_output_directory()).replace("\\", "/")
        status = "Upscaled to %dx%d with RelayVSR %s: output/%s/%s.%s" % (
            tw, th, model, rel, name, outside_note)
        _LOG.info("H3 Long Swap: %s", status)
        preview = [{"filename": name, "subfolder": rel, "type": "output"}]
        return {"ui": {"text": (status,), "images": preview, "animated": (True,)},
                "result": (status,)}

    @staticmethod
    def _original_problem(source, frames):
        """Why the original can't be used outside the swap, or '' if it can."""
        if source is None or source.get("video") is None:
            return "wire Load (source) into the upscale to keep the original."
        if tuple(source["frames"].shape) != tuple(frames.shape):
            return "the joined video doesn't match the loaded video (different clip?)."
        ow, oh = source["original_size"]
        if max(ow, oh) <= max(frames.shape[1], frames.shape[2]):
            return "the original is no bigger than the swap size, so there is nothing to keep."
        return ""


# -- outfit room ----------------------------------------------------------------

def grow_masks(masks, room_px):
    """Dilate every frame of a [N, H, W] mask by room_px pixels (square)."""
    if room_px <= 0:
        return masks
    k = 2 * int(room_px) + 1
    out = torch.empty_like(masks)
    for i in range(0, masks.shape[0], 16):
        part = masks[i:i + 16].unsqueeze(1).float()
        # two 1-D passes: same result as a k x k max filter, much cheaper
        part = F.max_pool2d(part, (k, 1), stride=1, padding=(room_px, 0))
        part = F.max_pool2d(part, (1, k), stride=1, padding=(0, room_px))
        out[i:i + 16] = part.squeeze(1)
    return out


class H3OutfitRoom:
    """Grows the chosen person's mask before the swap, so an outfit bigger than
    the original clothes (baggy pants over bare legs, a jacket over a crop
    top) has room to be drawn and pasted."""

    CATEGORY = "H3 Long Swap"
    FUNCTION = "grow"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK",),
            "room_px": ("INT", {
                "default": 0, "min": 0, "max": 200, "step": 4,
                "tooltip": "Extra pixels around the person that the swap may "
                           "redraw. 0 = the original outline (best when the new "
                           "outfit has the same shape). 32-48 at 720p for baggy "
                           "clothes over tight ones. Too much redraws the floor "
                           "and wall around the person."}),
        }}

    def grow(self, mask, room_px):
        return (grow_masks(mask, room_px),)


class H3PersonInChunk:
    """Turns a swap off for a chunk where its person is not in the shot (the
    camera panned away or they walked out). Without it the crop finds an empty
    mask, the chunk fails, and every following Run retries the same chunk."""

    CATEGORY = "H3 Long Swap"
    FUNCTION = "check"
    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("on",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "on": ("BOOLEAN", {"forceInput": True}),
            "mask": ("MASK",),
            "min_area": ("FLOAT", {
                "default": 0.2, "min": 0.0, "max": 10.0, "step": 0.1,
                "tooltip": "Percent of the frame the person must cover in at "
                           "least one frame of the chunk. Below it (only a hand "
                           "or a sliver at the edge) the swap is skipped for "
                           "this chunk and the frames pass through unchanged."}),
        }}

    def check(self, on, mask, min_area=0.2):
        if not on:
            return (False,)
        m = mask if mask.dim() == 3 else mask.reshape(-1, *mask.shape[-2:])
        h, w = m.shape[-2:]
        peak = float((m > 0.5).flatten(1).sum(1).max()) if m.shape[0] else 0.0
        present = peak >= (min_area / 100.0) * h * w and peak > 0
        if not present:
            print("[H3 Long Swap] person not in this chunk (largest %.0f px): "
                  "swap skipped, frames pass through" % peak)
        return (present,)


NODE_CLASS_MAPPINGS = {
    "H3PersonInChunk": H3PersonInChunk,
    "H3OutfitRoom": H3OutfitRoom,
    "H3LongSwapLoad": H3LongSwapLoad,
    "H3LongSwapChunk": H3LongSwapChunk,
    "H3LongSwapSliceTrack": H3LongSwapSliceTrack,
    "H3LongSwapSave": H3LongSwapSave,
    "H3LongSwapUpscale": H3LongSwapUpscale,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3PersonInChunk": "H3 Long Swap · Person in chunk?",
    "H3OutfitRoom": "H3 Long Swap · Outfit room",
    "H3LongSwapLoad": "H3 Long Swap · Load video",
    "H3LongSwapChunk": "H3 Long Swap · Next chunk",
    "H3LongSwapSliceTrack": "H3 Long Swap · Chunk of track",
    "H3LongSwapSave": "H3 Long Swap · Save chunk / join",
    "H3LongSwapUpscale": "H3 Long Swap · Upscale (RelayVSR)",
}
