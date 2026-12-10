# MiniMax H3 Multi Swap · Long Video (ComfyUI)

Swap up to four people across a **long video** on a card that can only render a few seconds at once.
The video is cut into short chunks. Each chunk starts from the last swapped frames of the chunk before it, so faces, outfits and motion carry on.
After the last chunk, everything is joined, the original sound goes back on, and the result is upscaled to 4K.

- `workflows/MiniMax_H3_Multi_Swap_Long_Video.json`: the workflow.
- `custom_nodes/comfyui-h3-long-swap/`: the node pack it needs (Load whole video, Next chunk, Chunk of track, Person in chunk?, Outfit room, Save / join, Upscale to 4K).

Tested on an RTX 5070 Ti (16 GB): 3 s chunks, about 4 min each, with joins that stay seamless over a 31 s, 21-chunk clip.

## Install

1. Update ComfyUI. It needs the built-in MiniMax H3, SAM3, Background Removal and RelayVSR nodes.
2. Copy `custom_nodes/comfyui-h3-long-swap` into `ComfyUI/custom_nodes/`, then restart ComfyUI.
3. Install these node packs (the Manager can do it from the workflow's missing-nodes list):
   - [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes): Set/Get, Grow Mask With Blur, Image Batch Join With Transition, Get Image Range From Batch.
   - [MaskVidExperiments](https://github.com/drozbay/MaskVidExperiments): subject crop / uncrop and mask tools.
   - [comfyui-obvpm](https://github.com/chanon/comfyui-obvpm): Bundle, Unbundle and LazySwitch.
   - [comfyui-obvpm-timeline](https://github.com/chanon/comfyui-obvpm-timeline): H3 VRAM Headroom.
   - [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux): DWPose.
4. Put `example.png` in `ComfyUI/input/` if it isn't there (ComfyUI Desktop doesn't ship it). The empty picture slots point to it, and they need to point to *a* picture for the workflow to validate.

## Models

| File | Folder | Link |
|---|---|---|
| minimax_h3_ref2va_pruned_int8_convrot.safetensors | diffusion_models | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) |
| minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors | loras | [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors) |
| h3_character_swap_pro4500_1000.safetensors | loras | [akatz-ai/MiniMax-H3-Character-Swap-LoRA](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA/resolve/main/h3_character_swap_pro4500_1000.safetensors) |
| qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors | text_encoders | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| minimax_h3_video_vae_int8_convrot.safetensors | vae | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| minimax_h3_audio_vae_fp32.safetensors | vae | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| minimax_h3_fun_controlnet_union_pruned_bf16.safetensors | model_patches | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/model_patches/minimax_h3_fun_controlnet_union_pruned_bf16.safetensors) |
| sam3.1_multiplex_fp16.safetensors | checkpoints | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors) |
| birefnet.safetensors | background_removal | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors) |
| relayvsr_x2_lightx2v_int8_convrot.safetensors | diffusion_models | [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors) |
| relayvsr_flash_vae_x2_fp32.safetensors | vae | [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x2_fp32.safetensors) |

For the `x4` upscale option, also get `relayvsr_x4_int8_convrot.safetensors` and `relayvsr_flash_vae_x4_fp32.safetensors` from [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR).
DWPose downloads its own detector files on first run.

## Run it

The note inside the workflow has the full guide. In short:

1. **Your video:** load the clip in **Video 1**. Keep **max_size** at 1280 for a 4K clip (full 4K in RAM crashes); your original 4K is still used at the end.
2. Select **Who's who** and press Run once. SAM3 tracks the whole video and numbers people **0, 1, 2…** from left to right.
3. **Each Swap:** turn it on, then set **Which** (the person's number), **Picture 1** (face), **Picture 2** (full body) and the **prompt**.
   - **Outfit room:** 0 for tight clothes, 16 for a dress, 40 for baggy clothes.
   - **Prompt:** describe the new outfit, then say what it is *not* (the old clothes).
4. **Next chunk:** give a **run name**, and leave **chunk** at **-1**. Press Run once; the status line says how many chunks the video needs. Set **Batch count** to that number and press Run.
5. The joined video and its `_4k.mp4` land in `output/video/h3_long_swap/`; each chunk is in `chunks/`.

**Good to know**
- "All chunks done" after the last chunk is normal.
- Someone walks out of shot? **Person in chunk?** turns that swap off for those chunks. If they come back unswapped, the tracker gave them a new number.
- Stopped halfway? Press Run again with the same run name and it carries on from the first missing chunk.
- Time = number of chunks × one normal run.

## Known limits

- H3 redraws the whole frame, so a swapped outfit's colour can glow onto the people next to it (a red outfit leaves pink on a white jacket). Fix that in post if it shows.
- A person who leaves the shot and comes back may get a new tracker number and come back unswapped.

## License

GPL-3.0 (see `LICENSE`), the same licence as ComfyUI. The models and the other node packs keep their own licences.
