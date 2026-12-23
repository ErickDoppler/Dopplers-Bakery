# Dopplers Bakery

An offline studio for **chat, images, music, sound effects and speech** on your own Windows PC.
A native C++ app (ggml / llama.cpp), no Python, no ComfyUI, no cloud. Talk to the assistant and it makes pictures, audio and a spoken reply; edit your own pictures; use the same chat from a browser.

![Chat: one message made a picture and music; the queue with speed, size and time on the right](docs/screenshot-chat.png)

![Audio tab: LIKE buttons and Prune output under the results, player, Extend... next to the length trackbar](docs/screenshot-audio.png)

![Image tab with image-to-image, size sliders and the results list](docs/screenshot-image.png)

![Video tab: Improve, Expand and Extend buttons, a finished clip in the results list](docs/screenshot-video.png)

> ## ⚠️ Read this first: the app downloads gigabytes of data
> The program itself is small (~70 MB), but it **does not contain any AI models**. To work it needs model files: about **36 GB** for chat, speech, images and audio (**73 GB** on a PC with 64 GB RAM or more, which gets the large chat model),
> and another **42 GB** for the video tab (all features ≈ 78 GB, ≈ 115 GB with the large chat model; images only ≈ 18.6 GB; speech only ≈ 4.5 GB; video only ≈ 42 GB). On first launch **one button** (*Download and set up*) downloads everything the PC needs, from Hugging Face, plus the CUDA libraries from GitHub on NVIDIA PCs
> (resumable). Make sure you have **free disk space, an unmetered connection and time**. A GPU with 8 GB+ VRAM (Vulkan) is recommended;
> without a GPU it runs on the CPU, much more slowly.

## Features
- **Chat** (first tab): ChatGPT-style. Ask for *"a lighthouse at sunset"*, *"20 seconds of calm piano"*, *"a door creaking"*; the assistant calls the image / audio / speech tools and answers (optionally out loud). Replies are formatted (headings, lists, tables, code blocks), and pictures, audio and video play in the chat, with *Open* and *Show in folder* under the results. Text, including error messages, can be selected and copied; every reply has a **Copy** button. The tab shows the app's own web page through the Microsoft Edge WebView2 Runtime (part of Windows 11 and of Windows 10 with Edge); without it a simpler built-in view is used.
- **Audio in chat has no length limit of its own**: say "2 minutes" or "45 seconds" and you get exactly that (up to the model's 380 s, with a note if more is asked); if you give no length the app picks a random one: songs 90-320 s, one-shots 4-30 s, sound effects 1-10 s.
- **Pictures and videos in chat**: attach with the **+** button, drag & drop, or Ctrl+V; then ask about them (Qwen4 reads both) or say how to change a picture (image-to-image).
- **Chat in the browser**: the same chat on `http://127.0.0.1:8787` (menu *Web*), images and sound play in the page. *Share on the local network* is opt-in and protected by a secret key in the link.
- **Tabs**: LLM (Qwen), TTS (Qwen3-TTS, incl. voice cloning with the Base model), Image (Krea 2, image-to-image), Audio (Stable Audio 3, MP3/WAV), **Video** (LTX-2.3: video and sound together, saved as an MP4; optional start image; 8 + 3 steps with the distilled LoRA and a x2 upscaler).
- Job **queue** with columns `#` | `Tab` | `Progress` (percent, then Done / Failed) | `Speed / size / length` (tokens per second, image size or audio length) | `Time` | `Actions`: small buttons in every row to **stop** the running job, **delete** the job from the list (stopping it first; its result files stay) and **run it again** with the same settings. A stopped job shows *Stopping...* until its current step is finished. Click a job to see its prompt and details. The title counts the jobs (running / waiting / done), click a column header to sort, the list keeps its scroll position and follows the running job. Pause, cancel, reorder; hide the panel, drag its edge to resize it, resize its columns.
- **Audio tab**: the length trackbar goes up to 5 minutes for every kind of sound, and the **Extend...** button next to it opens a number field for any length up to what the model can make (380 s). A player under the list (Prev / Play-Pause / Stop / Next, position bar, name and time of what is playing, stop works even after the list was cleared) and keyboard shortcuts: **F2** generate, **F3** play / stop the newest result, **Shift+Delete** delete the selected result and its file (to the Recycle Bin). Audio in the chat has a position bar you can drag.
- **LIKE and Prune output** (the list under every tab): LIKE marks a result you want to keep (remembered in `output\liked.txt`). **Prune output** moves the other files of that list to the Recycle Bin, after asking. It only touches what the list shows (this session, this tab); other tabs and earlier sessions stay.
- **Repeated jobs start faster** (Audio, Video): while the prompt and settings stay the same, the rewritten prompt and its text encoding are reused, and only the random seed changes the result. Change the prompt, or restart the app, for a new rewrite.
- **Improve** button (Video, Audio, Image, TTS tabs): the chat model rewrites the prompt in the box (scene, camera, lighting, sound for video; the Audio per-mode style; a rich picture description; natural phrasing for speech). Nothing is generated; Ctrl+Z brings the old text back.
- **Video tab**: **Expand...** next to the length slider allows up to 60 s; **Extend...** under the results list makes a longer video from the selected one (the last frame starts the new part, same or new prompt, the sound is joined); the results lists can be sorted, the prompt boxes resized and formatted.
- **Video in chat**: ask for a video, with or without a picture from the chat. Without parameters you get a quick 320x192, 5 s clip with an improved prompt; length, resolution, camera, tone, spoken words and music can be given in the message ("10 seconds 1280x768 ... says \"...\"").
- **Memory**: models stay loaded between jobs of a tab; when you switch tabs the app frees the other tabs' big models by the RAM of the PC (16 GB: over 4.5 GB or below 4 GB free; 32 GB: 8 / 8; 64 GB: 20 / 16; 128 GB: 32 / 16).
- Command line mode; models are plain files you can reuse from ComfyUI folders.

## Requirements
- Windows 10/11 64-bit, CPU with AVX2 (2013+), ~36 GB free disk space (~78 GB with the video models; add 37 GB for the large chat model, which needs 64 GB RAM), 16 GB+ RAM (the video tab needs about 80 GB of RAM while it works: 128 GB recommended for it; the app frees other tabs' models first), a GPU with 12 GB VRAM for the video tab.
- GPU with current Vulkan drivers (NVIDIA / AMD / Intel) for usable speed. Measured on an RTX 3080 Ti: about 1.5 s per image step at 720×720; 20 s of audio in about 8 s (after the models are loaded).
- **Image size limit on Vulkan:** the built-in Vulkan backend renders correctly up to about 1264 x 1264 px (a limit of the Vulkan driver path: above roughly 6500 DiT tokens the picture turns to noise). Larger requests are reduced automatically. For bigger images install the optional **CUDA libraries** (NVIDIA GPU, about 0.66 GB, downloaded from the llama.cpp release the app was built with): tick the *CUDA libraries* row in **Models > Download models** (or press *Download CUDA libraries* in any tab's *Model settings*), then restart the app. After that the *Image* tab has a **Backend** selector (Vulkan = faster for normal sizes, CUDA = any size, e.g. 2000 x 2000) and the Width/Height sliders follow the choice. The **chat** uses CUDA automatically when it is installed; without CUDA it tells you the cap (1264 x 1264) and sizes the picture down on its own, keeping the aspect ratio. Command line: `DopplersBakery.exe cuda-install`, `image --backend CUDA`.

## Install
1. Download `DopplersBakery-<version>-win64.zip` from the **Releases** page and unpack it anywhere (keep the folder together).
2. Run `DopplersBakery.exe`. A dialog offers to download the models below, or use **Search in folder** if you already have them. Models you pick are checked by their content, so a wrong file in the wrong slot is replaced automatically.
3. Models go to `models\`, results to `output\` (both next to the exe).

## Files the app needs (exact types and current download links)
The app reads **three kinds of model files**: `.gguf` (language model), `.safetensors` (diffusion / audio / text encoder / VAE) and **one model folder** for speech (`.safetensors` plus `.json` and tokenizer files). No other formats (no `.ckpt`, `.pt`, `.bin`).

| Feature (tab) | Role | File | Type | Size | Where it goes | Download |
|---|---|---|---|---|---|---|
| Chat / LLM, PCs with 64 GB+ RAM | Qwen4 35B, uncensored: model + vision part (pictures, video) + drafting head (faster) | `OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`, `mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf`, `mtp-OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` | `.gguf` | 39.5 GB | `models\LLM\` | [model](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf), [vision](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf), [head](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf) (save it under the name in this row) |
| Chat / LLM, smaller PCs | language model (abliterated: the community removed the refusals) | `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf` | `.gguf` | 2.5 GB | `models\LLM\` | [link](https://huggingface.co/mradermacher/Huihui-Qwen3-4B-Instruct-2507-abliterated-GGUF/resolve/main/Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf) |
| Speech (TTS) | model folder | `Qwen3-TTS-12Hz-1.7B-CustomVoice` (whole repo, incl. `speech_tokenizer\`) | folder: `model.safetensors` 3.8 GB, `speech_tokenizer\model.safetensors` 0.7 GB, `config.json`, `generation_config.json`, `merges.txt`, `vocab.json`, `tokenizer_config.json`, `preprocessor_config.json` | 4.5 GB | `models\qwen-tts\Qwen3-TTS-12Hz-1.7B-CustomVoice\` | [repo](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) |
| Images | diffusion model (Krea 2 fine-tune) | `realiaKrea2_v10.safetensors` | `.safetensors` | 13.1 GB | `models\diffusion_models\` | [link](https://huggingface.co/Buattensorart2/dari_civitai/resolve/706bec4c237bd6602f9187d377dea0c9359f1c1e/diffusion_models/realiaKrea2_v10.safetensors) |
| Images | text encoder | `qwen3vl_4b_fp8_scaled.safetensors` | `.safetensors` | 5.2 GB | `models\text_encoders\` | [link](https://huggingface.co/AlperKTS/Krea2_FP8/resolve/main/qwen3vl_4b_fp8_scaled.safetensors) |
| Images | VAE | `qwen_image_vae.safetensors` | `.safetensors` | 0.25 GB | `models\vae\` | [link](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors) |
| Audio | audio model | `stable_audio_3_medium.safetensors` | `.safetensors` | 9.2 GB | `models\checkpoints\` | [link](https://huggingface.co/Comfy-Org/stable-audio-3/resolve/main/checkpoints/stable_audio_3_medium.safetensors) |
| Audio | text encoder | `t5gemma_b_b_ul2.safetensors` | `.safetensors` | 1.2 GB | `models\text_encoders\` | [link](https://huggingface.co/Comfy-Org/stable-audio-3/resolve/main/text_encoders/t5gemma_b_b_ul2.safetensors) |
| Video | LTX-2.3 model (video, audio, VAEs, vocoder) | `ltx-2.3-22b-dev-fp8.safetensors` | `.safetensors` | 29.1 GB | `models\checkpoints\` | [link](https://huggingface.co/Lightricks/LTX-2.3-fp8/resolve/main/ltx-2.3-22b-dev-fp8.safetensors) |
| Video | text encoder | `gemma_3_12B_it_fp4_mixed.safetensors` | `.safetensors` | 9.4 GB | `models\text_encoders\` | [link](https://huggingface.co/Comfy-Org/ltx-2/resolve/main/split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors) |
| Video | spatial upscaler x2 | `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `.safetensors` | 1.0 GB | `models\latent_upscale_models\` | [link](https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors) |
| Video | distilled LoRA | `ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors` | `.safetensors` | 2.7 GB | `models\loras\` | [link](https://huggingface.co/Comfy-Org/ltx-2.3/resolve/main/split_files/loras/ltx_2.3_22b_distilled_1.1_lora_dynamic_fro09_avg_rank_111_bf16.safetensors) |
| **Total** | | | | **≈ 78.4 GB** (36.1 without video) with the small chat model; **≈ 115.4 GB** (73.1) with Qwen4 | | |

Optional:
- Both chat models offered by the app are uncensored builds; any other `.gguf` chat model also works (pick it in the LLM tab). Models are third-party: check each licence and use them responsibly.
- **Chat model speed** (Qwen4 on a 12 GB card, the model larger than the card): about 80 tokens/s with the CUDA libraries, about 27 with Vulkan only. Loading takes a while from a hard disk; an SSD is recommended.
- Voice cloning in the TTS tab: [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (another model folder, similar size) in `models\qwen-tts\`.
- LoRA for images (`.safetensors`) and for the LLM (`.gguf`); the audio prompt enhancer uses the LLM tab's `.gguf`.
- Other builds of the same models work if they have the same tensor layout; use **Models > Add models folder** to point at an existing ComfyUI `models` folder.

Notes on the sources: these are vendor / community mirrors on Hugging Face and the links may change (checked 2026-11-12). The image model `realiaKrea2_v10` is a community fine-tune of [Krea 2](https://huggingface.co/krea/Krea-2-Raw) (FP8). It is downloaded from a third-party Hugging Face mirror of Civitai files (`Buattensorart2/dari_civitai`, link pinned to one commit; that repository also hosts unrelated adult LoRAs, only this one file is used) - the mirror can disappear, and the licence is the one on the model's Civitai page and the Krea 2 license. The Qwen3-VL text encoder comes from [AlperKTS/Krea2_FP8](https://huggingface.co/AlperKTS/Krea2_FP8) (it also hosts `krea2_turbo_fp8.safetensors`, a faster but lower-quality turbo variant that the app can use too).
Check the license of each model before using or sharing its outputs.

## Laptops, integrated GPUs and low memory
- Integrated GPUs (Intel, AMD APU) are used through Vulkan like any other GPU; on a PC whose only GPU is integrated the *Image* tab shows a **Backend** selector (Auto / Vulkan / CPU).
- The image models need about 19 GB of free RAM in 8-bit form. If less is free the app switches to a **4-bit low-memory mode** by itself (about 11 GB, quality is still good); if even that does not fit it says so instead of crashing.
- On a GPU with little or shared memory (integrated graphics) the app runs the image model in smaller slices and decodes in smaller tiles. If a graph still does not fit into the GPU memory, the job is repeated automatically on the CPU (slower, but it finishes) and the reason is written to `bakery.log`.
- **Safe mode.** After a crash inside a GPU job, the next start uses the CPU for *Backend = Auto* until a GPU job succeeds again (choose Backend = Vulkan or CUDA to retry; the command line prints a note while safe mode is on). It also starts when the PC went down during a GPU job, or when a job was cut off twice in a row for no known reason. Ending a job once from outside (Task Manager, or a program that runs Bakery) does not switch it on. Engine warnings and crash details are written to `bakery.log` next to the exe: attach it when reporting a problem.

## Command line
```
DopplersBakery.exe chat  --say "make a picture of a fox" [--image file.png] [--voice]
DopplersBakery.exe serve [--port 8787] [--lan]        chat in a browser, no window
DopplersBakery.exe image --prompt "..." [--init_image file.png --denoise 0.6] [--backend Vulkan|CUDA]
DopplersBakery.exe cuda-install                        download the optional CUDA libraries (restart afterwards)
DopplersBakery.exe audio --prompt "calm piano" --length 20
DopplersBakery.exe tts   --text "Hello" --speaker Ryan
DopplersBakery.exe llm   --prompt "hello"
DopplersBakery.exe models list | scan | download <id>
```
`<tab> --help` lists every setting. The environment variable `BAKERY_BACKEND=cpu|vulkan|cuda` forces a backend.

## Build from source
Needs the toolchain in `c:\workenv` (w64devkit, cmake, ninja) and the prebuilt llama.cpp release **b13059** DLLs in `runtime\` (the same commit as the headers in `third_party\llama.cpp`). The WebView2 header and loader for the Chat tab are in `third_party\webview2`.
`build.bat` builds into `dist\`; `package.bat` assembles `release\DopplersBakery\` (Vulkan + CPU runtime, no CUDA). More in `docs\`.

## How it works
Re-implementations of the ComfyUI graphs on ggml, validated against reference tensors: Krea 2 (Qwen3-VL text tower → DiT → Wan VAE, with the VAE encoder for image-to-image), Qwen3-TTS 12 Hz (talker + code predictor + speech decoder, ECAPA/Mimi encoders for cloning), Stable Audio 3 (T5Gemma → differential-attention DiT → audio VAE). See `docs\KREA2-PORT.md`, `docs\TTS-PORT.md`, `docs\AUDIO-PORT.md`.

## License
Free for **personal use**; **enterprise / organizational use requires a paid license of US$100 per workstation** that launches the app. Source-available, not open source. See [LICENSE](LICENSE) for the exact terms (contact: the repository owner on GitHub). The AI models are not covered by this license and have their own terms; llama.cpp / ggml is MIT-licensed.

