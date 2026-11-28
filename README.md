![MiniMax H3 INT4 Standalone](/presets/setsave/2026-11-01%2010_14_23-.jpg)

# MiniMax H3 Standalone
---
---
- A Windows desktop application for running MiniMax H3 locally on NVIDIA RTX GPUs for using pre-quantized INT4 / W4A8 / INT8 model weights.
- This project provides a standalone PySide6 GUI for MiniMax H3 video generation without requiring the user to install or launch ComfyUI. A minimal comfyui backend to load the models runs in the background
---

Main Features :

- Text → video + audio (T2VA)

- First/last image/video → video + audio (FL2VA)

- Video To Video with sound memory

- 'use last finished job' feature for automation allows you to create unlimited length of footage.

- Reference image/video/audio → video + audio (Ref2VA)

- Up to 30 seconds at 24 FPS by default + experimental : up to 100 seconds ! (tested working on RTX 3090 with low 320p resolution, don't expect it to follow prompts properly, mostly for testing/fun projects)

- MiniMax H3 4 step LoRA included in the installer (Use 'Beta' instead of 'simple' scheduler when using the EMA speedup lora)

- Built-in generation queue

- Timeline Director

- Minimax Image / edit

- Music video clip creator

- Text and effects overlay creation (beatsyncFX)

- Preview pane with repeat, fullscreen, slider, zoom & panning. 

- Integrated H3 Prompt Builder with presets

- Telegram bot support (use the app from your phone)

- Automatic VRAM management with override features

- Optional Spectrum Forecasting (use at least 6 steps to avoid bad results)

- Optional SageAttention / SOL / SLA acceleration

- System hud with job progress

- options for extended logging and debugging 

- Automatic setup, first time use downloads ffmpeg bundle and llama server when needed

---

- 11/28/26
  - Plato's Keys added
    - this allows you to use a smaller qwen 3.5 2B text encoder instead of the original 32B text encoder and reduce vram use for text encoding below 6 gig of vram (+ much faster). But it comes with a price : prompt following is not as good.
    
  - Refpacks added
    - integrated in generation tab and can also be used in the music videoclip creator
    - can save subject description for automated re-use

  - Bugfixes for sla attention and sage attention to have better memory management when creating longer high resolution clips (for example 243 frames at 1088p no longer crashes)

- 11/21/2026

  - Important update – Major performance improvements
  - After updating GrizzlyMax, close the application and run install.bat again to update the required dependencies.
  - This update includes:
    - Fixed DynamicVRAM / VBAR activation.
    - Restored SLA attention support.
    - Accelerated INT8 dense attention.
    - Updated Comfy Kitchen to 0.2.41.
    - Significantly faster high-resolution video generation.
  - For best performance, try DynamicVRAM combined with SLA Attention. (in settings tab)
![MiniMax H3 INT4 Standalone](/presets/setsave/2026-11-21%2004_03_18-minimax%20H3%20Standalone.jpg)


---

- 11/15/2026

  - MiniMax H3 Image Generation & Editing
    - Fully integrated local text-to-image and image editing.
    - Native high-resolution image generation up to 16 MP and beyond.
    - Support for up to 16 reference images.
    - Adjustable resolution, sampling steps and seed.
    - Enhanced fine details with adjustable influence.
    - Smart reference framing to reduce unwanted cropping.
    - Support for multiple quantized diffusion checkpoints.
    - Optimized CUDA acceleration for faster generation on consumer GPUs.
    - Low VRAM mode for GPUs with limited memory.
    - dedicated agent instructions included in the assets folder.

      - Performance example — RTX 3090 24 GB:
      - 2048 × 2048 text-to-image: approximately 12 seconds.
      - 4096 × 4096 text-to-image: approximately 41 seconds.
      - 16 MP image editing: approximately 44 seconds.

    - All image generation and editing runs locally, without cloud services or API costs.
    - Performance varies depending on hardware, checkpoints and generation settings.
  
  - 🤖 Agent-Ready Video Production
    - GrizzlyMax now includes built-in AI agent tooling and comprehensive AGENTS.md instructions,
    - enabling compatible AI agents to generate videos, configure generation parameters, submit batches,
    - monitor queues, upscale clips and assist with complete music video production workflows.
    - No additional AI agent server is required for the local queue bridge.

  - added a batch tool to allow multiple prompts at once

  - cleanup of beatsyncFX app :
    -  new tab with timeline for video/png/gif layers
    -  all effects (50+) ordered in 1 place, no more confusing separate beatsync tab

  - bugfixes

---

- 11/11/2026
  - added Relay VSR upscale

---

- 11//09/2026 : Refmods added
  - Grizzlymax now allows creating and using Refmods

---

- 10/31/2026 :
  BeatSyncFX (Slopcore creator)
![MiniMax H3 INT4 Standalone](/presets/setsave/2026-11-01%2010_16_09-.jpg)
  - Full blown text and effects overlay creation in the new BeatSyncFX tab.
  - create stunning beat synced slopcore effects or overlays, add lyrics or subtitles, track objects or faces with brackets (do this yourself or give it to your favorite agent)
  - save templates for later use
  - allows loading png and gif files on top of video footage.
  - built in 30+ effects + 10 global sound effects & 10 default subtitle effects
  - draw boxes, brackets.. around something and let them follow the subject as it moves
  - color picker, bpm analyzer, effects timeline with drag and rezize
  - integrated with the GrizzlyMax queue and timeline director.
  - easy to use with agents such as codex, tell it where to find the video that needs effects, give it a  sample video of what you want and tell it to create the templates for the full video
  The next video clip was created from scratch with the Grizzlymax music clip creator and this new tool with the help of Codex to add all the text and effects (original footage 1600x896, upscaled wuth VSR x2)
---

[![Watch Example on YouTube](https://img.youtube.com/vi/7y6fabhdXiI/maxresdefault.jpg)](https://youtu.be/7y6fabhdXiI)

---


- 10/10/26 :

  Telegram bot support added
  - Connect a Telegram bot from the standalone GrizzlyMax application, with persistent configuration and connect/disconnect controls.
  - Restrict remote commands to explicitly allowed numeric Telegram user IDs; unauthorized accounts cannot use generation controls.
  - Start a text/image/reference-to-video request remotely with /t2v, /i2v and /ref2v (or ref2va)

  - Choose current saved Generation settings or customize supported options such as resolution, seed, steps and requested duration/frame count.

  - Use /status or /queue to inspect the application’s internal job queue remotely.

  - Use /cancel to request cancellation of the current standalone GrizzlyMax job.

  - Use /last to request the most recent finished generation.

  - Receive generated video files through Telegram when enabled, with a reduced-size delivery copy when needed.

  - Use /help to view the commands supported by the connected bot.
 
---
- 09/24/26 :
  
  create full movies with the help of the timeline director.
  
![MiniMax H3 INT4 Standalone](/presets/setsave/2026-09-25%2023_13_56-.jpg)

Watch a 6 minute shortfilm made from scratch with the timeline director.


  <p align="center">
  <a href="https://youtu.be/uye8BzmC_jE">
    <img
      src="https://i.ytimg.com/vi/uye8BzmC_jE/0.jpg"
      width="800"
      alt="GrizzlyMax video demo"
    >
  </a>
</p>

<p align="center">
  <a href="https://youtu.be/uye8BzmC_jE">
    ▶ Watch the example on YouTube
  </a>
</p>

---  
- 09/13/26 :

  Added support for several int8 models, including the singularity & SparseRef15_Hybrid checkpoints.
  More choice between speed and quality while still trying to make it work on most RTX gpu cards.
  download these checkpoints wherever you want and load them directly for use in the app. 

  Added support for Sol attention and SLA attention, (only 1 has effect at the same time)

  Best quality/speed combination i found : use included speedup lora (use BETA instead of SIMPLE Scheduler for this particular lora) at 9 instead of 4 steps and activate Spectrum forecast in the settings, speed will be almost as fast as using 4 or 6 steps but quality is better.

---  
- 08/17/26 : added support for the hybrid models (INT4/W4A8)
  Folder location now has a toggle 'use hybrid model' and the installer now has option to download the hybrid model.

---  
- 08/16/26:

![MiniMax H3 INT4 Standalone](/presets/setsave/2026-09-26%2000_40_12-minimax%20H3%20Standalone.jpg)

  imported the Framevision music clip creator and converted it for use with MiniMax H3
  
  Built-in mini whisper Cpp support for Lyrics, energy detection for non lyric tracks

  smart reference system for backgrounds and characters,
  Randomizer with option for unlimited amount of reference images
  
  shotlist creator/director/review tab and much more.
 
  Add an idea, extra details, camera shots, location(s) in the idea tab and a music track and click start
  to create a full music videoclip with the click of a button.

  Tip : if you have for example 25 clips, add many (up to 25 for this example) locations and lot's of camera effects to get a non stop change in the finished videoclip


---

What is MiniMax H3?

MiniMax H3 is an omni-modal generative video system from MiniMax. H3 can understand combinations of text, images, video and audio and generate video together with native stereo audio.

Official MiniMax H3: Hugging Face: https://huggingface.co/MiniMaxAI/MiniMax-H3 / MiniMax: https://www.minimax.io / MiniMax GitHub: https://github.com/MiniMax-AI

---

Quick install / Requirements


Windows 10 or Windows 11 with NVIDIA RTX GPU

Recent NVIDIA driver with CUDA 13-capable PyTorch support

Miniconda or Anaconda (not included in the installer)

Enough free disk space for the selected models (11+ gigabyte per checkpoint, int8 can be around 20 gigabyte per checkpoint)

Internet connection for the installation/model download(s)

This build was created specifically to make MiniMax H3 practical on consumer RTX hardware.

The included VRAM Manager / VRAM Lab can selectively keep model weights on the GPU and offload them when required. If a job is estimated to fit in dedicated VRAM, VRAM Lab is automatically bypassed so the model can run without unnecessary offloading overhead. Supports rtx cards with as low as 6 gigabyte (test int4 384p first if you have less then 12 gig of vram, 32 gigabyte or more ddr memory is recommended to handle offloading without a generation taking forever to finish)


Installation

1. Clone or download this repository

Using Git:

git clone https://github.com/Koongrizzly/MiniMax_H3_Standalone_app.git

Or download the repository as a ZIP from GitHub and extract it.

2. Install Miniconda or Anaconda

The installer expects conda.exe to be available either in a normal Miniconda/Anaconda installation location or on your PATH.

Miniconda is enough; a full Anaconda installation is not required.


3. Run install.bat

Double-click:

install.bat

The installer creates its own isolated environment inside the application folder, so it does not use or modify your normal Python installation.

Current runtime installed by install.bat:

Component

Version / location
Conda environment
environments\.minimax_h3_int4
Python 3.12
PyTorch 2.11.0
TorchVision 0.26.0
TorchAudio 2.11.0
PyTorch CUDA build
CUDA 13.0 / cu130
Triton for Windows 3.6.x
SageAttention 2.2.0.post6

GUI
PySide6

The installer later starts the model downloader and asks whether you want:
FL2VA only
Ref2VA only
Hybrid (2 models combined into one with Ref2va as the majority of tensors)

It also offers available MiniMax H3 LoRAs.

4. Start the application
After installation, double-click:
start.bat

---
---

Troubleshooting

conda.exe was not found

Install Miniconda (or Anaconda) and run install.bat again.

CUDA / Torch import error

Update your NVIDIA driver first. The supplied installer creates its own PyTorch 2.11.0 + cu130 environment, so replacing Torch manually is not recommended unless you know the rest of the runtime is compatible.

Model is missing

Run:

presets\download_models.bat

You can rerun the downloader later to install the second model or additional LoRAs.

Generation is extremely slow and shared GPU memory keeps increasing

Enable extended logging and inspect the VRAM Manager output. Large jobs may require offloading, but normal jobs that fit should show the automatic VRAM bypass path.

SageAttention changes the result

Disable SageAttention. Standard attention is the recommended baseline when exact seed behavior, audio quality or maximum fidelity matters more than speed.

---

Credits

This project exists because of the work of several upstream projects and community contributors.

MiniMax

Creators of MiniMax H3.

https://www.minimax.io

https://huggingface.co/MiniMaxAI/MiniMax-H3

https://github.com/MiniMax-AI

Comfy-Org / ComfyUI

MiniMax H3 loading, model-management, VAE and related backend components used by this standalone.

https://github.com/Comfy-Org/ComfyUI

https://docs.comfy.org/

Winnougan

INT4 / W4A8 ConvRot MiniMax H3 model and text-encoder work used as the basis for the quantized setup.

https://huggingface.co/Winnougan

https://huggingface.co/Winnougan/MiniMax-H3-INT4_Convrot_ComfyUI

Bob Doyle Media

Creator of the unofficial Hailuo H3 Prompt Builder integrated into the application.

https://www.bobdoylemedia.com

https://www.youtube.com/@BobDoyleMedia

SageAttention / Triton-Windows

Optional acceleration components.

SageAttention: https://github.com/thu-ml/SageAttention

Triton-Windows: https://github.com/woct0rdho/triton-windows

Standalone application

PySide6 GUI and standalone installer by Contrinsan.

---

Disclaimer

This is an unofficial community project. It is not affiliated with or endorsed by MiniMax.


Repository

https://github.com/Koongrizzly/MiniMax_H3_Standalone_app

