# H3Depth for ComfyUI

**Monocular depth estimation for video, with steady, detailed depth and automatic 3D, made with [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3).** This repo has the ComfyUI app and nodes. The models, more examples and how it was made are on Hugging Face:

**[Models and examples: huggingface.co/Rowan3D/H3Depth](https://huggingface.co/Rowan3D/H3Depth)**

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/rowan3d)

![A water splash and its depth, side by side](docs/preview.webp)

- **One step** per part of the video, on a 16 GB graphics card
- **Videos of any length,** and whole folders in one go
- **Pictures too:** JPG, PNG, WebP, AVIF, TIFF, BMP, GIF, JPEG XL, JPEG 2000, PSD, TGA, DDS, EXR, HDR and more. Depth is saved as 16-bit PNG, and 3D as PNG. The model is trained on video, not on single images, so the quality of pictures varies. It is built on the MiniMax H3 video model. It doesn't use the newer image model, [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), and wasn't trained on it. If you only need depth for images, a model made for images is a better choice.
- **16-bit depth** as lossless video or PNG frames, with an optional 2x resolution pass
- **3D video** with automatic strength and convergence for each shot
- **Downloads its own models** from inside the app

![The app with five videos loaded and the depth settings open](docs/app_depth.jpg)

## Install

You need an up-to-date [ComfyUI](https://github.com/comfyanonymous/ComfyUI) with MiniMax H3 support and App Mode, and [ffmpeg](https://ffmpeg.org/download.html). ComfyUI Manager installs a small copy of ffmpeg with the app; if you install the app by hand, you need ffmpeg yourself. On Windows, open PowerShell and run `winget install Gyan.FFmpeg`, then restart ComfyUI. It was made on an RTX 4080 16 GB with 64 GB of system memory.

1. In ComfyUI's `custom_nodes` folder, run:

   ```
   git clone https://github.com/Rowan3D/H3Depth
   ```

   Without git: choose **Code > Download ZIP** above and unzip it into `custom_nodes`. If you installed H3Depth from a zip before, delete `custom_nodes/h3_depth_tools` first, so it isn't loaded twice.
2. Restart ComfyUI and open [`H3Depth.app.json`](H3Depth.app.json) from this folder. You can drag it onto ComfyUI. It opens as an app.
3. Press **Download all** if the app says model files are missing. That is about 28 GB with everything, most of it MiniMax H3 itself.
4. Drop in videos, pictures or a whole folder, and press **Run**. The first time you use a folder outside ComfyUI, the app asks you to allow it.

To update, run `git pull` in `custom_nodes/H3Depth` and restart ComfyUI.

## Where the model files go

Easiest: open `H3Depth.app.json` and press **Download all**. The app puts every file in the right folder, and the nodes only workflow uses the same files.

To do it by hand, put each file in this folder inside your ComfyUI folder:

| File | Put it in | Size | Needed for |
|---|---|---|---|
| [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | `models/diffusion_models` | 21 GB | always (MiniMax H3) |
| [`minimax_h3_video_vae_fp16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) | `models/vae` | 5.2 GB | always (MiniMax H3 video VAE) |
| [`minimax_h3_depth_d10_step40000.safetensors`](https://huggingface.co/Rowan3D/H3Depth/resolve/main/loras/minimax_h3_depth_d10_step40000.safetensors) | `models/loras` | 1.2 GB | always (the depth LoRA) |
| [`h3_depth_head_c_d10.safetensors`](https://huggingface.co/Rowan3D/H3Depth/resolve/main/depth_heads/h3_depth_head_c_d10.safetensors) | `models/depth_heads` | 150 MB | always (the depth head) |
| [`Rowan_High-Depth_Inpaint_v1-Medium.pth`](https://huggingface.co/Rowan3D/H3Depth/resolve/main/inpaint/Rowan_High-Depth_Inpaint_v1-Medium.pth) | `models/rowan_inpaint` | 85 MB | inpainted 3D video |
| [`clip_vitb32_laion400m_visual_fp16.pth`](https://huggingface.co/Rowan3D/H3Depth/resolve/main/auto3d/clip_vitb32_laion400m_visual_fp16.pth) | `models/h3_auto3d` | 176 MB | auto strength and convergence |
| [`iw3_sod_v1_20260125.pth`](https://github.com/nagadomi/nunif/releases/download/0.0.0/iw3_sod_v1_20260125.pth), renamed to `iw3_sod_v1.pth` | `models/h3_auto3d` | 5 MB | auto strength and convergence |
| [`h3_depth_head_2x_d10.safetensors`](https://huggingface.co/Rowan3D/H3Depth/resolve/main/depth_heads/h3_depth_head_2x_d10.safetensors) | `models/depth_heads` | 3 MB | 2x resolution |

If a folder doesn't exist yet, make it yourself with exactly that name. In a browser, the **Download** buttons in ComfyUI's own missing models window only save the files to your Downloads folder. Move each one into the folder shown here, then press **R** in ComfyUI to refresh the lists.

## Automatic 3D

![The 3D settings](docs/app_3d.jpg)

- **Auto strength** looks at how close each shot is and picks the 3D strength to match. Wide shots get less, close-ups get more.
- **Auto convergence** finds the main subject in each shot and places it at the depth of the screen, so it's comfortable to look at.
- **It follows the edit.** The values change right at a cut and move smoothly within a shot.

The **Saved** tab shows the 3D videos you've made and plays them in the app.

![The Saved tab playing a 3D video](docs/app_saved.jpg)

**Owl3D Shift:** with an [Owl3D Shift](https://www.owl3d.com/shift) glasses-free 3D monitor connected, a **3D monitor** button plays your 3D videos on it. This needs Windows and your own copy of the Owl3D app, installed and set to English.

## Making changes

There is no build step. Edit a file, then restart ComfyUI for the Python files or reload the page for the ones in `web`.

| Where | What it does |
|---|---|
| [`app_node.py`](app_node.py) | The app's node: runs the whole job for each video |
| [`web/h3depth.js`](web/h3depth.js), [`web/h3depth.css`](web/h3depth.css) | The app's page |
| [`app_routes.py`](app_routes.py), [`stats.py`](stats.py) | What the page asks the server for: files, thumbnails, the Progress tab |
| [`downloads.py`](downloads.py) | The model files, where they come from and where they go |
| [`nodes_video.py`](nodes_video.py) | The separate nodes, for graphs of your own |
| [`long_video.py`](long_video.py) | Runs MiniMax H3 part by part, so videos can be any length |
| [`head_c.py`](head_c.py), [`head_2x.py`](head_2x.py), [`depth_head.py`](depth_head.py) | The depth head and the 2x head |
| [`fast_decoder.py`](fast_decoder.py), [`fast_head.py`](fast_head.py) | The faster decoder |
| [`auto3d.py`](auto3d.py) | Auto strength, auto convergence and finding cuts |
| [`export3d.py`](export3d.py), [`rowan3d/`](rowan3d), [`rowan_inpaint.py`](rowan_inpaint.py) | Makes the 3D video and fills in the gaps |
| [`shift3d.py`](shift3d.py), [`owl3d.ps1`](owl3d.ps1), [`web/shift.html`](web/shift.html) | The Owl3D Shift |
| [`video_io.py`](video_io.py), [`images.py`](images.py) | Reads and writes videos and pictures |
| [`folders.py`](folders.py), [`safety.py`](safety.py) | What the app may read, save, open and download |
| [`vendor/`](vendor) | Parts of nunif/iw3, with their imports changed |

**Prefer normal nodes to the app?** Open [`H3Depth_nodes_only.json`](H3Depth_nodes_only.json). It makes the same depth and 3D from one video at a time. The files it needs are under [Where the model files go](#where-the-model-files-go).

For a picture, use **H3 Load Image** in place of **H3 Load Video**. To use the depth with other nodes, connect the **depth_video** output of **H3 Video Depth** to any node that takes a video, or add **H3 Depth to Images** to get normal images, for ControlNet for example. The **audio** output of **H3 Load Video** has the video's sound, so you can add it back at the end.

The separate nodes are **H3 Depth Model Loader**, **H3 Load Video**, **H3 Load Image**, **H3 Video Depth**, **H3 Depth to Images**, **H3 Save Depth** and **H3 Save 3D**.

Found a bug or want to suggest a change? Open an issue or a pull request.

## What the app can access

The app and the nodes only list, read and save files in ComfyUI's own input, output and temp folders and in folders you have allowed.

- **Allowing a folder:** press **Allow a folder** in the app or on the H3 Load Video and H3 Load Image nodes, and pick it in your system's own folder window. It counts for everything in that folder and is remembered. A workflow or a web page can't allow a folder. To take one off the list, click **Add** in the app and press the x next to it.
- The list is saved in `user/__h3depth/folders.json` in your ComfyUI folder. On a computer without a screen, write it by hand: `{"folders": ["/data/videos"]}`.
- Links inside an allowed folder can't lead out of it, and playlist files that point to other files are refused.

- It only answers ComfyUI's own page in a browser on the same computer. Other websites, other computers, proxies and tunnels are refused.
- The player, the thumbnails and the nodes only take video and picture files.
- Network addresses such as `\\server\share` are refused. Give the network folder a drive letter in Windows instead.
- Folder buttons only open folders in your file manager.
- It downloads nothing until you click **Download**, and then only the listed model files, from Hugging Face and GitHub. Each file is checked before it is used, and model files can't run code when they are loaded.

If you find a security problem, please open an issue that asks for a private contact, and leave the details out of it.

## Licence

- **The code** is [GPL-3.0](LICENSE), like ComfyUI. You can use, change and share it, as long as you share your version under the same licence.
- **Third-party parts:** [nunif/iw3](https://github.com/nagadomi/nunif) by nagadomi ([MIT](vendor/LICENSE.nunif)) and U²-Net-p by Xuebin Qin et al. ([Apache-2.0](auto3d_data/LICENSE.U-2-Net)).
- **The models are separate.** MiniMax H3, the H3Depth LoRA and the depth heads are under the [MiniMax H3 Community License Agreement](licenses/LICENSE_MiniMax-H3.txt), which also applies to the encoded caption in `cond_cache` (see [`NOTICE`](NOTICE)). It does not cover use in the European Union, the United Kingdom, South Korea or the United States without MiniMax's authorisation, and it has rules on commercial use and on training other AI models. The short version is on the [Hugging Face page](https://huggingface.co/Rowan3D/H3Depth#licence).

This is an independent project. It is not made or endorsed by MiniMax, ComfyUI or Owl3D.
