# Licences of the models

This repository contains no model weights. They are downloaded from their publishers when you deploy. If you pass weights or images on to others, pass these licences on with them.

| Model | By | Licence | Text |
| --- | --- | --- | --- |
| [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus) | OpenImagingLab | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [RelayVSR](https://github.com/kopperx/RelayVSR) | kopperx | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [ReCaVSR](https://github.com/kopperx/ReCaVSR) | kopperx | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [Wan2.2](https://github.com/Wan-Video/Wan2.2), which ReCaVSR is built on | Wan-AI | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [Kandinsky VSR 2.0](https://github.com/kandinskylab/kandinsky-video-sr) | kandinskylab | MIT | [Kandinsky-VSR-MIT.txt](Kandinsky-VSR-MIT.txt) |
| [SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B), run with [ComfyUI-SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) | ByteDance Seed, numz | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| Smaller weights: [ReCaVSR int8](https://huggingface.co/paralaif/ReCaVSR-comfy-int8-convrot) | paralaif | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| Smaller weights: [Kandinsky VSR 2.0 Q8](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) | kandinskylab | MIT | [Kandinsky-VSR-MIT.txt](Kandinsky-VSR-MIT.txt) |
| Smaller weights: [SeedVR2 Q8 and Q4](https://huggingface.co/AInVFX/SeedVR2_comfyUI) | cmeka, AInVFX | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen), which runs ReCaVSR int8 | Comfy-Org | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [VividFace](https://github.com/shulianz/VividFace) | Shulian Zhang and others | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [Wan2.1](https://github.com/Wan-Video/Wan2.1) video encoder and text encoder, used by VividFace | Wan-AI | Apache-2.0 | [Apache-2.0.txt](Apache-2.0.txt) |
| [YuNet](https://huggingface.co/opencv/face_detection_yunet) face detector, used by VividFace | Shiqi Yu | MIT | [YuNet-MIT.txt](YuNet-MIT.txt) |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | Xintao Wang | BSD-3-Clause | [Real-ESRGAN-BSD-3-Clause.txt](Real-ESRGAN-BSD-3-Clause.txt) |
| [RIFE](https://github.com/hzwer/Practical-RIFE), code by way of [vs-rife](https://github.com/HolyWu/vs-rife) | hzwer, HolyWu | MIT | [RIFE-MIT.txt](RIFE-MIT.txt) and `videoserve/backends/_rife_v4_25.py` |

All of these licences allow commercial use. They cover the published code and weights, and say nothing about the data the models were trained on. This is a summary, not legal advice. VividFace states Apache-2.0 in its README and on its model page, but its repository has no licence file.

## Face models that were left out

| Model | Why |
| --- | --- |
| CodeFormer, KEEP, DicFace (S-Lab License 1.0), PGTFormer | Non-commercial only |
| SVFR | Weights are for non-commercial research only |
| GFPGAN | Its licence file includes NVIDIA's non-commercial terms for the StyleGAN2 parts |
| PMRF | MIT, but built on DifFace weights under the non-commercial S-Lab licence. Also made for single images |
| DVFace | Code and weights are not published yet |

## Upscalers that were left out

Checked in December 2026. Licences of new models change, so look again before you add one.

| Model | Why |
| --- | --- |
| SwiftVR | Since October 2026 its weights are for research only, and the licence rules out APIs and hosted services |
| Stream-STVSR | CC BY-NC-SA, non-commercial only |
| VOVR | The weights are MIT, but the code has no licence |
| LTX-2.5 restoration add-ons | Community licence behind a sign-up, with a paid licence above a revenue limit |
