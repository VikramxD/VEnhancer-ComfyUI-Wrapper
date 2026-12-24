"""The nodes, in ComfyUI's V3 schema."""

from __future__ import annotations

from comfy_api.latest import ComfyExtension, io

from . import post
from .frames import target_size
from .models import Upscaler, catalogue
from .video import upscale_video

CATEGORY = "video/upscaling"
UpscalerType = io.Custom("VIDEO_UPSCALER")
DOWNLOAD = io.Boolean.Input(
    "download_missing", default=True, advanced=True,
    tooltip="Fetch model files that are not in your models folder from Hugging Face. When off, you get their links.",
)
CUT = io.Float.Input(
    "cut_threshold", default=0.15, min=0.0, max=1.0, step=0.01, advanced=True,
    tooltip="How much the picture must change between two frames to count as a cut. Lower finds more cuts. "
            "0 ignores cuts.",
)


def _model_input() -> io.DynamicCombo.Input:
    options, notes = [], []
    for spec in catalogue().values():
        labels = list(spec.variants())
        variant = io.Combo.Input("variant", options=labels, default=labels[0], tooltip="Which weights to use.")
        options.append(io.DynamicCombo.Option(spec.name, [variant, *spec.inputs()]))
        notes.append(f"{spec.name}: {spec.summary} Licence: {spec.licence}.")
    return io.DynamicCombo.Input("model", options=options, tooltip="\n".join(notes))


def _size_input() -> io.DynamicCombo.Input:
    return io.DynamicCombo.Input(
        "size",
        options=[
            io.DynamicCombo.Option("scale by", [io.Float.Input("factor", default=2.0, min=0.25, max=8.0, step=0.05)]),
            io.DynamicCombo.Option(
                "short side",
                [io.Int.Input("pixels", default=1080, min=64, max=8192, step=2,
                              tooltip="1080 gives Full HD and 2160 gives 4K for 16:9 video.")],
            ),
        ],
        tooltip="The output size. The shape of the picture is kept.",
    )


def _seed_input() -> io.Int.Input:
    return io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
                        control_after_generate=io.ControlAfterGenerate.fixed)


class LoadUpscaler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VSRLoadUpscaler",
            display_name="Load Video Upscaler",
            category=CATEGORY,
            description="Pick a video upscaling model. It loads when it is first used.",
            search_aliases=["seedvr2", "relayvsr", "flashvsr", "real-esrgan", "vsr", "super resolution", "venhancer"],
            inputs=[_model_input(), DOWNLOAD],
            outputs=[UpscalerType.Output(display_name="upscaler")],
        )

    @classmethod
    def execute(cls, model, download_missing) -> io.NodeOutput:
        options = dict(model)
        name, variant = options.pop("model"), options.pop("variant")
        if name not in catalogue():
            raise ValueError(f"unknown video upscaler {name!r}")
        return io.NodeOutput(Upscaler(catalogue()[name], variant, options, download_missing))


class UpscaleFrames(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VSRUpscaleFrames",
            display_name="Upscale Video Frames",
            category=CATEGORY,
            description="Upscale a clip that is already split into images. All frames stay in memory, "
                        "so use Upscale Video for anything long.",
            search_aliases=["video upscale", "vsr", "super resolution"],
            inputs=[UpscalerType.Input("upscaler"), io.Image.Input("images"), _size_input(), _seed_input()],
            outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, upscaler, images, size, seed) -> io.NodeOutput:
        with upscaler.session() as run:
            return io.NodeOutput(run(images, target_size(images.shape[2], images.shape[1], size), seed))


class UpscaleVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VSRUpscaleVideo",
            display_name="Upscale Video",
            category=CATEGORY,
            description="Upscale a video of any length, a segment at a time, and keep its sound. "
                        "Finished segments wait on disk.",
            search_aliases=["video upscale", "vsr", "super resolution", "enhance video", "4k"],
            inputs=[
                UpscalerType.Input("upscaler"),
                io.Video.Input("video"),
                _size_input(),
                _seed_input(),
                io.Int.Input(
                    "segment_frames", default=121, min=17, max=2001, step=4,
                    tooltip="Frames held in memory at a time. Lower it if you run out of system memory. "
                            "Neighbouring segments overlap and are cross-faded.",
                ),
                io.Float.Input(
                    "crf", default=14.0, min=0.0, max=40.0, step=1.0, advanced=True,
                    tooltip="H.264 quality of the result; lower is better and larger. "
                            "Save Video keeps this encoding when its codec is set to auto.",
                ),
            ],
            outputs=[io.Video.Output(display_name="video")],
        )

    @classmethod
    def execute(cls, upscaler, video: io.Video.Type, size, seed, segment_frames, crf) -> io.NodeOutput:
        target = target_size(*video.get_dimensions(), size)
        with upscaler.session() as run:
            return io.NodeOutput(
                upscale_video(video, segment_frames, upscaler.spec.context, crf, lambda images: run(images, target, seed))
            )


class InterpolateFrames(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VSRInterpolateFrames",
            display_name="Change Video Frame Rate",
            category=CATEGORY,
            description="Make motion smoother by adding frames, at any target frame rate, without blending across cuts.",
            search_aliases=["rife", "film", "frame interpolation", "60 fps", "smooth motion"],
            inputs=[
                io.Image.Input("images"),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001,
                               tooltip="Frame rate of the images. Connect the fps of Get Video Components."),
                io.Float.Input("target_fps", default=60.0, min=1.0, max=240.0, step=0.001),
                io.Combo.Input("model", options=list(post.INTERPOLATORS), default="RIFE 4.26"),
                CUT,
                DOWNLOAD,
            ],
            outputs=[io.Image.Output(display_name="images"), io.Float.Output(display_name="fps")],
        )

    @classmethod
    def execute(cls, images, fps, target_fps, model, cut_threshold, download_missing) -> io.NodeOutput:
        result = post.interpolate(images, fps, target_fps, model, cut_threshold, download_missing)
        # A single image cannot be interpolated, and then keeps its frame rate.
        return io.NodeOutput(result, target_fps if len(images) > 1 else fps)


class RestoreFaces(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VSRRestoreFaces",
            display_name="Restore Video Faces",
            category=CATEGORY,
            description="Sharpen faces with VividFace, which works on whole clips and so stays steady over time. "
                        "It invents detail: a restored face can differ from the real person. "
                        "Needs the packages in requirements-faces.txt.",
            search_aliases=["face restoration", "face fix", "vividface", "gfpgan", "codeformer"],
            is_experimental=True,
            inputs=[
                io.Image.Input("images"),
                io.Float.Input("strength", default=0.8, min=0.0, max=1.0, step=0.05),
                CUT,
                DOWNLOAD,
            ],
            outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, strength, cut_threshold, download_missing) -> io.NodeOutput:
        if not strength:
            return io.NodeOutput(images)
        return io.NodeOutput(post.restore_faces(images, strength, cut_threshold, download_missing))


class FinishFrames(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VSRFinishFrames",
            display_name="Finish Video Frames",
            category=CATEGORY,
            description="Last touches after upscaling: match colours to the source, sharpen without halos, add film grain.",
            search_aliases=["film grain", "sharpen", "color match", "post production"],
            inputs=[
                io.Image.Input("images"),
                io.Image.Input("source", optional=True,
                               tooltip="The frames before upscaling, for match_color. Any size, same number of frames."),
                io.Float.Input("match_color", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Does nothing unless source is connected."),
                io.Float.Input("sharpen", default=0.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("grain", default=0.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Fine grain hides banding and the smooth look upscalers can leave. Try 0.2."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, advanced=True,
                             control_after_generate=io.ControlAfterGenerate.fixed),
            ],
            outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, match_color, sharpen, grain, seed, source=None) -> io.NodeOutput:
        return io.NodeOutput(post.finish(images, source, match_color, sharpen, grain, seed))


class VideoUpscalingExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [LoadUpscaler, UpscaleFrames, UpscaleVideo, InterpolateFrames, RestoreFaces, FinishFrames]


async def comfy_entrypoint() -> VideoUpscalingExtension:
    return VideoUpscalingExtension()
