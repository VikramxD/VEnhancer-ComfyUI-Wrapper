"""Face restoration: tracking, geometry, and the VividFace steps against the original Wan code."""

import importlib
import os
import sys
import types
from contextlib import contextmanager
from fractions import Fraction

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from videoserve import engine as engine_module  # noqa: E402
from videoserve import faces, media  # noqa: E402
from videoserve.backends import vividface  # noqa: E402
from videoserve.cli import run_local  # noqa: E402
from videoserve.schemas import JobRequest  # noqa: E402

SIZE = (640, 360)


@pytest.fixture(autouse=True)
def on_cpu(monkeypatch):
    monkeypatch.setenv("VIDEOSERVE_DEVICE", "cpu")


# --- tracking -------------------------------------------------------------------


def test_a_moving_face_is_one_smooth_track_despite_gaps_and_jitter():
    rng = np.random.default_rng(0)
    truth = [(100 + 2 * i, 80 + i, 60, 80) for i in range(60)]
    seen = [[np.array(b) + rng.normal(0, 1.5, 4)] for b in truth]
    for lost in (10, 11, 12, 40):
        seen[lost] = []
    (track,) = faces.track_faces(seen, [], SIZE)
    assert (track.start, track.stop) == (0, 60)
    centres = np.array([(r.x + r.side / 2, r.y + r.side / 2) for r in track.regions])
    wanted = np.array([(x + w / 2, y + h / 2) for x, y, w, h in truth])
    assert np.abs(centres - wanted).max() < 3
    assert np.ptp([r.side for r in track.regions]) <= 6
    assert all(r.weight == 1 for r in track.regions)


def test_tracks_stop_at_cuts_and_two_people_stay_apart():
    left, right = (50, 100, 60, 60), (400, 100, 80, 80)
    tracks = faces.track_faces([[right, left]] * 20 + [[left]] * 20, [20], SIZE)
    assert sorted((t.start, t.stop) for t in tracks) == [(0, 20), (0, 20), (20, 40)]


def test_small_faces_and_single_frame_detections_are_ignored():
    assert faces.track_faces([[(10, 10, 20, 20)]] * 30, [], SIZE) == []
    blip = [[] for _ in range(30)]
    blip[10] = [(100, 100, 80, 80)]
    assert faces.track_faces(blip, [], SIZE) == []
    # In a very short shot the face is there from start to end.
    assert len(faces.track_faces([[(100, 100, 80, 80)]] * 3, [], SIZE)) == 1


def test_a_face_that_appears_mid_shot_fades_in():
    (track,) = faces.track_faces([[]] * 10 + [[(100, 100, 80, 80)]] * 20, [], SIZE)
    weights = [r.weight for r in track.regions]
    assert weights[0] < 0.2 and weights[8] == 1 and weights[-1] == 1  # still there when the video ends


@pytest.mark.parametrize("length", [1, 5, 81, 82, 89, 160, 246, 500])
def test_windows_cover_everything_with_overlap(length):
    spans = faces.windows(length, 81, 8)
    assert spans[0][0] == 0 and spans[-1][1] == length
    for (_, stop), (start, _) in zip(spans, spans[1:], strict=False):
        assert stop - start >= 8


# --- crop and paste --------------------------------------------------------------


@pytest.mark.parametrize("region", [
    faces.Region(100, 50, 200, 1.0), faces.Region(-40, -30, 150, 1.0), faces.Region(500, 250, 300, 1.0),
    faces.Region(20, 0, 900, 1.0),
])
def test_an_unchanged_face_leaves_the_frame_unchanged(region):
    image = torch.rand(3, 360, 640)
    out = image.clone()
    before = faces.crop(image, region, 128)
    assert before.shape == (3, 128, 128)
    faces.paste(out, image, region, before, before, 1.0)
    assert torch.allclose(out, image, atol=1e-6)


def test_a_change_lands_in_the_right_place_and_colour_shifts_do_not():
    image = torch.full((3, 360, 640), 0.5)
    region = faces.Region(200, 100, 256, 1.0)
    before = faces.crop(image, region, 512)
    shifted = before + 0.1  # a global tint, as diffusion models tend to add
    out = image.clone()
    faces.paste(out, image, region, before, shifted, 1.0)
    assert (out - image).abs().max() < 1e-3
    after = before.clone()
    after[:, 250:262, 250:262] += 0.4  # detail at the crop's centre
    faces.paste(out, image, region, before, after, 1.0)
    y, x = divmod(int((out - image)[0].abs().argmax()), 640)
    assert abs(x - 328) <= 2 and abs(y - 228) <= 2


# --- the adapter ------------------------------------------------------------------


def adapter(run_clip, boxes):
    model = vividface.VividFace("vividface", "unused")
    model._run_clip = run_clip
    model._detect = lambda read, size: boxes
    return model


def test_long_tracks_are_cross_faded_in_order():
    lengths = []

    def run(clip):
        lengths.append(len(clip))
        return clip.float() / 255

    model = adapter(run, [])
    store = np.broadcast_to(np.arange(200, dtype=np.uint8)[:, None, None, None], (200, 3, 512, 512)).copy()
    model._restore_track(store)
    assert max(lengths) == 81 and len(lengths) == 3
    assert np.array_equal(store[:, 0, 0, 0], np.arange(200))


def test_frame_counts_are_padded_for_the_video_encoder():
    seen = []

    class Vae:
        config = types.SimpleNamespace(latents_mean=[0.5] * 16, latents_std=[2.0] * 16)

        def encode(self, video):
            seen.append(video.shape[2])
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mode=lambda: video.mean(1, True).repeat(1, 16, 1, 1, 1)))

        def decode(self, latents, return_dict):
            return (latents[:, :3],)

    model = vividface.VividFace("vividface", "unused")
    model._vae, model._context = Vae(), torch.zeros(1, 512, 8)
    model._dit = lambda latents, step, context, return_dict: (torch.zeros_like(latents),)
    for count in (1, 2, 5, 80, 81):
        clip = torch.arange(count, dtype=torch.uint8).view(-1, 1, 1, 1).expand(count, 3, 16, 16)
        out = model._run_clip(clip)
        assert torch.allclose(out[:, 0, 0, 0] * 255, torch.arange(count).float(), atol=0.01)
    assert seen == [1, 5, 5, 81, 81]


def test_faces_stage_in_a_whole_job(clip, tmp_path, monkeypatch):
    """Two segments with a fake model that paints detail; only the face area may change."""
    def run(crops):
        out = crops.float() / 255
        out[:, :, 236:276, 236:276] = 1 - out[:, :, 236:276, 236:276]
        return out

    model = adapter(run, None)
    model.load = lambda: None

    def detect(read, size):
        with read((96, 54)) as frames:
            assert next(iter(frames)).shape == (54, 96, 3)
        with read(None) as frames:
            return [[(120, 60, 60, 60)] for _ in frames]

    model._detect = detect
    monkeypatch.setattr(engine_module, "create", lambda *_: model)
    monkeypatch.setattr("videoserve.pipeline.MAX_SEGMENT_FRAMES", 60)
    request = JobRequest.model_validate({
        "source": {"url": "https://example.com/a"}, "upscale": {"model": "lanczos", "scale": 2},
        "faces": {"strength": 1.0}, "output": {"quality": "high"},
    })
    result = run_local(request, clip, tmp_path, tmp_path)
    assert (result["width"], result["height"], result["frames"]) == (384, 216, 150)
    shared = tmp_path / "shared"
    assert len(list((shared / "faces").glob("*.body.mp4"))) >= 2

    def middle(path):
        with media.FrameReader(path, Fraction(30000, 1001), 100, 1, 384, 216) as reader:
            return next(iter(reader)).astype(int)

    difference = np.abs(middle(shared / "upscaling.mp4") - middle(shared / result["file"])).mean(-1)
    assert difference[86:94, 146:154].mean() > 40  # the face centre
    assert difference[:, 260:].mean() < 3


@pytest.mark.skipif("VIDEOSERVE_YUNET" not in os.environ, reason="needs the YuNet model file")
def test_detector_finds_a_real_face(tmp_path):
    image = pytest.importorskip("skimage.data").astronaut()
    (tmp_path / "vividface").mkdir()
    os.symlink(os.environ["VIDEOSERVE_YUNET"], tmp_path / "vividface" / "face_detection_yunet_2023mar.onnx")
    model = vividface.VividFace("vividface", tmp_path)

    @contextmanager
    def read(size):
        yield iter([image, np.zeros_like(image)])

    found = model._detect(read, (512, 512))
    assert len(found[0]) == 1 and found[1] == []
    x, y, w, h = found[0][0]
    assert abs(x + w / 2 - 224) < 25 and abs(y + h / 2 - 115) < 35


# --- the same numbers as the original Wan code --------------------------------------

original = pytest.mark.skipif(
    "VIDEOSERVE_DIFFSYNTH_DIR" not in os.environ, reason="needs the unpacked diffsynth 1.1.7 wheel"
)


def wan(module):
    """One DiffSynth module, without its package's many unrelated imports."""
    root = os.environ["VIDEOSERVE_DIFFSYNTH_DIR"]
    for name, path in (("diffsynth", root), ("diffsynth.models", f"{root}/models")):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__path__ = [path]
    return importlib.import_module(f"diffsynth.models.{module}")


@original
def test_transformer_matches_the_original():
    pytest.importorskip("diffusers")
    torch.manual_seed(0)
    reference = wan("wan_video_dit").WanModel(
        dim=256, in_dim=16, ffn_dim=512, out_dim=16, text_dim=32, freq_dim=256, eps=1e-6, patch_size=(1, 2, 2),
        num_heads=2, num_layers=2, has_image_input=False,
    ).eval()
    config = {**vividface.WAN_1_3B, "num_attention_heads": 2, "ffn_dim": 512, "text_dim": 32, "num_layers": 2}
    model = vividface.build_transformer(reference.state_dict(), config).eval()
    latents, context = torch.randn(1, 16, 3, 16, 16), torch.randn(1, 512, 32)
    step = torch.tensor([400.0])
    with torch.inference_mode():
        expected = reference(latents, step, context)
        got = model(latents, step, context, return_dict=False)[0]
    assert expected.std() > 1e-3
    assert torch.allclose(expected, got, atol=1e-4 * expected.abs().max().item() + 1e-5)


@original
def test_full_size_transformer_has_exactly_the_published_layout():
    pytest.importorskip("diffusers")
    with torch.device("meta"):
        reference = wan("wan_video_dit").WanModel(
            dim=1536, in_dim=16, ffn_dim=8960, out_dim=16, text_dim=4096, freq_dim=256, eps=1e-6,
            patch_size=(1, 2, 2), num_heads=12, num_layers=30, has_image_input=False,
        )
    state = reference.state_dict()
    vividface.build_transformer(state, vividface.WAN_1_3B)  # strict: any missing or extra key raises
    in_bfloat16 = 2 * sum(v.numel() for v in state.values())
    assert 0 < 2838254976 - in_bfloat16 < 1_000_000  # the published file is this plus zip headers


@original
def test_video_autoencoder_matches_the_original():
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKLWan
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    torch.manual_seed(0)
    reference = wan("wan_video_vae").WanVideoVAE().eval()
    model = AutoencoderKLWan().eval()
    state = {k.removeprefix("model."): v for k, v in reference.state_dict().items()}
    model.load_state_dict(convert_wan_vae_to_diffusers(state))
    adapter_ = vividface.VividFace("vividface", "unused")
    captured = {}

    def keep(latents, step, context, return_dict):
        captured["latents"] = latents
        return (torch.zeros_like(latents),)

    adapter_._vae, adapter_._dit, adapter_._context = model, keep, torch.zeros(1, 512, 8)
    clip = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
    with torch.inference_mode():
        got = adapter_._run_clip(clip)
        video = (clip.float() / 127.5 - 1).permute(1, 0, 2, 3)[None]
        latents = reference.encode(video, "cpu")
        expected = reference.decode(latents, "cpu")[0].permute(1, 0, 2, 3) / 2 + 0.5
    assert torch.allclose(captured["latents"], latents, atol=1e-3)
    assert torch.allclose(got, expected.clamp(0, 1), atol=1e-3)


@original
def test_empty_prompt_matches_the_original_text_encoder():
    torch.manual_seed(0)
    encoder = wan("wan_video_text_encoder").WanTextEncoder(
        vocab=50, dim=64, dim_attn=64, dim_ffn=128, num_heads=4, num_layers=3
    ).eval()
    ids, mask = torch.zeros(1, 512, dtype=torch.long), torch.zeros(1, 512, dtype=torch.long)
    ids[0, 0], mask[0, 0] = 1, 1  # the tokenizer turns "" into one end-of-text token and padding
    with torch.inference_mode():
        expected = encoder(ids, mask)[0, 0]
        got = vividface.empty_prompt(encoder.state_dict())
    assert torch.allclose(expected, got, atol=1e-4)
