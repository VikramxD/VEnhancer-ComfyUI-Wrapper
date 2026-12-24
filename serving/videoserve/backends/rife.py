"""RIFE 4.25 frame interpolation to an arbitrary frame rate."""

from __future__ import annotations

from ..planner import source_position
from .base import Upscaler


class RIFE(Upscaler):
    def load(self) -> None:
        self.check_weights()
        import torch

        state = torch.load(self.weights / "flownet.pkl", map_location="cpu", weights_only=True)
        self._set_network({k.removeprefix("module."): v for k, v in state.items()})

    def _set_network(self, state: dict) -> None:
        import torch

        from ._rife_v4_25 import IFNet

        self._dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._net = IFNet()
        # The checkpoint also holds training-only layers; what must not happen is a missing one.
        missing = self._net.load_state_dict(state, strict=False).missing_keys
        if missing:
            raise RuntimeError(f"RIFE checkpoint lacks {len(missing)} tensors, for example {missing[0]}")
        self._net = self._net.eval().to(self.device, self._dtype)

    def process(self, frames, count, src, dst, options, emit):
        raise NotImplementedError("RIFE changes the frame rate; use interpolate")

    def interpolate(self, frames, *, first: int, start: int, stop: int, total: int, src_fps, dst_fps,
                    cuts, size: tuple[int, int], emit) -> None:
        """Emit output frames ``[start, stop)``. ``frames`` begins at source frame ``first``.

        ``cuts`` holds the first frame of each shot; nothing is blended across one.
        """
        import torch
        import torch.nn.functional as F

        width, height = size
        # Estimate motion at half size for 4K, as upstream recommends.
        flow_scale = 0.5 if width * height > 2560 * 1440 or self.low_memory else 1.0
        grid = int(128 / flow_scale)
        pad = (0, -width % grid, 0, -height % grid)
        pw, ph = width + pad[1], height + pad[3]
        warp = _warp_grid(pw, ph, self.device)
        cuts = set(cuts)
        source = iter(frames)
        loaded = first - 1
        previous = current = None

        def advance():
            frame = torch.from_numpy(next(source)).to(self.device, non_blocking=True)
            x = frame.permute(2, 0, 1)[None].to(self._dtype).div_(255)
            return {"image": x, "padded": F.pad(x, pad), "features": None}

        def features(item):
            if item["features"] is None:
                item["features"] = self._net.encode(item["padded"])
            return item["features"]

        for index in range(start, stop):
            base, fraction = source_position(index, total, src_fps, dst_fps)
            blend = 1e-3 < fraction < 1 - 1e-3 and base + 1 not in cuts
            if not blend and fraction >= 0.5 and base + 1 not in cuts:
                base, fraction = base + 1, 0.0
            while loaded < base + blend:
                previous, current = current, advance()
                loaded += 1
            if not blend:
                emit((current if loaded == base else previous)["image"].float())
                continue
            step = torch.full((1, 1, ph, pw), fraction, device=self.device, dtype=self._dtype)
            middle = self._net(
                previous["padded"], current["padded"], step, *warp, features(previous), features(current), flow_scale
            )
            emit(middle[..., :height, :width].float().clamp_(0, 1))


def source_range(start: int, stop: int, total: int, src_fps, dst_fps) -> tuple[int, int]:
    """Source frames needed for output frames ``[start, stop)``."""
    first = source_position(start, total, src_fps, dst_fps)[0]
    last = source_position(stop - 1, total, src_fps, dst_fps)[0]
    return first, min(total, last + 2)


def _warp_grid(width: int, height: int, device):
    import torch

    x = torch.linspace(-1, 1, width, device=device).view(1, 1, 1, width).expand(1, 1, height, width)
    y = torch.linspace(-1, 1, height, device=device).view(1, 1, height, 1).expand(1, 1, height, width)
    divide = torch.tensor([(width - 1) / 2, (height - 1) / 2], device=device)
    return divide, torch.cat([x, y], 1)
