"""Finishing on the CPU in one pass over each frame, instead of one pass per operation.

Images are rows of interleaved RGB float32. Every function works on a range of rows and
allocates nothing, so Python can spread a frame over threads and the compiled library
needs no Mojo runtime. `vsr/kernels/__init__.py` holds the matching declarations.
"""

from std.math import ceildiv, floor, sqrt
from std.sys import simd_width_of

comptime Floats = Pointer[Float32, MutUntrackedOrigin]
comptime WIDTH = simd_width_of[DType.float32]()


@always_inline
def load[n: Int](row: Floats, at: Int) -> SIMD[DType.float32, n]:
    return row.unsafe_offset(at).unsafe_load[n]()


@always_inline
def store[n: Int](row: Floats, at: Int, value: SIMD[DType.float32, n]):
    row.unsafe_offset(at).unsafe_store(value)


@always_inline
def cubic(t: Float32) -> SIMD[DType.float32, 4]:
    """The weights of PyTorch's bicubic interpolation, for the pixels at -1, 0, 1 and 2."""
    comptime a: Float32 = -0.75
    var near = SIMD[DType.float32, 2](t, 1 - t)
    var far = near + 1
    var inner = ((a + 2) * near - (a + 3)) * near * near + 1
    var outer = ((a * far - 5 * a) * far + 8 * a) * far - 4 * a
    return SIMD[DType.float32, 4](outer[0], inner[0], inner[1], outer[1])


@export("vsr_area_mean")
def area_mean(
    image: Floats, height: Int, width: Int, grid: Floats, grid_height: Int, grid_width: Int, first: Int, last: Int
) abi(.c):
    """Average the image over each cell of rows `first` to `last` of a coarse grid."""
    for gy in range(first, last):
        var top = gy * height // grid_height
        var bottom = ceildiv((gy + 1) * height, grid_height)
        for gx in range(grid_width):
            var left = gx * width // grid_width
            var right = ceildiv((gx + 1) * width, grid_width)
            var red: Float32 = 0
            var green: Float32 = 0
            var blue: Float32 = 0
            for y in range(top, bottom):
                # Summing row by row keeps float32 exact enough for large cells.
                var row = image.unsafe_offset(y * width * 3)
                var r: Float32 = 0
                var g: Float32 = 0
                var b: Float32 = 0
                for x in range(left, right):
                    r += row[unsafe_offset=3 * x]
                    g += row[unsafe_offset=3 * x + 1]
                    b += row[unsafe_offset=3 * x + 2]
                red += r
                green += g
                blue += b
            var count = Float32((bottom - top) * (right - left))
            var cell = grid.unsafe_offset((gy * grid_width + gx) * 3)
            cell[unsafe_offset=0] = red / count
            cell[unsafe_offset=1] = green / count
            cell[unsafe_offset=2] = blue / count


@always_inline
def matched_row(image: Floats, drift: Floats, drift_rows: Int, height: Int, width: Int, y: Int, line: Floats):
    """Row `y` plus its colour drift, with the pixels at both ends repeated once."""
    var n = width * 3
    var source = image.unsafe_offset(y * n)
    var target = line.unsafe_offset(3)

    if drift_rows:
        var position = (Float32(y) + 0.5) * (Float32(drift_rows) / Float32(height)) - 0.5
        var base = floor(position)
        var weights = cubic(position - base)
        var r0 = drift.unsafe_offset(min(max(Int(base) - 1, 0), drift_rows - 1) * n)
        var r1 = drift.unsafe_offset(min(max(Int(base), 0), drift_rows - 1) * n)
        var r2 = drift.unsafe_offset(min(max(Int(base) + 1, 0), drift_rows - 1) * n)
        var r3 = drift.unsafe_offset(min(max(Int(base) + 2, 0), drift_rows - 1) * n)

        @always_inline
        def add[w: Int](i: Int) {imm}:
            var change = load[w](r0, i) * weights[0] + load[w](r1, i) * weights[1]
            change += load[w](r2, i) * weights[2] + load[w](r3, i) * weights[3]
            store(target, i, load[w](source, i) + change)

        var i = 0
        while i + WIDTH <= n:
            add[WIDTH](i)
            i += WIDTH
        while i < n:
            add[1](i)
            i += 1
    else:
        var i = 0
        while i + WIDTH <= n:
            store(target, i, load[WIDTH](source, i))
            i += WIDTH
        while i < n:
            target[unsafe_offset=i] = source[unsafe_offset=i]
            i += 1

    for c in range(3):
        line[unsafe_offset=c] = line[unsafe_offset=3 + c]
        line[unsafe_offset=n + 3 + c] = line[unsafe_offset=n + c]


@export("vsr_finish_rows")
def finish_rows(
    image: Floats,
    result: Floats,
    drift: Floats,
    noise: Floats,
    scratch: Floats,
    height: Int,
    width: Int,
    drift_rows: Int,
    sharpen: Float32,
    grain: Float32,
    first: Int,
    last: Int,
) abi(.c):
    """Finish rows `first` to `last` of one frame.

    `drift` is the colour change, already `width` wide but only `drift_rows` high; 0 means none.
    `noise` has one value per pixel and is only read when `grain` is not 0. `scratch` has room
    for six rows of `width + 2` pixels.
    """
    var n = width * 3
    var padded = n + 6
    var above = scratch
    var here = scratch.unsafe_offset(padded)
    var below = scratch.unsafe_offset(2 * padded)
    var low = scratch.unsafe_offset(3 * padded)
    var high = scratch.unsafe_offset(4 * padded)
    var total = scratch.unsafe_offset(5 * padded)

    if sharpen != 0:
        matched_row(image, drift, drift_rows, height, width, max(first - 1, 0), above)
        matched_row(image, drift, drift_rows, height, width, first, here)

    for y in range(first, last):
        var target = result.unsafe_offset(y * n)

        if sharpen != 0:
            matched_row(image, drift, drift_rows, height, width, min(y + 1, height - 1), below)

            @always_inline
            def columns[w: Int](i: Int) {imm}:
                var a = load[w](above, i)
                var b = load[w](here, i)
                var c = load[w](below, i)
                store(low, i, min(min(a, b), c))
                store(high, i, max(max(a, b), c))
                store(total, i, a + b + c)

            @always_inline
            def sharp[w: Int](i: Int) {imm}:
                var x = load[w](here, i + 3)
                var mean = (load[w](total, i) + load[w](total, i + 3) + load[w](total, i + 6)) / 9
                var floor_ = min(min(load[w](low, i), load[w](low, i + 3)), load[w](low, i + 6))
                var ceiling = max(max(load[w](high, i), load[w](high, i + 3)), load[w](high, i + 6))
                store(target, i, min(max(x + (x - mean) * sharpen, floor_), ceiling))

            var i = 0
            while i + WIDTH <= padded:
                columns[WIDTH](i)
                i += WIDTH
            while i < padded:
                columns[1](i)
                i += 1
            i = 0
            while i + WIDTH <= n:
                sharp[WIDTH](i)
                i += WIDTH
            while i < n:
                sharp[1](i)
                i += 1
            var free = above
            above = here
            here = below
            below = free
        else:
            matched_row(image, drift, drift_rows, height, width, y, here)
            for i in range(n):
                target[unsafe_offset=i] = here[unsafe_offset=i + 3]

        if grain != 0:
            var line = noise.unsafe_offset(y * width)
            for x in range(width):
                var pixel = target.unsafe_offset(3 * x)
                var luma = (pixel[unsafe_offset=0] + pixel[unsafe_offset=1] + pixel[unsafe_offset=2]) / 3
                luma = min(max(luma, 0), 1)
                var change = line[unsafe_offset=x] * sqrt(luma * (1 - luma)) * grain
                for c in range(3):
                    pixel[unsafe_offset=c] += change

        var i = 0
        while i + WIDTH <= n:
            store(target, i, load[WIDTH](target, i).clamp(0, 1))
            i += WIDTH
        while i < n:
            target[unsafe_offset=i] = target[unsafe_offset=i].clamp(0, 1)
            i += 1
