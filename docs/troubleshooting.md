# Troubleshooting

## ComfyUI

| Message or symptom | What to do |
| --- | --- |
| `These nodes need ComfyUI 0.46 or newer` | Update ComfyUI and restart it |
| An old workflow shows missing nodes | The VEnhancer nodes were replaced. [What to use instead](comfyui.md#install) |
| `Model files are missing` | Turn on `download_missing` in the node, or put the files where the message says |
| `Could not download ...` | Download the file by hand from the link in the message, and put it where the message says |
| `Face restoration needs ...` | Install `requirements-faces.txt` in ComfyUI's Python environment |
| `model code for ... not found` | Kandinsky VSR 2.0 and ReCaVSR need [extra setup](comfyui.md#kandinsky-vsr-20-and-recavsr) |
| `source has ... frames but images has ...` | Use **Finish Video Frames** before you change the frame rate |
| Out of system memory | Use **Upscale Video**, not **Upscale Video Frames**, and lower `segment_frames` |
| Out of GPU memory | Ask for a smaller size, or choose [smaller weights](comfyui.md#smaller-gpus) |
| Fine texture flickers | Raise `deflicker` for the image upscaler, or choose a video model |

## API

A failed job explains itself in the `error` field of `GET /v1/jobs/{id}`. When the message is `internal error; the server log has the details`, read the log:

```bash
modal app logs videoserve
```

If you deployed under another name with `VIDEOSERVE_APP`, use that name.

### Setup

| Message or symptom | What to do |
| --- | --- |
| `missing or wrong API key` (401) | Send `Authorization: Bearer YOUR_KEY`, with a key that is in the `videoserve` secret |
| `set at least one API key of 24 characters or more` | Create the secret again with a longer key, then deploy again |
| `weights for ... are missing` | Run the [download step](../serving/README.md#3-download-weights-and-deploy) with that model in `--models` |
| `model code for ... not found` | On your own machine, set the `VIDEOSERVE_*_DIR` variable to the [upstream checkout](../serving/README.md#run-on-your-own-machine) |
| The first job takes long to start | A container is starting and loading the weights. `VIDEOSERVE_KEEP_WARM=1` avoids this, but you pay for the idle GPU |

### Source video

| Message | What to do |
| --- | --- |
| `the source is HDR` | Set `prepare.tonemap` to `true`. The output will be SDR |
| `the video is ... long; the limit is 1800s` | Cut the video into parts of 30 minutes or less |
| `... is not a public address` | The source must be reachable from the internet. Upload the file instead |
| `the source URL answered 403` | The link has expired or needs a login. Use a presigned URL |
| `uploads are limited to ... bytes` (413) | Use `source.url` |
| An upload breaks off | Modal ends requests that take over 150 seconds. Use `source.url` for large files |
| `the uploaded source has expired` | Upload it again. Files are deleted after 72 hours by default |

### Size and frame rate

| Message | What to do |
| --- | --- |
| `... upscales at most 4x` | Ask for a smaller `scale` or `height` |
| `... is above the ... megapixel limit` | Use the largest scale named in the message, or a model with a [higher limit](models.md#what-each-model-needs) |
| `output height ... is below the source height` | The API only upscales. Set `upscale` to `null` to keep the size |
| `interpolate.fps must be at least the source rate` | Choose a higher `fps`, or use `factor` |

### Results

| Problem | What to try |
| --- | --- |
| Fine texture flickers | Change from `realesrgan` to a model that looks at several frames |
| Detail is lost in fast motion | `flashvsr-plus` with `"motion": "high"` |
| Faces look like someone else | Lower `faces.strength`, or leave out `faces` |
| Edges look harsh | Lower `finish.sharpen`, or remove it |
| Combing lines on moving edges | The source is interlaced. Set `prepare.deinterlace` to `true` |
| The file does not play | Use `h264`, which plays in the most places |

### Out of memory

The API already tries a segment again in a low-memory mode. If it still fails, ask for a smaller output, use [smaller weights](models.md#smaller-gpus), or [choose a larger GPU](../serving/README.md#settings) for that model.

## Still stuck?

[Open an issue](https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper/issues) with the error, the job request without its URLs and keys, and the size, frame rate and length of the source.
