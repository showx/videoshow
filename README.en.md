<div align="center">
  <img src="docs/images/logo.svg" alt="VideoShow" width="360">

  <p><strong>Video-based detection of defects on product appearance</strong></p>

  <p>Upload a product video. VideoShow detects scratches, damage, and missing parts, returns a pass/fail verdict for the whole video (OK / NG), and keeps evidence that can be reviewed for every defect.</p>

  [![CI](https://github.com/showx/videoshow/actions/workflows/ci.yml/badge.svg)](https://github.com/showx/videoshow/actions/workflows/ci.yml)
  [![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/downloads/)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
  [![GitHub stars](https://img.shields.io/github/stars/showx/videoshow?style=flat)](https://github.com/showx/videoshow/stargazers)
  [![Last commit](https://img.shields.io/github/last-commit/showx/videoshow)](https://github.com/showx/videoshow/commits/master)

  <p>
    <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <a href="CHANGELOG.md">Changelog</a> · <a href="#try-it-now">Try it now</a> · <a href="#training-a-model">Training</a> · <a href="#api">HTTP API</a> · <a href="#docker-deployment">Docker</a>
  </p>
</div>

<p align="center"><img src="docs/images/demo.gif" alt="Animated demo of VideoShow detecting and tracking defects" width="640"></p>

<p align="center"><sub>The animation uses the sample video and sample model from this repository. Both are synthetic data made for this demo. They only show how detection and tracking work.</sub></p>

> **Project status**: This project is at an early stage. The pipeline for data preparation, training, video analysis, and web-based upload works end to end, but the repository does not include a model trained on real data. You need to prepare your own data and train a model as described in [Training a model](#training-a-model). The sample model in the repository is only for trying out the workflow. See [Try it now](#try-it-now).

| Learn | Use | Contribute |
|---|---|---|
| [How it works](#how-it-works) · [Screenshots](#screenshots) | [Installation](#installation) · [Training a model](#training-a-model) · [Web app](#web-app) · [HTTP API](#api) | [Development and contributing](#development-and-contributing) · [FAQ](#faq) |

## Contents

| Learn and get started | Details and reference |
|---|---|
| [Features](#features) | [Web app](#web-app) |
| [How it works](#how-it-works) | [API](#api) |
| [Screenshots](#screenshots) | [Command line](#command-line) |
| [Requirements](#requirements) | [Configuration](#configuration) |
| [Installation](#installation) | [Docker deployment](#docker-deployment) |
| [Quick start](#quick-start) · [Try it now](#try-it-now) | [Limitations](#limitations) |
| [Training a model](#training-a-model) | [FAQ](#faq) |
| [Analyzing videos](#analyzing-videos) | [Development and contributing](#development-and-contributing) |
| [Project layout](#project-layout) | [License](#license) |
| [Acknowledgements](#acknowledgements) | [Changelog](CHANGELOG.md) |

## Features

- **Video-level detection**: defects are detected and tracked frame by frame, and multi-frame confirmation filters out isolated false detections. The output is a pass/fail verdict for the whole video.
- **Reviewable results**: besides the verdict, you get a video with bounding boxes and, for each defect, its class, confidence, time range, and an evidence crop.
- **Several ways to use it**: through the web app, the HTTP API, or the command line.
- **A complete data toolchain**: scripts for extracting frames from videos, validating annotations, and splitting the dataset by video.
- **Evaluation focused on misses**: recall, precision, miss rate, and false alarm rate for each class.

## How it works

```mermaid
flowchart LR
    V[Product video] --> D[Frame detection<br>YOLO]
    D --> T[Tracking<br>ByteTrack]
    T --> M[Multi-frame confirmation<br>at least 3 frames]
    M --> Q{Confirmed defect found}
    Q -- Yes --> N[Fail NG]
    Q -- No --> O[Pass OK]
```

- **Detection**: a YOLO model detects defects frame by frame.
- **Tracking**: ByteTrack links detections of the same defect across frames into one track.
- **Multi-frame confirmation**: a defect is counted only if it is detected in at least 3 frames, which filters out isolated false detections. The number of frames can be changed with `min_hits`.
- **Verdict**: the video is judged as failing (NG) if at least one defect is confirmed, and passing (OK) otherwise.

The defect classes are defined in [configs/data.yaml](configs/data.yaml):

| Class | Meaning |
|---|---|
| `scratch` | Scratch |
| `damage` | Damage |
| `missing_part` | Missing part |

## Screenshots

The screenshots use the sample video and sample model from this repository. Both are synthetic data made for this demo. They only show the interface.

**Upload a video**: drop in or select a video and click "开始分析" (Start analysis).

![Uploading a video](docs/images/screenshot-upload.png)

**Pass OK**: no defect is confirmed.

![The result of an analysis without defects](docs/images/screenshot-ok.png)

**Fail NG**: at least one defect is confirmed. Click an item in the defect list to jump to the corresponding frame in the video.

![The result of an analysis with defects](docs/images/screenshot-result.png)

**API documentation**: open `/docs` after starting the service to call the API from the page.

![The Swagger UI](docs/images/screenshot-api.png)

## Requirements

| Dependency | Description |
|---|---|
| Python | 3.11 or newer |
| NVIDIA GPU | Needed for training. Inference also works on the CPU |
| [ffmpeg](https://ffmpeg.org/download.html) | Must be on your PATH. It produces annotated videos that browsers can play |

## Installation

```bash
git clone https://github.com/showx/videoshow.git
cd videoshow

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

# Install the CUDA build of PyTorch first. On Windows, pip installs the CPU-only
# build by default, which cannot use the GPU.
# This uses cu128. For other builds see https://pytorch.org/get-started/locally/
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision

pip install -e ".[dev]"
```

Check that the GPU is available:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Quick start

### Try it now

The repository ships with a sample model, `examples/sample.pt`, and two sample videos. You can run the full pipeline without preparing data or training:

```bash
videoshow-predict --model examples/sample.pt --source examples/demo-ng.mp4 --out outputs/demo
```

Once the command finishes, `outputs/demo/` contains:

- `demo-ng.mp4`: the video with bounding boxes.
- `demo-ng.json`: the verdict and, for each defect, its class, confidence, time range, and other fields. These are the same fields as `verdict` and `defects` in the API result.

Set `--source` to `examples/demo-ok.mp4` to see the result for a video without defects, which is a pass (OK).

To try it in the web app, copy the sample model to the default path, start the service, and upload a sample video:

```bash
cp examples/sample.pt models/best.pt
uvicorn videoshow.app:app
```

> The sample model was trained on synthetic demo data. It only detects the defects in the sample videos and must not be used for real inspection.

### Using your own model

Real inspection needs a model trained on your own data. See [Training a model](#training-a-model). By default the trained weights go to `models/best.pt`.

```bash
uvicorn videoshow.app:app
```

Open http://127.0.0.1:8000 , drop in or select a video, and click "开始分析" (Start analysis). The page shows the progress. Once the analysis finishes, it shows the verdict, the video with bounding boxes, and the details of each defect. See [Web app](#web-app) for more information.

To analyze local images or videos without the web app, use the command line:

```bash
videoshow-predict --model models/best.pt --source <image, video, or directory> --out outputs/predict
```

The three ways to use VideoShow:

| Way | Input | Output | Typical use |
|---|---|---|---|
| [Web app](#web-app) | One video | Verdict, video with bounding boxes, defect details with evidence crops, and a list of recent results | Checking videos one by one in a browser and reviewing the results |
| [HTTP API](#api) | A video uploaded through `POST /api/analyze` | Verdict and defect list as JSON. The annotated video and evidence crops are available through URLs | Integrating with a production line or a quality inspection platform |
| [Command line](#command-line) | Images, videos, or a directory | Annotated images or videos. Videos also produce a JSON result file | Offline batch processing, or producing draft labels for new images |

## Training a model

These are the steps of the training workflow. Each step has its own section below.

```mermaid
flowchart LR
    A[Record videos] --> B[Extract frames<br>extract_frames.py]
    B --> C[Annotate<br>annotation tool]
    C --> D[Check labels<br>check_labels.py]
    D --> E[Split dataset<br>split_dataset.py]
    E --> F[Train<br>videoshow-train]
    F --> G[Evaluate<br>videoshow-evaluate]
    G -. Add data and train again .-> A
    F -. Draft labels from the initial model .-> C
```

The dotted arrows are optional loops: when the evaluation shows misses, record more data and train again. Once you have an initial model, you can use it to produce draft labels for new images. See [Annotate](#annotate).

Run all commands from the project root. By default the data goes into the `data/` directory. Nothing in that directory is committed to Git.

### Record videos

Record under lighting, angles, and backgrounds that match real use. Do not use underscores in video file names, for example `cam0001.mp4`, because the file name is used to group the data.

### Extract frames

```bash
python scripts/extract_frames.py --source <video directory> --out data/frames --fps 2
```

| Option | Default | Description |
|---|---|---|
| `--source` | required | A video file or a directory of videos |
| `--out` | `data/frames` | Output directory |
| `--fps` | `2` | Frames to extract per second |
| `--max-frames` | no limit | Maximum number of frames to extract per video |
| `--min-sharpness` | `100` | Sharpness threshold. Frames below it are discarded as blurry. Set it to `0` to disable the filter |

The output images are named `<video name>_<frame number>.jpg`.

### Annotate

Annotate the images with a tool that supports the YOLO format, such as [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling). The class order must match [configs/data.yaml](configs/data.yaml). Then place the files like this:

```text
data/pool/
├── images/
│   └── <video name>_<frame number>.jpg
└── labels/
    └── <video name>_<frame number>.txt
```

Images without defects also go into `images/`, each with an empty txt file. The check and split scripts stop with an error if a label file is missing.

The first dataset has to be annotated by hand. Once an initial model is trained, you can use it to produce draft labels for new images and correct them in the annotation tool:

```bash
videoshow-predict --model models/best.pt --source data/frames --out data/autolabel --labels
```

Each output txt file has the same name as its image. Every line has the format `class center_x center_y width height confidence`. The last column can be ignored when importing into the annotation tool.

### Check labels

Once the labels are done, check the data before splitting and training. This catches wrong class ids, out-of-range coordinates, and missing label files early:

```bash
python scripts/check_labels.py
```

The script reports the number of images, boxes per class, the share of images without defects, and image sizes. It also reports two kinds of problems:

- **Errors** (exit code 1): missing or extra label files, images or labels that cannot be read, lines with too few fields, class ids that are not in the configuration, and coordinates outside 0~1.
- **Warnings** (do not change the exit code): boxes that extend past the image edge, boxes that are too small, classes with no samples or that appear in fewer than 3 videos, and large differences in image size.

| Option | Default | Description |
|---|---|---|
| `--pool` | `data/pool` | Directory of the annotated data |
| `--config` | `configs/data.yaml` | Class configuration |

### Split the dataset

```bash
python scripts/split_dataset.py
```

The data is grouped by video and split into training, validation, and test sets with a 7:2:1 ratio. The output goes to `data/dataset/`. All frames from one video end up in the same set, so near-identical frames never appear in both the training and validation sets and inflate the evaluation results. At least 3 videos are required.

The script prints the class distribution of each set. It warns you if the validation or test set has no samples of a class. In that case, record more videos of that class.

| Option | Default | Description |
|---|---|---|
| `--pool` | `data/pool` | Directory of the annotated data |
| `--out` | `data/dataset` | Output directory of the dataset |
| `--config` | `configs/data.yaml` | Class configuration |
| `--seed` | `0` | Random seed used for the split |

### Training

```bash
videoshow-train --name defect
```

| Option | Default | Description |
|---|---|---|
| `--data` | `configs/data.yaml` | Dataset configuration |
| `--model` | `yolo11n.pt` | Pretrained weights |
| `--epochs` | `100` | Number of training epochs |
| `--imgsz` | `640` | Input image size |
| `--batch` | `16` | Batch size. Lower it if you run out of GPU memory |
| `--device` | `0` when a GPU is present | Training device |
| `--name` | `defect` | Name of this training run |

Results are saved in `models/runs/<name>/`. Copy the best weights to the location used by the rest of the project:

```bash
cp models/runs/defect/weights/best.pt models/best.pt
```

### Evaluation

```bash
videoshow-evaluate --model models/best.pt --split test
```

| Option | Default | Description |
|---|---|---|
| `--model` | required | Trained weights file |
| `--data` | `configs/data.yaml` | Dataset configuration |
| `--split` | `test` | Dataset to evaluate on, `val` or `test` |

This reports recall, precision, miss rate, and false alarm rate for each class on the chosen dataset, plus the overall mAP. The metrics are taken at the confidence threshold that maximizes F1. The miss rate is 1 minus recall, and the false alarm rate is 1 minus precision.

The miss rate is the number to watch. If it is high for a class, add more training data for that class. Plots such as the confusion matrix and the precision-recall curves are saved in `models/runs/evaluate-<split>/`.

## Analyzing videos

### Web app

```bash
uvicorn videoshow.app:app
```

Open http://127.0.0.1:8000 , drop in or select a video, and click "开始分析" (Start analysis). MP4, MOV, AVI, MKV, WebM, and M4V are supported.

Once the analysis finishes, the page shows:

- **The verdict**, together with the video duration, the number of analyzed frames, and the number of defects.
- **The video with bounding boxes**.
- **The defect list**: for each defect, its class, confidence, time range, and an evidence crop. Clicking a defect seeks the video to that moment.

The "检测参数" (Detection parameters) panel lets you adjust the confidence threshold and the number of confirming frames. Previous analyses are listed at the bottom of the page and can be opened again.

Videos are analyzed in the background and the page shows the progress. One video is analyzed at a time. The others wait in a queue.

### API

The interactive API documentation (Swagger UI) is available at http://127.0.0.1:8000/docs .

| Method | Path | Description | Successful response |
|---|---|---|---|
| `GET` | `/api/health` | The service version, whether the model is ready, and the default parameters | `200` |
| `POST` | `/api/analyze` | Upload a video and submit an analysis job. Form fields: `file` (required), `conf`, `min_hits` (optional) | `202` with a `result_id` |
| `GET` | `/api/results` | Previous analyses | `200` |
| `GET` | `/api/results/{result_id}` | Job status. Once the analysis finishes, the complete result | `200` |
| `GET` | `/results/{result_id}/{file}` | The annotated video `annotated.mp4` or an evidence crop `defect_<number>.jpg` | The file |

Analysis is asynchronous. The request returns a `result_id` immediately. Poll `GET /api/results/{result_id}` afterwards. `status` is `pending`, `running`, `done`, or `error`.

```bash
# Submit a video
curl -X POST http://127.0.0.1:8000/api/analyze \
     -F "file=@cam0001.mp4" -F "conf=0.25" -F "min_hits=3"
# {"result_id": "3f9c2a7b1d4e", "status": "pending"}

# Get the status and the result
curl http://127.0.0.1:8000/api/results/3f9c2a7b1d4e
```

<details>
<summary>Example result and field descriptions</summary>

The result returned once the analysis is done:

```json
{
  "result_id": "3f9c2a7b1d4e",
  "filename": "cam0001.mp4",
  "created_at": "2026-12-08T14:30:00",
  "model": "best.pt",
  "conf": 0.25,
  "min_hits": 3,
  "video_url": "/results/3f9c2a7b1d4e/annotated.mp4",
  "verdict": "NG",
  "frame_count": 300,
  "analyzed_frames": 300,
  "fps": 30.0,
  "defects": [
    {
      "track_id": 1,
      "cls_id": 0,
      "cls_name": "scratch",
      "hits": 12,
      "first_frame": 45,
      "last_frame": 71,
      "best_frame": 60,
      "confidence": 0.81,
      "box": [412.5, 180.2, 505.3, 236.7],
      "evidence": "defect_1.jpg"
    }
  ],
  "class_counts": { "scratch": 1 },
  "status": "done"
}
```

| Field | Description |
|---|---|
| `verdict` | The pass/fail verdict, `OK` or `NG` |
| `defects` | The list of confirmed defects |
| `defects[].cls_name` | The class of the defect |
| `defects[].confidence` | The average confidence of the defect over all frames in which it was detected |
| `defects[].hits` | The number of frames in which the defect was detected |
| `defects[].first_frame` / `last_frame` | The frame index of the first and the last frame in which the defect appears |
| `defects[].box` | The position in the frame with the highest confidence, as `[x1, y1, x2, y2]` in pixels |
| `defects[].evidence` | The file name of the evidence crop. It is available at `/results/{result_id}/{evidence}` |
| `class_counts` | The number of confirmed defects per class |

</details>

Possible error responses:

| Status code | Reason |
|---|---|
| `400` | The video format is not supported, or `conf` or `min_hits` is out of range |
| `404` | The result does not exist, or the requested file does not exist |
| `429` | Too many videos are waiting in the queue |
| `413` | The video exceeds the size limit set by `max_upload_mb` |
| `503` | No detection model is configured |

### Command line

```bash
videoshow-predict --model models/best.pt --source <image, video, or directory> --out outputs/predict
```

| Option | Default | Description |
|---|---|---|
| `--model` | required | Trained weights file |
| `--source` | required | An image, a video, or a directory of them |
| `--out` | `outputs/predict` | Output directory |
| `--conf` | `0.25` | Confidence threshold. Detections below it are ignored |
| `--min-hits` | `3` | Minimum number of frames a defect must be detected in to be confirmed |
| `--labels` | off | Write label files in the YOLO format for images |

For images, it writes annotated images. For videos, it writes an annotated video and a JSON file with the same name. The JSON file contains the same `verdict`, `fps`, `defects`, and other fields as the API result.

### Configuration

The default parameters of the web app are in [configs/app.yaml](configs/app.yaml). Paths are relative to the project root.

| Option | Default | Description |
|---|---|---|
| `model` | `models/best.pt` | Model file to use |
| `output_dir` | `outputs` | Where results are stored. The uploaded video is deleted once the analysis finishes |
| `conf` | `0.25` | Confidence threshold. Detections below it are ignored |
| `min_hits` | `3` | Minimum number of frames a defect must be detected in to be confirmed |
| `frame_step` | `1` | Analyze every n-th frame. Raise it to speed up long videos |
| `max_results` | `200` | Maximum number of results to keep. The oldest are deleted beyond it. `0` keeps everything |
| `max_upload_mb` | `500` | Maximum size of an uploaded video in MB. The API returns `413` beyond it. `0` means no limit |

## Docker deployment

The image includes the CPU build of PyTorch and ffmpeg, so the web app runs on machines without Python or a GPU.

```bash
# Build the image
docker build -t videoshow .

# Run the service. best.pt must be in the model directory beforehand
docker run -d --name videoshow -p 8000:8000 \
     -v <model directory>:/app/models:ro \
     -v videoshow-outputs:/app/outputs \
     videoshow
```

Then open http://127.0.0.1:8000 .

To try the service first, mount the [sample model](#try-it-now) as the default model:

```bash
mkdir models && cp examples/sample.pt models/best.pt

docker run -d --name videoshow -p 8000:8000 \
     -v "$(pwd)/models:/app/models:ro" \
     -v videoshow-outputs:/app/outputs \
     videoshow
```

| Mount point | Description |
|---|---|
| `/app/models` | Directory with the model weights. The service reads `best.pt` from it by default. Mount it read-only |
| `/app/outputs` | Where results are stored. With a named volume, the results survive when the container is recreated |
| `/app/configs/app.yaml` | Optional. Mount your own configuration file to change the default parameters |

By default the image runs inference on the CPU. To use a GPU, switch to the CUDA build of PyTorch as described in the comments in the [Dockerfile](Dockerfile).

## Limitations

- The web app has no login or access control. Deploy it on an intranet or in another trusted network.
- One video is analyzed at a time, and at most 4 videos can wait in the queue.
- The verdict rule is fixed: at least one confirmed defect means a fail. Different rules based on class, count, or size of defects are not supported yet.

## FAQ

**The web app shows that no model is configured, or the API returns `503`**

No model file was found at the configured path. [Train a model](#training-a-model) and copy the weights to `models/best.pt`. You can also change `model` in [configs/app.yaml](configs/app.yaml) to point to an existing weights file. To try the workflow first, use the sample model as described in [Try it now](#try-it-now).

**`torch.cuda.is_available()` returns `False`**

The CPU-only build of PyTorch is installed. Reinstall the CUDA build with the command in [Installation](#installation).

**The analysis fails with a message that ffmpeg was not found**

Install [ffmpeg](https://ffmpeg.org/download.html) and add it to your PATH, then restart the service.

**Submitting a video fails with a message that too many videos are waiting**

Wait until the queued videos have been analyzed, then submit again.

**Frame extraction warns that a file name contains an underscore**

The underscore in a file name separates the video name from the frame number. Remove the underscores from the video file name and extract the frames again.

**Splitting the dataset fails with a message that label files are missing**

Images without defects also need an empty txt file. Create a label file with the same name as each image.

## Development and contributing

The project is linted and formatted with [Ruff](https://docs.astral.sh/ruff/) and tested with pytest. Before you submit a change, make sure all these checks pass:

```bash
ruff format --check .
ruff check .
pytest
```

If the formatting check fails, run `ruff format .` to fix it.

Contributions through pull requests are welcome. Create a branch from the latest `master` branch and describe what your pull request changes and why. GitHub Actions runs these checks on Python 3.11 and 3.12 for every push to `master` and for every pull request.

## Project layout

```text
videoshow/
├── configs/
│   ├── data.yaml           Class definitions and dataset paths
│   └── app.yaml            Default parameters of the web app
├── scripts/
│   ├── extract_frames.py   Extract frames from videos and drop blurry ones
│   ├── check_labels.py     Validate labels before training
│   └── split_dataset.py    Split the dataset by video
├── src/videoshow/
│   ├── analyzer.py         Video analysis: detection, tracking, multi-frame confirmation, evidence crops
│   ├── train.py            Training entry point
│   ├── evaluate.py         Evaluation entry point: miss rate and false alarm rate per class
│   ├── predict.py          Inference entry point
│   ├── app.py              Web API
│   └── static/             Web interface and icons
├── tests/                  Unit tests
├── docs/images/            Logo, screenshots, and demo animation used in the README
├── examples/               Sample model and sample videos (synthetic data)
├── Dockerfile              Docker image of the web service
├── .github/
│   ├── workflows/ci.yml    CI: lint and tests on Python 3.11 and 3.12
│   ├── ISSUE_TEMPLATE/     Issue templates
│   └── PULL_REQUEST_TEMPLATE.md  Pull request template
└── CHANGELOG.md            Changelog (中文)
```

After installation, these command line tools are available:

| Command | Description |
|---|---|
| `videoshow-train` | Train a model |
| `videoshow-evaluate` | Evaluate a model |
| `videoshow-predict` | Detect defects in images, videos, or directories |

## Acknowledgements

VideoShow builds on these open source projects:

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics): the YOLO11 detection model and the ByteTrack tracker.
- [ByteTrack](https://github.com/ifzhang/ByteTrack): the multi-object tracking algorithm.
- [FastAPI](https://github.com/fastapi/fastapi): the web framework.
- [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling): the annotation tool.
- [Ruff](https://github.com/astral-sh/ruff): linting and formatting.

## License

This project is released under the [MIT License](LICENSE). The Ultralytics YOLO dependency is licensed under AGPL-3.0 or a commercial license. Make sure you meet its license terms before commercial use.
