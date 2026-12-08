# VideoShow

English | [简体中文](README.md)

Video-based product appearance defect detection. Upload a product video to detect scratches, damage, and missing parts, and get a pass/fail verdict for the whole video.

> This project is at an early stage. The pipeline for data preparation, training, video analysis, and web-based upload works end to end, but there is no model trained on real data yet. You need to prepare your own data and train a model as described below.

## How it works

- **Detection**: a YOLO model detects defects frame by frame.
- **Tracking**: ByteTrack links detections of the same defect across frames into one track.
- **Multi-frame confirmation**: a defect is counted only if it is detected in at least 3 frames, which filters out isolated false detections.
- **Verdict**: the video is judged as failing if at least one defect is confirmed, and passing otherwise.

The defect classes are defined in [configs/data.yaml](configs/data.yaml):

| Class | Meaning |
|---|---|
| `scratch` | Scratch |
| `damage` | Damage |
| `missing_part` | Missing part |

## Requirements

- Python 3.11 or newer
- An NVIDIA GPU for training. Inference also works on the CPU.
- [ffmpeg](https://ffmpeg.org/download.html) on your PATH, used to produce annotated videos that browsers can play

## Installation

```bash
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

## Preparing data

### 1. Record videos

Record under lighting, angles, and backgrounds that match real use. Do not use underscores in video file names, for example `cam0001.mp4`, because the file name is used to group the data.

### 2. Extract frames

```bash
python scripts/extract_frames.py --source <video directory> --out data/frames --fps 2
```

By default, 2 frames are extracted per second of video. Use `--fps` to change the rate, `--max-frames` to limit the frames per video, and `--min-sharpness` to set the sharpness threshold (default 100). Frames below the threshold are discarded as blurry. Set it to 0 to disable the filter. The output images are named `<video name>_<frame number>.jpg`.

### 3. Annotate

Annotate the images with a tool that supports the YOLO format, such as [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling). Use the same class order as `configs/data.yaml`, then place the files like this:

```
data/pool/
├── images/
│   └── <video name>_<frame number>.jpg
└── labels/
    └── <video name>_<frame number>.txt
```

Images without defects also go into `images/`, each with an empty txt file. The split script stops with an error if a label file is missing.

The first dataset has to be annotated by hand. Once an initial model is trained, you can use it to produce draft labels for new images and correct them in the annotation tool:

```bash
videoshow-predict --model models/best.pt --source data/frames --out data/autolabel --labels
```

Each output txt file has the same name as its image. Every line has the format `class center_x center_y width height confidence`. The last column can be ignored when importing into the annotation tool.

Once the labels are done, check the data before splitting and training. This catches wrong class ids, out-of-range coordinates, and missing label files early:

```bash
python scripts/check_labels.py
```

The script reports the number of images, boxes per class, the share of images without defects, and image sizes. It warns about boxes that extend past the image edge, boxes that are too small, and classes that appear in only a few videos. The exit code is 1 when there are errors and 0 otherwise.

### 4. Split the dataset

```bash
python scripts/split_dataset.py
```

The data is grouped by video and split into training, validation, and test sets with a 7:2:1 ratio. The output goes to `data/dataset/`. All frames from one video end up in the same set, so near-identical frames never appear in both the training and validation sets and inflate the evaluation results.

The script prints the class distribution of each set. It warns you if the validation or test set has no samples of a class. In that case, record more videos of that class.

## Training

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

## Evaluation

```bash
videoshow-evaluate --model models/best.pt --split test
```

This reports recall, precision, miss rate, and false alarm rate for each class on the test set, plus the overall mAP. The metrics are taken at the confidence threshold that maximizes F1. The miss rate is the number to watch. If it is high for a class, add more training data for that class.

Use `--split val` to evaluate on the validation set instead. Plots such as the confusion matrix and the precision-recall curves are saved in `models/runs/evaluate-<split>/`.

## Analyzing videos

### Web app

```bash
uvicorn videoshow.app:app
```

Open http://127.0.0.1:8000 , drop in or select a video, and click "开始分析" (Start analysis). The page shows the verdict, the video with bounding boxes, and for each defect its class, confidence, time range, and an evidence crop. Clicking a defect seeks the video to that moment. You can adjust the confidence threshold and the number of confirming frames on the page. Previous analyses are listed below.

Videos are analyzed in the background and the page shows the progress. One video is analyzed at a time. The others wait in a queue.

### API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Whether the model is ready, and the default parameters |
| `POST` | `/api/analyze` | Upload a video (form field `file`, optional `conf` and `min_hits`). Returns 202 and a `result_id` immediately |
| `GET` | `/api/results` | Past analyses |
| `GET` | `/api/results/{result_id}` | Job status and result. `status` is `pending`, `running`, `done`, or `error` |

### Command line

```bash
videoshow-predict --model models/best.pt --source <image, video, or directory> --out outputs/predict
```

For images, it writes annotated images. For videos, it writes an annotated video and a JSON file with the same name. `--conf` sets the confidence threshold, `--min-hits` sets how many frames a defect must be detected in to be confirmed, and `--labels` writes label files for images.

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

## Running the tests

```bash
pytest
ruff check .
```

## Project layout

```
configs/
  data.yaml           Class definitions and dataset paths
  app.yaml            Default parameters of the web app
scripts/
  extract_frames.py   Extract frames from videos and drop blurry ones
  check_labels.py     Validate labels before training
  split_dataset.py    Split the dataset by video
src/videoshow/
  analyzer.py         Video analysis: detection, tracking, multi-frame confirmation, evidence crops
  train.py            Training entry point
  evaluate.py         Evaluation entry point: miss rate and false alarm rate per class
  predict.py          Inference entry point
  app.py              Web API
  static/index.html   Web interface
tests/                Unit tests
```

## License

[MIT](LICENSE)
