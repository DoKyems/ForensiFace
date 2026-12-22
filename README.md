# ForensiFace · Deepfake video analysis

**Hansung University · Team capstone · Mar – Jun 2026 · Outstanding Project Award**

Which face and which moment led a detector to flag a video? ForensiFace lets a reviewer move from a video-level score to individual frames, face crops and visual explanations.

I implemented the AI analysis pipeline for our team’s web application. My work covered face preprocessing, inference with a pretrained detector, frame scoring and visualizing the highest-scoring face.

[Analysis API](api.py) · [Evaluation](evaluate.py) · [How scoring works](#from-a-video-to-a-score) · [Local setup](#local-setup) · [Full team application](https://github.com/grriiia/deepfake-detection-server)

## Inside the analysis report

[![Team exhibition report with sampled faces at left, score plots and evidence maps in the center, and model information at right](docs/analysis-report.png)](docs/analysis-report.png)

*Our team’s report as exhibited at Hansung University. Select any image to open the original at full size.*

- **Left** — Compare the sampled faces and read the video summary.
- **Center** — Inspect changes across frames, then compare the face heatmap with the frequency view.
- **Right** — Read the model information and capture-quality warnings separately from the clip score.

The report and [architecture diagram](docs/architecture.png) come from [Hansung’s 2026 exhibition booklet, B-2, page 3](https://www.hansung.ac.kr/bbs/CSE/1974/63146/download.do#page=3). The exhibition graphics say “Xception.” The [published model definition](https://github.com/grriiia/deepfake-detection-server/blob/542ab6d01edc2fb980146275474c5b95d41c7a01/backend/app/ai/model.py) instantiates **EfficientNet-B4**. The displayed scores belong to the exhibit. I have not reproduced them with this release.

## The team application

[![ForensiFace landing page in Korean with actions to start an analysis or view the demo](docs/landing.png)](docs/landing.png)

| [Upload a recording](docs/upload.png) | [Review a live source](docs/live.png) |
| :--- | :--- |
| [![Video input panel, file picker and capture guidelines](docs/upload.png)](docs/upload.png) | [![Idle live detection screen with webcam and screen sharing controls](docs/live.png)](docs/live.png) |
| The upload screen lists file formats and suggests lighting and framing conditions. | The live view offers webcam and screen sharing. This capture shows the idle state before a source is connected. |

I captured these three screens from a local build of the team’s [React frontend at commit 542ab6d](https://github.com/grriiia/deepfake-detection-server/tree/542ab6d01edc2fb980146275474c5b95d41c7a01/frontend). No camera, screen share or uploaded recording was used for these captures.

## From a video to a score

This repository preserves my April analysis service and subset evaluation script. The [team’s June implementation](https://github.com/grriiia/deepfake-detection-server/blob/542ab6d01edc2fb980146275474c5b95d41c7a01/backend/app/services/deepfake_service.py) uses a different sampling schedule and decision thresholds. The steps below describe [this API](api.py).

| Step | Implementation | Reason |
| :--- | :--- | :--- |
| Sample | Read a frame every `max(1, int(fps × 0.5))` frames. | Keep timestamps tied to the source video while reducing repeated inference. |
| Detect | Run RetinaFace on RGB frames. Keep boxes at least half the area of the largest face in that frame. | Limit the influence of small background faces. This can exclude distant subjects. |
| Classify | Resize face crops to 380 × 380, scale RGB values to [0, 1] and run the two-class EfficientNet-B4 detector. | Each crop receives a class-1 softmax score. |
| Aggregate | Use the maximum face score in each frame and average the sampled frame scores. | A frame with several people contributes one value to the video mean. |
| Inspect | Save the face tensor and timestamp at the highest score. Compute both visualizations on that crop. | The reviewer can check the face behind the peak separately from the video average. |

The April service uses a strict threshold of 0.5. A missing face or processing error contributes a fallback value of 0.5. This release lists those indices in `metrics.fallback_frames`. If every frame falls back, this release returns an error instead of classifying the clip. A brief high score can also disappear in the average, so review `confidence_timeline` before interpreting the label.

### Reading the two evidence images

**Gradient overlay.** The function named `get_layercam` hooks the last convolutional layer and differentiates the fake-class logit. It multiplies activations by signed gradients, sums over channels and applies ReLU. This project variant rectifies after aggregation. The color overlay shows model sensitivity and cannot locate edited pixels with certainty.

**Frequency spectrum.** The service converts the same crop to grayscale, centers its 2D Fourier transform and displays log magnitude. The spectrum describes spatial frequencies across the crop. The center of the spectrum represents low frequencies, independent of where the face appears in the image.

<details>
<summary><b>Where the AI service fits in the team architecture</b></summary>

[![Team architecture showing the React client, FastAPI server, SQLite storage and separate analysis server](docs/architecture.png)](docs/architecture.png)

The team’s [API client](https://github.com/grriiia/deepfake-detection-server/blob/542ab6d01edc2fb980146275474c5b95d41c7a01/backend/app/services/ai_client.py) documents the original handoff. The application manages uploads and analysis records. The analysis service accepts a clip reference and returns scores, timestamps and encoded images. This repository focuses on that service. The complete UI, authentication and storage code live in the team repository.

</details>

## Local setup

Use Python 3.11 in a fresh environment. The API and [tests](test_api.py) can start without model weights. Run the following commands in this repository.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python api.py
```

Open [the local API documentation](http://127.0.0.1:8000/docs). The tests check the request schema, local file restrictions, PNG encoding and hook cleanup. They do not evaluate classifier accuracy.

### Analyze a clip

1. Obtain the team dependencies shown below. The [adapter](platform_adapter.py) imports the model and crop functions from that checkout.
2. Place a compatible, trusted [Self-Blended Images](https://github.com/mapooon/SelfBlendedImages) checkpoint named `SBI.tar` beside `api.py`. It must contain a `model` state dictionary for the two-class network. Initial model setup may download pretrained weights.
3. Put a video you have permission to process in `videos/`. Run `python api.py` and submit its filename to `POST /analyze` through the local documentation.

```sh
git clone https://github.com/grriiia/deepfake-detection-server.git platform
git -C platform checkout 542ab6d01edc2fb980146275474c5b95d41c7a01
```

Example request for a file named `videos/clip.mp4`

```json
{
  "analysis_id": "local-review",
  "video_path": "clip.mp4"
}
```

The local version binds to loopback, restricts requests to filenames under `videos/` and serializes access to gradient hooks. Check `prediction` and `error` before reading the timeline. When no peak crop exists, the two image fields are empty. The original checkpoint and source videos are excluded.

### Evaluate a Celeb-DF subset

[The evaluation script](evaluate.py) reads the official test list, samples 50 Celeb-real and 50 Celeb-synthesis videos with seed 1, and reports video-level ROC AUC. It requests 32 evenly spaced samples per clip through the team extractor. This differs from the half-second API schedule. The script prints the number of failed videos receiving the fallback score.

```sh
python evaluate.py --dataset_root Celeb-DF --list_txt Celeb-DF/List_of_testing_videos.txt --weight_name SBI.tar
```

Use the dataset layout `Celeb-DF/{Celeb-real,Celeb-synthesis}/videos/`. Model weights and dataset access are subject to their respective terms. The example commands do not imply a new evaluation run.
