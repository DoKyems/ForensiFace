import cv2
import numpy as np
import torch
import base64
import random
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from threading import Lock

app = FastAPI(title="ForensiFace", description="Local video scoring and visual evidence")
REPO_ROOT = Path(__file__).resolve().parent
CLIP_ROOT = REPO_ROOT / "videos"
INFER_DIR = REPO_ROOT / "platform" / "backend" / "app" / "ai"
ANALYSIS_LOCK = Lock()


def local_clip(filename: str) -> Path:
    """Accept a single local video filename under videos/."""
    path = Path(filename)
    if (not filename or path.name != filename or any(c in filename for c in ("/", "\\", ":", "\0"))
            or path.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}):
        raise HTTPException(400, "Use a video filename under videos/.")
    clip = (CLIP_ROOT / path).resolve()
    if clip.parent != CLIP_ROOT.resolve() or not clip.is_file():
        raise HTTPException(404, "Video not found under videos/.")
    return clip


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
FACE_DETECTOR = None

class AnalyzeRequest(BaseModel):
    analysis_id: str
    video_path: str

class TimelineItem(BaseModel):
    frame: int
    time: float
    score: float

class TopEvidence(BaseModel):
    frame_index: int
    time_sec: float
    confidence: float
    layercam_base64: str
    spectrum_base64: str

class AnalyzeResponse(BaseModel):
    prediction: str
    overall_confidence: float
    manipulated_frame_count: int
    metrics: dict
    confidence_timeline: List[TimelineItem]
    top_evidence: TopEvidence
    error: Optional[str] = None

def image_to_base64(img: np.ndarray) -> str:
    if img is None:
        return ""
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')

def _set_seed(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _load_model_and_detector():
    global MODEL, FACE_DETECTOR
    if MODEL is not None and FACE_DETECTOR is not None:
        return MODEL, FACE_DETECTOR

    if not (INFER_DIR / "model.py").is_file():
        raise FileNotFoundError("Set up the team repository under platform/ first.")
    if not (REPO_ROOT / "SBI.tar").is_file():
        raise FileNotFoundError("Place your trusted SBI.tar checkpoint next to api.py.")
    from platform_adapter import load_modules
    Detector, _, _ = load_modules(REPO_ROOT)
    from retinaface.pre_trained_models import get_model
    _set_seed(1)
    model = Detector().to(DEVICE)
    weight_path = REPO_ROOT / "SBI.tar"
    cnn_sd = torch.load(str(weight_path), map_location=DEVICE, weights_only=True)["model"]
    model.load_state_dict(cnn_sd)
    model.eval()

    face_detector = get_model("resnet50_2020-07-20", max_size=2048, device=DEVICE)
    face_detector.eval()

    MODEL = model
    FACE_DETECTOR = face_detector
    return MODEL, FACE_DETECTOR

def _extract_faces_from_frame(frame_bgr: np.ndarray, face_detector, image_size=(380, 380)):
    from platform_adapter import load_modules
    _, crop_face, _ = load_modules(REPO_ROOT)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    faces = face_detector.predict_jsons(frame_rgb)
    if len(faces) == 0:
        return [], []

    croppedfaces_temp = []
    size_list = []
    for face in faces:
        if len(face.get("bbox", [])) != 4:
            continue
        x0, y0, x1, y1 = face["bbox"]
        if x1 <= x0 or y1 <= y0:
            continue
        bbox = np.array([[x0, y0], [x1, y1]])
        cropped = crop_face(
            frame_rgb, None, bbox, False, crop_by_bbox=True, only_img=True, phase="test"
        )
        cropped = cv2.resize(cropped, dsize=image_size).transpose((2, 0, 1))
        croppedfaces_temp.append(cropped)
        size_list.append((x1 - x0) * (y1 - y0))

    if not size_list:
        return [], []
    max_size = max(size_list)
    kept_faces = [f for i, f in enumerate(croppedfaces_temp) if size_list[i] >= max_size / 2]
    kept_areas = [s for s in size_list if s >= max_size / 2]
    return kept_faces, kept_areas

def get_layercam(model, img_tensor, original_img):
    model.eval()
    if img_tensor.ndim == 3:
        img_tensor = img_tensor.unsqueeze(0)
    img_tensor = img_tensor.to(DEVICE).float()

    target_layer = None
    if hasattr(model.net, "features"):
        target_layer = model.net.features[-1]
    elif hasattr(model.net, "_conv_head"):
        target_layer = model.net._conv_head
    else:
        raise RuntimeError("Cannot find final convolution layer for LayerCAM.")

    activations, gradients = {}, {}

    def _forward_hook(_, __, output):
        activations["value"] = output

    def _backward_hook(_, __, grad_output):
        gradients["value"] = grad_output[0]

    f_handle = target_layer.register_forward_hook(_forward_hook)
    b_handle = target_layer.register_full_backward_hook(_backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(img_tensor)
        fake_logit = logits[:, 1].sum()
        fake_logit.backward()

        acts = activations["value"]
        grads = gradients["value"]
        # Original project variant: rectify after channel aggregation.
        cam = (acts * grads).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam[0, 0].detach().cpu().numpy()
    finally:
        f_handle.remove()
        b_handle.remove()

    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    cam = np.uint8(cam * 255)

    h, w = original_img.shape[:2]
    cam = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)
    return overlay

def get_frequency_spectrum(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1e-8)
    norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    norm = norm.astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_MAGMA)
    return colored

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_video(req: AnalyzeRequest):
    """Sample a server-local clip and return scores and PNGs for the peak face."""
    clip = local_clip(req.video_path)
    # Hooks and model gradients are shared across requests.
    with ANALYSIS_LOCK:
        return analyze_clip(clip)


def analyze_clip(clip: Path):
    cap = None
    try:
        model, face_detector = _load_model_and_detector()
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            raise ValueError("Could not open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid FPS")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        interval = int(fps * 0.5)
        interval = max(1, interval)
        sample_indices = range(0, total_frames, interval)

        fallback_frames = []
        timeline = []
        manipulated_count = 0
        peak_data = {"score": -1.0, "frame_idx": -1, "time": 0.0, "img": None, "tensor": None}

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break

            try:
                face_list, _ = _extract_faces_from_frame(frame, face_detector)
                if len(face_list) == 0:
                    score = 0.5
                    peak_face_tensor = None
                    peak_face_bgr = None
                else:
                    with torch.no_grad():
                        img_batch = torch.from_numpy(np.stack(face_list)).to(DEVICE).float() / 255
                        preds = model(img_batch).softmax(1)[:, 1]
                    score = float(torch.max(preds).item())
                    peak_face_idx = int(torch.argmax(preds).item())
                    peak_face_tensor = img_batch[peak_face_idx].detach().cpu()

                    peak_face_rgb = face_list[peak_face_idx].transpose(1, 2, 0)
                    peak_face_bgr = cv2.cvtColor(peak_face_rgb, cv2.COLOR_RGB2BGR)

            except Exception as e:
                print(f"Frame {idx} processing error: {e}")
                score = 0.5
                peak_face_tensor = None
                peak_face_bgr = None

            if peak_face_tensor is None:
                fallback_frames.append(idx)
            time_sec = round(idx / fps, 2)
            timeline.append(TimelineItem(frame=idx, time=time_sec, score=score))

            if score > 0.5:
                manipulated_count += 1

            if score > peak_data["score"]:
                peak_data = {
                    "score": score,
                    "frame_idx": idx,
                    "time": time_sec,
                    "img": peak_face_bgr,
                    "tensor": peak_face_tensor,
                }

        if len(timeline) == 0:
            raise ValueError("No frames were processed.")
        if len(timeline) == len(fallback_frames):
            raise ValueError("No usable faces in sampled frames.")

        peak_img = peak_data["img"]
        peak_tensor = peak_data["tensor"]

        if peak_tensor is None:
            cam_img = None
        else:
            cam_img = get_layercam(model, peak_tensor, peak_img)

        spec_img = get_frequency_spectrum(peak_img) if peak_tensor is not None else None

        scores = np.array([t.score for t in timeline], dtype=np.float32)
        overall_conf = float(np.mean(scores))

        return AnalyzeResponse(
            prediction="fake" if overall_conf > 0.5 else "real",
            overall_confidence=round(overall_conf, 4),
            manipulated_frame_count=manipulated_count,
            metrics={
                "sampled_frames": int(len(timeline)),
                "fallback_frames": fallback_frames,
                "fake_ratio": round(float(manipulated_count / len(timeline)), 4),
            },
            confidence_timeline=timeline,
            top_evidence=TopEvidence(
                frame_index=peak_data["frame_idx"],
                time_sec=peak_data["time"],
                confidence=float(peak_data["score"]),
                layercam_base64=image_to_base64(cam_img),
                spectrum_base64=image_to_base64(spec_img)
            )
        )

    except Exception as e:
        return AnalyzeResponse(
            prediction="error", overall_confidence=0, manipulated_frame_count=0,
            metrics={}, confidence_timeline=[],
            top_evidence=TopEvidence(frame_index=0, time_sec=0, confidence=0, layercam_base64="", spectrum_base64=""),
            error=str(e)
        )

    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
