import argparse
import random
from pathlib import Path

import numpy as np
import torch
from retinaface.pre_trained_models import get_model
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


from platform_adapter import load_modules


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_subset(
    dataset_root: Path, list_txt: Path, n_per_class: int, seed: int
) -> tuple[list[str], list[int]]:
    class_to_items: dict[str, list[tuple[str, int]]] = {
        "Celeb-real": [],
        "Celeb-synthesis": [],
    }

    for line in list_txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue

        raw_label, rel_path = parts
        folder_name, file_name = rel_path.split("/", 1)
        if folder_name not in class_to_items:
            continue

        # Match original init_cdf label conversion: label = 1 - int(raw_label)
        label = 1 - int(raw_label)
        abs_video = dataset_root / folder_name / "videos" / file_name
        class_to_items[folder_name].append((str(abs_video), label))

    rng = random.Random(seed)
    selected: list[tuple[str, int]] = []
    for cls_name in ("Celeb-real", "Celeb-synthesis"):
        items = class_to_items[cls_name]
        if len(items) < n_per_class:
            raise ValueError(
                f"{cls_name} videos are insufficient: {len(items)} < {n_per_class}"
            )
        selected.extend(rng.sample(items, n_per_class))

    video_list = [v for v, _ in selected]
    target_list = [t for _, t in selected]
    return video_list, target_list


def run_eval(
    weight_path: Path,
    n_frames: int,
    device: torch.device,
    video_list: list[str],
    target_list: list[int],
    detector_cls,
    extract_frames_fn,
) -> float:
    model = detector_cls().to(device)
    cnn_sd = torch.load(str(weight_path), map_location=device, weights_only=True)["model"]
    model.load_state_dict(cnn_sd)
    model.eval()

    face_detector = get_model("resnet50_2020-07-20", max_size=2048, device=device)
    face_detector.eval()

    output_list = []
    fallback_count = 0
    for filename in tqdm(video_list):
        try:
            face_list, idx_list = extract_frames_fn(filename, n_frames, face_detector)
            with torch.no_grad():
                img = torch.from_numpy(np.stack(face_list)).to(device).float() / 255
                pred = model(img).softmax(1)[:, 1]

            pred_list = []
            idx_img = -1
            for i in range(len(pred)):
                if idx_list[i] != idx_img:
                    pred_list.append([])
                    idx_img = idx_list[i]
                pred_list[-1].append(pred[i].item())

            pred_res = np.zeros(len(pred_list))
            for i in range(len(pred_res)):
                pred_res[i] = max(pred_list[i])
            pred = pred_res.mean()
        except Exception as e:
            print(e)
            fallback_count += 1
            pred = 0.5
        output_list.append(pred)

    print(f"Fallback videos: {fallback_count}/{len(video_list)}")
    if fallback_count == len(video_list):
        raise RuntimeError("No usable predictions.")
    return roc_auc_score(target_list, output_list)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo_root", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=Path(__file__).resolve().parent / "Celeb DF",
    )
    parser.add_argument(
        "--list_txt",
        type=Path,
        default=Path(__file__).resolve().parent / "Celeb DF" / "List_of_testing_videos.txt",
    )
    parser.add_argument("--weight_name", type=str, default="SBI.tar")
    parser.add_argument("--n_frames", type=int, default=32)
    parser.add_argument("--n_per_class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    _set_seed(args.seed)
    detector_cls, _, extract_frames_fn = load_modules(args.repo_root)

    weight_path = Path(args.weight_name)
    if not weight_path.is_absolute():
        weight_path = args.repo_root / args.weight_name
    if not weight_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    video_list, target_list = _build_subset(
        dataset_root=args.dataset_root,
        list_txt=args.list_txt,
        n_per_class=args.n_per_class,
        seed=args.seed,
    )

    real_count = sum(1 for x in target_list if x == 0)
    fake_count = sum(1 for x in target_list if x == 1)
    print(f"Evaluating Celeb-DF subset | real={real_count}, fake={fake_count}")

    auc = run_eval(
        weight_path=weight_path,
        n_frames=args.n_frames,
        device=torch.device(args.device),
        video_list=video_list,
        target_list=target_list,
        detector_cls=detector_cls,
        extract_frames_fn=extract_frames_fn,
    )
    print(f"CDF subset (Celeb-real + Celeb-synthesis) | AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
