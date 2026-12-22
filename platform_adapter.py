"""Load only the model and preprocessing modules from the pinned team checkout."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _module(folder, name):
    path = folder / (name + ".py")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Follow the setup instructions in README.md.")
    spec = spec_from_file_location("forensiface_" + name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_modules(root: Path):
    ai = root / "platform" / "backend" / "app" / "ai"
    model, crops = _module(ai, "model"), _module(ai, "preprocess")
    return model.Detector, crops.crop_face, crops.extract_frames
