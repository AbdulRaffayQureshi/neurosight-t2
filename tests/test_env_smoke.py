from __future__ import annotations

from pathlib import Path


def test_torch_cpu_build() -> None:
    import torch
    import torchvision

    assert torch.__version__
    assert torchvision.__version__
    assert torch.version.cuda is None, "Expected CPU-only PyTorch build"
    assert torch.cuda.is_available() is False
    out = (torch.ones(2, 3) @ torch.ones(3, 2)).sum().item()
    assert out == 12.0


def test_nibabel_import() -> None:
    import nibabel as nib

    assert nib.__version__


def test_fastapi_import() -> None:
    import fastapi
    from fastapi import FastAPI

    assert fastapi.__version__
    assert FastAPI() is not None


def test_scientific_stack_imports() -> None:
    import cv2
    import numpy
    import pandas
    import PIL
    import sklearn
    from pytorch_grad_cam import GradCAM  # noqa: F401

    assert all([cv2.__version__, numpy.__version__, pandas.__version__, PIL.__version__, sklearn.__version__])


def test_config_loads() -> None:
    from backend.config import PROJECT_ROOT, Settings, get_settings

    get_settings.cache_clear()
    settings = get_settings()

    assert isinstance(settings, Settings)
    assert 1 <= settings.api_port <= 65535
    assert settings.cors_origins_list, "CORS_ORIGINS must contain at least one origin"
    for path in (
        settings.data_dir,
        settings.model_weights_path,
        settings.preprocess_config_path,
        settings.metrics_json_path,
    ):
        assert isinstance(path, Path)
        assert path.is_absolute()
    assert settings.model_weights_path.name == "resnet_t2_best.pt"
    assert settings.raw_data_dir == settings.data_dir / "raw"
    assert settings.processed_data_dir == settings.data_dir / "processed"
    assert PROJECT_ROOT.name == Path(__file__).resolve().parent.parent.name


def test_config_env_override(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from backend.config import Settings

    monkeypatch.setenv("API_PORT", "9001")
    monkeypatch.setenv("CORS_ORIGINS", "http://a.test, http://b.test")
    settings = Settings()

    assert settings.api_port == 9001
    assert settings.cors_origins_list == ["http://a.test", "http://b.test"]
