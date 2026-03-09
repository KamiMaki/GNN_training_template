"""Jupyter Lab runtime utilities.

Provides functions to run all project operations (train, eval, experiment,
tests, scripts) from Jupyter notebook cells without needing a terminal.

Usage in a notebook:
    from src.utils.notebook import init_notebook, run_train, run_experiment, shell

    # Initialize (call once at the top of your notebook)
    init_notebook()

    # Run training with Hydra config composition
    metrics, objects = run_train(overrides=["experiment=penguins_dnn", "trainer.max_epochs=10"])

    # Run shell commands (for environments without terminal access)
    shell("pip install some-package")
"""

import os
import sys
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

# ---------------------------------------------------------------------------
# Runtime mode switching
# ---------------------------------------------------------------------------

_RUNTIME_MODE = "terminal"  # "terminal" or "jupyter"


def set_runtime(mode: str) -> None:
    """Switch runtime mode.

    Args:
        mode: Either ``"jupyter"`` or ``"terminal"``.
              When ``"jupyter"``, helper functions use in-process Hydra compose
              instead of subprocess calls.
    """
    global _RUNTIME_MODE
    if mode not in ("jupyter", "terminal"):
        raise ValueError(f"mode must be 'jupyter' or 'terminal', got '{mode}'")
    _RUNTIME_MODE = mode
    print(f"Runtime mode set to: {mode}")


def get_runtime() -> str:
    """Return the current runtime mode."""
    return _RUNTIME_MODE


# ---------------------------------------------------------------------------
# Project root helpers
# ---------------------------------------------------------------------------

_PROJECT_ROOT: Optional[Path] = None


def _find_project_root(search_from: Optional[str] = None) -> Path:
    """Find and return the project root directory."""
    global _PROJECT_ROOT
    if _PROJECT_ROOT is not None:
        return _PROJECT_ROOT

    import rootutils

    root = rootutils.setup_root(
        search_from=search_from or ".",
        indicator=".project-root",
        pythonpath=True,
    )
    _PROJECT_ROOT = Path(root)
    return _PROJECT_ROOT


def init_notebook(search_from: Optional[str] = None) -> Path:
    """Initialize notebook environment: set project root, PYTHONPATH, and switch to jupyter mode.

    Call this once at the top of your notebook.

    Args:
        search_from: Directory to start searching for .project-root.
                     Defaults to current directory.

    Returns:
        Project root path.
    """
    root = _find_project_root(search_from)

    # Ensure src is importable
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    os.environ["PROJECT_ROOT"] = root_str

    # Auto-switch to jupyter mode
    set_runtime("jupyter")

    print(f"Project root: {root}")
    return root


# ---------------------------------------------------------------------------
# Hydra config composition
# ---------------------------------------------------------------------------


def compose_config(
    config_name: str = "train.yaml",
    overrides: Optional[List[str]] = None,
) -> DictConfig:
    """Compose a Hydra config without running the decorated main function.

    This is the notebook-friendly replacement for ``@hydra.main()``.

    Args:
        config_name: Name of the config file (e.g. ``"train.yaml"``, ``"main.yaml"``).
        overrides: List of Hydra overrides, same syntax as CLI
                   (e.g. ``["experiment=penguins_dnn", "trainer.max_epochs=10"]``).

    Returns:
        Composed DictConfig.
    """
    root = _find_project_root()
    config_dir = str(root / "configs")
    overrides = overrides or []

    # Clear any previous Hydra state (safe to call repeatedly in notebooks)
    GlobalHydra.instance().clear()

    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name=config_name, overrides=overrides)

    # Manually resolve paths that Hydra runtime would normally fill
    with OmegaConf.read_write(cfg):
        if OmegaConf.select(cfg, "paths"):
            if OmegaConf.is_missing(cfg, "paths.output_dir") or cfg.paths.get("output_dir") is None:
                cfg.paths.output_dir = str(root / "logs" / "notebook")
            if OmegaConf.is_missing(cfg, "paths.work_dir") or cfg.paths.get("work_dir") is None:
                cfg.paths.work_dir = str(root)

    return cfg


def print_config(cfg: DictConfig, resolve: bool = True) -> None:
    """Pretty-print a Hydra config in the notebook."""
    print(OmegaConf.to_yaml(cfg, resolve=resolve))


# ---------------------------------------------------------------------------
# Train / Eval / Experiment runners
# ---------------------------------------------------------------------------


def _run_in_process(cfg: DictConfig, task_fn: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run a task function with the given config (in-process, no subprocess)."""
    root = _find_project_root()

    # Late imports to avoid circular deps
    from src.utils import (
        extras,
        instantiate_callbacks,
        instantiate_loggers,
        log_hyperparameters,
        log_test_metrics_to_mlflow,
    )

    # Seed
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    # Instantiate components
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    callbacks = instantiate_callbacks(cfg.get("callbacks"))
    logger = instantiate_loggers(cfg.get("logger"))
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log_hyperparameters(object_dict)

    # Train
    if cfg.get("train"):
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = trainer.callback_metrics

    # Test
    if cfg.get("test"):
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)

        if logger:
            log_test_metrics_to_mlflow(trainer, trainer.callback_metrics)

    test_metrics = trainer.callback_metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


def _run_via_subprocess(script: str, overrides: List[str]) -> subprocess.CompletedProcess:
    """Run a script as a subprocess (terminal mode)."""
    root = _find_project_root()
    cmd = [sys.executable, str(root / "src" / script)] + overrides
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(root), capture_output=False, text=True)
    return result


def run_train(
    overrides: Optional[List[str]] = None,
    config_name: str = "train.yaml",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run training, equivalent to ``python src/train.py [overrides]``.

    In jupyter mode: composes config and runs in-process (returns metrics).
    In terminal mode: runs as subprocess.

    Args:
        overrides: Hydra CLI overrides (e.g. ``["experiment=penguins_dnn"]``).
        config_name: Config file name.

    Returns:
        Tuple of (metric_dict, object_dict) in jupyter mode.
    """
    overrides = overrides or []
    if _RUNTIME_MODE == "jupyter":
        cfg = compose_config(config_name=config_name, overrides=overrides)
        return _run_in_process(cfg, "train")
    else:
        _run_via_subprocess("train.py", overrides)
        return {}, {}


def run_experiment(
    overrides: Optional[List[str]] = None,
    config_name: str = "main.yaml",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run full experiment (train + test), equivalent to ``python src/main.py [overrides]``.

    Args:
        overrides: Hydra CLI overrides.
        config_name: Config file name.

    Returns:
        Tuple of (metric_dict, object_dict) in jupyter mode.
    """
    overrides = overrides or []
    if _RUNTIME_MODE == "jupyter":
        cfg = compose_config(config_name=config_name, overrides=overrides)
        return _run_in_process(cfg, "experiment")
    else:
        _run_via_subprocess("main.py", overrides)
        return {}, {}


def run_eval(
    ckpt_path: str,
    overrides: Optional[List[str]] = None,
    config_name: str = "eval.yaml",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run evaluation, equivalent to ``python src/eval.py ckpt_path=... [overrides]``.

    Args:
        ckpt_path: Path to the checkpoint file.
        overrides: Additional Hydra CLI overrides.
        config_name: Config file name.

    Returns:
        Tuple of (metric_dict, object_dict) in jupyter mode.
    """
    overrides = overrides or []
    overrides = [f"ckpt_path={ckpt_path}"] + overrides
    if _RUNTIME_MODE == "jupyter":
        cfg = compose_config(config_name=config_name, overrides=overrides)

        # Eval-specific: only test, no train
        from src.utils import instantiate_loggers, log_hyperparameters

        if cfg.get("seed"):
            L.seed_everything(cfg.seed, workers=True)

        datamodule = hydra.utils.instantiate(cfg.data)
        model = hydra.utils.instantiate(cfg.model)
        logger = instantiate_loggers(cfg.get("logger"))
        trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

        object_dict = {
            "cfg": cfg,
            "datamodule": datamodule,
            "model": model,
            "logger": logger,
            "trainer": trainer,
        }

        if logger:
            log_hyperparameters(object_dict)

        trainer.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path, weights_only=False)
        metric_dict = dict(trainer.callback_metrics)
        return metric_dict, object_dict
    else:
        _run_via_subprocess("eval.py", overrides)
        return {}, {}


# ---------------------------------------------------------------------------
# Shell command helper (for environments without terminal)
# ---------------------------------------------------------------------------


def shell(cmd: str, cwd: Optional[str] = None, timeout: int = 600) -> subprocess.CompletedProcess:
    """Run a shell command from a notebook cell.

    Replacement for ``!cmd`` syntax when running on remote Jupyter Lab
    without a terminal.

    Args:
        cmd: Shell command string.
        cwd: Working directory. Defaults to project root.
        timeout: Timeout in seconds.

    Returns:
        CompletedProcess with stdout/stderr.
    """
    root = _find_project_root()
    cwd = cwd or str(root)
    print(f"$ {cmd}")
    result = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    if result.returncode != 0:
        print(f"[exit code: {result.returncode}]")
    return result


# ---------------------------------------------------------------------------
# Convenience wrappers for common operations
# ---------------------------------------------------------------------------


def run_tests(
    test_path: str = "tests/",
    extra_args: Optional[List[str]] = None,
) -> subprocess.CompletedProcess:
    """Run pytest from a notebook cell.

    Args:
        test_path: Path to test file or directory.
        extra_args: Additional pytest arguments (e.g. ``["-x", "-v"]``).
    """
    args = extra_args or []
    cmd = f"{sys.executable} -m pytest {test_path} {' '.join(args)}"
    return shell(cmd)


def pip_install(*packages: str) -> subprocess.CompletedProcess:
    """Install packages via pip from a notebook cell."""
    pkgs = " ".join(packages)
    return shell(f"{sys.executable} -m pip install {pkgs}")


def download_data(script: str = "scripts/download_mnist.py") -> subprocess.CompletedProcess:
    """Run a data download script."""
    root = _find_project_root()
    return shell(f"{sys.executable} {root / script}")


def make(target: str) -> subprocess.CompletedProcess:
    """Run a Makefile target from a notebook cell.

    Args:
        target: Makefile target (e.g. ``"clean"``, ``"test"``, ``"format"``).
    """
    return shell(f"make {target}")


def clean_logs() -> None:
    """Clean logs directory (equivalent to ``make clean-logs``)."""
    import shutil

    root = _find_project_root()
    logs_dir = root / "logs"
    if logs_dir.exists():
        shutil.rmtree(logs_dir)
        print(f"Removed {logs_dir}")
    else:
        print("No logs directory to clean.")


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------


def run_hparams_search(
    overrides: Optional[List[str]] = None,
    config_name: str = "train.yaml",
) -> None:
    """Run Optuna hyperparameter search.

    In jupyter mode, this must run via subprocess because Hydra multirun
    requires the full Hydra launcher infrastructure.

    Args:
        overrides: Hydra overrides. Must include ``hparams_search=<config>``
                   (e.g. ``["hparams_search=mnist_optuna"]``).
        config_name: Config file name.
    """
    overrides = overrides or []
    if "--multirun" not in overrides and "-m" not in overrides:
        overrides = ["--multirun"] + overrides
    _run_via_subprocess(
        "train.py" if config_name == "train.yaml" else "main.py",
        overrides,
    )
