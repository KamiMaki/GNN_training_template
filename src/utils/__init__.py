from src.utils.instantiators import instantiate_callbacks, instantiate_loggers
from src.utils.logging_utils import log_hyperparameters, log_test_metrics_to_mlflow
from src.utils.pylogger import RankedLogger
from src.utils.rich_utils import enforce_tags, print_config_tree
from src.utils.utils import extras, get_metric_value, task_wrapper

# Notebook utilities (lazy import to avoid heavy deps when not needed)
def _lazy_notebook():
    from src.utils.notebook import (
        init_notebook,
        set_runtime,
        get_runtime,
        compose_config,
        print_config,
        run_train,
        run_experiment,
        run_eval,
        run_tests,
        run_hparams_search,
        shell,
        pip_install,
        download_data,
        make,
        clean_logs,
    )
    return {
        "init_notebook": init_notebook,
        "set_runtime": set_runtime,
        "get_runtime": get_runtime,
        "compose_config": compose_config,
        "print_config": print_config,
        "run_train": run_train,
        "run_experiment": run_experiment,
        "run_eval": run_eval,
        "run_tests": run_tests,
        "run_hparams_search": run_hparams_search,
        "shell": shell,
        "pip_install": pip_install,
        "download_data": download_data,
        "make": make,
        "clean_logs": clean_logs,
    }
