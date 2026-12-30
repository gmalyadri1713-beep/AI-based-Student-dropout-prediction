"""Runs one training job at a time in the background."""
import threading
import traceback

from database import sync_model_performance

_lock = threading.Lock()
_state = {"running": False, "percent": 0, "message": "Idle", "error": None, "finished": False}


def status():
    with _lock:
        return dict(_state)


def _set(**values):
    with _lock:
        _state.update(values)


def start(path, keys, enrolled_policy, stage):
    with _lock:
        if _state["running"]:
            return False
        _state.update(running=True, percent=1, message="Starting", error=None, finished=False)
    threading.Thread(target=_work, args=(path, keys, enrolled_policy, stage), daemon=True).start()
    return True


def prepare_models():
    """At start-up: rebuild models that were saved with other library versions.

    The active model is rebuilt first, before the site opens (about a second for
    Logistic Regression). The others follow in the background.
    """
    from ml.trainer import outdated, rebuild
    waiting = {}
    for schema in ("institutional", "uci"):
        keys = outdated(schema)
        if not keys:
            continue
        print(f"  Preparing the {schema} models for the library versions on this computer...", flush=True)
        try:
            sync_model_performance(rebuild(schema, keys[:1]))
            waiting[schema] = keys[1:]
        except Exception as exc:
            print("  Models were not prepared:", exc, flush=True)
    if any(waiting.values()):
        _set(running=True, percent=1, message="Preparing models for this computer", error=None, finished=False)
        threading.Thread(target=_prepare_rest, args=(waiting,), daemon=True).start()


def _prepare_rest(waiting):
    from ml.trainer import rebuild
    try:
        for schema, keys in waiting.items():
            if keys:
                sync_model_performance(rebuild(schema, keys, lambda pct, message: _set(
                    percent=round(pct), message=message)))
        _set(running=False, percent=100, finished=True, message="All models are ready")
        print("  All models are ready.", flush=True)
    except Exception as exc:
        traceback.print_exc()
        _set(running=False, finished=True, error=str(exc), message="Preparation stopped")


def _work(path, keys, enrolled_policy, stage):
    try:
        from ml.eda import draw
        from ml.trainer import train_models
        registry = train_models(path, keys, enrolled_policy, stage,
                                lambda pct, message: _set(percent=round(pct), message=message))
        sync_model_performance(registry)
        draw(path, enrolled_policy)
        best = registry["models"][registry["active"]]["label"]
        _set(running=False, percent=100, finished=True, message=f"Training complete. Active model: {best}")
    except Exception as exc:
        traceback.print_exc()
        _set(running=False, finished=True, error=str(exc), message="Training stopped")
