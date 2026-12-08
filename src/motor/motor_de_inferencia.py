from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import time
import threading
from contextlib import contextmanager
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
from html import escape

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import config
from training.rna import SentimentMLP
from training.data import CLASS_NAMES
from utils import extractor_reviews

LOG_DIR = config.PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOGGER = logging.getLogger("mallow.inference")
if not LOGGER.handlers:
    handler = RotatingFileHandler(LOG_DIR / "mallow.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False

_MODEL_CACHE = {}
_MODEL_ERRORS = {}
_VECTORIZER_CACHE = {}
_BACKGROUND_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mallow-inference")
_BACKGROUND_JOBS = {}
_BACKGROUND_LOCK = threading.Lock()
_JOB_CONTEXT = threading.local()


@contextmanager
def _logged_stage(name, trace):
    started = time.perf_counter()
    finished = threading.Event()
    job_id = getattr(_JOB_CONTEXT, "job_id", None)
    if job_id:
        with _BACKGROUND_LOCK:
            if job_id in _BACKGROUND_JOBS:
                _BACKGROUND_JOBS[job_id]["stage"] = name

    def heartbeat():
        while not finished.wait(15):
            LOGGER.info("inference_still_running trace=%s job=%s stage=%s elapsed_seconds=%.1f", trace, job_id, name, time.perf_counter() - started)

    worker = threading.Thread(target=heartbeat, daemon=True)
    LOGGER.info("inference_stage_started trace=%s job=%s stage=%s", trace, job_id, name)
    worker.start()
    try:
        yield
    except Exception:
        LOGGER.exception("inference_stage_failed trace=%s job=%s stage=%s seconds=%.3f", trace, job_id, name, time.perf_counter() - started)
        raise
    finally:
        finished.set()
        LOGGER.info("inference_stage_finished trace=%s job=%s stage=%s seconds=%.3f", trace, job_id, name, time.perf_counter() - started)


REPS = {
    "bow": (config.bow_vectorizer, CountVectorizer),
    "tf_idf_monogram": (config.tfidf_monogram_vectorizer, lambda: TfidfVectorizer(ngram_range=(1, 1))),
    "tf_idf_bigram": (config.tfidf_bigram_vectorizer, lambda: TfidfVectorizer(ngram_range=(2, 2))),
    "fasttext": (config.fasttext_vectorizer, None),
}


VOCABULARIES = {
    "bow": config.DATA / "bow_vect_vocab.csv",
    "tf_idf_monogram": config.DATA / "idf_monogram_vocab.csv",
    "tf_idf_bigram": config.DATA / "idf_bigram_vocab.csv",
}


def _feature_count(vectorizer):
    stored_matrix = getattr(vectorizer, "matriz_reseñas_", None)
    matrix_shape = getattr(stored_matrix, "shape", None)
    if matrix_shape is not None and len(matrix_shape) == 2:
        return int(matrix_shape[1])
    for attribute in ("n_features_in_", "n_features_"):
        value = getattr(vectorizer, attribute, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    try:
        return len(vectorizer.vocabulary_)
    except (AttributeError, TypeError):
        return None


def _vocabulary_from_csv(path):
    # Tokens such as "na" and "nan" are valid vocabulary terms, not missing values.
    frame = pd.read_csv(path, keep_default_na=False, dtype={"index": "int64", "term": str})
    if not {"index", "term"}.issubset(frame.columns):
        raise ValueError(f"El vocabulario {Path(path).name} debe incluir index y term.")
    indices = frame["index"].tolist()
    terms = frame["term"].tolist()
    if sorted(indices) != list(range(len(indices))):
        raise ValueError(f"El vocabulario {Path(path).name} tiene índices repetidos o discontinuos.")
    if len(set(terms)) != len(terms):
        raise ValueError(f"El vocabulario {Path(path).name} contiene términos repetidos.")
    return {term: index for index, term in zip(indices, terms)}


def _vectorizer(rep, expected_features=None):
    cache_key = (rep, expected_features)
    if cache_key in _VECTORIZER_CACHE:
        return _VECTORIZER_CACHE[cache_key]
    started = time.perf_counter()
    path, factory = REPS[rep]
    cache_path = config.VECTORIZADORES / f"inference_{rep}_{expected_features or 'auto'}.pkl"
    for candidate in (cache_path, Path(path)):
        if candidate.is_file():
            vectorizer = joblib.load(candidate)
            count = _feature_count(vectorizer)
            if expected_features is None or count == expected_features:
                _VECTORIZER_CACHE[cache_key] = vectorizer
                LOGGER.info("vectorizer_loaded representation=%s path=%s features=%s seconds=%.3f", rep, candidate, count, time.perf_counter() - started)
                return vectorizer
            LOGGER.warning("vectorizer_incompatible representation=%s path=%s features=%s expected=%s", rep, candidate, count, expected_features)
    if factory is None:
        raise FileNotFoundError(f"Falta el vectorizador FastText: {path}")
    vocab_path = VOCABULARIES.get(rep)
    vocabulary = None
    if vocab_path and Path(vocab_path).is_file():
        vocabulary = _vocabulary_from_csv(vocab_path)
    if rep == "bow" and vocabulary is not None:
        vectorizer = CountVectorizer(vocabulary=vocabulary)
        vectorizer.get_feature_names_out()
        if expected_features and len(vocabulary) != expected_features:
            raise ValueError(f"El vocabulario BoW tiene {len(vocabulary)} términos; el modelo requiere {expected_features}.")
    else:
        if not Path(config.dataset_clean).is_file():
            raise FileNotFoundError(f"Falta el dataset limpio: {config.dataset_clean}")
        frame = pd.read_csv(config.dataset_clean, usecols=["reviews"])
        vectorizer = factory()
        if vocabulary is not None and rep.startswith("tf_idf_"):
            vectorizer.set_params(vocabulary=vocabulary)
        vectorizer.fit(extractor_reviews(frame))
        if expected_features and _feature_count(vectorizer) != expected_features:
            raise ValueError(
                f"El vectorizador {rep} produce {_feature_count(vectorizer)} características; "
                f"el modelo requiere {expected_features}. Revisá su vocabulario de entrenamiento."
            )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    joblib.dump(vectorizer, temporary)
    temporary.replace(cache_path)
    _VECTORIZER_CACHE[cache_key] = vectorizer
    LOGGER.info("vectorizer_rebuilt representation=%s path=%s features=%s seconds=%.3f", rep, cache_path, _feature_count(vectorizer), time.perf_counter() - started)
    return vectorizer


def _label(value):
    if isinstance(value, str):
        return value.lower()
    index = int(value)
    return CLASS_NAMES[index] if 0 <= index < len(CLASS_NAMES) else str(value)


def available_models():
    found = []
    for root in (config.MODELS,):
        if not root.exists():
            continue
        for path in list(root.rglob("*.joblib")) + list(root.rglob("*.pkl")):
            relatives = path.relative_to(root).parts
            lower_parts = [part.lower() for part in relatives]
            # RNA result folders contain scaler artifacts, not standalone sklearn estimators.
            if "rna_results" in lower_parts or lower_parts[0] in {"rna", "rna_modelos_finales"}:
                continue
            parts = path.parts
            rep = next((key for key in REPS if key in parts), None)
            if rep is None:
                stem = path.stem.lower()
                aliases = {
                    "bow": ("bow",),
                    "tf_idf_monogram": ("tf_idf_monogram", "tfidf_monogram", "tf-idf_monograma"),
                    "tf_idf_bigram": ("tf_idf_bigram", "tfidf_bigram", "tf-idf_bigrama"),
                    "fasttext": ("fasttext",),
                }
                rep = next((key for key, names in aliases.items() if any(name in stem for name in names)), None)
            if rep:
                stem = path.stem.lower()
                if "linear_svc" in stem or "linear_svc" in lower_parts:
                    family = "LinearSVC"
                elif "svm" in lower_parts or "svm-models" in lower_parts:
                    family = "SVM"
                elif "sgd_opt" in lower_parts or stem.startswith("sgd_"):
                    family = "SGD"
                else:
                    family = root.name
                if any(part in {"sin_balancear", "not_balanced"} for part in lower_parts) or "sin_escalado" in stem:
                    variant = "Sin balancear"
                elif any(part in {"balanceado", "balanced"} for part in lower_parts) or "balanceado" in stem:
                    variant = "Balanceado"
                else:
                    variant = path.parent.name
                meta_path = path.parent / "metadata.json"
                missing = []
                if rep == "fasttext" and not Path(config.fasttext_vectorizer).is_file():
                    missing.append(f"Falta el vectorizador FastText: {config.fasttext_vectorizer}")
                found.append({
                    "id": str(path.resolve()),
                    "label": f"{family} · {rep.replace('_', ' ').upper()} · {variant}",
                    "type": "sklearn",
                    "path": path,
                    "rep": rep,
                    "meta": meta_path if meta_path.is_file() else None,
                    "missing": missing,
                })
    rna_result_roots = (config.RNA_MODELS,)
    rna_entries = {}
    for result_root in rna_result_roots:
        for meta_path in result_root.glob("rna_*_metadata_*.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                rep = {"idf-monogram": "tf_idf_monogram", "idf-bigram": "tf_idf_bigram"}.get(
                    meta["representation"], meta["representation"].replace("-", "_")
                )
                suffix = f"_{meta['phase']}_{'scaled' if meta['scaled'] else 'unscaled'}"
                model_path = result_root / f"rna_{meta['representation']}_best_model{suffix}.pt"
                scaler_path = result_root / f"rna_{meta['representation']}_scaler{suffix}.joblib"
                if rep in REPS and model_path.is_file():
                    missing = []
                    if meta["scaled"] and not scaler_path.is_file():
                        missing.append(f"Falta el escalador RNA: {scaler_path}")
                    if rep == "fasttext" and not Path(config.fasttext_vectorizer).is_file():
                        missing.append(f"Falta el vectorizador FastText: {config.fasttext_vectorizer}")
                    key = (rep, meta["phase"], bool(meta["scaled"]))
                    candidate = {"id": str(model_path.resolve()), "label": f"RNA · {rep.replace('_', ' ').upper()} · {meta['phase']} · {'escalado' if meta['scaled'] else 'sin escalar'}", "type": "rna", "path": model_path, "meta": meta_path, "rep": rep, "scaler": scaler_path, "missing": missing}
                    previous = rna_entries.get(key)
                    if previous is None or len(missing) < len(previous["missing"]):
                        rna_entries[key] = candidate
            except (OSError, ValueError, KeyError, TypeError):
                continue
    found.extend(rna_entries.values())
    return list({item["id"]: item for item in sorted(found, key=lambda item: item["label"].lower())}.values())


def _load_model(choice):
    model_id = choice["id"]
    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]
    started = time.perf_counter()
    try:
        if choice["type"] == "sklearn":
            loaded = joblib.load(choice["path"])
        else:
            metadata = json.loads(choice["meta"].read_text(encoding="utf-8"))
            checkpoint = torch.load(choice["path"], map_location="cpu", weights_only=False)
            params = metadata["parameters"]
            loaded = SentimentMLP(int(metadata["input_dim"]), tuple(params["hidden_dims"]), float(params["dropout"]))
            loaded.load_state_dict(checkpoint["model_state_dict"])
            loaded.eval()
            if checkpoint.get("selected_features") is not None:
                loaded.selected_features = checkpoint["selected_features"]
        _MODEL_CACHE[model_id] = loaded
        _MODEL_ERRORS.pop(model_id, None)
        LOGGER.info("model_loaded model=%s type=%s seconds=%.3f", choice["label"], choice["type"], time.perf_counter() - started)
        return loaded
    except Exception as error:
        _MODEL_ERRORS[model_id] = str(error)
        LOGGER.exception("model_load_failed model=%s seconds=%.3f error=%s", choice["label"], time.perf_counter() - started, error)
        raise


def loaded_model_ids():
    return set(_MODEL_CACHE)


def submit_background_task(callback, *args, task_type="inference", metadata=None, **kwargs):
    """Run model loading/inference away from Gradio's request handler."""
    job_id = uuid4().hex[:12]
    record = {
        "id": job_id,
        "kind": task_type,
        "state": "queued",
        "stage": "waiting for a background worker",
        "created": time.perf_counter(),
        "result": None,
        "error": None,
        "future": None,
        "metadata": metadata or {},
    }
    with _BACKGROUND_LOCK:
        _BACKGROUND_JOBS[job_id] = record

    def run():
        _JOB_CONTEXT.job_id = job_id
        with _BACKGROUND_LOCK:
            record["state"] = "running"
            record["stage"] = "starting"
        LOGGER.info("background_job_started job=%s kind=%s", job_id, task_type)
        try:
            result = callback(*args, **kwargs)
            with _BACKGROUND_LOCK:
                record["result"] = result
                record["state"] = "completed"
                record["stage"] = "completed"
            LOGGER.info("background_job_completed job=%s kind=%s seconds=%.3f", job_id, task_type, time.perf_counter() - record["created"])
        except Exception as error:
            with _BACKGROUND_LOCK:
                record["error"] = str(error)
                record["state"] = "failed"
                record["stage"] = "failed"
            LOGGER.exception("background_job_failed job=%s kind=%s seconds=%.3f error=%s", job_id, task_type, time.perf_counter() - record["created"], error)
        finally:
            _JOB_CONTEXT.job_id = None

    with _BACKGROUND_LOCK:
        future = _BACKGROUND_EXECUTOR.submit(run)
        record["future"] = future
    LOGGER.info("background_job_queued job=%s kind=%s", job_id, task_type)
    return job_id


def background_job_status(job_id):
    with _BACKGROUND_LOCK:
        record = _BACKGROUND_JOBS.get(job_id)
        if record is None:
            return None
        return {
            "id": record["id"],
            "kind": record["kind"],
            "state": record["state"],
            "stage": record["stage"],
            "elapsed": time.perf_counter() - record["created"],
            "result": record["result"],
            "error": record["error"],
            "metadata": record["metadata"],
        }


def forget_background_job(job_id):
    with _BACKGROUND_LOCK:
        _BACKGROUND_JOBS.pop(job_id, None)


def render_models_status():
    models = available_models()
    if not models:
        return (
            "<div class='empty-state'>No se detectaron archivos de modelos compatibles.</div>"
            f"<p class='worker-meta'>Actualizado: {datetime.now():%d/%m/%Y %H:%M:%S}</p>"
        )
    cards = []
    for item in models:
        error = _MODEL_ERRORS.get(item["id"])
        if item["id"] in _MODEL_CACHE and error:
            state, state_class, detail = "Cargado · último intento fallido", "off", escape(error)
        elif item["id"] in _MODEL_CACHE:
            state, state_class, detail = "Cargado en memoria", "on", "Listo para inferir en esta sesión."
        elif error:
            state, state_class, detail = "Error de carga", "off", escape(error)
        elif item.get("missing"):
            state, state_class, detail = "Incompleto", "off", escape("; ".join(item["missing"]))
        else:
            state, state_class, detail = "Disponible, aún no cargado", "off", "Se carga al realizar la primera inferencia."
        cards.append("<div class='worker-row'><div><div class='worker-name'>" + escape(item["label"]) +
                     "</div><div class='worker-meta'>" + detail +
                     "</div></div><span class='worker-pill " + state_class + "'>" + state + "</span></div>")
    return (
        "<div class='soft-card'>" + "<hr style='border:0;border-top:1px solid #f0edf5;margin:16px 0'>".join(cards) + "</div>"
        + f"<p class='worker-meta'>Actualizado: {datetime.now():%d/%m/%Y %H:%M:%S}</p>"
    )


def infer(review, model_id):
    trace = f"inf-{time.time_ns()}"
    started = time.perf_counter()
    review = str(review or "").strip()
    choice = next((item for item in available_models() if item["id"] == model_id), None)
    if choice is None:
        LOGGER.error("inference_rejected trace=%s model_id=%s reason=model_not_available", trace, model_id)
        raise ValueError("El modelo seleccionado ya no está disponible. Actualizá la pantalla o seleccioná otro motor.")
    job_id = getattr(_JOB_CONTEXT, "job_id", None)
    LOGGER.info("inference_started trace=%s job=%s model=%s chars=%d", trace, job_id, choice["label"], len(review))
    try:
        if not review:
            _MODEL_ERRORS.pop(choice["id"], None)
            raise ValueError("Escribí una reseña para analizar.")
        if choice.get("missing"):
            raise FileNotFoundError("; ".join(choice["missing"]))
        with _logged_stage("model_load", trace):
            model = _load_model(choice)
        if choice["type"] == "rna":
            metadata = json.loads(choice["meta"].read_text(encoding="utf-8"))
            expected_features = int(metadata.get("original_input_dim", metadata["input_dim"]))
        else:
            expected_features = getattr(model, "n_features_in_", None)
            if expected_features is None and choice.get("meta"):
                metadata = json.loads(choice["meta"].read_text(encoding="utf-8"))
                expected_features = metadata.get("input", {}).get("n_features")
            expected_features = int(expected_features) if expected_features is not None else None
        with _logged_stage("vectorizer_prepare", trace):
            vectorizer = _vectorizer(choice["rep"], expected_features)
        with _logged_stage("text_vectorization", trace):
            clean = extractor_reviews(pd.DataFrame({"reviews": [review]}))
            features = vectorizer.transform(clean)
            LOGGER.info("inference_vectorized trace=%s shape=%s", trace, features.shape)
        with _logged_stage("prediction", trace):
            if choice["type"] == "sklearn":
                prediction = _label(model.predict(features)[0])
                if hasattr(model, "predict_proba"):
                    raw = model.predict_proba(features)[0]
                    probabilities = {_label(cls): float(value) for cls, value in zip(model.classes_, raw)}
                elif hasattr(model, "decision_function"):
                    scores = np.asarray(model.decision_function(features)).reshape(1, -1)[0]
                    raw = np.exp(scores - scores.max())
                    probabilities = {_label(cls): float(value) for cls, value in zip(model.classes_, raw / raw.sum())}
                else:
                    probabilities = {}
            else:
                if hasattr(model, "selected_features"):
                    features = features[:, model.selected_features]
                metadata = json.loads(choice["meta"].read_text(encoding="utf-8"))
                if features.shape[1] != int(metadata["input_dim"]):
                    raise ValueError(f"Dimensión del vectorizador incompatible: {features.shape[1]} vs {metadata['input_dim']}.")
                if metadata.get("scaled"):
                    features = joblib.load(choice["scaler"]).transform(features)
                values = features.toarray() if hasattr(features, "toarray") else np.asarray(features)
                with torch.inference_mode():
                    raw = torch.softmax(model(torch.tensor(values, dtype=torch.float32)), dim=1)[0].numpy()
                probabilities = {CLASS_NAMES[i]: float(value) for i, value in enumerate(raw)}
                prediction = CLASS_NAMES[int(np.argmax(raw))]
        for key in CLASS_NAMES:
            probabilities.setdefault(key, 0.0)
        _MODEL_ERRORS.pop(choice["id"], None)
        LOGGER.info("inference_predicted trace=%s model=%s label=%s", trace, choice["label"], prediction)
        LOGGER.info("inference_completed trace=%s model=%s total_seconds=%.3f", trace, choice["label"], time.perf_counter() - started)
        return {"prediction": prediction, "probabilities": probabilities}
    except Exception as error:
        if review:
            _MODEL_ERRORS[choice["id"]] = str(error)
        LOGGER.exception("inference_failed trace=%s model=%s total_seconds=%.3f error=%s", trace, choice["label"], time.perf_counter() - started, error)
        raise


def motor(vectorizador, entrada, modelo):
    frame = pd.DataFrame({"reviews": [entrada]}) if isinstance(entrada, str) else entrada.copy()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("La entrada debe ser un string o un DataFrame")
    matrix = vectorizador.transform(extractor_reviews(frame))
    predictions = modelo.predict(matrix)
    return {"texto": frame, "prediccion": predictions[0] if isinstance(entrada, str) else predictions.tolist(), "probabilidades": None}


def main():
    models = available_models()
    if not models:
        print("No hay modelos disponibles.")
        return 1
    for i, item in enumerate(models, 1):
        print(f"({i}) {item['label']}")
    try:
        choice = models[int(input("Modelo: ")) - 1]
        print(infer(input("Reseña en inglés: "), choice["id"]))
    except (ValueError, IndexError, OSError) as error:
        print(f"No se pudo inferir: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
