"""Recover missing inference scalers for already-trained scaled RNA models.

This recreates only the StandardScaler fitted by the historical training run.
It does not train or modify any neural-network weights.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config
from training.data import load_sentiment_labels


MATRICES = {
    "bow": config.bow_vect,
    "idf-monogram": config.idf_monogram,
    "idf-bigram": config.idf_bigram,
    "fasttext": config.fasttext_embeddings,
}
RESULT_ROOTS = (
    config.RNA_MODELS,
)


def _verify_signature(metadata: dict, matrix_path: Path, *, allow_regenerated_fasttext=False) -> None:
    signature = metadata["input_signature"]
    dataset_stat = config.dataset_clean.stat()
    matrix_stat = matrix_path.stat()
    if (dataset_stat.st_size, dataset_stat.st_mtime_ns) != tuple(signature["dataset"][1:3]):
        raise RuntimeError(
            f"El dataset actual no coincide con el usado para entrenar {metadata['representation']}. "
            "No se puede reconstruir su scaler con seguridad."
        )
    recorded_matrix = tuple(signature["embedding"][1:3])
    current_matrix = (matrix_stat.st_size, matrix_stat.st_mtime_ns)
    same_size_regenerated_fasttext = (
        allow_regenerated_fasttext
        and metadata["representation"] == "fasttext"
        and current_matrix[0] == recorded_matrix[0]
    )
    if current_matrix != recorded_matrix and not same_size_regenerated_fasttext:
        raise RuntimeError(
            f"La matriz actual no coincide con la usada para entrenar {metadata['representation']}. "
            "No se puede reconstruir su scaler con seguridad."
        )
    if same_size_regenerated_fasttext and current_matrix != recorded_matrix:
        print(
            "AVISO FastText: la matriz se regeneró (cambió su fecha), pero conserva el tamaño "
            "registrado; se validará contra la matriz guardada en ft_vect.pkl."
        )


def _verify_fasttext_vectorizer(matrix) -> None:
    vectorizer_path = Path(config.fasttext_vectorizer)
    if not vectorizer_path.is_file():
        raise FileNotFoundError(f"Falta el vectorizador FastText: {vectorizer_path}")
    vectorizer = joblib.load(vectorizer_path)
    cached_matrix = getattr(vectorizer, "matriz_reseñas_", None)
    if cached_matrix is None or cached_matrix.shape != matrix.shape:
        raise RuntimeError("ft_vect.pkl no contiene la misma matriz de reseñas que fasttext_embeddings.npz.")
    difference = (cached_matrix.tocsr() - matrix).tocsr()
    difference.eliminate_zeros()
    if difference.nnz:
        raise RuntimeError(
            "La matriz de ft_vect.pkl difiere de fasttext_embeddings.npz; no se puede "
            "confirmar que corresponda a la representación usada por las RNA."
        )


def _selected_columns(checkpoint: dict):
    selected = checkpoint.get("selected_features")
    if torch.is_tensor(selected):
        selected = selected.detach().cpu().numpy()
    return None if selected is None else np.asarray(selected, dtype=np.int64)


def _atomic_dump(scaler, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=target.stem + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        joblib.dump(scaler, temp_name)
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _save_completion_record(path: Path, scaler_path: Path) -> None:
    if not path.is_file():
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    record.setdefault("outputs", {})["scaler"] = str(scaler_path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def recover(*, overwrite: bool = False, include_fasttext: bool = False) -> int:
    labels = load_sentiment_labels(config.dataset_clean, as_indices=True)
    created = 0
    found = 0

    for root in RESULT_ROOTS:
        if not root.is_dir():
            continue
        for metadata_path in sorted(root.glob("rna_*_metadata_*_scaled.json")):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            rep = metadata.get("representation")
            if rep == "fasttext" and not include_fasttext:
                continue
            if rep not in MATRICES:
                continue

            phase = metadata["phase"]
            suffix = f"{phase}_scaled"
            model_path = root / f"rna_{rep}_best_model_{suffix}.pt"
            scaler_path = root / f"rna_{rep}_scaler_{suffix}.joblib"
            complete_path = root / f"rna_{rep}_complete_{suffix}.json"
            if not model_path.is_file():
                raise FileNotFoundError(f"Faltan los pesos RNA: {model_path}")

            _verify_signature(
                metadata,
                MATRICES[rep],
                allow_regenerated_fasttext=include_fasttext,
            )
            matrix = load_npz(MATRICES[rep]).tocsr()
            if rep == "fasttext":
                _verify_fasttext_vectorizer(matrix)
            if matrix.shape[0] != len(labels) or matrix.shape[0] != int(metadata["rows"]):
                raise RuntimeError(f"Filas incompatibles entre etiquetas y matriz para {metadata_path}.")

            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
            selected = _selected_columns(checkpoint)
            features = matrix if selected is None else matrix[:, selected]
            if features.shape[1] != int(metadata["input_dim"]):
                raise RuntimeError(
                    f"Dimensión incompatible para {model_path}: matriz={features.shape[1]}, "
                    f"modelo={metadata['input_dim']}."
                )

            found += 1
            if scaler_path.is_file() and not overwrite:
                existing = joblib.load(scaler_path)
                if int(existing.n_features_in_) != int(metadata["input_dim"]):
                    raise RuntimeError(f"El scaler existente no coincide con el modelo: {scaler_path}")
                _save_completion_record(complete_path, scaler_path)
                print(f"YA EXISTE {rep} {phase}: {scaler_path}")
                continue

            trainval_indices, _ = train_test_split(
                np.arange(len(labels)), test_size=0.20, shuffle=True,
                stratify=labels, random_state=102,
            )
            train_indices, _ = train_test_split(
                trainval_indices, test_size=0.10, shuffle=True,
                stratify=labels[trainval_indices],
                random_state=int(metadata["parameters"]["seed"]),
            )
            scaler = StandardScaler(with_mean=False).fit(features[train_indices])
            _atomic_dump(scaler, scaler_path)
            loaded = joblib.load(scaler_path)
            if int(loaded.n_features_in_) != int(metadata["input_dim"]):
                raise RuntimeError(f"El scaler guardado no coincide con el modelo: {scaler_path}")
            _save_completion_record(complete_path, scaler_path)
            created += 1
            print(f"RECUPERADO {rep} {phase}: {scaler_path}")

    if not found:
        raise FileNotFoundError("No se encontraron RNA escaladas BoW/TF-IDF para recuperar.")
    print(f"Scalers creados: {created}; modelos revisados: {found}.")
    return created


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruye los scalers faltantes de las RNA BoW/TF-IDF sin reentrenar sus pesos."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Regenera también scalers ya existentes después de validarlos con los metadatos.",
    )
    parser.add_argument(
        "--include-fasttext", action="store_true",
        help="Incluye FastText si la matriz regenerada conserva el tamaño original y coincide con ft_vect.pkl.",
    )
    args = parser.parse_args(argv)
    recover(overwrite=args.overwrite, include_fasttext=args.include_fasttext)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
