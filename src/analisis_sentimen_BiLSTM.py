from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    LSTM,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    Embedding,
    GlobalMaxPooling1D,
    Input,
    MaxPooling1D,
    SpatialDropout1D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.regularizers import l2

LABEL_ORDER = ["negatif", "netral", "positif"]
NEGATION_WORDS = {"tidak", "kurang", "jangan", "belum", "bukan", "tak"}
RESOURCE_DIR = Path(__file__).resolve().parent / "resources"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    display_name: str
    model_variant: str
    test_size: float
    validation_fraction: float
    max_vocab: int
    max_len: int
    embedding_dim: int
    batch_size: int
    epochs: int
    learning_rate: float
    spatial_dropout: float
    dropout: float
    dense_units: int
    lstm_units_first: int
    lstm_units_second: int
    l2_value: float = 0.0
    conv_filters: int = 128
    conv_kernel_size: int = 5
    patience: int = 4
    loss_name: str = "cross_entropy"
    oversample_target_ratio: float = 0.0
    use_class_weight: bool = True


@dataclass
class ExperimentResult:
    name: str
    display_name: str
    model_variant: str
    split_train_test: str
    train_size: int
    train_size_after_sampling: int
    validation_size: int
    test_size: int
    train_accuracy: float
    validation_accuracy: float
    test_accuracy: float
    train_loss: float
    validation_loss: float
    test_loss: float
    macro_f1: float
    accuracy_gap: float
    class_weight_used: bool
    imbalance_ratio: float
    overfit_flag: bool
    loss_name: str
    oversample_target_ratio: float
    history_plot: str
    report_path: str
    config_path: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih model analisis sentimen Play Store dengan beberapa eksperimen."
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Path dataset final hasil scraping.",
    )
    parser.add_argument(
        "--experiment",
        choices=["all", "exp1_bilstm_80_20", "exp2_bilstm_70_30", "exp3_cnn_bilstm_80_20"],
        default="all",
        help="Eksperimen yang dijalankan.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Folder penyimpanan plot, ringkasan, dan laporan evaluasi.",
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Folder penyimpanan model terbaik dan artefak inference.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Seed agar hasil eksperimen reproducible.",
    )
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def resolve_data_path(raw_data_path: Optional[str]) -> Path:
    if raw_data_path:
        return Path(raw_data_path)

    processed_dir = Path("data/processed")
    candidate_patterns = ["*_dedup_full.csv", "*_final.csv"]
    for pattern in candidate_patterns:
        candidates = sorted(
            processed_dir.glob(pattern),
            key=lambda current_path: current_path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            selected_path = candidates[0]
            print(f"[*] Dataset default dipilih otomatis: {selected_path}")
            return selected_path

    raise FileNotFoundError(
        "Tidak ada dataset terproses yang ditemukan di data/processed. "
        "Jalankan scraper terlebih dahulu atau isi --data-path secara manual."
    )


def label_from_rating(score: int) -> str:
    if score <= 2:
        return "negatif"
    if score == 3:
        return "netral"
    return "positif"


def load_slang_map() -> Dict[str, str]:
    slang_path = RESOURCE_DIR / "slang_map.json"
    return json.loads(slang_path.read_text(encoding="utf-8"))


def load_stopwords() -> set[str]:
    stopword_path = RESOURCE_DIR / "stopwords_id.txt"
    stopwords = {
        line.strip()
        for line in stopword_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    return stopwords - NEGATION_WORDS


def compress_repeated_characters(text: str) -> str:
    return re.sub(r"([a-z])\1{2,}", r"\1", text)


def clean_text(text: str, slang_map: Dict[str, str], stopwords: set[str]) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = compress_repeated_characters(text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    normalized_tokens: List[str] = []
    for token in text.split():
        normalized_phrase = slang_map.get(token, token)
        for normalized_token in normalized_phrase.split():
            if normalized_token in stopwords and normalized_token not in NEGATION_WORDS:
                continue
            normalized_tokens.append(normalized_token)

    return " ".join(normalized_tokens)


def load_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_path}")

    df = pd.read_csv(data_path)
    if "teks" not in df.columns and "content" in df.columns:
        df = df.rename(columns={"content": "teks"})
    if "rating" not in df.columns and "score" in df.columns:
        df = df.rename(columns={"score": "rating"})
    if "label" not in df.columns and "rating" in df.columns:
        numeric_rating = pd.to_numeric(df["rating"], errors="coerce")
        df["label"] = numeric_rating.apply(
            lambda value: label_from_rating(int(value)) if pd.notna(value) else None
        )

    required_columns = {"teks", "rating", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing_columns_string = ", ".join(sorted(missing_columns))
        raise ValueError(f"Kolom wajib dataset tidak lengkap: {missing_columns_string}")

    df["teks"] = df["teks"].fillna("").astype(str)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["label"] = df["label"].fillna("").astype(str).str.lower().str.strip()
    df = df.dropna(subset=["rating"]).copy()
    df["rating"] = df["rating"].astype(int)
    df = df[df["label"].isin(LABEL_ORDER)].copy()
    return df.reset_index(drop=True)


def preprocess_dataframe(
    df: pd.DataFrame, slang_map: Dict[str, str], stopwords: set[str]
) -> pd.DataFrame:
    processed_df = df.copy()
    processed_df["teks_bersih"] = processed_df["teks"].apply(
        lambda value: clean_text(value, slang_map, stopwords)
    )

    before_drop_empty = len(processed_df)
    processed_df = processed_df[processed_df["teks_bersih"].astype(bool)].copy()
    empty_removed = before_drop_empty - len(processed_df)
    if empty_removed:
        print(f"[*] Menghapus {empty_removed} baris karena teks bersih kosong.")

    before_drop_duplicates = len(processed_df)
    processed_df = processed_df.drop_duplicates(subset=["teks_bersih"]).reset_index(drop=True)
    duplicate_removed = before_drop_duplicates - len(processed_df)
    if duplicate_removed:
        print(f"[*] Menghapus {duplicate_removed} duplikasi setelah preprocessing.")

    return processed_df


def safe_train_test_split(
    *arrays,
    test_size: float,
    random_state: int,
    stratify_values: Optional[Iterable],
    split_name: str,
):
    try:
        return train_test_split(
            *arrays,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_values,
        )
    except ValueError as error:
        print(
            f"[!] Split stratified untuk {split_name} gagal ({error}). "
            "Fallback ke split tanpa stratify."
        )
        return train_test_split(
            *arrays,
            test_size=test_size,
            random_state=random_state,
            stratify=None,
        )


def encode_and_split_dataset(
    df: pd.DataFrame, label_encoder: LabelEncoder, config: ExperimentConfig, random_state: int
) -> Dict[str, np.ndarray]:
    encoded_labels = label_encoder.transform(df["label"])
    train_texts, test_texts, train_labels, test_labels = safe_train_test_split(
        df["teks_bersih"].to_numpy(),
        encoded_labels,
        test_size=config.test_size,
        random_state=random_state,
        stratify_values=encoded_labels,
        split_name=f"{config.name}-train-test",
    )
    train_texts, val_texts, train_labels, val_labels = safe_train_test_split(
        train_texts,
        train_labels,
        test_size=config.validation_fraction,
        random_state=random_state,
        stratify_values=train_labels,
        split_name=f"{config.name}-train-val",
    )
    return {
        "train_texts": train_texts,
        "val_texts": val_texts,
        "test_texts": test_texts,
        "train_labels": np.asarray(train_labels),
        "val_labels": np.asarray(val_labels),
        "test_labels": np.asarray(test_labels),
    }


def prepare_sequences(
    train_texts: np.ndarray,
    val_texts: np.ndarray,
    test_texts: np.ndarray,
    max_vocab: int,
    max_len: int,
) -> tuple[Tokenizer, np.ndarray, np.ndarray, np.ndarray]:
    tokenizer = Tokenizer(num_words=max_vocab, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts.tolist())

    train_sequences = tokenizer.texts_to_sequences(train_texts.tolist())
    val_sequences = tokenizer.texts_to_sequences(val_texts.tolist())
    test_sequences = tokenizer.texts_to_sequences(test_texts.tolist())

    train_padded = pad_sequences(
        train_sequences, maxlen=max_len, padding="post", truncating="post"
    )
    val_padded = pad_sequences(
        val_sequences, maxlen=max_len, padding="post", truncating="post"
    )
    test_padded = pad_sequences(
        test_sequences, maxlen=max_len, padding="post", truncating="post"
    )
    return tokenizer, train_padded, val_padded, test_padded


def compute_class_weights_if_needed(
    y_train: np.ndarray, threshold: float = 1.2
) -> tuple[Optional[Dict[int, float]], bool, float]:
    class_counts = np.bincount(y_train)
    valid_counts = class_counts[class_counts > 0]
    if len(valid_counts) == 0:
        return None, False, 1.0

    imbalance_ratio = float(valid_counts.max() / valid_counts.min())
    if imbalance_ratio < threshold:
        return None, False, imbalance_ratio

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(label): float(weight) for label, weight in zip(classes, weights)}
    return class_weight, True, imbalance_ratio


def oversample_training_data(
    train_texts: np.ndarray,
    train_labels: np.ndarray,
    target_ratio: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    training_df = pd.DataFrame({"teks": train_texts, "label": train_labels})
    label_counts = training_df["label"].value_counts()
    majority_count = int(label_counts.max())
    desired_minority_count = max(1, int(round(majority_count * target_ratio)))

    balanced_parts = []
    for label, count in label_counts.items():
        target_count = max(int(count), desired_minority_count)
        current_df = training_df[training_df["label"] == label]
        sampled_df = current_df.sample(
            n=target_count,
            replace=len(current_df) < target_count,
            random_state=random_state,
        )
        balanced_parts.append(sampled_df)

    balanced_df = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )
    return balanced_df["teks"].to_numpy(), balanced_df["label"].to_numpy()


def build_loss(config: ExperimentConfig, base_class_weight: Optional[Dict[int, float]]):
    if config.loss_name != "focal":
        return "sparse_categorical_crossentropy"

    alpha_values = None
    if base_class_weight:
        max_label = max(base_class_weight)
        alpha_values = [float(base_class_weight.get(index, 1.0)) for index in range(max_label + 1)]
        mean_alpha = sum(alpha_values) / len(alpha_values)
        alpha_values = [value / mean_alpha for value in alpha_values]

    def focal_loss(y_true, y_pred):
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred_clipped = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon(),
        )
        y_true_one_hot = tf.one_hot(y_true_int, depth=tf.shape(y_pred_clipped)[-1])
        cross_entropy = -y_true_one_hot * tf.math.log(y_pred_clipped)
        focal_weight = tf.pow(1.0 - y_pred_clipped, 2.0)
        loss_tensor = focal_weight * cross_entropy

        if alpha_values is not None:
            alpha_tensor = tf.constant(alpha_values, dtype=tf.float32)
            loss_tensor = loss_tensor * alpha_tensor

        return tf.reduce_sum(loss_tensor, axis=1)

    return focal_loss


def build_bilstm_model(
    config: ExperimentConfig, num_classes: int, loss_function
) -> tf.keras.Model:
    regularizer = l2(config.l2_value) if config.l2_value > 0 else None
    model = Sequential(
        [
            Input(shape=(config.max_len,)),
            Embedding(config.max_vocab, config.embedding_dim, trainable=True),
            SpatialDropout1D(config.spatial_dropout),
            Bidirectional(
                LSTM(
                    config.lstm_units_first,
                    return_sequences=True,
                    kernel_regularizer=regularizer,
                    recurrent_regularizer=regularizer,
                )
            ),
            Dropout(config.dropout),
            Bidirectional(
                LSTM(
                    config.lstm_units_second,
                    kernel_regularizer=regularizer,
                    recurrent_regularizer=regularizer,
                )
            ),
            Dropout(config.dropout),
            Dense(config.dense_units, activation="relu", kernel_regularizer=regularizer),
            Dropout(config.dropout),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        loss=loss_function,
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        metrics=["accuracy"],
    )
    return model


def build_cnn_bilstm_model(
    config: ExperimentConfig, num_classes: int, loss_function
) -> tf.keras.Model:
    model = Sequential(
        [
            Input(shape=(config.max_len,)),
            Embedding(config.max_vocab, config.embedding_dim, trainable=True),
            SpatialDropout1D(config.spatial_dropout),
            Conv1D(config.conv_filters, config.conv_kernel_size, activation="relu"),
            MaxPooling1D(pool_size=2),
            Bidirectional(LSTM(config.lstm_units_first, return_sequences=True)),
            Dropout(config.dropout),
            GlobalMaxPooling1D(),
            Dense(config.dense_units, activation="relu"),
            Dropout(config.dropout),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        loss=loss_function,
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        metrics=["accuracy"],
    )
    return model


def build_model(
    config: ExperimentConfig, num_classes: int, loss_function
) -> tf.keras.Model:
    if config.model_variant == "cnn_bilstm":
        return build_cnn_bilstm_model(config, num_classes, loss_function)
    return build_bilstm_model(config, num_classes, loss_function)


def create_experiment_configs() -> List[ExperimentConfig]:
    return [
        ExperimentConfig(
            name="exp1_bilstm_80_20",
            display_name="Eksperimen 1 - BiLSTM 80/20",
            model_variant="bilstm",
            test_size=0.2,
            validation_fraction=0.1,
            max_vocab=20000,
            max_len=80,
            embedding_dim=128,
            batch_size=64,
            epochs=12,
            learning_rate=0.001,
            spatial_dropout=0.2,
            dropout=0.3,
            dense_units=64,
            lstm_units_first=64,
            lstm_units_second=32,
        ),
        ExperimentConfig(
            name="exp2_bilstm_70_30",
            display_name="Eksperimen 2 - BiLSTM Reguler 70/30",
            model_variant="bilstm",
            test_size=0.3,
            validation_fraction=0.1,
            max_vocab=20000,
            max_len=80,
            embedding_dim=128,
            batch_size=64,
            epochs=15,
            learning_rate=0.0007,
            spatial_dropout=0.35,
            dropout=0.45,
            dense_units=64,
            lstm_units_first=96,
            lstm_units_second=48,
            l2_value=1e-4,
            patience=5,
        ),
        ExperimentConfig(
            name="exp3_cnn_bilstm_80_20",
            display_name="Eksperimen 3 - CNN + BiLSTM 80/20",
            model_variant="cnn_bilstm",
            test_size=0.2,
            validation_fraction=0.1,
            max_vocab=20000,
            max_len=80,
            embedding_dim=128,
            batch_size=64,
            epochs=12,
            learning_rate=0.0008,
            spatial_dropout=0.3,
            dropout=0.35,
            dense_units=64,
            lstm_units_first=64,
            lstm_units_second=32,
            conv_filters=128,
            conv_kernel_size=5,
            use_class_weight=False,
        ),
    ]


def plot_training_history(history: tf.keras.callbacks.History, output_path: Path) -> None:
    history_dict = history.history
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history_dict.get("accuracy", []), label="Train Accuracy")
    plt.plot(history_dict.get("val_accuracy", []), label="Validation Accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Nilai")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history_dict.get("loss", []), label="Train Loss")
    plt.plot(history_dict.get("val_loss", []), label="Validation Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Nilai")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_text_file(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def train_single_experiment(
    df: pd.DataFrame,
    label_encoder: LabelEncoder,
    config: ExperimentConfig,
    output_dir: Path,
    random_state: int,
) -> tuple[ExperimentResult, tf.keras.Model, Tokenizer]:
    print(f"\n=== {config.display_name} ===")
    split_data = encode_and_split_dataset(df, label_encoder, config, random_state)
    original_train_size = len(split_data["train_texts"])
    base_class_weight, _, base_imbalance_ratio = compute_class_weights_if_needed(
        split_data["train_labels"]
    )

    if config.oversample_target_ratio > 0:
        oversampled_texts, oversampled_labels = oversample_training_data(
            train_texts=split_data["train_texts"],
            train_labels=split_data["train_labels"],
            target_ratio=config.oversample_target_ratio,
            random_state=random_state,
        )
        split_data["train_texts"] = oversampled_texts
        split_data["train_labels"] = oversampled_labels

    tokenizer, train_padded, val_padded, test_padded = prepare_sequences(
        train_texts=split_data["train_texts"],
        val_texts=split_data["val_texts"],
        test_texts=split_data["test_texts"],
        max_vocab=config.max_vocab,
        max_len=config.max_len,
    )
    class_weight, class_weight_used, imbalance_ratio = compute_class_weights_if_needed(
        split_data["train_labels"]
    )
    if not config.use_class_weight:
        class_weight = None
        class_weight_used = False
    loss_function = build_loss(config, base_class_weight)

    print(f"[*] Jumlah data train      : {original_train_size}")
    print(f"[*] Train setelah sampling : {len(split_data['train_texts'])}")
    print(f"[*] Jumlah data validasi   : {len(split_data['val_texts'])}")
    print(f"[*] Jumlah data test       : {len(split_data['test_texts'])}")
    print(f"[*] Rasio imbalance awal   : {base_imbalance_ratio:.4f}")
    print(f"[*] Rasio imbalance train  : {imbalance_ratio:.4f}")
    print(f"[*] Loss function         : {config.loss_name}")
    print(f"[*] Oversample ratio      : {config.oversample_target_ratio:.2f}")
    print(f"[*] Class weight dipakai   : {'ya' if class_weight_used else 'tidak'}")
    if class_weight:
        print(f"[*] Nilai class weight     : {class_weight}")

    model = build_model(
        config,
        num_classes=len(label_encoder.classes_),
        loss_function=loss_function,
    )
    model.summary(print_fn=lambda line: print(f"    {line}"))

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=config.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_padded,
        split_data["train_labels"],
        validation_data=(val_padded, split_data["val_labels"]),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
    )

    train_loss, train_accuracy = model.evaluate(
        train_padded, split_data["train_labels"], verbose=0
    )
    validation_loss, validation_accuracy = model.evaluate(
        val_padded, split_data["val_labels"], verbose=0
    )
    test_loss, test_accuracy = model.evaluate(
        test_padded, split_data["test_labels"], verbose=0
    )

    predicted_probabilities = model.predict(test_padded, verbose=0)
    predicted_labels = np.argmax(predicted_probabilities, axis=1)
    macro_f1 = f1_score(split_data["test_labels"], predicted_labels, average="macro")
    test_accuracy_sklearn = accuracy_score(split_data["test_labels"], predicted_labels)
    report_text = classification_report(
        split_data["test_labels"],
        predicted_labels,
        target_names=label_encoder.classes_,
        zero_division=0,
    )

    accuracy_gap = float(train_accuracy - test_accuracy)
    overfit_flag = (train_accuracy > 0.95 and test_accuracy < 0.85) or (accuracy_gap > 0.1)

    experiment_dir = output_dir / "experiments"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    history_plot_path = experiment_dir / f"{config.name}_history.png"
    report_path = experiment_dir / f"{config.name}_classification_report.txt"
    config_path = experiment_dir / f"{config.name}_config.json"

    plot_training_history(history, history_plot_path)
    save_text_file(report_path, report_text)
    config_path.write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n--- Evaluasi Eksperimen ---")
    print(f"Akurasi Training : {train_accuracy:.4f} ({train_accuracy * 100:.2f}%)")
    print(f"Akurasi Validasi : {validation_accuracy:.4f} ({validation_accuracy * 100:.2f}%)")
    print(f"Akurasi Testing  : {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    print(f"Macro F1 Score   : {macro_f1:.4f}")
    print(f"Gap Train-Test   : {accuracy_gap:.4f}")
    print(f"Akurasi sklearn  : {test_accuracy_sklearn:.4f}")
    print("\nLaporan Klasifikasi:")
    print(report_text)

    result = ExperimentResult(
        name=config.name,
        display_name=config.display_name,
        model_variant=config.model_variant,
        split_train_test=f"{int((1 - config.test_size) * 100)}/{int(config.test_size * 100)}",
        train_size=original_train_size,
        train_size_after_sampling=len(split_data["train_texts"]),
        validation_size=len(split_data["val_texts"]),
        test_size=len(split_data["test_texts"]),
        train_accuracy=float(train_accuracy),
        validation_accuracy=float(validation_accuracy),
        test_accuracy=float(test_accuracy),
        train_loss=float(train_loss),
        validation_loss=float(validation_loss),
        test_loss=float(test_loss),
        macro_f1=float(macro_f1),
        accuracy_gap=accuracy_gap,
        class_weight_used=class_weight_used,
        imbalance_ratio=imbalance_ratio,
        overfit_flag=overfit_flag,
        loss_name=config.loss_name,
        oversample_target_ratio=config.oversample_target_ratio,
        history_plot=str(history_plot_path),
        report_path=str(report_path),
        config_path=str(config_path),
    )
    return result, model, tokenizer


def is_better_result(candidate: ExperimentResult, current_best: Optional[ExperimentResult]) -> bool:
    if current_best is None:
        return True
    candidate_rank = (
        candidate.test_accuracy,
        -candidate.accuracy_gap,
        candidate.macro_f1,
    )
    current_rank = (
        current_best.test_accuracy,
        -current_best.accuracy_gap,
        current_best.macro_f1,
    )
    return candidate_rank > current_rank


def save_best_artifacts(
    model: tf.keras.Model,
    tokenizer: Tokenizer,
    label_encoder: LabelEncoder,
    config: ExperimentConfig,
    result: ExperimentResult,
    model_dir: Path,
    output_dir: Path,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "sentiment_model_best.keras"
    tokenizer_path = model_dir / "tokenizer_best.pkl"
    label_encoder_path = model_dir / "label_encoder_best.pkl"
    metadata_path = output_dir / "best_model_summary.json"

    model.save(model_path)
    with tokenizer_path.open("wb") as tokenizer_file:
        pickle.dump(tokenizer, tokenizer_file)
    with label_encoder_path.open("wb") as label_encoder_file:
        pickle.dump(label_encoder, label_encoder_file)

    metadata = {
        "best_experiment": result.name,
        "display_name": result.display_name,
        "model_variant": result.model_variant,
        "max_len": config.max_len,
        "max_vocab": config.max_vocab,
        "embedding_dim": config.embedding_dim,
        "labels": label_encoder.classes_.tolist(),
        "metrics": asdict(result),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_experiment_summary(results: List[ExperimentResult], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "metrics_ringkasan_eksperimen.csv"
    summary_df = pd.DataFrame([asdict(result) for result in results])
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    return summary_path


def predict_sentiment(
    model: tf.keras.Model,
    tokenizer: Tokenizer,
    label_encoder: LabelEncoder,
    text: str,
    max_len: int,
    slang_map: Dict[str, str],
    stopwords: set[str],
) -> str:
    cleaned_text = clean_text(text, slang_map, stopwords)
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(
        sequence,
        maxlen=max_len,
        padding="post",
        truncating="post",
    )
    probabilities = model.predict(padded_sequence, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]

    print(f"Teks Input  : '{text}'")
    print(f"Teks Bersih : '{cleaned_text}'")
    print(
        f"Prediksi    : {predicted_label.upper()} "
        f"(Probabilitas: {np.max(probabilities) * 100:.2f}%)\n"
    )
    return predicted_label


def run_demo_inference(
    model: tf.keras.Model,
    tokenizer: Tokenizer,
    label_encoder: LabelEncoder,
    config: ExperimentConfig,
    slang_map: Dict[str, str],
    stopwords: set[str],
) -> None:
    print("\n--- Uji Coba Inference ---")
    demo_texts = [
        "Wah, pelayanan toko ini sangat memuaskan, pengiriman juga cepat sekali!",
        "Barangnya rusak pas nyampe, adminnya di chat gak balas. Nyesel beli di sini.",
        "Paket sudah diterima sesuai pesanan, standar saja.",
    ]
    for text in demo_texts:
        predict_sentiment(
            model=model,
            tokenizer=tokenizer,
            label_encoder=label_encoder,
            text=text,
            max_len=config.max_len,
            slang_map=slang_map,
            stopwords=stopwords,
        )


def print_dataset_summary(df: pd.DataFrame) -> None:
    print("--- Ringkasan Dataset ---")
    print(f"Total data setelah preprocessing: {len(df)}")
    print("Distribusi label:")
    print(df["label"].value_counts())
    text_lengths = df["teks_bersih"].str.split().map(len)
    print(
        f"Panjang teks median: {int(text_lengths.median())} token | "
        f"P95: {int(text_lengths.quantile(0.95))} token"
    )


def main() -> None:
    args = parse_args()
    set_global_seed(args.random_state)

    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    data_path = resolve_data_path(args.data_path)

    slang_map = load_slang_map()
    stopwords = load_stopwords()

    print(f"--- Memuat Dataset dari {data_path} ---")
    df = load_dataset(data_path)
    df = preprocess_dataframe(df, slang_map, stopwords)
    if len(df) < 30:
        raise ValueError("Dataset terlalu kecil setelah preprocessing. Tambah data terlebih dahulu.")

    print_dataset_summary(df)

    label_encoder = LabelEncoder()
    label_encoder.fit(df["label"])
    if len(label_encoder.classes_) != 3:
        raise ValueError(
            f"Jumlah kelas terdeteksi {len(label_encoder.classes_)}. Dataset harus memiliki 3 kelas."
        )

    experiment_configs = create_experiment_configs()
    if args.experiment != "all":
        experiment_configs = [
            config for config in experiment_configs if config.name == args.experiment
        ]

    results: List[ExperimentResult] = []
    best_result: Optional[ExperimentResult] = None
    best_config: Optional[ExperimentConfig] = None
    best_tokenizer: Optional[Tokenizer] = None
    best_model_path = model_dir / "sentiment_model_best.keras"

    for config in experiment_configs:
        result, trained_model, tokenizer = train_single_experiment(
            df=df,
            label_encoder=label_encoder,
            config=config,
            output_dir=output_dir,
            random_state=args.random_state,
        )
        results.append(result)

        if is_better_result(result, best_result):
            best_result = result
            best_config = config
            best_tokenizer = tokenizer
            save_best_artifacts(
                model=trained_model,
                tokenizer=tokenizer,
                label_encoder=label_encoder,
                config=config,
                result=result,
                model_dir=model_dir,
                output_dir=output_dir,
            )
        tf.keras.backend.clear_session()

    if not results or best_result is None or best_config is None or best_tokenizer is None:
        raise RuntimeError("Tidak ada eksperimen yang berhasil dijalankan.")

    summary_path = save_experiment_summary(results, output_dir)
    print(f"\n[+] Ringkasan metrik eksperimen disimpan ke: {summary_path}")
    print(f"[+] Model terbaik saat ini: {best_result.display_name}")
    print(
        f"[+] Akurasi train/test terbaik: "
        f"{best_result.train_accuracy * 100:.2f}% / {best_result.test_accuracy * 100:.2f}%"
    )

    if best_result.train_accuracy >= 0.92 and best_result.test_accuracy >= 0.92:
        print("[+] Target akurasi >92% pada train dan test berhasil dicapai.")
    else:
        print(
            "[!] Target >92% belum tercapai di salah satu sisi. "
            "Lihat metrik eksperimen dan distribusi label untuk mencari bottleneck."
        )

    best_model = tf.keras.models.load_model(best_model_path)
    run_demo_inference(
        model=best_model,
        tokenizer=best_tokenizer,
        label_encoder=label_encoder,
        config=best_config,
        slang_map=slang_map,
        stopwords=stopwords,
    )


if __name__ == "__main__":
    main()
