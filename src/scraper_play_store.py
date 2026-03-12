from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from google_play_scraper import Sort, reviews

LABEL_ORDER = ["negatif", "netral", "positif"]
RESOURCE_DIR = Path(__file__).resolve().parent / "resources"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scraping ulasan Google Play Store dan siapkan dataset sentimen."
    )
    parser.add_argument(
        "--app-id",
        default="com.tokopedia.tkpd",
        help="ID aplikasi di Google Play Store.",
    )
    parser.add_argument(
        "--raw-target",
        type=int,
        default=30000,
        help="Target jumlah data mentah sebelum balancing.",
    )
    parser.add_argument(
        "--final-target",
        type=int,
        default=10000,
        help="Target jumlah data final setelah balancing.",
    )
    parser.add_argument(
        "--lang",
        default="id",
        help="Bahasa ulasan yang ingin diambil.",
    )
    parser.add_argument(
        "--country",
        default="id",
        help="Negara target scraping.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Jumlah ulasan per request scraping.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Nama prefix file output. Jika kosong, nama dibuat dari app_id.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Seed untuk proses sampling dataset final.",
    )
    return parser.parse_args()


def sanitize_output_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name).strip("._")
    return cleaned or "dataset_playstore"


def resolve_output_paths(app_id: str, output_name: Optional[str]) -> Dict[str, Path]:
    default_name = f"playstore_{app_id.replace('.', '_')}"
    stem_source = Path(output_name).stem if output_name else default_name
    stem = sanitize_output_name(stem_source)

    raw_path = Path("data/raw") / f"{stem}_raw.csv"
    dedup_full_path = Path("data/processed") / f"{stem}_dedup_full.csv"
    final_path = Path("data/processed") / f"{stem}_final.csv"
    summary_path = Path("outputs") / f"{stem}_scrape_summary.json"

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    dedup_full_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    return {
        "raw": raw_path,
        "dedup_full": dedup_full_path,
        "final": final_path,
        "summary": summary_path,
    }


def label_sentiment(score: int) -> str:
    if score <= 2:
        return "negatif"
    if score == 3:
        return "netral"
    return "positif"


def load_slang_map() -> Dict[str, str]:
    slang_path = RESOURCE_DIR / "slang_map.json"
    return json.loads(slang_path.read_text(encoding="utf-8"))


def load_label_refinement_rules() -> Dict[str, object]:
    rules_path = RESOURCE_DIR / "label_refinement_rules.json"
    return json.loads(rules_path.read_text(encoding="utf-8"))


def minimal_clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text, flags=re.MULTILINE)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text_for_label_refinement(text: str, slang_map: Dict[str, str]) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    normalized_tokens = []
    for token in text.split():
        normalized_tokens.extend(slang_map.get(token, token).split())
    return " ".join(normalized_tokens)


def score_label_signals(
    normalized_text: str, refinement_rules: Dict[str, object]
) -> Dict[str, int]:
    tokens = normalized_text.split()
    positive_words = set(refinement_rules["positive_words"])
    negative_words = set(refinement_rules["negative_words"])
    neutral_words = set(refinement_rules["neutral_words"])
    positive_phrases = refinement_rules["positive_phrases"]
    negative_phrases = refinement_rules["negative_phrases"]
    neutral_phrases = refinement_rules["neutral_phrases"]

    positive_score = sum(1 for token in tokens if token in positive_words)
    negative_score = sum(1 for token in tokens if token in negative_words)
    neutral_score = sum(1 for token in tokens if token in neutral_words)

    positive_score += sum(2 for phrase in positive_phrases if phrase in normalized_text)
    negative_score += sum(2 for phrase in negative_phrases if phrase in normalized_text)
    neutral_score += sum(2 for phrase in neutral_phrases if phrase in normalized_text)

    return {
        "positive_score": positive_score,
        "negative_score": negative_score,
        "neutral_score": neutral_score,
    }


def refine_label_by_text(
    text: str,
    rating: int,
    slang_map: Dict[str, str],
    refinement_rules: Dict[str, object],
) -> Dict[str, object]:
    rating_label = label_sentiment(rating)
    normalized_text = normalize_text_for_label_refinement(text, slang_map)
    scores = score_label_signals(normalized_text, refinement_rules)

    if rating != 3:
        return {
            "label_rating": rating_label,
            "label": rating_label,
            "refine_reason": "rating_non_3",
            "refine_positive_score": scores["positive_score"],
            "refine_negative_score": scores["negative_score"],
            "refine_neutral_score": scores["neutral_score"],
        }

    rating_rules = refinement_rules["rating_3_rules"]
    positive_score = scores["positive_score"]
    negative_score = scores["negative_score"]
    neutral_score = scores["neutral_score"]
    has_mixed_signal = positive_score > 0 and negative_score > 0

    if (
        negative_score >= int(rating_rules["negative_min_score"])
        and negative_score >= positive_score + int(rating_rules["negative_margin"])
    ):
        final_label = "negatif"
        reason = "rating3_negative_text_signal"
    elif (
        positive_score >= int(rating_rules["positive_min_score"])
        and negative_score <= int(rating_rules["positive_max_negative_score"])
        and neutral_score <= int(rating_rules["positive_max_neutral_score"])
    ):
        final_label = "positif"
        reason = "rating3_positive_text_signal"
    elif has_mixed_signal:
        final_label = "netral"
        reason = "rating3_mixed_text_signal"
    else:
        final_label = "netral"
        reason = "rating3_default"

    return {
        "label_rating": rating_label,
        "label": final_label,
        "refine_reason": reason,
        "refine_positive_score": positive_score,
        "refine_negative_score": negative_score,
        "refine_neutral_score": neutral_score,
    }


def scrape_playstore_reviews(
    app_id: str,
    target_count: int,
    batch_size: int,
    lang: str = "id",
    country: str = "id",
) -> List[dict]:
    print(f"[*] Memulai scraping ulasan untuk aplikasi: {app_id}")
    print(f"[*] Target data mentah: {target_count} ulasan")

    collected_reviews: List[dict] = []
    continuation_token = None
    batch_number = 0

    while len(collected_reviews) < target_count:
        current_batch_size = min(batch_size, target_count - len(collected_reviews))
        batch_number += 1
        print(
            f"[*] Mengambil batch ke-{batch_number} sebanyak maksimal "
            f"{current_batch_size} ulasan..."
        )

        result, continuation_token = reviews(
            app_id,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=current_batch_size,
            continuation_token=continuation_token,
            filter_score_with=None,
        )

        if not result:
            print("[!] Batch kosong diterima. Proses scraping dihentikan.")
            break

        collected_reviews.extend(result)
        print(f"[+] Total ulasan mentah terkumpul: {len(collected_reviews)}")

        if continuation_token is None:
            print("[!] Tidak ada continuation token lagi. Data Play Store sudah habis.")
            break

    return collected_reviews


def convert_reviews_to_dataframe(
    raw_reviews: List[dict], app_id: str, lang: str, country: str
) -> pd.DataFrame:
    rows = []
    for item in raw_reviews:
        created_at = item.get("at")
        replied_at = item.get("repliedAt")
        rows.append(
            {
                "review_id": item.get("reviewId"),
                "user_name": item.get("userName"),
                "teks": item.get("content", ""),
                "rating": item.get("score"),
                "thumbs_up": item.get("thumbsUpCount"),
                "versi_aplikasi": item.get("reviewCreatedVersion"),
                "tanggal": created_at.isoformat() if created_at else "",
                "balasan_pengembang": item.get("replyContent") or "",
                "tanggal_balasan": replied_at.isoformat() if replied_at else "",
                "app_id": app_id,
                "bahasa": lang,
                "negara": country,
            }
        )

    return pd.DataFrame(rows)


def compute_balanced_targets(
    counts: Dict[str, int], desired_total: int
) -> Dict[str, int]:
    desired_total = min(desired_total, sum(counts.values()))
    targets = {label: 0 for label in LABEL_ORDER}
    remaining_capacity = {label: counts.get(label, 0) for label in LABEL_ORDER}
    active_labels = [label for label, total in remaining_capacity.items() if total > 0]
    remaining = desired_total

    while active_labels and remaining > 0:
        share = max(1, remaining // len(active_labels))
        distributed = 0
        next_active = []

        for label in active_labels:
            grant = min(share, remaining_capacity[label], remaining)
            if grant <= 0:
                continue
            targets[label] += grant
            remaining_capacity[label] -= grant
            remaining -= grant
            distributed += grant
            if remaining_capacity[label] > 0:
                next_active.append(label)

        if distributed == 0:
            break
        active_labels = next_active

    while remaining > 0:
        progressed = False
        for label in sorted(
            LABEL_ORDER,
            key=lambda current_label: remaining_capacity[current_label],
            reverse=True,
        ):
            if remaining_capacity[label] <= 0:
                continue
            targets[label] += 1
            remaining_capacity[label] -= 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            break

    return targets


def balance_dataset(
    labeled_df: pd.DataFrame, final_target: int, random_state: int
) -> tuple[pd.DataFrame, Dict[str, int]]:
    counts = labeled_df["label"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    available_total = sum(counts.values())

    if available_total <= final_target:
        print(
            "[!] Data yang tersedia setelah deduplikasi masih di bawah target final. "
            "Seluruh data akan dipakai apa adanya."
        )
        return labeled_df.sample(frac=1, random_state=random_state).reset_index(drop=True), counts

    sample_targets = compute_balanced_targets(counts, final_target)
    balanced_parts = []
    for label in LABEL_ORDER:
        current_df = labeled_df[labeled_df["label"] == label]
        current_target = sample_targets.get(label, 0)
        if current_target == 0:
            continue
        if current_target >= len(current_df):
            sampled_df = current_df.copy()
        else:
            sampled_df = current_df.sample(n=current_target, random_state=random_state)
        balanced_parts.append(sampled_df)

    final_df = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )
    if len(final_df) > final_target:
        final_df = final_df.sample(n=final_target, random_state=random_state).reset_index(drop=True)
    return final_df, sample_targets


def prepare_deduplicated_dataset(
    raw_df: pd.DataFrame,
    slang_map: Dict[str, str],
    refinement_rules: Dict[str, object],
) -> tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
    working_df = raw_df.copy()
    working_df["teks"] = working_df["teks"].fillna("").astype(str)
    working_df["rating"] = pd.to_numeric(working_df["rating"], errors="coerce")
    working_df = working_df.dropna(subset=["teks", "rating"]).copy()
    working_df["rating"] = working_df["rating"].astype(int)
    working_df = working_df[working_df["rating"].between(1, 5)].copy()
    working_df["teks_minimal"] = working_df["teks"].apply(minimal_clean_text)
    working_df = working_df[working_df["teks_minimal"].astype(bool)].copy()
    working_df["label_rating"] = working_df["rating"].apply(label_sentiment)

    distribution_before_dedup = (
        working_df["label_rating"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    )
    rows_before_dedup = len(working_df)

    working_df = working_df.drop_duplicates(subset=["teks_minimal"]).reset_index(drop=True)
    removed_duplicates = rows_before_dedup - len(working_df)
    print(f"[*] Jumlah duplikasi yang dihapus: {removed_duplicates}")

    refinement_columns = working_df.apply(
        lambda row: refine_label_by_text(
            text=row["teks"],
            rating=int(row["rating"]),
            slang_map=slang_map,
            refinement_rules=refinement_rules,
        ),
        axis=1,
        result_type="expand",
    )
    for column_name in refinement_columns.columns:
        working_df[column_name] = refinement_columns[column_name]

    distribution_after_dedup = (
        working_df["label_rating"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    )
    return working_df, distribution_before_dedup, distribution_after_dedup


def prepare_final_dataset(
    raw_df: pd.DataFrame,
    final_target: int,
    random_state: int,
    slang_map: Dict[str, str],
    refinement_rules: Dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, int]], bool]:
    deduplicated_df, distribution_before_dedup, distribution_after_dedup = (
        prepare_deduplicated_dataset(raw_df, slang_map, refinement_rules)
    )
    final_df, sample_targets = balance_dataset(deduplicated_df, final_target, random_state)
    distribution_final = (
        final_df["label"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    )
    refined_distribution_after_dedup = (
        deduplicated_df["label"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
    )
    changed_label_count = int((deduplicated_df["label_rating"] != deduplicated_df["label"]).sum())
    changed_label_distribution = (
        deduplicated_df.loc[deduplicated_df["label_rating"] != deduplicated_df["label"], "label"]
        .value_counts()
        .reindex(LABEL_ORDER, fill_value=0)
        .to_dict()
    )
    refine_reason_distribution = (
        deduplicated_df["refine_reason"].value_counts().to_dict()
    )

    positive_counts = [value for value in distribution_final.values() if value > 0]
    positive_max = max(positive_counts) if positive_counts else 0
    positive_min = min(positive_counts) if positive_counts else 0
    needs_class_weight = positive_max > 0 and (positive_max / positive_min) >= 1.5

    summary = {
        "berdasarkan_rating_sebelum_dedup": distribution_before_dedup,
        "berdasarkan_rating_setelah_dedup": distribution_after_dedup,
        "setelah_refinement_dedup": refined_distribution_after_dedup,
        "perubahan_label": {
            "jumlah_diubah": changed_label_count,
            "distribusi_label_baru": changed_label_distribution,
            "distribusi_alasan": refine_reason_distribution,
        },
        "target_sampling": sample_targets,
        "dataset_final": distribution_final,
    }
    return deduplicated_df, final_df, summary, needs_class_weight


def save_summary(
    summary_path: Path,
    app_id: str,
    lang: str,
    country: str,
    raw_count: int,
    dedup_count: int,
    final_count: int,
    label_summary: Dict[str, Dict[str, int]],
    needs_class_weight: bool,
) -> None:
    payload = {
        "app_id": app_id,
        "lang": lang,
        "country": country,
        "jumlah_data_mentah": raw_count,
        "jumlah_data_dedup": dedup_count,
        "jumlah_data_final": final_count,
        "distribusi_label": label_summary,
        "needs_class_weight": needs_class_weight,
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    raw_target = max(args.raw_target, args.final_target)
    slang_map = load_slang_map()
    refinement_rules = load_label_refinement_rules()

    if raw_target != args.raw_target:
        print(
            "[!] raw_target lebih kecil dari final_target. "
            f"raw_target otomatis dinaikkan menjadi {raw_target}."
        )

    output_paths = resolve_output_paths(args.app_id, args.output)
    raw_reviews = scrape_playstore_reviews(
        app_id=args.app_id,
        target_count=raw_target,
        batch_size=args.batch_size,
        lang=args.lang,
        country=args.country,
    )

    if not raw_reviews:
        raise RuntimeError("Scraping tidak menghasilkan data. Coba app_id atau parameter lain.")

    raw_df = convert_reviews_to_dataframe(raw_reviews, args.app_id, args.lang, args.country)
    raw_df.to_csv(output_paths["raw"], index=False, encoding="utf-8")
    print(f"[+] Dataset mentah disimpan ke: {output_paths['raw']}")

    deduplicated_df, final_df, label_summary, needs_class_weight = prepare_final_dataset(
        raw_df=raw_df,
        final_target=args.final_target,
        random_state=args.random_state,
        slang_map=slang_map,
        refinement_rules=refinement_rules,
    )
    deduplicated_df.to_csv(output_paths["dedup_full"], index=False, encoding="utf-8")
    print(f"[+] Dataset deduplikasi penuh disimpan ke: {output_paths['dedup_full']}")
    final_df.to_csv(output_paths["final"], index=False, encoding="utf-8")
    print(f"[+] Dataset final disimpan ke: {output_paths['final']}")

    save_summary(
        summary_path=output_paths["summary"],
        app_id=args.app_id,
        lang=args.lang,
        country=args.country,
        raw_count=len(raw_df),
        dedup_count=len(deduplicated_df),
        final_count=len(final_df),
        label_summary=label_summary,
        needs_class_weight=needs_class_weight,
    )
    print(f"[+] Ringkasan scraping disimpan ke: {output_paths['summary']}")

    print("\n--- Ringkasan Dataset Final ---")
    print(f"Total data final : {len(final_df)}")
    print(f"Butuh class_weight saat training : {'ya' if needs_class_weight else 'tidak'}")
    print(
        f"Jumlah label yang diubah dari rating dasar : "
        f"{label_summary['perubahan_label']['jumlah_diubah']}"
    )
    print(pd.Series(label_summary["dataset_final"], name="jumlah"))
    print("\nContoh 5 data final:")
    print(final_df[["teks", "rating", "label"]].head())


if __name__ == "__main__":
    main()
