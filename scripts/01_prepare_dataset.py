"""
01 - Persiapkan Dataset untuk Fine-tuning
Membuat dan memvalidasi dataset format JSONL untuk OpenAI fine-tuning.
"""

import os
import json
import random
from pathlib import Path


def buat_contoh(system: str, user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def validasi_dataset(path: str) -> dict:
    """Validasi format dan kualitas dataset JSONL."""
    errors = []
    warnings = []
    total = 0
    token_counts = []

    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                data = json.loads(line)
                if "messages" not in data:
                    errors.append(f"Baris {i}: Tidak ada field 'messages'")
                    continue
                messages = data["messages"]
                if len(messages) < 2:
                    errors.append(f"Baris {i}: Butuh minimal 2 messages")
                roles = [m.get("role") for m in messages]
                if "assistant" not in roles:
                    errors.append(f"Baris {i}: Harus ada role 'assistant'")
                # Estimasi token count
                total_chars = sum(len(m.get("content", "")) for m in messages)
                token_counts.append(total_chars // 4)
            except json.JSONDecodeError as e:
                errors.append(f"Baris {i}: JSON error - {e}")

    avg_tokens = sum(token_counts) / len(token_counts) if token_counts else 0
    if avg_tokens > 4096:
        warnings.append(f"Rata-rata token terlalu tinggi: {avg_tokens:.0f}")
    if total < 10:
        warnings.append(f"Dataset kecil ({total} contoh). Rekomendasi minimal 50-100.")

    return {
        "total_contoh": total,
        "errors": errors,
        "warnings": warnings,
        "valid": len(errors) == 0,
        "estimasi_token_rata": f"{avg_tokens:.0f}",
    }


def buat_dataset_csv_ke_jsonl(data: list[dict], system_prompt: str, output_path: str):
    """Konversi data ke format JSONL untuk fine-tuning."""
    with open(output_path, "w", encoding="utf-8") as f:
        for item in data:
            contoh = buat_contoh(system_prompt, item["user"], item["assistant"])
            f.write(json.dumps(contoh, ensure_ascii=False) + "\n")
    print(f"Dataset disimpan: {output_path} ({len(data)} contoh)")


def split_dataset(path: str, train_ratio: float = 0.8):
    """Split dataset menjadi train dan validation set."""
    with open(path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]

    random.shuffle(data)
    split = int(len(data) * train_ratio)
    train_data = data[:split]
    val_data = data[split:]

    base = Path(path).stem
    dir_path = Path(path).parent

    train_path = dir_path / f"{base}_train.jsonl"
    val_path = dir_path / f"{base}_val.jsonl"

    for fpath, dataset in [(train_path, train_data), (val_path, val_data)]:
        with open(fpath, "w", encoding="utf-8") as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Train: {len(train_data)} contoh -> {train_path}")
    print(f"Validation: {len(val_data)} contoh -> {val_path}")
    return str(train_path), str(val_path)


if __name__ == "__main__":
    dataset_path = os.path.join(os.path.dirname(__file__), "../data/sample_dataset.jsonl")

    print("=== Validasi Dataset ===")
    result = validasi_dataset(dataset_path)
    print(f"Total contoh: {result['total_contoh']}")
    print(f"Valid: {result['valid']}")
    print(f"Estimasi token rata-rata: {result['estimasi_token_rata']}")
    if result["errors"]:
        print(f"Errors: {result['errors']}")
    if result["warnings"]:
        print(f"Warnings: {result['warnings']}")

    print("\n=== Split Dataset ===")
    train_path, val_path = split_dataset(dataset_path, train_ratio=0.8)
