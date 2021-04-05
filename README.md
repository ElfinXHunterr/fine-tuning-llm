# Fine-Tuning LLM

Panduan lengkap fine-tuning Large Language Models menggunakan OpenAI Fine-tuning API.

## Scripts

| File | Deskripsi |
|------|-----------|
| `scripts/01_prepare_dataset.py` | Persiapkan dataset format JSONL |
| `scripts/02_upload_dataset.py` | Upload dataset ke OpenAI |
| `scripts/03_start_finetuning.py` | Mulai fine-tuning job |
| `scripts/04_use_finetuned_model.py` | Gunakan model hasil fine-tuning |
| `data/sample_dataset.jsonl` | Contoh dataset |

## Alur Fine-Tuning

```
1. Siapkan data (JSONL format)
       ↓
2. Upload ke OpenAI Files API
       ↓
3. Buat fine-tuning job
       ↓
4. Tunggu selesai (bisa berjam-jam)
       ↓
5. Gunakan model yang sudah di-fine-tune
```

## Format Dataset

```jsonl
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

## Kapan Pakai Fine-tuning?

- Output harus mengikuti format/gaya tertentu secara konsisten
- Domain sangat spesifik (hukum, medis, kode internal)
- Ingin mengurangi panjang prompt (hemat token)
- Performa few-shot prompting masih kurang memuaskan
