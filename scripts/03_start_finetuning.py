"""
03 - Mulai Fine-tuning Job
Buat dan monitor fine-tuning job di OpenAI.
"""

import os
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def buat_finetuning_job(
    training_file_id: str,
    validation_file_id: str = None,
    model: str = "gpt-3.5-turbo",
    suffix: str = "custom",
    n_epochs: int = 3,
) -> dict:
    """Buat fine-tuning job baru."""
    params = {
        "training_file": training_file_id,
        "model": model,
        "suffix": suffix,
        "hyperparameters": {"n_epochs": n_epochs},
    }
    if validation_file_id:
        params["validation_file"] = validation_file_id

    job = client.fine_tuning.jobs.create(**params)
    return {
        "id": job.id,
        "model": job.model,
        "status": job.status,
        "created_at": job.created_at,
    }


def cek_status_job(job_id: str) -> dict:
    """Cek status fine-tuning job."""
    job = client.fine_tuning.jobs.retrieve(job_id)
    return {
        "id": job.id,
        "status": job.status,
        "model_hasil": job.fine_tuned_model,
        "trained_tokens": job.trained_tokens,
        "error": job.error.message if job.error else None,
    }


def list_semua_job() -> list:
    """List semua fine-tuning job."""
    jobs = client.fine_tuning.jobs.list(limit=10)
    return [
        {
            "id": j.id,
            "model": j.model,
            "status": j.status,
            "model_hasil": j.fine_tuned_model,
            "created_at": j.created_at,
        }
        for j in jobs.data
    ]


def monitor_job(job_id: str, interval: int = 60) -> str:
    """Monitor job sampai selesai."""
    print(f"Monitoring job {job_id}...")
    while True:
        status = cek_status_job(job_id)
        print(f"  Status: {status['status']}")
        if status["status"] in ["succeeded", "failed", "cancelled"]:
            if status["status"] == "succeeded":
                print(f"Fine-tuning selesai! Model: {status['model_hasil']}")
                return status["model_hasil"]
            else:
                print(f"Fine-tuning gagal: {status.get('error')}")
                return None
        time.sleep(interval)


def batalkan_job(job_id: str) -> bool:
    """Batalkan fine-tuning job yang sedang berjalan."""
    job = client.fine_tuning.jobs.cancel(job_id)
    print(f"Job {job_id} dibatalkan. Status: {job.status}")
    return job.status == "cancelled"


if __name__ == "__main__":
    # Ganti dengan File ID dari langkah upload
    TRAINING_FILE_ID = os.getenv("TRAINING_FILE_ID", "file-XXXXXXXXXX")

    if TRAINING_FILE_ID == "file-XXXXXXXXXX":
        print("Set TRAINING_FILE_ID di .env atau langsung di script.")
        print("Jalankan 02_upload_dataset.py untuk mendapatkan File ID.")
    else:
        print("=== Membuat Fine-tuning Job ===")
        job = buat_finetuning_job(
            training_file_id=TRAINING_FILE_ID,
            model="gpt-3.5-turbo",
            suffix="techstore-cs",
            n_epochs=3,
        )
        print(f"Job ID  : {job['id']}")
        print(f"Model   : {job['model']}")
        print(f"Status  : {job['status']}")

    print("\n=== Semua Fine-tuning Job ===")
    jobs = list_semua_job()
    if jobs:
        for j in jobs:
            print(f"  [{j['id']}] {j['model']} - {j['status']}")
            if j['model_hasil']:
                print(f"    Model: {j['model_hasil']}")
    else:
        print("  Belum ada job")
