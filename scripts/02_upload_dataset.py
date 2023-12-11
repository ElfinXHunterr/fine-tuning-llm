"""
02 - Upload Dataset ke OpenAI
Upload file JSONL ke OpenAI Files API untuk fine-tuning.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def upload_file(file_path: str, purpose: str = "fine-tune") -> dict:
    """Upload file ke OpenAI."""
    with open(file_path, "rb") as f:
        response = client.files.create(file=f, purpose=purpose)
    return {
        "id": response.id,
        "filename": response.filename,
        "size": response.bytes,
        "status": response.status,
    }


def list_uploaded_files() -> list:
    """List semua file yang sudah diupload."""
    files = client.files.list(purpose="fine-tune")
    return [
        {"id": f.id, "filename": f.filename, "size": f.bytes, "status": f.status, "created": f.created_at}
        for f in files.data
    ]


def delete_file(file_id: str) -> bool:
    """Hapus file dari OpenAI."""
    response = client.files.delete(file_id)
    return response.deleted


def get_file_content(file_id: str) -> str:
    """Ambil konten file (untuk verifikasi)."""
    content = client.files.content(file_id)
    return content.text


if __name__ == "__main__":
    dataset_path = os.path.join(os.path.dirname(__file__), "../data/sample_dataset.jsonl")

    print("=== Upload Dataset ===")
    if not os.path.exists(dataset_path):
        print(f"File tidak ditemukan: {dataset_path}")
        print("Jalankan 01_prepare_dataset.py terlebih dahulu")
    else:
        result = upload_file(dataset_path)
        print(f"File ID  : {result['id']}")
        print(f"Filename : {result['filename']}")
        print(f"Size     : {result['size']} bytes")
        print(f"Status   : {result['status']}")
        print(f"\nSimpan File ID ini untuk langkah selanjutnya: {result['id']}")

    print("\n=== File yang Sudah Diupload ===")
    files = list_uploaded_files()
    if files:
        for f in files[:5]:
            print(f"  [{f['id']}] {f['filename']} - {f['size']} bytes - {f['status']}")
    else:
        print("  Belum ada file yang diupload")
