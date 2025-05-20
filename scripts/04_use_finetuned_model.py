"""
04 - Gunakan Model Fine-tuned
Cara menggunakan dan mengevaluasi model hasil fine-tuning.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Ganti dengan model ID hasil fine-tuning kamu
FINETUNED_MODEL = os.getenv("FINETUNED_MODEL", "ft:gpt-3.5-turbo:your-org:techstore-cs:XXXXXXXX")
BASE_MODEL = "gpt-3.5-turbo"
SYSTEM_PROMPT = "Kamu adalah customer service TechStore yang ramah dan profesional."


def chat_dengan_model(model: str, pesan: str) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": pesan},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content


def bandingkan_model(pertanyaan_list: list[str]):
    """Bandingkan output base model vs fine-tuned model."""
    print("="*60)
    print(f"{'Base Model':^30} | {'Fine-tuned Model':^30}")
    print("="*60)

    for q in pertanyaan_list:
        print(f"\nPertanyaan: {q}")
        base_reply = chat_dengan_model(BASE_MODEL, q)
        ft_reply = chat_dengan_model(FINETUNED_MODEL, q)
        print(f"\nBase   : {base_reply[:150]}...")
        print(f"Tuned  : {ft_reply[:150]}...")
        print("-"*60)


def evaluasi_model(test_cases: list[dict]) -> dict:
    """Evaluasi kualitas model dengan test cases."""
    benar = 0
    hasil = []

    for tc in test_cases:
        reply = chat_dengan_model(FINETUNED_MODEL, tc["input"])
        # Cek apakah keyword yang diharapkan ada di respons
        keywords_found = all(kw.lower() in reply.lower() for kw in tc.get("expected_keywords", []))
        benar += 1 if keywords_found else 0
        hasil.append({
            "input": tc["input"],
            "reply": reply[:100],
            "passed": keywords_found,
        })

    return {
        "total": len(test_cases),
        "passed": benar,
        "accuracy": f"{(benar / len(test_cases) * 100):.1f}%" if test_cases else "N/A",
        "details": hasil,
    }


if __name__ == "__main__":
    pertanyaan = [
        "Berapa harga laptop terbaru?",
        "Produk saya rusak, apa yang harus saya lakukan?",
        "Apakah bisa bayar pakai DANA?",
    ]

    if "XXXXXXXX" in FINETUNED_MODEL:
        print("Set FINETUNED_MODEL di .env dengan model ID fine-tuned kamu.")
        print("\nDemo dengan base model saja:")
        for p in pertanyaan:
            print(f"\nQ: {p}")
            print(f"A: {chat_dengan_model(BASE_MODEL, p)}")
    else:
        print("=== Perbandingan Model ===")
        bandingkan_model(pertanyaan)

        test_cases = [
            {"input": "Ada garansi berapa lama?", "expected_keywords": ["garansi", "tahun"]},
            {"input": "Berapa lama pengiriman?", "expected_keywords": ["hari", "kerja"]},
        ]
        print("\n=== Evaluasi Model ===")
        import json
        result = evaluasi_model(test_cases)
        print(json.dumps(result, indent=2, ensure_ascii=False))
