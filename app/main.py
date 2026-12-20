"""
Notulen Rapat Otomatis
Alur: upload audio -> transkrip (Whisper) -> ringkasan notulen (LLM)

Dua mode (diatur lewat file .env):
- Mode RINGAN : STT & LLM lewat API cloud (Groq / Gemini / server Ollama kampus)
                  -> laptop mahasiswa cukup menjalankan 1 container kecil
- Mode LOKAL  : Whisper & LLM dijalankan sendiri di mesin (butuh RAM >= 8 GB)

LLM dipanggil lewat endpoint "OpenAI-compatible" (/v1/chat/completions),
sehingga Groq, Gemini, maupun Ollama bisa dipakai dengan kode yang sama.
"""
import asyncio
import io
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from gtts import gTTS
from pydantic import BaseModel

# ---------------- Konfigurasi (dari .env / docker-compose) ----------------
# Speech-to-Text
STT_PROVIDER = os.getenv("STT_PROVIDER", "api").lower()          # api | local
STT_BASE_URL = os.getenv("STT_BASE_URL", "https://api.groq.com/openai/v1")
STT_API_KEY = os.getenv("STT_API_KEY", "")
STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")
STT_MAX_MB = float(os.getenv("STT_MAX_MB", "24"))                # batas upload API (Groq free: 25 MB)

# Whisper lokal (hanya dipakai jika STT_PROVIDER=local)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# LLM (OpenAI-compatible). LLM_PROVIDER=none untuk mematikan ringkasan.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "api").lower()          # api | none
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
ALLOWED_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".webm", ".mp4", ".flac", ".aac"}

app = FastAPI(title="Notulen Rapat Otomatis", version="2.1")
_whisper = None


def fmt_waktu(detik: float) -> str:
    m, s = divmod(int(detik or 0), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def gabung_segmen(segmen):
    """segmen: list of (start, end, text) -> (teks bertimestamp, teks polos)"""
    baris, polos = [], []
    for start, end, teks in segmen:
        teks = teks.strip()
        if teks:
            baris.append(f"[{fmt_waktu(start)} - {fmt_waktu(end)}] {teks}")
            polos.append(teks)
    return "\n".join(baris), " ".join(polos)


# ------------------------- STT: mode LOKAL -------------------------
def stt_lokal(path: str, bahasa: str):
    global _whisper
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise HTTPException(500, "faster-whisper belum terpasang. Build image dengan INSTALL_LOCAL_STT=true.")
    if _whisper is None:
        _whisper = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE,
                                compute_type=WHISPER_COMPUTE, download_root="/models")
    segments, info = _whisper.transcribe(path, language=bahasa or None, vad_filter=True, beam_size=5)
    segmen = [(s.start, s.end, s.text) for s in segments]
    return segmen, info.language, info.duration


# ------------------------- STT: mode API -------------------------
def kompres_audio(path: str) -> str:
    """Ubah ke MP3 mono 16 kHz 32 kbps (±14 MB per jam) agar muat batas upload API."""
    out = path + ".kecil.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", out],
        check=True,
    )
    return out


async def stt_api(path: str, bahasa: str):
    if not STT_API_KEY:
        raise HTTPException(500, "STT_API_KEY belum diisi di file .env")

    kirim = path
    if os.path.getsize(path) > STT_MAX_MB * 1024 * 1024:
        kirim = kompres_audio(path)
        if os.path.getsize(kirim) > STT_MAX_MB * 1024 * 1024:
            raise HTTPException(413, "Audio terlalu panjang untuk batas API, potong menjadi beberapa bagian.")

    data = {"model": STT_MODEL, "response_format": "verbose_json"}
    if bahasa:
        data["language"] = bahasa
    try:
        async with httpx.AsyncClient(timeout=600) as client:
            with open(kirim, "rb") as f:
                r = await client.post(
                    f"{STT_BASE_URL}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {STT_API_KEY}"},
                    data=data,
                    files={"file": (Path(kirim).name, f)},
                )
        if r.status_code != 200:
            raise HTTPException(502, f"API STT error {r.status_code}: {r.text[:300]}")
        hasil = r.json()
    finally:
        if kirim != path and os.path.exists(kirim):
            os.remove(kirim)

    segs = hasil.get("segments") or []
    if segs:
        segmen = [(s.get("start", 0), s.get("end", 0), s.get("text", "")) for s in segs]
    else:
        segmen = [(0, hasil.get("duration", 0), hasil.get("text", ""))]
    return segmen, hasil.get("language", bahasa or "-"), hasil.get("duration", 0)


# ------------------------- LLM: ringkasan notulen -------------------------
# Transkrip panjang dirangkum bertahap (map-reduce):
#   1) transkrip dipotong per ±LLM_CHUNK_CHARS karakter,
#   2) tiap potongan diringkas menjadi catatan poin-poin,
#   3) catatan digabung lalu disusun menjadi notulen akhir.
# Dengan begitu tidak ada bagian rapat yang terpotong diam-diam oleh batas konteks
# model (mis. qwen2.5:3b di Ollama) dan tiap request tetap di bawah batas token free tier.
SYSTEM_PROMPT = "Kamu adalah sekretaris rapat yang teliti dan ringkas."

PROMPT_NOTULEN = """Berdasarkan {sumber} rapat di bawah, buat NOTULEN RAPAT dalam Bahasa Indonesia baku dengan format:

1. Topik/Agenda Rapat
2. Ringkasan Pembahasan (poin-poin singkat)
3. Keputusan yang Diambil
4. Tindak Lanjut (tugas - penanggung jawab - tenggat, jika disebutkan)
5. Catatan Lain

Jangan mengarang informasi yang tidak ada di {sumber}. Jika suatu bagian tidak ada, tulis "Tidak disebutkan".

Judul rapat: {judul}

{label}:
{isi}
"""

PROMPT_BAGIAN = """Berikut adalah bagian {ke} dari {total} {sumber} sebuah rapat (judul: {judul}).
Catat isi penting bagian ini dalam Bahasa Indonesia, berupa poin-poin singkat, dikelompokkan menjadi:
- Pembahasan
- Keputusan
- Tindak lanjut (tugas - penanggung jawab - tenggat, jika disebutkan)
- Catatan lain

Hanya catat yang benar-benar ada di teks. Lewati kelompok yang kosong. Jangan menambahkan pembuka atau penutup.

TEKS:
{isi}
"""

LLM_CHUNK_CHARS = int(os.getenv("LLM_CHUNK_CHARS", "12000"))   # ±3-4 ribu token per request
LLM_MAX_RETRY = int(os.getenv("LLM_MAX_RETRY", "6"))           # ulangi otomatis saat kena 429


def potong_teks(teks: str, maks: int) -> list[str]:
    """Potong teks per kalimat menjadi beberapa bagian dengan panjang <= maks karakter."""
    kalimat = re.split(r"(?<=[.!?])\s+|\n+", teks.strip())
    bagian, buf = [], ""
    for k in kalimat:
        k = k.strip()
        if not k:
            continue
        # kalimat yang sangat panjang (transkrip tanpa tanda baca) dipotong per kata
        while len(k) > maks:
            pos = k.rfind(" ", 0, maks)
            pos = pos if pos > 0 else maks
            if buf:
                bagian.append(buf)
                buf = ""
            bagian.append(k[:pos].strip())
            k = k[pos:].strip()
        if buf and len(buf) + 1 + len(k) > maks:
            bagian.append(buf)
            buf = k
        else:
            buf = f"{buf} {k}" if buf else k
    if buf:
        bagian.append(buf)
    return bagian


def _waktu_tunggu(r: httpx.Response, percobaan: int) -> float:
    try:
        return min(float(r.headers.get("retry-after", "")), 60.0)
    except ValueError:
        return min(5.0 * 2 ** percobaan, 60.0)


async def panggil_llm(client: httpx.AsyncClient, prompt: str) -> str:
    headers = {"Authorization": f"Bearer {LLM_API_KEY or 'ollama'}"}
    payload = {
        "model": LLM_MODEL,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    for percobaan in range(LLM_MAX_RETRY + 1):
        r = await client.post(f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload)
        if r.status_code in (429, 503) and percobaan < LLM_MAX_RETRY:
            # batas kuota per menit (free tier) / server sibuk: tunggu lalu coba lagi
            await asyncio.sleep(_waktu_tunggu(r, percobaan))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"API LLM error {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"].strip()
    raise RuntimeError("API LLM terus menolak (batas kuota). Coba lagi beberapa menit lagi.")


async def ringkas_per_bagian(client, teks: str, sumber: str, judul: str) -> str:
    bagian = potong_teks(teks, LLM_CHUNK_CHARS)
    catatan = []
    for i, isi in enumerate(bagian, 1):
        hasil = await panggil_llm(client, PROMPT_BAGIAN.format(
            ke=i, total=len(bagian), sumber=sumber, judul=judul, isi=isi))
        catatan.append(f"=== Bagian {i}/{len(bagian)} ===\n{hasil}")
    return "\n\n".join(catatan)


async def buat_notulen(transkrip: str, judul: str) -> str:
    judul = judul or "-"
    async with httpx.AsyncClient(timeout=900) as client:
        if len(transkrip) <= LLM_CHUNK_CHARS:
            isi, sumber, label = transkrip, "transkrip", "TRANSKRIP"
        else:
            isi = await ringkas_per_bagian(client, transkrip, "transkrip", judul)
            # catatan gabungan masih terlalu panjang -> ringkas lagi (maks beberapa putaran)
            for _ in range(3):
                if len(isi) <= LLM_CHUNK_CHARS:
                    break
                lebih_pendek = await ringkas_per_bagian(client, isi, "catatan", judul)
                if len(lebih_pendek) >= len(isi):
                    break
                isi = lebih_pendek
            sumber, label = "catatan per bagian", "CATATAN PER BAGIAN"
        return await panggil_llm(client, PROMPT_NOTULEN.format(
            sumber=sumber, judul=judul, label=label, isi=isi))


# ------------------------------- Endpoint -------------------------------
@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "app": "ok",
        "stt": {"provider": STT_PROVIDER,
                "model": WHISPER_MODEL if STT_PROVIDER == "local" else STT_MODEL,
                "api_key_terisi": bool(STT_API_KEY) if STT_PROVIDER == "api" else None},
        "llm": {"provider": LLM_PROVIDER, "base_url": LLM_BASE_URL, "model": LLM_MODEL},
    }


@app.post("/api/notulen")
async def proses_notulen(
    file: UploadFile = File(...),
    judul: str = Form(""),
    bahasa: str = Form("id"),
    ringkas: bool = Form(True),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Format {ext} tidak didukung. Gunakan: {', '.join(sorted(ALLOWED_EXT))}")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        if os.path.getsize(tmp_path) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"File melebihi {MAX_UPLOAD_MB} MB")

        t0 = time.time()
        if STT_PROVIDER == "local":
            # dijalankan di thread terpisah agar server tetap melayani request lain
            segmen, lang, durasi = await run_in_threadpool(stt_lokal, tmp_path, bahasa)
        else:
            segmen, lang, durasi = await stt_api(tmp_path, bahasa)
        t_stt = time.time() - t0

        transkrip_ts, transkrip_polos = gabung_segmen(segmen)
        if not transkrip_polos:
            raise HTTPException(422, "Tidak ada suara yang berhasil dikenali dari audio.")

        notulen, t_llm = "", 0.0
        if ringkas and LLM_PROVIDER != "none":
            t1 = time.time()
            try:
                notulen = await buat_notulen(transkrip_polos, judul)
            except Exception as e:
                notulen = f"(Gagal membuat ringkasan: {e})"
            t_llm = time.time() - t1

        return {
            "judul": judul,
            "mode": f"STT={STT_PROVIDER}, LLM={LLM_PROVIDER}",
            "bahasa_terdeteksi": lang,
            "durasi_audio": fmt_waktu(durasi),
            "waktu_transkrip_detik": round(t_stt, 1),
            "waktu_ringkasan_detik": round(t_llm, 1),
            "transkrip": transkrip_ts,
            "notulen": notulen,
        }
    finally:
        os.remove(tmp_path)


# -------------------- Tambahan Endpoint: Chat, Translate, TTS --------------------
class ChatRequest(BaseModel):
    message: str
    system_prompt: str | None = None


class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "en"


class TTSRequest(BaseModel):
    text: str
    lang: str = "id"


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    if LLM_PROVIDER == "none":
        raise HTTPException(400, "LLM_PROVIDER sedang 'none'.")
    pesan = req.message.strip()
    if not pesan:
        raise HTTPException(400, "Pesan tidak boleh kosong.")

    headers = {"Authorization": f"Bearer {LLM_API_KEY or 'ollama'}"}
    payload = {
        "model": LLM_MODEL,
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": req.system_prompt or "Kamu adalah asisten AI yang jelas dan membantu."},
            {"role": "user", "content": pesan},
        ],
    }
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload)
        if r.status_code != 200:
            raise HTTPException(502, f"API LLM error {r.status_code}: {r.text[:300]}")
        reply = r.json()["choices"][0]["message"]["content"].strip()
    return {"reply": reply, "model": LLM_MODEL}


@app.post("/api/translate")
async def translate_endpoint(req: TranslateRequest):
    if LLM_PROVIDER == "none":
        raise HTTPException(400, "LLM_PROVIDER sedang 'none'.")
    teks = req.text.strip()
    if not teks:
        raise HTTPException(400, "Teks tidak boleh kosong.")

    prompt = (
        f"Terjemahkan teks berikut ke bahasa '{req.target_lang}'. "
        "Outputkan hanya hasil terjemahannya tanpa penjelasan tambahan.\n\n"
        f"{teks}"
    )
    async with httpx.AsyncClient(timeout=120) as client:
        try:
            hasil = await panggil_llm(client, prompt)
        except RuntimeError as e:
            raise HTTPException(502, str(e))
    return {"target_lang": req.target_lang, "translated_text": hasil}


@app.post("/api/tts")
async def tts_endpoint(req: TTSRequest):
    teks = req.text.strip()
    if not teks:
        raise HTTPException(400, "Teks tidak boleh kosong.")

    def _buat_mp3() -> bytes:
        buf = io.BytesIO()
        gTTS(text=teks, lang=req.lang).write_to_fp(buf)
        buf.seek(0)
        return buf.read()

    audio_bytes = await run_in_threadpool(_buat_mp3)
    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": 'inline; filename="tts.mp3"',
            "Content-Length": str(len(audio_bytes)),
        },
    )