# Notulen Rapat Otomatis (Speech-to-Text + LLM)

Contoh project Cloud Computing: Docker untuk AI.
Upload rekaman rapat → ditranskrip oleh **Whisper** → dirangkum menjadi notulen oleh **LLM**.

## Pilih Mode

| | **Mode Ringan** (default) | **Mode Lokal** |
|---|---|---|
| Untuk | Laptop mahasiswa | Server lab / PC dosen |
| RAM minimal | ±4 GB | ±8 GB (16 GB lebih nyaman) |
| Container | 1 (`notulen-app`, image kecil) | 3 (`app`, `ollama`, `ollama-pull`) |
| Whisper | API Groq (gratis) | faster-whisper di mesin sendiri |
| LLM | API Groq / Gemini / Ollama kampus | Ollama (qwen2.5:3b) di mesin sendiri |
| Internet | Perlu saat dipakai | Hanya saat download pertama |
| Kecepatan | Sangat cepat | Tergantung CPU/GPU |

```
MODE RINGAN
[Browser] -> [notulen-app] --HTTPS--> [Groq Whisper API]
                           --HTTPS--> [Groq / Gemini / Ollama kampus]  (endpoint OpenAI-compatible)

MODE LOKAL
[Browser] -> [notulen-app + faster-whisper] --> [ollama : qwen2.5:3b]
```

---

## Mode Ringan (laptop mahasiswa)

1. Buat API key gratis di **https://console.groq.com/keys** (login dengan akun Google, tanpa kartu kredit).
2. Siapkan konfigurasi:
   ```bash
   cd notulen-rapat-ai
   cp .env.example .env
   # buka .env, isi STT_API_KEY dan LLM_API_KEY dengan key Groq
   ```
3. Jalankan:
   ```bash
   docker compose up -d --build
   curl http://localhost:8000/health
   ```
4. Buka **http://localhost:8000**.

Di file `.env` ada 4 pilihan LLM: **[A] Groq**, **[B] Gemini**, **[C] server Ollama kampus**, **[D] tanpa ringkasan**.

> **Batas free tier:** Groq membatasi ukuran file audio 25 MB. Aplikasi otomatis mengompres audio
> (MP3 mono 16 kHz 32 kbps ≈ 14 MB/jam), jadi audio rapat hingga ±1,5 jam masih muat untuk transkripsi.
>
> Untuk ringkasan, transkrip panjang (rapat 1 jam ≈ 20 ribu token) melebihi batas token per menit free tier.
> Karena itu aplikasi merangkum **bertahap**: transkrip dipotong per ±12.000 karakter (`LLM_CHUNK_CHARS`),
> tiap potongan diringkas, lalu hasilnya disusun menjadi notulen akhir. Jika kena error 429, aplikasi
> menunggu dan mengulang otomatis (`LLM_MAX_RETRY`), sehingga rapat panjang tetap berhasil, hanya lebih lama
> (rapat 1 jam bisa butuh beberapa menit untuk ringkasan).

## Mode Lokal (server lab)

```bash
docker compose -f docker-compose.lokal.yml up -d --build
docker compose -f docker-compose.lokal.yml logs -f ollama-pull   # tunggu download model
```

Dengan GPU NVIDIA:
```bash
docker compose -f docker-compose.lokal.yml -f docker-compose.gpu.yml up -d --build
```
Mode GPU butuh driver NVIDIA + `nvidia-container-toolkit` di host. Image app otomatis memasang library
CUDA 12 (cuBLAS + cuDNN 9) yang dibutuhkan faster-whisper (`requirements-gpu.txt`), sehingga image lebih besar (±2–3 GB).

Container Ollama di mode ini memakai `OLLAMA_CONTEXT_LENGTH=8192`. Tanpa itu, Ollama hanya memakai
konteks 2048–4096 token dan memotong transkrip panjang **tanpa pesan error**.

### Server LLM bersama untuk satu kelas (opsi [C])

Dosen/laboran menjalankan **satu** Ollama di server lab, mahasiswa memakai Mode Ringan dan mengarahkan
`LLM_BASE_URL=http://IP_SERVER_LAB:11434/v1`. Laptop mahasiswa tetap ringan, tanpa perlu API key LLM,
dan sekaligus menjadi contoh nyata arsitektur *shared AI service* di cloud privat kampus.
Batasi akses port 11434 hanya untuk jaringan lab (firewall), karena Ollama tidak punya autentikasi.
Jalankan Ollama server dengan `OLLAMA_CONTEXT_LENGTH=8192` (atau lebih) agar transkrip tidak terpotong.

---

## Contoh Audio untuk Uji Coba

Folder `contoh/` berisi rekaman simulasi rapat koordinasi unit TIK (±2 menit, 2 pembicara, **bahasa Inggris**):

| File | Ukuran |
|---|---|
| `contoh/rapat-contoh.mp3` | ±1 MB |
| `contoh/rapat-contoh.wav` | ±5 MB |

Saat mengunggah, pilih **Bahasa: English**. Notulen tetap dihasilkan dalam Bahasa Indonesia.
Untuk tugas, coba juga dengan rekaman rapat berbahasa Indonesia milik sendiri.

```bash
curl -X POST http://localhost:8000/api/notulen \
  -F "file=@contoh/rapat-contoh.mp3" -F "judul=Rapat Koordinasi Unit TIK" -F "bahasa=en"
```

## Lewat API (tanpa browser)

```bash
curl -X POST http://localhost:8000/api/notulen \
  -F "file=@rapat.mp3" -F "judul=Rapat Koordinasi" -F "bahasa=id"
```

Dokumentasi API otomatis: **http://localhost:8000/docs**

## Perintah Berguna

```bash
docker compose ps                    # status container
docker compose logs -f app           # log aplikasi
docker stats                         # pemakaian CPU/RAM tiap container
docker images | grep notulen         # bandingkan ukuran image mode ringan vs lokal
docker compose down                  # stop
```

## Ide Pengembangan (untuk tugas mahasiswa)

1. **Bandingkan mode**: ukur waktu proses, pemakaian RAM (`docker stats`), ukuran image, dan akurasi (WER) mode ringan vs lokal.
2. **Bandingkan provider LLM** (Groq vs Gemini vs Ollama lokal) untuk kualitas notulen.
3. **Diarization**: bedakan pembicara (Pembicara 1, 2, …).
4. **Simpan riwayat** notulen ke PostgreSQL (container tambahan) + halaman daftar rapat.
5. **Export ke DOCX/PDF** dengan format kop surat.
6. **Audio panjang**: potong otomatis per 10 menit lalu gabungkan transkripnya.
7. **Deploy ke cloud** (VPS / Google Cloud Run) dengan HTTPS (Nginx/Traefik) dan API key disimpan sebagai secret.

## Troubleshooting

| Masalah | Solusi |
|---|---|
| `STT_API_KEY belum diisi` | Pastikan file `.env` ada dan key sudah diisi, lalu `docker compose up -d` lagi |
| Error 401 dari API | API key salah / kedaluwarsa |
| Error 429 dari API | Kena batas kuota free tier, tunggu 1 menit |
| Error "model not found / decommissioned" | Ganti `LLM_MODEL` sesuai daftar model terbaru provider |
| Mode lokal lambat / container mati | Pakai `WHISPER_MODEL=base` atau `tiny`, atau gunakan Mode Ringan |
