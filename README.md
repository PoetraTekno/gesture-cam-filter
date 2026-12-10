# Gesture-Controlled Camera & Filter App

Aplikasi kamera Computer Vision real-time berbasis **OpenCV**, **MediaPipe HandLandmarker**, dan **NumPy** yang memungkinkan pengguna memilih filter kamera menggunakan gestur tangan kiri dan mengambil foto dengan hitung mundur 3 detik menggunakan gestur tangan kanan.

## Fitur Utama

- **Real-Time Mirror Webcam**: Tampilan kamera dibalik secara horizontal agar posisi tangan kiri dan kanan sesuai dengan perspektif pengguna.
- **Kontrol Filter (Tangan Kiri / `Left`)**: Mengganti efek filter secara real-time berdasarkan jumlah jari yang diangkat (dengan stabilisasi 3 frame):
  - **1 Jari**: Normal (Tanpa Filter)
  - **2 Jari**: Grayscale
  - **3 Jari**: Sepia
  - **4 Jari**: Cartoonify
  - **5 Jari**: Canny Edge Detection
- **Shutter Foto (Tangan Kanan / `Right`)**: Pose **mengepal (0 jari)** atau pose **"OK"** memicu hitung mundur **3 detik** di layar sebelum mengambil foto.
- **Clean Capture**: Foto yang disimpan ke folder `result/` hanya menerapkan efek filter kamera, tanpa menyertakan garis landmark tangan maupun teks status UI/countdown.
- **Kompatibel dengan API Terbaru**: Menggunakan `mediapipe.tasks.vision.HandLandmarker` (`RunningMode.VIDEO`) dan operasi matriks NumPy 2.x.

## Struktur Projek

```text
.
├── main.py             # Aplikasi utama: akses kamera, deteksi gestur, UI, dan clean capture
├── filters.py          # Modul pengolahan citra (Normal, Grayscale, Sepia, Cartoonify, Canny)
├── requirements.txt    # Daftar dependensi Python
├── .gitignore          # Mengabaikan folder result/, models/, cache, dan repo referensi
├── models/             # Folder model MediaPipe (hand_landmarker.task diunduh otomatis)
└── result/             # Folder output foto hasil tangkapan (.jpg)
```

## Instalasi

1. Pastikan Python (disarankan Python 3.10–3.13) sudah terpasang.
2. Pasang seluruh dependensi:
   ```powershell
   pip install -r requirements.txt
   ```

## Cara Menjalankan

Jalankan aplikasi dari root folder projek:

```powershell
python main.py
```

- Saat dijalankan pertama kali, program akan mengunduh model `hand_landmarker.task` secara otomatis ke folder `models/` (membutuhkan koneksi internet).
- Tekan **`Q`** atau **`ESC`** pada jendela kamera untuk keluar dari aplikasi.

## Kontrol Gestur Tangan

| Tangan | Gestur | Aksi |
| :--- | :--- | :--- |
| **Kiri (`Left`)** | 1 Jari | Filter **Normal** |
| **Kiri (`Left`)** | 2 Jari | Filter **Grayscale** |
| **Kiri (`Left`)** | 3 Jari | Filter **Sepia** |
| **Kiri (`Left`)** | 4 Jari | Filter **Cartoonify** |
| **Kiri (`Left`)** | 5 Jari | Filter **Canny Edge** |
| **Kanan (`Right`)** | Mengepal (0 Jari) / Pose **OK** | Mulai hitung mundur **3 detik** & simpan foto ke `result/` |
