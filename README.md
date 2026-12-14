# Prediksi Harga Jual Motor Bekas

Tugas Besar Machine Learning (Part 3) — Dafa Ariel Nurliansyah, NPM 202343501500.

Aplikasi web untuk memperkirakan harga jual motor bekas. Model dilatih di Google Colab
(dataset Kaggle *Motorcycle Dataset* oleh Nehal Birla) dan disimpan sebagai `model/model_harga_motor.pth`.

## Struktur
```
app.py                    # backend Flask + API /api/predict
model/model_harga_motor.pth   # model hasil Google Colab
templates/index.html      # antarmuka (HTML)
static/style.css, script.js   # CSS dan JavaScript
requirements.txt
```

## Menjalankan
```bash
pip install -r requirements.txt
python app.py
```
Buka http://localhost:5000

## Catatan
- Harga pada dataset aslinya dalam Rupee India; aplikasi mengonversinya ke Rupiah dengan kurs tetap di `app.py` (`KURS_INR_IDR`, default 190). Semua tampilan dan input memakai Rupiah.
- Hasil adalah acuan awal, bukan harga transaksi pasti.
- File `.pth` berisi pipeline scikit-learn dan dimuat dengan `torch.load(..., weights_only=False)`; hanya muat file model dari sumber tepercaya.
