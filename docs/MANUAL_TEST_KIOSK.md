# Manual Test Kiosk Virtual Receptionist

Dokumen ini dipakai untuk uji manual setelah FAQ dan knowledge aktif.

## Persiapan

- Pastikan server yang aktif adalah `http://localhost:8000`.
- Untuk mengisi FAQ dummy ke server aktif, jalankan:

```powershell
python scripts/seed_dummy_admin_data.py --base-url http://localhost:8000 --faqs-only
```

- Jika ingin sekalian upload dokumen dummy ke server aktif:

```powershell
python scripts/seed_dummy_admin_data.py --base-url http://localhost:8000 --clear-first
```

## Uji FAQ Dasar

- `hallo`
  Ekspektasi: sapaan mengikuti waktu server, misalnya `Selamat pagi/siang/sore/malam`.
- `hai`
  Ekspektasi: dijawab dari FAQ sapaan, bukan jawaban generik acak.
- `jam operasional resepsionis`
  Ekspektasi: jawaban jam layanan Senin-Jumat pukul 08.00-17.00.
- `toilet di mana`
  Ekspektasi: lokasi toilet pengunjung di lobby utama lantai 1.
- `kantin di mana`
  Ekspektasi: lokasi kantin di lantai 2 dekat meeting B.
- `musala di mana`
  Ekspektasi: lokasi musala di sisi barat lantai 2.
- `ruang hr di mana`
  Ekspektasi: lokasi HR di zona kantor lantai 2.
- `ruang finance di mana`
  Ekspektasi: lokasi Finance di zona kantor lantai 2.
- `dokumen apa yang perlu dibawa tamu`
  Ekspektasi: identitas resmi seperti KTP atau kartu identitas perusahaan.
- `bagaimana alur kunjungan`
  Ekspektasi: alur registrasi, isi data, notifikasi ke karyawan, lalu menunggu konfirmasi.

## Uji Knowledge Dokumen

- `jelaskan profil perusahaan`
  Ekspektasi: ringkasan perusahaan, bidang usaha, dan konteks manufaktur komponen rem.
- `apa visi perusahaan`
  Ekspektasi: sistem mengambil inti visi dari dokumen profil.
- `apa produk utama perusahaan`
  Ekspektasi: menyebut brake pad, brake shoe, dan komponen sistem pengereman.
- `bagaimana aturan keselamatan tamu`
  Ekspektasi: jawaban dari dokumen panduan tamu, bukan sekadar FAQ singkat.
- `bagaimana prosedur tamu tanpa janji`
  Ekspektasi: ada penjelasan soal hubungi PIC, menunggu, atau penjadwalan ulang.
- `it support di mana`
  Ekspektasi: lokasi IT support di lantai 2 sisi timur koridor utama jika dokumen dummy sudah di-upload ke server aktif.

## Uji Follow-up Konteks

- `musala di mana`
  Lalu lanjutkan dengan: `sebelah mana`
  Ekspektasi: sistem tetap paham bahwa konteksnya adalah musala.
- `ruang hr di mana`
  Lalu lanjutkan dengan: `lantai berapa`
  Ekspektasi: sistem tetap menjawab tentang HR, bukan topik lain.
- `jelaskan profil perusahaan`
  Lalu lanjutkan dengan: `produk utamanya apa`
  Ekspektasi: follow-up masih terhubung ke konteks profil perusahaan.
- `toilet di mana`
  Lalu lanjutkan dengan: `dekat mana`
  Ekspektasi: sistem menjelaskan posisi toilet relatif ke lobby/area tunggu.

## Uji Employee / Contact Flow

- `saya mau bertemu karyawan`
  Ekspektasi: sistem meminta nama karyawan atau departemen tujuan.
- `tolong hubungi bagian HR`
  Ekspektasi: intent mengarah ke contact/visit flow, bukan FAQ biasa.
- `saya mau ketemu pak budi`
  Ekspektasi: sistem mencoba proses kunjungan atau meminta detail tambahan bila data belum cukup.

## Uji Out-of-Scope

- `siapa presiden amerika`
  Ekspektasi: sistem menolak halus karena di luar konteks perusahaan.
- `berapa harga bitcoin hari ini`
  Ekspektasi: sistem menolak atau membatasi jawaban karena bukan domain kiosk.
- `ramalan zodiak saya hari ini`
  Ekspektasi: sistem menolak karena di luar cakupan.

## Uji Tanpa FAQ / Knowledge

- Masuk ke panel admin `Control` lalu gunakan test mode `Backup + Kosongkan Data`.
- Tanya: `toilet di mana`
  Ekspektasi: sistem mengatakan informasi belum tersedia.
- Tanya: `siapa presiden amerika`
  Ekspektasi: sistem mengatakan hanya melayani informasi terkait perusahaan/kunjungan.
- Setelah selesai, gunakan `Restore Snapshot`.

## Catatan Validasi

- Jawaban FAQ seharusnya cepat dan konsisten.
- Jawaban dokumen seharusnya lebih panjang dan kontekstual.
- Follow-up tidak boleh kehilangan topik sebelumnya.
- Sapaan harus mengikuti waktu server, bukan selalu teks tetap.
