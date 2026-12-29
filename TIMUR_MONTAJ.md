# Timur aka (Rieker) — Reels montaj qo'llanmasi

Bu fayl Timur aka intervyu reelslarini montaj qilish uchun barcha qoidalar, uslub va ish tartibini jamlaydi.
Kod: `projects/` ichida. Eng yangi va to'liq shablon — `projects/v81` (keyin `v80`).

## 1. Qattiq qoidalar (buzilmaydi)
1. **Gapni o'rtasidan kesmang, so'z boshini qirqmang.** Kesish faqat jimlikda. Har kesishdan keyin energiya auditi (`scripts/edges.py`): uzilgan har chegaradan tashqaridagi 20 ms RMS (highpass) < −36 dB.
2. **Parazit so'zlar va pauzalar kesiladi**, sezilmaydigan qilib: «э-э», «опять же», «и так далее», «вот это я тоже хотел подчеркнуть» kabi. Cho'zilgan so'z ichini (masalan «когда», «наши») kesib bo'lmaydi — foydalanuvchiga ayting.
3. **Subtitrlarda nuqta yo'q.**
4. **Matn hech qachon yuzga tushmasin.**
5. **O'lcham:** asosiy so'zlar 72–120 px, kichik matn ~44–48 px.
6. **Animatsiyalar silliq**, kesishda zoom sakrashi bo'lmasin.
7. **Iliq rang grade.** Yuz o'tkir (sharp) bo'lsin.
8. **Instagram xavfsiz zonasi:** tepada ~220 px, pastda ~300 px bo'sh (kontent y = 220…1620). Barcha matn va animatsiya yashil zonada.
9. **Hook ko'z darajasida va 1-kadrdan ko'rinadi.**
10. **Hamma subtitr va kesishni o'zingiz tekshiring** (kesilgan ovozni whisper bilan qayta transkripsiya qiling).
11. **Narx/fakt to'qilmaydi.** Noaniq so'zlarni ro'yxat qilib foydalanuvchidan so'rang.
12. **SFX yo'q.** Yengil fon musiqasi mumkin (`scripts/music.py`, sidechain bilan ovoz ostida).
13. **Har yangi videoga yangi uslub.**
14. **Oyoq kadrlari kerak emas** (v81 fikri) — kadr butun video davomida yuzda.
15. **B-roll rasm ustiga yozuv qo'yilmaydi** (v81 v1_2 fikri) — rasm toza, faqat 3D harakat.
16. **Nomlash:** `Rieker_Timur_Mavzu_reels_vN.mp4`, tuzatish `vN_1`, `vN_2`. Eski versiyalar o'chirilmaydi.

## 2. Uslub (Timur aka shaxsiy brendi)
- Format 1080×1920, 25 fps. Ekran ikkiga bo'lingan: tepada Timur aka (yuz ~y 0.43), pastda vizual panel.
- Tomoshabin ko'zi **pastdagi vizual panelda** tursin: gapga mos real kadrlar (AI rasm + pseudo-3D dolly, `br_frame()` warpPerspective), 0.35 s crossfade.
- Panel tepasida qizil chiziq (7 px). Rieker logotipi, qizil Rieker devori kadrda.
- Shrift: Inter ExtraBold. Hook — 96 px, kalit so'z sariq bilan.
- Subtitr karaoke uslubida, panel ustida, qora yumaloq plashka bilan.
- Yakuniy karta ~2.6 s: Rieker logo + qisqa shior.
- Video 1.15× tezlashtiriladi (`setpts=PTS/1.15`, ovoz `atempo=1.15`).

Oldingi uslublar (takrorlamang): m5050, t2, t3 (3 reels), tb, v80 «shahar muammolari» (shahar xaritasi), v81 «trotuar» (real AI b-roll panel).

## 3. Ish tartibi
1. Videoni Drive'dan oling → `src/raw.mp4` (kerak bo'lsa `transpose=1`).
2. Transkripsiya: faster-whisper `large-v3` int8 (rus tili), `initial_prompt` bilan parazit so'zlarni chiqarish → `cache/asr.json`.
3. `plan/plan.py`: `SEGS` (manba vaqtlari), `FILLERS`, `END_CARD`.
4. `python3 scripts/build_segs.py` → pauzalar qisqaradi (`PAD_END, PAD_ON, MINRUN, MINPIECE = 0.06, 0.09, 0.14, 0.30`), keyin `scripts/edges.py` audit.
5. `python3 scripts/audio.py` → `cache/cut.raw`; DFN shovqin tozalash (`projects/ny/scripts/dfn.py cache/cut.raw cache/cut_df.raw 12`).
6. Ovoz zanjiri:
   `highpass=f=80,adeclick,atempo=1.15,equalizer=f=160:t=q:w=0.9:g=2,equalizer=f=420:t=q:w=1.2:g=-2.5,equalizer=f=3300:t=q:w=1.4:g=2,highshelf=f=9000:g=1.5,deesser=i=0.4,acompressor=threshold=-20dB:ratio=3:attack=6:release=150:makeup=2.5,loudnorm=I=-14:TP=-1.5:LRA=8`
7. Musiqa + mix: `scripts/music.py $D`, keyin
   `[0:a]aformat=channel_layouts=stereo,asplit[v][sc];[1:a]volume=0.85[mm];[mm][sc]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=500:makeup=1[m];[v][m]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.89`
8. Avval bir nechta still (hook, har sahna, yakuniy karta), keyin to'liq render 4 bo'lakda parallel: `python3 scripts/render.py work/p_A.mp4 A B`, concat.
9. B-roll: ElevenLabs `bytedance-seedream-5-lite`, 1:1, 2560 px (~106 kredit/rasm). Avval narxni ayting va rozilik oling; bir vaqtda 2 tadan ortiq chaqirmang; qayta urinish uchun qayta chaqirmang. Rasmlar AI ekanini foydalanuvchiga ayting.
10. Encode (Instagram):
    `-c:v libx264 -preset slow -crf 18 -maxrate 14M -bufsize 28M -profile:v high -level:v 4.2 -pix_fmt yuv420p -c:a aac -b:a 192k -ar 48000 -movflags +faststart`
    + yengil `_tg` versiya (~4000k, < 30 MB).
11. Contact sheet bilan tekshiring, keyin yuboring: nima qilindi, nima kesildi, noaniq so'zlar.

## 4. Nashr qilish
Caption va akkauntni foydalanuvchi tasdiqlamaguncha hech narsa chiqarilmaydi.

## 5. Kerakli vositalar
Python 3 (numpy, opencv-python, Pillow, soundfile, faster-whisper, DeepFilterNet `df`), ffmpeg, Inter shrifti.
Manba videolar, renderlar va oraliq fayllar repoda yo'q (`.gitignore`).
