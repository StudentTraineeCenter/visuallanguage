# VisualLanguage.ai (Object Teacher)

[![CodeQL](https://github.com/StudentTraineeCenter/visuallanguage/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/StudentTraineeCenter/visuallanguage/actions/workflows/github-code-scanning/codeql/badge.svg)

**[🇨🇿 Česky](#česky) | [🇬🇧 English](#english)**

---

## 🇨🇿 Česky

**VisualLanguage.ai** je multiplatformní mobilní aplikace (Android & iOS) propojená s cloudovým AI backendem, která učí cizí jazyky pomocí vizuálního pojmenovávání reálných předmětů v reálném čase. Uživatel namíří kameru telefonu na předmět, aplikace ho rozpozná, zobrazí jeho název ve zvoleném jazyce (včetně přepisu do latinky u ruštiny a řečtiny) a po klepnutí ho nahlas vysloví.

### Hlavní funkce a architektura
* **Rozpoznávání 15 tříd objektů:** `bag`, `bed`, `bird`, `book`, `cat`, `chair`, `cup`, `dog`, `horse`, `lamp`, `pants`, `shirt`, `shoe`, `table`, `tree`.
* **6 podporovaných jazyků:** angličtina (`en`), francouzština (`fr`), němčina (`de`), ruština (`ru`), španělština (`es`) a řečtina (`el`).
* **Mobilní aplikace (React Native):** živá kamera (`VisionCamera`), stabilizace predikce proti blikání, systémový převod textu na řeč (TTS), lokální knihovna uložených slovíček, 2 režimy kvízů (*Napiš slovo* a *Najdi předmět kamerou*) a 8 barevných motivů.
* **Cloudové inference API (FastAPI + ONNX Runtime):** běží na `https://onrender.com`, zpracovává snímky pouze v paměti (bez ukládání na disk) a podporuje formáty JPEG (Android) i HEIC (iOS) přes `pillow-heif`.

### Repozitáře projektu (STC)
* **ML, dataset & dokumentace:** [StudentTraineeCenter/visuallanguage](https://github.com/StudentTraineeCenter/visuallanguage)
* **Mobilní aplikace (Android `.apk` & iOS `.ipa`):** [StudentTraineeCenter/visuallanguage-app](https://github.com)
* **Cloudové inference API (Render):** [StudentTraineeCenter/visual-language-api](https://github.com)

### Výsledky modelu a vizualizace
* **C-RADIOv2-L (NVIDIA TAO transfer learning):** **98,3 %** validační přesnost / **97,6 %** testovací přesnost (`mAP 0,993`).
* **MobileNetV3-Large (produkční ONNX model v cloudu):** **91,5 %** přesnost při nízké latenci.

| Matice záměn (Confusion Matrix) | Průběh tréninku (Training Curves) |
| :---: | :---: |
| ![Confusion Matrix](docs/results/confusion_matrix_test.png) | ![Training Curves](docs/results/training_curves.png) |

### Uživatelský manuál (rychlý start)
1. Nainstalujte mobilní aplikaci (`.apk` pro Android nebo `.ipa` pro iOS) a povolte přístup ke kameře.
2. V levém menu (`☰`) vyberte jazyk, který se chcete učit, a barevný motiv.
3. Namiřte rámeček kamery na reálný předmět — po ustálení predikce se zobrazí bublina se slovem; klepnutím na bublinu se slovo vysloví, spodním tlačítkem ho uložíte do knihovny.

---

## 🇬🇧 English

**VisualLanguage.ai** is a cross-platform mobile application (Android & iOS) backed by a cloud AI inference API that teaches foreign vocabulary through real-time visual object recognition. Point your phone camera at an everyday object to instantly see its name in your target language (including Latin transliteration for Russian and Greek) and hear native text-to-speech pronunciation.

### Key Features & Architecture
* **15 Object Classes:** `bag`, `bed`, `bird`, `book`, `cat`, `chair`, `cup`, `dog`, `horse`, `lamp`, `pants`, `shirt`, `shoe`, `table`, `tree`.
* **6 Languages:** English (`en`), French (`fr`), German (`de`), Russian (`ru`), Spanish (`es`), and Greek (`el`).
* **Mobile App (React Native):** Live camera (`VisionCamera`), two-frame prediction stabilization, native text-to-speech (TTS), private saved vocabulary library, two interactive quiz modes (*Type the word* and *Find the object*), and 8 color themes.
* **Cloud Inference API (FastAPI + ONNX Runtime):** Deployed on `https://onrender.com`, processes uploaded frames strictly in memory, and decodes both Android JPEG and iOS HEIC images via `pillow-heif`.

### Project Repositories
* **ML Pipeline, Dataset & Results:** [StudentTraineeCenter/visuallanguage](https://github.com/StudentTraineeCenter/visuallanguage)
* **Mobile App (Android `.apk` & iOS `.ipa`):** [StudentTraineeCenter/visuallanguage-app](https://github.com)
* **Cloud Inference API:** [StudentTraineeCenter/visual-language-api](https://github.com)

### Status
- [x] Dataset pipeline (15 classes, train/val/test split)
- [x] Model training & evaluation (`C-RADIOv2-L` 97.6% test acc, `MobileNetV3-Large` 91.5% ONNX)
- [x] Cloud FastAPI + ONNX Runtime deployment on Render
- [x] Cross-platform React Native mobile app (Android `.apk` & iOS `.ipa`)

### Build the Image Dataset & Run Locally
```powershell
python -m pip install fiftyone Pillow numpy
python ml\scripts\download_photos.py --sources open-images --per-class 10000 --oversample 6 --delete-originals
python ml\scripts\split_photos.py --train-count 7000 --val-count 1500 --test-count 1500
python ml\scripts\package_dataset.py
python ml\scripts\verify_projekt.py
```
