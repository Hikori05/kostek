# Prompty do Nano Banana – Kostek AI

Poniżej masz gotowe prompty do wklejenia w **Nano Banana** (format `16:9`, idealny na slajd prezentacji lub plakat projektu).
**Wskazówka:** Najostrzejsze polskie napisy w Nano Banana wychodzą, gdy opis sceny jest po angielsku, a dokładne etykiety tekstowe w cudzysłowach po polsku (Wariant 1).

---

## Wariant 1 (Zalecany): Pełna infografika projektu z polskimi napisami (`16:9`)

```text
Create a sleek, ultra-clean, high-resolution 16:9 technical infographic poster presenting a veterinary AI medical imaging project called "Kostek AI".

Visual style:
- Modern dark clinical UI aesthetic matching a dark-slate web app: deep navy background (#070B14) with subtle radial cyan (#38BDF8) and emerald (#22C55E) glow, crisp dark cards (#111827) with thin glowing borders (#24304A), sharp modern sans-serif typography, vector-crisp medical illustration, zero clutter, perfectly legible Polish text.

Top Header:
- Left: glowing cyan rounded square logo badge with letter "K", bold white title "KOSTEK AI", subtitle "Automatyczny pomiar kąta TPA na zdjęciach RTG kończyn psów".
- Right: green status pill "100% w pamięci RAM • Zero zapisu na dysku".

Centerpiece (Left-Center focal visual):
- A clean, realistic veterinary lateral radiograph (X-ray) of a canine tibia (stifle/knee at the top, tarsus/ankle at the bottom) framed inside a sleek medical viewer card.
- Precise geometric overlay drawn cleanly on the X-ray:
  - Four small crisp red dots with thin white outlines labeled: "P1 (Talus)", "P2 (Eminence)", "P3 (Cranial)", "P4 (Caudal)".
  - Bright amber-yellow line connecting P1 to P2 (tibial long axis).
  - Bright green line connecting P3 to P4 (tibial plateau line).
  - Subtle dashed perpendicular 90° reference line and a glowing cyan angle arc labeled "TPA: 29.6°".

Right Side – 4-Step System Pipeline (vertical or grid cards with subtle connecting arrows):
1. "1. Wejście RTG" — "Przesłanie zdjęcia w przeglądarce (FastAPI) + auto-kadrowanie czarnych pasów".
2. "2. Detekcja AI" — "Model YOLO-pose (ONNX Runtime) wykrywa 4 punkty anatomiczne P1–P4 w ~44 ms".
3. "3. Geometria TPA" — "Automatyczne wyliczenie kąta nachylenia plateau względem osi piszczeli".
4. "4. Wynik i Eksport" — "Podgląd Oryginał vs Wynik z zoomem + pobranie JPG i raportu Excel (.xlsx)".

Bottom Metrics Bar (4 clean dark KPI cards in a row):
- Card 1: "44 ms" / "Czas analizy obrazu (ONNX)"
- Card 2: "10,6°" / "Średni błąd TPA (spadek z 17,7°)"
- Card 3: "3,5× mniej" / "Błąd punktu P1 (671 px → 191 px)"
- Card 4: "ML Dashboard" / "Trening GPU, podgląd danych i wybór modelu"

Keep all text razor-sharp, correctly spelled in Polish, well-aligned, with generous spacing and balanced visual hierarchy like a winning university AI engineering presentation slide.
```

---

## Wariant 2: Pełna infografika w języku angielskim (`16:9`)

```text
Create a high-resolution 16:9 modern clinical-tech infographic slide showcasing an AI veterinary orthopedics project named "Kostek AI — Automated Canine Tibial Plateau Angle (TPA) Measurement".

Aesthetic:
- Dark slate medical AI dashboard theme (#070B14 background, #111827 glass cards, #24304A crisp borders, cyan #38BDF8, amber #FFC800, and emerald #22C55E accents), minimalist scientific typography, crisp lines, presentation-ready layout.

Left Panel (Main Visual):
- High-contrast lateral X-ray radiograph of a canine tibia inside a modern viewer card.
- Clean geometric annotations: 4 small sharp red keypoints with white rings labeled "P1 Talus", "P2 Eminence", "P3 Cranial", "P4 Caudal"; yellow tibial axis line (P1–P2); green tibial plateau line (P3–P4); dashed 90° reference line; cyan angle readout badge "TPA: 29.6°".

Right Panel (End-to-End Architecture Flow):
- Step 1: "Upload X-Ray" — FastAPI web app, in-memory RAM processing, automatic black-border cropping.
- Step 2: "YOLO-pose ONNX" — Multi-model selector (kostek-v5s, kostek-lines), ~44 ms inference.
- Step 3: "Geometric TPA Solver" — Vector dot-product angle calculation from P1–P4.
- Step 4: "Clinical Output" — Side-by-side zoom viewer, annotated JPG & Excel (.xlsx) report + local GPU ML Dashboard.

Bottom KPI Strip:
- "44 ms" Inference Time | "10.6°" Mean TPA Error (improved from 17.7°) | "3.5× Lower" P1 Ankle Error | "Zero Disk Storage" Privacy-First RAM Pipeline.
```

---

## Wariant 3: Baner tytułowy / slajd otwierający prezentację (minimalistyczny `16:9`)

```text
Minimalist futuristic veterinary medical AI hero banner in 16:9 widescreen format. Deep dark navy background (#070B14) with subtle glowing cyan grid lines. On the right side, an artistic, crisp lateral X-ray silhouette of a dog's tibia bone with a delicate glowing yellow vertical axis (P1–P2), a glowing green plateau line (P3–P4), four sharp red anatomical landmark dots with white halos, and a clean cyan geometric angle arc reading "TPA". On the left side, clean bold typography: "KOSTEK AI" in white with a subtle cyan glow, and subtitle below: "Automatyczny pomiar kątów deformacji kości na zdjęciach RTG • YOLO-pose & ONNX". Ultra-clean, high-end keynote slide cover, no clutter, razor-sharp text.
```
