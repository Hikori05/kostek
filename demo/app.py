import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from openpyxl import Workbook
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel

if getattr(sys, "frozen", False):
    BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    _ext_models = Path(sys.executable).resolve().parent / "models"
    MODELS_DIR = _ext_models if _ext_models.exists() else BASE_DIR / "models"
else:
    BASE_DIR = Path(__file__).resolve().parent
    MODELS_DIR = BASE_DIR / "models"
DEFAULT_MODEL = "kostek-v5s.onnx"

IMGSZ = 640         # używane tylko, gdy model ma dynamiczny rozmiar wejścia
CONF_THRES = 0.25   # minimalna pewność detekcji

NAMES = ["P1", "P2", "P3", "P4"]
NK = len(NAMES)

MODEL_LABELS = {
    "kostek-v5s.onnx": "Kostek v5s (nowy – czyste RTG, domyślny)",
    "kostek-lines.onnx": "Kostek lines (nowy – RTG z liniami)",
    "kostek-v4s.onnx": "Kostek v4s (poprzednia wersja – 1024 px)",
}

PROVIDERS = [
    p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
    if p in ort.get_available_providers()
]
_SESSION_CACHE: dict[str, tuple[ort.InferenceSession, str, int, int]] = {}


def list_models() -> list[dict[str, str]]:
    files = sorted(p.name for p in MODELS_DIR.glob("*.onnx"))
    if DEFAULT_MODEL in files:
        files.remove(DEFAULT_MODEL)
        files.insert(0, DEFAULT_MODEL)
    return [
        {"file": name, "label": MODEL_LABELS.get(name, name)}
        for name in files
    ]


def get_model(model_file: str) -> tuple[ort.InferenceSession, str, int, int]:
    available = {m["file"] for m in list_models()}
    if not available:
        raise FileNotFoundError(
            f"Brak modeli .onnx w {MODELS_DIR}\nWyeksportuj wagi: python export_onnx.py --weights best.pt"
        )
    if model_file not in available:
        raise HTTPException(status_code=400, detail=f"Nieznany model: {model_file}")

    if model_file not in _SESSION_CACHE:
        model_path = MODELS_DIR / model_file
        sess = ort.InferenceSession(str(model_path), providers=PROVIDERS)
        inp_name = sess.get_inputs()[0].name
        shape = sess.get_inputs()[0].shape
        if all(isinstance(v, int) for v in shape[2:]):
            mh, mw = shape[2], shape[3]
        else:
            mh = mw = IMGSZ
        _SESSION_CACHE[model_file] = (sess, inp_name, mh, mw)
    return _SESSION_CACHE[model_file]


def preprocess(img: Image.Image, model_h: int, model_w: int):
    """Letterbox jak w Ultralytics: zachowanie proporcji + szare pola (114)."""
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    scale = min(model_h / h, model_w / w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)

    dw, dh = (model_w - nw) / 2, (model_h - nh) / 2
    left, top = round(dw - 0.1), round(dh - 0.1)

    canvas = np.full((model_h, model_w, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized

    blob = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(blob), scale, left, top


def xray_bbox(im_rgb: Image.Image, thr: int = 10, color_thr: int = 18):
    """Zwraca (x0, y0, x1, y1) nieczarnego prostokąta RTG z pominięciem kolorowych linii."""
    r, g, b = im_rgb.split()
    gray = im_rgb.convert("L")
    d1 = ImageChops.difference(r, g)
    d2 = ImageChops.difference(g, b)
    d3 = ImageChops.difference(r, b)
    color = ImageChops.lighter(ImageChops.lighter(d1, d2), d3)
    bright_m = gray.point(lambda p: 255 if p > thr else 0)
    gray_m = color.point(lambda p: 255 if p <= color_thr else 0)
    bbox = ImageChops.darker(bright_m, gray_m).getbbox()
    if bbox is None:
        return (0, 0, im_rgb.width, im_rgb.height)
    return bbox


def crop_black_margins(img: Image.Image, thr: int = 10):
    """Jeśli obraz ma duże czarne pasy (np. zrzut ekranu 4254x1518), zwraca (wycinek, ox, oy)."""
    bbox = xray_bbox(img, thr=thr)
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    if bw < 64 or bh < 64:
        return img, 0, 0
    if bw < img.width * 0.85 or bh < img.height * 0.85:
        return img.crop((x0, y0, x1, y1)), x0, y0
    return img, 0, 0


def map_points_lines_to_clean(lines_img: Image.Image, clean_img: Image.Image, pts_lines: list[tuple[float, float]]):
    """Przenosi punkty wykryte na obrazie z liniami na odpowiadające piksele obrazu czystego."""
    cx0, cy0, cx1, cy1 = xray_bbox(clean_img)
    lx0, ly0, lx1, ly1 = xray_bbox(lines_img)

    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    lw, lh = max(1, lx1 - lx0), max(1, ly1 - ly0)
    scale = (lw / cw + lh / ch) / 2.0

    # Doprecyzowanie położenia czystego RTG wewnątrz obrazu z liniami (matchTemplate)
    clean_gray = np.asarray(clean_img.crop((cx0, cy0, cx1, cy1)).convert("L"))
    lines_gray = np.asarray(lines_img.convert("L"))
    tw, th = max(1, round(cw * scale)), max(1, round(ch * scale))
    tmpl = cv2.resize(clean_gray, (tw, th), interpolation=cv2.INTER_AREA)

    pad = 25
    sy0 = max(0, ly0 - pad)
    sx0 = max(0, lx0 - pad)
    sy1 = min(lines_gray.shape[0], ly0 + th + pad)
    sx1 = min(lines_gray.shape[1], lx0 + tw + pad)
    search = lines_gray[sy0:sy1, sx0:sx1]

    if search.shape[0] >= th and search.shape[1] >= tw:
        res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(res)
        ox = sx0 + max_loc[0]
        oy = sy0 + max_loc[1]
        ref_w, ref_h = float(tw), float(th)
    else:
        ox, oy = lx0, ly0
        ref_w, ref_h = float(lw), float(lh)

    mapped = []
    for xl, yl in pts_lines:
        xc = cx0 + (xl - ox) * (cw / ref_w)
        yc = cy0 + (yl - oy) * (ch / ref_h)
        xc = float(np.clip(xc, 0, clean_img.width))
        yc = float(np.clip(yc, 0, clean_img.height))
        mapped.append((xc, yc))
    return mapped


def detect(img: Image.Image, model_file: str):
    """Zwraca None albo (xs, ys, conf) dla punktów P1..P4 w pikselach oryginału."""
    sess, inp_name, model_h, model_w = get_model(model_file)
    w, h = img.size
    work_img, ox, oy = crop_black_margins(img)
    blob, scale, left, top = preprocess(work_img, model_h, model_w)
    out = sess.run(None, {inp_name: blob})[0][0]

    if out.shape[0] < out.shape[1]:
        out = out.T
        conf, kpts = out[:, 4], out[:, 5:]
    else:
        conf, kpts = out[:, 4], out[:, 6:]

    i = int(np.argmax(conf))
    if conf[i] < CONF_THRES:
        return None

    k = kpts[i][: NK * 3].reshape(NK, 3)
    xs = np.clip((k[:, 0] - left) / scale + ox, 0, w)
    ys = np.clip((k[:, 1] - top) / scale + oy, 0, h)
    return xs, ys, k[:, 2]


def calc_tpa(pts):
    """Wylicza kąt TPA oraz kąt między wektorami P1->P2 i P3->P4 (wzór z Cases.xlsx)."""
    if len(pts) < 4:
        return None, None
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts[:4]
    v_tibia = np.array([x2 - x1, y2 - y1], dtype=np.float64)
    v_plateau = np.array([x4 - x3, y4 - y3], dtype=np.float64)
    denom = float(np.linalg.norm(v_tibia) * np.linalg.norm(v_plateau))
    if denom < 1e-9:
        return None, None
    cos_a = float(np.clip(np.dot(v_tibia, v_plateau) / denom, -1.0, 1.0))
    theta = float(np.degrees(np.arccos(cos_a)))
    tpa = theta - 90.0
    return round(tpa, 1), round(theta, 1)


def build_excel_bytes(filename: str, model_label: str, width: int, height: int,
                      tpa_angle, raw_angle, points: list[dict]) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Pomiar TPA"

    ws.append(["Parametr", "Wartość"])
    ws.append(["Plik", filename])
    ws.append(["Model", model_label])
    ws.append(["Szerokość [px]", width])
    ws.append(["Wysokość [px]", height])
    ws.append(["Kąt TPA [°]", tpa_angle if tpa_angle is not None else "brak detekcji"])
    ws.append(["Kąt między osiami [°]", raw_angle if raw_angle is not None else "brak detekcji"])
    ws.append([])
    ws.append(["Punkt", "X [px]", "Y [px]", "Pewność [%]"])
    for p in points:
        ws.append([p["name"], p["x"], p["y"], p.get("conf", "")])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def img_to_jpeg_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def draw_overlay(img: Image.Image, pts: list[tuple[float, float]], tpa_angle):
    annotated = img.copy()
    if len(pts) < 4:
        return annotated
    draw = ImageDraw.Draw(annotated)
    base = min(annotated.width, annotated.height)
    s = max(2, base // 450)
    font = get_font(max(16, base // 55))

    draw.line([pts[0], pts[1]], fill=(255, 200, 0), width=s)
    draw.line([pts[2], pts[3]], fill=(0, 255, 0), width=s)
    for name, (x, y) in zip(NAMES, pts):
        rad = max(4, round(s * 1.4))
        draw.ellipse([x - rad, y - rad, x + rad, y + rad],
                     fill=(255, 0, 0), outline=(255, 255, 255), width=max(1, s // 2))
        draw.text((x + rad + 5, y - rad), name, font=font, fill=(255, 255, 255),
                  stroke_width=2, stroke_fill=(0, 0, 0))
    if tpa_angle is not None:
        draw.text((20, 20), f"TPA: {tpa_angle:.1f}°", font=get_font(max(22, base // 35)),
                  fill=(56, 189, 248), stroke_width=3, stroke_fill=(0, 0, 0))
    return annotated


# ------------------------------------------------------------------ aplikacja
app = FastAPI()
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


def get_font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "title": "Kostek – pomiar TPA",
            "models": list_models(),
        },
    )


@app.post("/api/submit", response_class=HTMLResponse)
async def handle_form(
    request: Request,
    file: UploadFile = File(...),
    model_name: str = Form(default=""),
):
    models = list_models()
    if not models:
        raise HTTPException(status_code=500, detail="Brak plików .onnx w folderze demo/models/")
    selected_model = model_name if model_name else models[0]["file"]

    contents = await file.read()
    input_image = ImageOps.exif_transpose(Image.open(io.BytesIO(contents))).convert("RGB")
    det = await run_in_threadpool(detect, input_image, selected_model)

    points = []
    tpa_angle = None
    raw_angle = None

    if det is not None:
        xs, ys, confs = det
        pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
        tpa_angle, raw_angle = calc_tpa(pts)
        points = [
            {
                "name": name,
                "x": round(x, 1),
                "y": round(y, 1),
                "conf": int(round(min(max(float(c), 0.0), 1.0) * 100)),
            }
            for name, (x, y), c in zip(NAMES, pts, confs)
        ]

    clean_b64 = img_to_jpeg_base64(input_image)
    model_label = MODEL_LABELS.get(selected_model, selected_model)
    fname = file.filename or "obraz.jpg"

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "mode": "single",
            "left_title": "Oryginał",
            "right_title": "Wynik detekcji (przeciągaj punkty lub linie)",
            "left_image_base64": clean_b64,
            "target_image_base64": clean_b64,
            "filename": fname,
            "download_stem": Path(fname).stem,
            "mime_type": "image/jpeg",
            "points": points,
            "has_conf": bool(points),
            "width": input_image.width,
            "height": input_image.height,
            "tpa_angle": tpa_angle,
            "raw_angle": raw_angle,
            "model_used": model_label,
        },
    )


@app.post("/api/submit-pair", response_class=HTMLResponse)
async def handle_pair_form(
    request: Request,
    clean_file: UploadFile = File(...),
    lines_file: UploadFile = File(...),
    direction: str = Form(default="lines_to_clean"),
    model_name: str = Form(default=""),
):
    models = list_models()
    if not models:
        raise HTTPException(status_code=500, detail="Brak plików .onnx w folderze demo/models/")
    available_files = [m["file"] for m in models]

    if direction not in {"lines_to_clean", "clean_to_lines"}:
        direction = "lines_to_clean"

    preferred = "kostek-lines.onnx" if direction == "lines_to_clean" else "kostek-v5s.onnx"
    if model_name and model_name in available_files:
        selected_model = model_name
    elif preferred in available_files:
        selected_model = preferred
    else:
        selected_model = available_files[0]

    clean_bytes = await clean_file.read()
    lines_bytes = await lines_file.read()
    clean_img = ImageOps.exif_transpose(Image.open(io.BytesIO(clean_bytes))).convert("RGB")
    lines_img = ImageOps.exif_transpose(Image.open(io.BytesIO(lines_bytes))).convert("RGB")
    lines_crop, lox, loy = crop_black_margins(lines_img)

    points = []
    tpa_angle = None
    raw_angle = None

    if direction == "lines_to_clean":
        # Wykrycie na zdjęciu z liniami -> przeniesienie na czyste RTG
        det = await run_in_threadpool(detect, lines_img, selected_model)
        ref_preview = lines_crop
        target_img = clean_img
        if det is not None:
            xs, ys, confs = det
            pts_src = [(float(x), float(y)) for x, y in zip(xs, ys)]
            tpa_src, _ = calc_tpa(pts_src)
            ref_preview = draw_overlay(lines_crop, [(x - lox, y - loy) for x, y in pts_src], tpa_src)
            pts_dst = await run_in_threadpool(map_points_lines_to_clean, lines_img, clean_img, pts_src)
            tpa_angle, raw_angle = calc_tpa(pts_dst)
            points = [
                {
                    "name": name,
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "conf": int(round(min(max(float(c), 0.0), 1.0) * 100)),
                }
                for name, (x, y), c in zip(NAMES, pts_dst, confs)
            ]
        left_title = "Obraz z liniami (wykrycie AI)"
        right_title = "Obraz czysty (przeniesione punkty – przeciągaj P1–P4)"
        fname = clean_file.filename or "czysty.png"
        transfer_label = "transfer: z linii → na czyste"
    else:
        # Wykrycie na czystym RTG -> przeniesienie na wykadrowane zdjęcie z liniami
        det = await run_in_threadpool(detect, clean_img, selected_model)
        ref_preview = clean_img
        target_img = lines_crop
        if det is not None:
            xs, ys, confs = det
            pts_src = [(float(x), float(y)) for x, y in zip(xs, ys)]
            tpa_src, _ = calc_tpa(pts_src)
            ref_preview = draw_overlay(clean_img, pts_src, tpa_src)
            pts_dst = await run_in_threadpool(map_points_lines_to_clean, clean_img, lines_crop, pts_src)
            tpa_angle, raw_angle = calc_tpa(pts_dst)
            points = [
                {
                    "name": name,
                    "x": round(x, 1),
                    "y": round(y, 1),
                    "conf": int(round(min(max(float(c), 0.0), 1.0) * 100)),
                }
                for name, (x, y), c in zip(NAMES, pts_dst, confs)
            ]
        left_title = "Obraz czysty (wykrycie AI)"
        right_title = "Obraz z liniami (przeniesione punkty – przeciągaj P1–P4)"
        fname = lines_file.filename or "z_liniami.jpg"
        transfer_label = "transfer: z czystego → na linie"

    model_label = MODEL_LABELS.get(selected_model, selected_model)

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "mode": "pair",
            "left_title": left_title,
            "right_title": right_title,
            "left_image_base64": img_to_jpeg_base64(ref_preview),
            "target_image_base64": img_to_jpeg_base64(target_img),
            "filename": fname,
            "download_stem": Path(fname).stem,
            "mime_type": "image/jpeg",
            "points": points,
            "has_conf": bool(points),
            "width": target_img.width,
            "height": target_img.height,
            "tpa_angle": tpa_angle,
            "raw_angle": raw_angle,
            "model_used": f"{model_label} ({transfer_label})",
        },
    )


class ExportPoint(BaseModel):
    name: str
    x: float
    y: float
    conf: int | None = None


class ExportPayload(BaseModel):
    filename: str
    model_used: str
    width: int
    height: int
    points: list[ExportPoint]


@app.post("/api/export/xlsx")
async def export_xlsx(payload: ExportPayload):
    pts = [(p.x, p.y) for p in payload.points]
    tpa_angle, raw_angle = calc_tpa(pts)
    data = build_excel_bytes(
        filename=payload.filename,
        model_label=payload.model_used,
        width=payload.width,
        height=payload.height,
        tpa_angle=tpa_angle,
        raw_angle=raw_angle,
        points=[p.model_dump() for p in payload.points],
    )
    stem = Path(payload.filename or "wynik").stem
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{stem}_tpa.xlsx"'},
    )
