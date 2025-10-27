import cv2
import numpy as np
import os
from shutil import which

try:
    import pytesseract
    TESS_AVAILABLE = True
except Exception:
    pytesseract = None
    TESS_AVAILABLE = False

TESS_EXE_FOUND = False
if TESS_AVAILABLE:
    # Попытка автодетекта исполняемого файла Tesseract под Windows
    candidate_paths = [
        getattr(getattr(pytesseract, 'pytesseract', pytesseract), 'tesseract_cmd', None),
        'tesseract',
        r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe',
        r'C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe',
    ]
    for cand in candidate_paths:
        if not cand:
            continue
        if os.path.isabs(cand) and os.path.exists(cand):
            pytesseract.pytesseract.tesseract_cmd = cand
            TESS_EXE_FOUND = True
            break
        if which(cand):
            pytesseract.pytesseract.tesseract_cmd = cand
            TESS_EXE_FOUND = True
            break


def _safe_write(path_str, image):
    try:
        cv2.imwrite(path_str, image)
    except Exception:
        pass


def _prep_for_ocr(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # Контраст/нормализация
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    # Порог
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Инверсия: цифры темные, фон светлый — инвертируем, чтобы текст был темным
    # Тессеракту обычно удобнее темный текст на белом
    # Выберем тот вариант, где больше черных пикселей (грубый хак)
    inv = cv2.bitwise_not(th)
    black_ratio_th = (255 - th).sum() / (255 * th.size)
    black_ratio_inv = (255 - inv).sum() / (255 * inv.size)
    bin_img = inv if black_ratio_inv > black_ratio_th else th
    return bin_img


def _tesseract_read_digits(bin_img):
    if not TESS_AVAILABLE or not TESS_EXE_FOUND:
        return ""
    config_primary = "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789"
    config_alt = "--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789"
    try:
        text = pytesseract.image_to_string(bin_img, config=config_primary)
        text = ''.join(ch for ch in text if ch.isdigit())
        if len(text) == 0:
            alt = pytesseract.image_to_string(bin_img, config=config_alt)
            alt = ''.join(ch for ch in alt if ch.isdigit())
            if len(alt) > len(text):
                text = alt
        return text
    except Exception:
        return ""


def _make_candidate_rois(obj_img, bx, by, bw, bh, margin=4):
    h, w = obj_img.shape[:2]
    rois = []
    # Ориентация: длинная сторона
    is_horizontal = bw >= bh
    if is_horizontal:
        # Ниже
        y1 = min(h, by + bh + margin)
        y2 = min(h, y1 + max(12, int(0.5 * bh)))
        rois.append((bx, y1, bw, max(1, y2 - y1)))
        # Выше
        y2 = max(0, by - margin)
        y1 = max(0, y2 - max(12, int(0.5 * bh)))
        rois.append((bx, y1, bw, max(1, y2 - y1)))
    else:
        # Справа
        x1 = min(w, bx + bw + margin)
        x2 = min(w, x1 + max(12, int(0.5 * bw)))
        rois.append((x1, by, max(1, x2 - x1), bh))
        # Слева
        x2 = max(0, bx - margin)
        x1 = max(0, x2 - max(12, int(0.5 * bw)))
        rois.append((x1, by, max(1, x2 - x1), bh))
    return rois, is_horizontal


def find_numeric_string_near_barcode(object_image, barcode, debug_dir_path, object_index, barcode_index):
    """
    Ищет и распознает числовую строку, расположенную вдоль длинной стороны штрих-кода.
    Возвращает: (digits_text, (rx, ry, rw, rh)) в координатах объекта.
    """
    # Исходный прямоугольник штрих-кода в координатах объекта
    bx, by, bw, bh = barcode.rect

    # Кандидатные ROI рядом с длинной стороной
    candidate_rois, is_horizontal = _make_candidate_rois(object_image, bx, by, bw, bh)

    best_text = ""
    best_roi = None
    for idx, (rx, ry, rw, rh) in enumerate(candidate_rois):
        if rw <= 0 or rh <= 0:
            continue
        roi = object_image[ry:ry+rh, rx:rx+rw]
        if roi.size == 0:
            continue

        # Для вертикальной ориентации удобнее повернуть ROI, чтобы цифры были горизонтально
        roi_vis = roi.copy()
        rotated = None
        if not is_horizontal:
            rotated = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)
        
        # Подготовка и OCR на исходном и, при необходимости, повернутом варианте
        cand_texts = []
        for variant, tag in ((roi, "orig"), (rotated, "rot")):
            if variant is None:
                continue
            bin_img = _prep_for_ocr(variant)
            text = _tesseract_read_digits(bin_img)
            cand_texts.append((text, bin_img, tag))

        # Отладочные сохранения
        base = f"{debug_dir_path}/05_obj{object_index}_bc{barcode_index}_digits_patch.jpg"
        _safe_write(base, roi_vis)
        if rotated is not None:
            _safe_write(f"{debug_dir_path}/05_obj{object_index}_bc{barcode_index}_rotated.jpg", rotated)
        for text, bin_img, tag in cand_texts:
            _safe_write(f"{debug_dir_path}/05_obj{object_index}_bc{barcode_index}_bin_{tag}.jpg", bin_img)

        # Выбираем лучший по длине цифр
        for text, _, _ in cand_texts:
            if len(text) > len(best_text):
                best_text = text
                best_roi = (rx, ry, rw, rh)

    return best_text, best_roi


