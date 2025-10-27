import cv2
import numpy as np


def _safe_write(path_str, image):
    try:
        cv2.imwrite(path_str, image)
    except Exception:
        pass


def _prep_for_digits(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(th)
    # Выбираем версию, где цифры темные, фон светлый (больше белого в бинарном)
    # Нам нужен белый фон, черный текст -> th подходит, если доля белого > 0.5
    white_ratio_th = th.sum() / (255 * th.size)
    white_ratio_inv = inv.sum() / (255 * inv.size)
    # Выберем тот, где белого больше
    bin_img = th if white_ratio_th >= white_ratio_inv else inv
    return bin_img


def _segment_digit_bboxes(bin_img):
    h, w = bin_img.shape[:2]
    # Немного закрыть разрывы
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    proc = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(proc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if bh < 8 or bw < 3:
            continue
        if area < 0.0005 * w * h:
            continue
        aspect = bw / float(bh)
        if 0.15 <= aspect <= 1.2:  # цифры не слишком плоские/полоски
            boxes.append((x, y, bw, bh))
    # Сортировка слева направо
    boxes.sort(key=lambda b: b[0])
    return boxes, proc


def _create_digit_templates(size=(24, 36)):
    templates = {}
    for d in range(10):
        canvas = np.full((size[1], size[0]), 255, dtype=np.uint8)
        text = str(d)
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Подберем масштаб и толщину
        scale = 0.9
        thickness = 2
        (tw, th), bl = cv2.getTextSize(text, font, scale, thickness)
        x = (size[0] - tw) // 2
        y = (size[1] + th) // 2 - bl
        cv2.putText(canvas, text, (x, y), font, scale, 0, thickness, cv2.LINE_AA)
        # Бинаризация: черный текст, белый фон
        _, tmpl_bin = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)
        templates[str(d)] = tmpl_bin
    return templates


def _score_digit(candidate_bin, template_bin):
    # Приводим размер
    th, tw = template_bin.shape[:2]
    resized = cv2.resize(candidate_bin, (tw, th), interpolation=cv2.INTER_AREA)
    # Нормализованная корреляция
    res = cv2.matchTemplate(255 - resized, 255 - template_bin, cv2.TM_CCOEFF_NORMED)
    return float(res.max())


def recognize_digits_in_roi(roi_bgr):
    bin_img = _prep_for_digits(roi_bgr)
    boxes, proc = _segment_digit_bboxes(bin_img)
    if not boxes:
        return "", proc, []
    templates = _create_digit_templates()
    chars = []
    char_boxes = []
    for (x, y, bw, bh) in boxes:
        digit_bin = bin_img[y:y+bh, x:x+bw]
        best_char = ""
        best_score = -1.0
        for ch, tmpl in templates.items():
            s = _score_digit(digit_bin, tmpl)
            if s > best_score:
                best_score = s
                best_char = ch
        if best_score >= 0.4:  # порог уверенности
            chars.append(best_char)
            char_boxes.append((x, y, bw, bh))
    text = ''.join(chars)
    return text, proc, char_boxes


def _make_candidate_rois(obj_img, bx, by, bw, bh, margin=4):
    h, w = obj_img.shape[:2]
    rois = []
    is_horizontal = bw >= bh
    if is_horizontal:
        # Ниже
        y1 = min(h, by + bh + margin)
        y2 = min(h, y1 + max(12, int(0.6 * bh)))
        rois.append((bx, y1, bw, max(1, y2 - y1)))
        # Выше
        y2 = max(0, by - margin)
        y1 = max(0, y2 - max(12, int(0.6 * bh)))
        rois.append((bx, y1, bw, max(1, y2 - y1)))
    else:
        # Справа
        x1 = min(w, bx + bw + margin)
        x2 = min(w, x1 + max(12, int(0.6 * bw)))
        rois.append((x1, by, max(1, x2 - x1), bh))
        # Слева
        x2 = max(0, bx - margin)
        x1 = max(0, x2 - max(12, int(0.6 * bw)))
        rois.append((x1, by, max(1, x2 - x1), bh))
    return rois


def find_numeric_string_near_barcode(object_image, barcode, debug_dir_path, object_index, barcode_index):
    bx, by, bw, bh = barcode.rect
    rois = _make_candidate_rois(object_image, bx, by, bw, bh)

    best_text = ""
    best_roi = None
    for idx, (rx, ry, rw, rh) in enumerate(rois, start=1):
        if rw <= 0 or rh <= 0:
            continue
        roi = object_image[ry:ry+rh, rx:rx+rw]
        if roi.size == 0:
            continue

        text, bin_img, char_boxes = recognize_digits_in_roi(roi)

        # Отладка
        if debug_dir_path:
            base = f"{debug_dir_path}/05_obj{object_index}_bc{barcode_index}_digits_patch.jpg"
            _safe_write(base, roi)
            _safe_write(f"{debug_dir_path}/05_obj{object_index}_bc{barcode_index}_bin_orig.jpg", bin_img)
            # Визуализация найденных символов
            vis = roi.copy()
            for (cx, cy, cw, ch) in char_boxes:
                cv2.rectangle(vis, (cx, cy), (cx+cw, cy+ch), (0, 0, 255), 1)
            _safe_write(f"{debug_dir_path}/05_obj{object_index}_bc{barcode_index}_chars.jpg", vis)

        if len(text) > len(best_text):
            best_text = text
            best_roi = (rx, ry, rw, rh)

    # Фоллбек: если pyzbar дал чисто цифры, используем их как текст, даже если OCR не сработал
    if not best_text:
        try:
            decoded = barcode.data.decode("utf-8")
        except Exception:
            decoded = ""
        if decoded.isdigit():
            best_text = decoded
            # если нет ROI, поставим ниже штрих-кода по умолчанию
            if best_roi is None:
                rx, ry, rw, rh = bx, min(object_image.shape[0]-1, by+bh+4), bw, min( max(12, int(0.5*bh)), object_image.shape[0]-ry )
                best_roi = (rx, ry, rw, rh)

    return best_text, best_roi


