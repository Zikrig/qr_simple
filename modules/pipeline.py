import os
from pathlib import Path
import cv2

from modules.preprocessing import crop_image
from modules.objects import find_objects_on_white_background, extract_object
from modules.barcodes import detect_barcodes_on_object
from modules.visualization import draw_barcode_boxes_on_object
from modules.digits import find_numeric_string_near_barcode


def _safewrite(path, img, enabled):
    if enabled:
        try:
            cv2.imwrite(str(path), img)
        except Exception:
            pass


def _ensure_dir(path, enabled):
    if enabled:
        Path(path).mkdir(parents=True, exist_ok=True)


class BarcodeProcessor:
    def __init__(self):
        pass

    def process_image(self, image_path, save_debug=False, save_final=False, final_output_path=None):
        original_image = cv2.imread(image_path)
        if original_image is None:
            print(f"Не удалось загрузить изображение: {image_path}")
            return None

        image_name = Path(image_path).name
        stem = Path(image_path).stem
        debug_folder = Path("data") / "debug" / stem
        _ensure_dir(debug_folder, save_debug)

        if final_output_path is None:
            final_output_path = Path("result") / Path(image_name)
        final_output_path = Path(final_output_path)
        _ensure_dir(final_output_path.parent, save_final)

        _safewrite(debug_folder / "00_original.jpg", original_image, save_debug)

        cropped_image, crop_info = crop_image(original_image)
        _safewrite(debug_folder / "01_cropped.jpg", cropped_image, save_debug)

        objects, binary_image = find_objects_on_white_background(cropped_image)
        _safewrite(debug_folder / "02_binary.jpg", binary_image, save_debug)

        objects_image = cropped_image.copy()
        for i, obj in enumerate(objects):
            x, y, w, h = obj['bbox']
            cv2.rectangle(objects_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(objects_image, f"Object {i+1}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        _safewrite(debug_folder / "03_objects_detected.jpg", objects_image, save_debug)

        final_result = original_image.copy()

        result_dict = {
            'name': image_name,
            'codes': {
                'qr': [],
                'bar': []
            }
        }

        for i, obj in enumerate(objects):
            object_image, object_offset = extract_object(cropped_image, obj['bbox'])
            _safewrite(debug_folder / f"04_object_{i+1}.jpg", object_image, save_debug)

            barcodes = detect_barcodes_on_object(object_image)
            if len(barcodes) == 0:
                continue
            _safewrite(debug_folder / f"05_object_{i+1}_with_barcodes.jpg", draw_barcode_boxes_on_object(object_image, barcodes), save_debug)

            obj_offset_x, obj_offset_y = object_offset
            crop_top, crop_bottom = crop_info

            for j, barcode in enumerate(barcodes, start=1):
                bx, by, bw, bh = barcode.rect
                global_x = obj_offset_x + bx
                global_y = obj_offset_y + by
                final_x = global_x
                final_y = global_y + crop_top

                cv2.rectangle(final_result, (final_x, final_y), (final_x + bw, final_y + bh), (0, 255, 0), 3)

                barcode_data = barcode.data.decode("utf-8")
                barcode_type = barcode.type
                from modules.visualization import draw_outlined_text
                draw_outlined_text(final_result, f"{barcode_type}", (final_x, max(18, final_y - 12)), font_scale=1.0, color=(0, 255, 0), thickness=2)

                digits_text, digits_roi = find_numeric_string_near_barcode(object_image, barcode, str(debug_folder) if save_debug else None, i+1, j)

                if barcode_type == 'QRCODE':
                    if barcode_data:
                        result_dict['codes']['qr'].append(barcode_data)
                else:
                    code_value = barcode_data
                    label_value = digits_text if digits_text else ""
                    sameness = str(code_value == label_value).lower()
                    result_dict['codes']['bar'].append({
                        'code': code_value,
                        'label': label_value,
                        'sameness': sameness
                    })

                if digits_text and digits_roi:
                    rx, ry, rw, rh = digits_roi
                    rx_global = obj_offset_x + rx
                    ry_global = obj_offset_y + ry
                    rx_final = rx_global
                    ry_final = ry_global + crop_top
                    cv2.rectangle(final_result, (rx_final, ry_final), (rx_final + rw, ry_final + rh), (255, 0, 0), 2)
                    draw_outlined_text(final_result, digits_text, (rx_final, max(18, ry_final - 10)), font_scale=1.0, color=(255, 0, 0), thickness=2)

        if save_final:
            _safewrite(final_output_path, final_result, True)

        return result_dict

    def process_folder(self, folder_path, save_debug=False, save_final=False, final_output_dir=None):
        folder = Path(folder_path)
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(folder.glob(f"*{ext}"))
            image_files.extend(folder.glob(f"*{ext.upper()}"))

        # Убираем дубликаты путей (Windows: поиск нечувствителен к регистру, добавление *ext и *EXT дает дубли)
        unique_files = []
        seen = set()
        for p in image_files:
            try:
                key = str(p.resolve()).lower()
            except Exception:
                key = str(p).lower()
            if key in seen:
                continue
            seen.add(key)
            unique_files.append(p)

        results = []
        for image_path in unique_files:
            if final_output_dir is None:
                out_path = Path("result") / image_path.name
            else:
                out_path = Path(final_output_dir) / image_path.name
            res = self.process_image(str(image_path), save_debug=save_debug, save_final=save_final, final_output_path=out_path)
            results.append(res)
        return results

    def process_folder_with_reports(self, folder_path, save_debug=False, save_final=False, final_output_dir=None):
        from datetime import datetime
        results = self.process_folder(folder_path, save_debug=save_debug, save_final=save_final, final_output_dir=final_output_dir)

        dt_dir = Path("result") / datetime.now().strftime("%Y%m%d_%H%M%S")
        dt_dir.mkdir(parents=True, exist_ok=True)

        no_codes = []
        mismatch = []
        missing_or_short_label = []
        others = []

        for r in results:
            name = r['name']
            qr_list = r['codes']['qr']
            bar_list = r['codes']['bar']
            if len(qr_list) == 0 and len(bar_list) == 0:
                no_codes.append(name)
                continue

            has_mismatch = any(item.get('sameness') == 'false' for item in bar_list)
            has_missing_or_short = False
            for item in bar_list:
                label = str(item.get('label') or '')
                if len(label) < 7:
                    has_missing_or_short = True
                    break
            if len(bar_list) > 0 and all(len(str(b.get('label') or '')) == 0 for b in bar_list):
                has_missing_or_short = True

            if has_mismatch:
                mismatch.append(name)
            elif has_missing_or_short:
                missing_or_short_label.append(name)
            else:
                others.append(name)

        # Уникализация списков перед записью
        def _unique(seq):
            out = []
            s = set()
            for x in seq:
                if x in s:
                    continue
                s.add(x)
                out.append(x)
            return out

        def _write_list(fname, items):
            p = dt_dir / fname
            uniq = _unique(items)
            with open(p, 'w', encoding='utf-8') as f:
                for it in uniq:
                    f.write(f"{it}\n")

        _write_list('1_no_codes.txt', no_codes)
        _write_list('2_mismatch.txt', mismatch)
        _write_list('3_missing_or_short_label.txt', missing_or_short_label)
        _write_list('4_others.txt', others)

        return {
            'datetime_dir': str(dt_dir),
            'no_codes': no_codes,
            'mismatch': mismatch,
            'missing_or_short_label': missing_or_short_label,
            'others': others,
            'results': results
        }


def process_images_in_folder(folder_path):
    """
    Обрабатывает все изображения в папке с предобработкой
    """
    folder = Path(folder_path)
    
    # Получаем список всех изображений
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(folder.glob(f"*{ext}"))
        image_files.extend(folder.glob(f"*{ext.upper()}"))
    
    print(f"Найдено {len(image_files)} изображений для обработки")
    
    for image_path in image_files:
        print(f"\n{'='*50}")
        print(f"Обрабатываем: {image_path.name}")
        print(f"{'='*50}")
        
        barcodes_info = process_image_with_preprocessing(str(image_path))
        
        if barcodes_info:
            print(f"\nИтого найдено {len(barcodes_info)} штрих-код(ов):")
            for info in barcodes_info:
                print(f"  - {info['type']}: {info['data']}")


