import os
from pathlib import Path
import cv2

from modules.preprocessing import crop_image
from modules.objects import find_objects_on_white_background, extract_object
from modules.barcodes import detect_barcodes_on_object
from modules.visualization import draw_barcode_boxes_on_object
from modules.digits import find_numeric_string_near_barcode


def process_image_with_preprocessing(image_path):
    """
    Обрабатывает изображение с предобработкой
    """
    # Загружаем изображение
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return None
    
    image_name = Path(image_path).stem
    output_folder = Path("data") / "debug" / image_name
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Сохраняем оригинальное изображение
    cv2.imwrite(str(output_folder / "00_original.jpg"), original_image)
    
    # Шаг 1: Обрезаем изображение
    cropped_image, crop_info = crop_image(original_image)
    cv2.imwrite(str(output_folder / "01_cropped.jpg"), cropped_image)
    print(f"Обрезано: верх {crop_info[0]}px, низ {crop_info[1]}px")
    
    # Шаг 2: Находим объекты
    objects, binary_image = find_objects_on_white_background(cropped_image)
    cv2.imwrite(str(output_folder / "02_binary.jpg"), binary_image)
    print(f"Найдено {len(objects)} объектов")
    
    # Создаем изображение с отмеченными объектами
    objects_image = cropped_image.copy()
    for i, obj in enumerate(objects):
        x, y, w, h = obj['bbox']
        cv2.rectangle(objects_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(objects_image, f"Object {i+1}", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.imwrite(str(output_folder / "03_objects_detected.jpg"), objects_image)
    
    # Шаг 3: Обрабатываем каждый объект
    final_result = original_image.copy()
    all_barcodes_info = []
    
    for i, obj in enumerate(objects):
        print(f"\nОбрабатываем объект {i+1}:")
        
        # Извлекаем объект
        object_image, object_offset = extract_object(cropped_image, obj['bbox'])
        cv2.imwrite(str(output_folder / f"04_object_{i+1}.jpg"), object_image)
        
        # Ищем штрих-коды на объекте
        barcodes = detect_barcodes_on_object(object_image)
        
        if len(barcodes) > 0:
            print(f"Найдено {len(barcodes)} штрих-код(ов) на объекте {i+1}")
            
            # Рисуем коробки на объекте
            object_with_barcodes = draw_barcode_boxes_on_object(object_image, barcodes)
            cv2.imwrite(str(output_folder / f"05_object_{i+1}_with_barcodes.jpg"), object_with_barcodes)
            
            # Переносим координаты штрих-кодов на исходное изображение
            obj_x, obj_y, obj_w, obj_h = obj['bbox']
            obj_offset_x, obj_offset_y = object_offset
            
            for j, barcode in enumerate(barcodes, start=1):
                # Координаты штрих-кода относительно объекта
                bx, by, bw, bh = barcode.rect
                
                # Переводим координаты на обрезанное изображение
                global_x = obj_offset_x + bx
                global_y = obj_offset_y + by
                
                # Переводим координаты на исходное изображение (учитываем обрезку)
                crop_top, crop_bottom = crop_info
                final_x = global_x
                final_y = global_y + crop_top
                
                # Рисуем на финальном изображении
                cv2.rectangle(final_result, (final_x, final_y), 
                            (final_x + bw, final_y + bh), (0, 255, 0), 3)
                
                # Добавляем текст
                barcode_data = barcode.data.decode("utf-8")
                barcode_type = barcode.type
                text = f"{barcode_type}: {barcode_data}"
                cv2.putText(final_result, text, (final_x, final_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                all_barcodes_info.append({
                    'type': barcode_type,
                    'data': barcode_data,
                    'position': (final_x, final_y, bw, bh)
                })

                # OCR числовой строки вдоль длинной стороны
                digits_text, digits_roi = find_numeric_string_near_barcode(
                    object_image, barcode, str(output_folder), i+1, j
                )
                if digits_text:
                    # Рисуем ROI цифр на финальной картинке (с учетом смещений)
                    rx, ry, rw, rh = digits_roi
                    rx_global = obj_offset_x + rx
                    ry_global = obj_offset_y + ry
                    rx_final = rx_global
                    ry_final = ry_global + crop_top
                    cv2.rectangle(final_result, (rx_final, ry_final), (rx_final + rw, ry_final + rh), (255, 0, 0), 2)
                    cv2.putText(final_result, digits_text, (rx_final, ry_final - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    all_barcodes_info.append({
                        'type': 'DIGITS',
                        'data': digits_text,
                        'position': (rx_final, ry_final, rw, rh)
                    })
        else:
            print(f"Штрих-коды на объекте {i+1} не найдены")
    
    # Сохраняем финальный результат
    cv2.imwrite(str(output_folder / "06_final_result.jpg"), final_result)
    
    return all_barcodes_info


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


