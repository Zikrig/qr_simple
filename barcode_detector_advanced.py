import cv2
import numpy as np
from pyzbar import pyzbar
import os
from pathlib import Path

def crop_image(image):
    """
    Обрезает изображение: удаляет верхние 10% и нижние 25%
    """
    height, width = image.shape[:2]
    
    # Вычисляем границы обрезки
    top_crop = int(height * 0.1)  # Удаляем верхние 10%
    bottom_crop = int(height * 0.235)  # Удаляем нижние 25%
    
    # Обрезаем изображение
    cropped = image[top_crop:height-bottom_crop, :]
    
    return cropped, (top_crop, bottom_crop)

def find_objects_on_white_background(image):
    """
    Находит крупные объекты на белом фоне
    """
    # Конвертируем в серый
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Применяем размытие для уменьшения шума
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Бинаризация - находим темные объекты на светлом фоне
    # Используем адаптивную бинаризацию для лучшего результата
    binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, 11, 2)
    
    # Морфологические операции для очистки
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # Находим контуры
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Фильтруем контуры по размеру
    min_area = (image.shape[0] * image.shape[1]) * 0.01  # Минимум 1% от площади изображения
    max_area = (image.shape[0] * image.shape[1]) * 0.8   # Максимум 80% от площади изображения
    
    objects = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            # Получаем ограничивающий прямоугольник
            x, y, w, h = cv2.boundingRect(contour)
            
            # Проверяем соотношение сторон (избегаем слишком вытянутых объектов)
            aspect_ratio = w / h
            if 0.2 < aspect_ratio < 5.0:
                objects.append({
                    'contour': contour,
                    'bbox': (x, y, w, h),
                    'area': area
                })
    
    # Сортируем по площади (от большего к меньшему)
    objects.sort(key=lambda x: x['area'], reverse=True)
    
    # Берем максимум 3 объекта
    return objects[:3], binary

def extract_object(image, bbox, margin=10):
    """
    Извлекает объект из изображения с небольшим отступом
    """
    x, y, w, h = bbox
    height, width = image.shape[:2]
    
    # Добавляем отступы, но не выходим за границы изображения
    x_start = max(0, x - margin)
    y_start = max(0, y - margin)
    x_end = min(width, x + w + margin)
    y_end = min(height, y + h + margin)
    
    return image[y_start:y_end, x_start:x_end], (x_start, y_start)

def detect_barcodes_on_object(object_image):
    """
    Обнаруживает штрих-коды на отдельном объекте
    """
    barcodes = pyzbar.decode(object_image)
    return barcodes

def draw_barcode_boxes_on_object(object_image, barcodes):
    """
    Рисует коробки вокруг найденных штрих-кодов на объекте
    """
    result_image = object_image.copy()
    
    for barcode in barcodes:
        # Получаем координаты прямоугольника
        (x, y, w, h) = barcode.rect
        
        # Рисуем прямоугольник вокруг штрих-кода
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Получаем данные штрих-кода
        barcode_data = barcode.data.decode("utf-8")
        barcode_type = barcode.type
        
        # Добавляем текст с информацией о штрих-коде
        text = f"{barcode_type}: {barcode_data}"
        cv2.putText(result_image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        print(f"Найден штрих-код: {barcode_type} - {barcode_data}")
    
    return result_image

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
            
            for barcode in barcodes:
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

def main():
    """
    Основная функция
    """
    data_folder = "data"
    
    if not os.path.exists(data_folder):
        print(f"Папка {data_folder} не найдена!")
        return
    
    print("Начинаем обработку изображений с предобработкой...")
    process_images_in_folder(data_folder)
    print("\nОбработка завершена!")
    print("Все промежуточные результаты сохранены в папке data/debug/")

if __name__ == "__main__":
    main()
