import cv2
import numpy as np
from pyzbar import pyzbar
import os
from pathlib import Path

def detect_barcodes(image_path):
    """
    Обнаруживает штрих-коды на изображении и возвращает информацию о них
    """
    # Загружаем изображение
    image = cv2.imread(image_path)
    if image is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return None, None
    
    # Обнаруживаем штрих-коды
    barcodes = pyzbar.decode(image)
    
    return image, barcodes

def draw_barcode_boxes(image, barcodes):
    """
    Рисует коробки вокруг найденных штрих-кодов
    """
    result_image = image.copy()
    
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

def process_images_in_folder(folder_path):
    """
    Обрабатывает все изображения в папке
    """
    folder = Path(folder_path)
    
    # Создаем папку для результатов
    output_folder = folder / "results"
    output_folder.mkdir(exist_ok=True)
    
    # Получаем список всех изображений
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(folder.glob(f"*{ext}"))
        image_files.extend(folder.glob(f"*{ext.upper()}"))
    
    print(f"Найдено {len(image_files)} изображений для обработки")
    
    for image_path in image_files:
        print(f"\nОбрабатываем: {image_path.name}")
        
        # Обнаруживаем штрих-коды
        image, barcodes = detect_barcodes(str(image_path))
        
        if image is None:
            continue
            
        if len(barcodes) == 0:
            print("Штрих-коды не найдены")
            # Сохраняем оригинальное изображение с пометкой
            result_image = image.copy()
            cv2.putText(result_image, "No barcodes found", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            print(f"Найдено {len(barcodes)} штрих-код(ов)")
            # Рисуем коробки вокруг найденных штрих-кодов
            result_image = draw_barcode_boxes(image, barcodes)
        
        # Сохраняем результат
        output_path = output_folder / f"result_{image_path.name}"
        cv2.imwrite(str(output_path), result_image)
        print(f"Результат сохранен: {output_path}")

def main():
    """
    Основная функция
    """
    data_folder = "data"
    
    if not os.path.exists(data_folder):
        print(f"Папка {data_folder} не найдена!")
        return
    
    print("Начинаем обработку изображений...")
    process_images_in_folder(data_folder)
    print("\nОбработка завершена!")

if __name__ == "__main__":
    main()
