import cv2
import numpy as np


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


