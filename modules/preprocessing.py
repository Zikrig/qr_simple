import cv2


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


