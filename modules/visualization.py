import cv2


def draw_outlined_text(img, text, org, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.9, color=(0, 255, 0), thickness=2, outline_color=(255, 255, 255), outline_thickness=4):
    # Белая обводка
    cv2.putText(img, text, org, font, font_scale, outline_color, outline_thickness, cv2.LINE_AA)
    # Основной цвет
    cv2.putText(img, text, org, font, font_scale, color, thickness, cv2.LINE_AA)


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
        draw_outlined_text(result_image, text, (x, max(15, y - 10)), font_scale=0.9, color=(0, 255, 0), thickness=2)
        
        print(f"Найден штрих-код: {barcode_type} - {barcode_data}")
    
    return result_image


