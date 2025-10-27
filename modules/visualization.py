import cv2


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


