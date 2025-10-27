from pyzbar import pyzbar


def detect_barcodes_on_object(object_image):
    """
    Обнаруживает штрих-коды на отдельном объекте
    """
    barcodes = pyzbar.decode(object_image)
    return barcodes


