from pyzbar import pyzbar
from pyzbar.pyzbar import ZBarSymbol


def detect_barcodes_on_object(object_image):
    """
    Обнаруживает штрих-коды на отдельном объекте
    """
    # Ограничиваем типы символов, чтобы избежать нестабильных декодеров (напр., PDF417)
    barcodes = pyzbar.decode(
        object_image,
        symbols=[ZBarSymbol.EAN13, ZBarSymbol.QRCODE]
    )
    return barcodes


