import os
from modules.pipeline import process_images_in_folder


def main():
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
