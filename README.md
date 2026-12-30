## Запуск проекта

1. Создайте и активируйте виртуальное окружение (рекомендуется Python 3.11–3.13):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Установите зависимости:
   ```bash
   pip install --only-binary=:all: -r requirements.txt
   ```
3. Запустите полный пайплайн обучения и тестирования:
   ```bash
   python main.py
   ```
