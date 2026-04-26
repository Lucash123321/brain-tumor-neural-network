# Система автоматического обнаружения опухолей мозга на МРТ-снимках

Веб-приложение на Django, использующее свёрточную нейронную сеть на базе **VGG16**
с трансферным обучением для бинарной классификации МРТ-снимков головного мозга
(«опухоль обнаружена» / «опухоль не обнаружена»).

Реализовано в соответствии с требованиями ВКР (МТУСИ, БФИ2203):
- бинарная классификация со степенью уверенности;
- предобработка снимков (224×224, нормализация);
- цветовая индикация результата + рекомендации;
- валидация формата (JPEG/PNG) и размера (≤10 МБ);
- юридический дисклеймер на странице результатов.

## Структура

```
brain_tumor_app/
├── requirements.txt
├── manage.py
├── train_model.py            # обучение VGG16 (transfer learning)
├── ml/
│   ├── __init__.py
│   └── predictor.py          # загрузка модели и инференс
├── config/                   # настройки Django-проекта
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│   └── asgi.py
├── diagnosis/                # Django-приложение
│   ├── __init__.py
│   ├── apps.py
│   ├── admin.py
│   ├── models.py
│   ├── forms.py
│   ├── views.py
│   ├── urls.py
│   └── migrations/__init__.py
├── templates/
│   ├── base.html
│   ├── index.html
│   └── result.html
├── static/                   # статические файлы (создаётся при collectstatic)
├── media/                    # загруженные снимки (создаётся автоматически)
└── models/                   # сохранённые .h5 модели
```

## Установка (Python 3.10)

```bash
cd brain_tumor_app
python3.10 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Обучение модели

Скачайте датасет [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
и распакуйте в каталог `data/` с такой структурой:

```
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

Запуск обучения:

```bash
python train_model.py --data-dir data --epochs 25 --batch-size 64
```

В результате модель сохраняется в `models/brain_tumor_vgg16.h5`.

## Запуск веб-приложения

```bash
python manage.py migrate
python manage.py runserver
```

Откройте http://127.0.0.1:8000/ в браузере, загрузите JPEG/PNG-снимок МРТ
и получите результат классификации с указанием уверенности.

## Дисклеймер

Система является вспомогательным инструментом и **не заменяет** консультацию
квалифицированного врача. Окончательный диагноз может поставить только
медицинский специалист.
