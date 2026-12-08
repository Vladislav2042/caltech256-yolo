[English](README.md) | **Русский**

# YOLOv8 на Caltech256 + мост телеметрии для дрона в Unity

Дообучение YOLOv8 на **Caltech256** (256 категорий объектов, ~30 000 изображений) и подключение
полученного детектора к двум реальным потребителям: потоку с IP-камеры в реальном времени с HUD на экране
и сервису на Flask, который принимает кадры от клиента Unity и возвращает детекции в виде JSON.

Университетский курсовой проект, приведённый в порядок для публикации. Комментарии в коде — на русском (как
в оригинале); данный файл — перевод README на русский.

## Конвейер

```
Caltech256 (256 folders of JPEGs)
        │  src/prepare_caltech256.py
        ▼
YOLO dataset  images/{train,val} + labels/{train,val} + caltech256.yaml
        │  src/train_yolo.py  (ultralytics)
        ▼
runs/detect/.../weights/best.pt
        │
        ├── src/detect_realtime.py   IP camera → boxes + HUD → saved frames
        └── src/unity_server.py      Unity frames → JSON detections
```

**Конвертация набора данных.** Caltech256 — это набор данных для *классификации*, поэтому каждое
изображение превращается в образец для детекции путём записи одной ограничивающей рамки на весь кадр с
меткой, равной индексу класса её папки, после чего выполняется разбиение на train/val с помощью
`sklearn.model_selection.train_test_split` и генерируется дескриптор `caltech256.yaml`, который ожидает
YOLO. Это прагматичный способ переиспользовать набор данных для классификации в детекторе и хорошее
упражнение по организации данных.

**Обучение.** `src/train_yolo.py` запускает Ultralytics YOLOv8 на всём сконвертированном наборе данных
(`KMP_DUPLICATE_LIB_OK` задаётся из-за конфликта OpenMP/OpenCV в Windows). `labs/quick_train.py` —
вариант с уменьшенным числом эпох, использовавшийся во время итераций.

**Инференс в реальном времени.** `src/detect_realtime.py` опрашивает эндпоинт формата MJPEG
(`http://<ip>:8080/shot.jpg`), запускает обученную модель, рисует рамки с классом и уверенностью, ведёт
счётчик в HUD и сохраняет кадры в `detected_objects/`. IP-адрес камеры в опубликованной версии —
заглушка, подставьте свой.

**Мост для Unity.** `src/unity_server.py` предоставляет эндпоинт Flask, который принимает кадр от клиента
Unity, запускает YOLO и возвращает `{"detections": [{class, confidence, bbox}]}`. Это паттерн
«симулятор отправляет изображение со своей камеры, получает детекции обратно», применяемый при
прототипировании восприятия дрона.

**Схема алгоритма.** `tools/flowchart.py` отрисовывает цикл детекции в виде диаграммы Graphviz
(`docs/drone_scheme.dot` — экспортированный исходник DOT) — та же схема, что идёт в отчёт по курсовой
работе.

## Структура

```
caltech256-yolo/
├─ src/
│  ├─ prepare_caltech256.py   # classification dataset -> YOLO detection dataset
│  ├─ train_yolo.py           # full training run
│  ├─ detect_realtime.py      # IP-camera inference + HUD + frame capture
│  └─ unity_server.py         # Flask service for the Unity client
├─ labs/
│  └─ quick_train.py          # short training run for iteration
├─ tools/
│  └─ flowchart.py            # Graphviz algorithm diagram
├─ dataset/
│  ├─ caltech256.yaml         # YOLO dataset descriptor
│  ├─ classes.txt             # 256 class names
│  └─ objects_sample.txt      # sample detection output
├─ docs/
│  └─ drone_scheme.dot        # exported flowchart source
└─ requirements.txt
```

## Быстрый старт

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. Скачайте Caltech256 (~1,2 ГБ) и распакуйте так, чтобы `256_ObjectCategories/256_ObjectCategories/`
   содержал 256 пронумерованных папок классов.
2. Сконвертируйте в формат YOLO:

```bash
cd src
python prepare_caltech256.py      # writes caltech256_yolo_full/
```

3. Обучите модель:

```bash
python train_yolo.py
```

4. Запустите инференс на камере в реальном времени:

```bash
python detect_realtime.py         # edit the `url` and model_path constants first
```

5. Или запустите мост для Unity:

```bash
python unity_server.py            # Flask on the default port
```

## Замечания и ограничения

* Изображения набора данных и обученные веса **не** версионируются (`.gitignore`), а `runs/` — это
  результат обучения; здесь хранятся только код и дескриптор набора данных.
* Ограничивающие рамки на весь кадр означают, что детектор учится определять, «что занимает кадр», а не
  точную локализацию; это хорошая заготовка для демо в Unity, но не промышленный детектор.
* Эндпоинты камер и пути к моделям — это константы в начале каждого скрипта, а не аргументы командной
  строки: так было в курсовой версии, так и оставлено.
* Сам клиент Unity не входит в этот репозиторий; контракт Flask и есть точка интеграции.

## Стек

Python 3.10+ · Ultralytics YOLOv8 · PyTorch · OpenCV · Flask · scikit-learn · PyYAML · Graphviz
