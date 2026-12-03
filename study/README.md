# Воспроизведение экспериментов GTA5 → Cityscapes

Результаты рассчитаны на компактных изображениях 256×128. При оценке каждая из 75 моделей получает одни и те же 500 фотографий. Разметка реальных обучающих кадров не считывается. Из 16 384 000 пикселей проверки 14 200 432 имеют метку одного из 19 классов и входят в матрицу ошибок. Исходные данные и веса моделей распространяют их авторы. В репозитории хранятся собственные измерения, индексы и скрипты.

## Пересчитать результаты без изображений

Команды выполняются из корня репозитория. Для пересчёта достаточно NumPy и Matplotlib. Для полного обучения зависимости перечислены в [requirements.txt](requirements.txt).

```bash
python -m pip install numpy==2.2.6 matplotlib==3.10.6
python study/sampling.py
python study/summarize.py --tables --figures figures
python study/frame_bootstrap.py
```

| Файл | Содержимое |
| --- | --- |
| [metrics.csv](metrics.csv) | mIoU по 19 классам, парный прирост и его выборочное стандартное отклонение, диапазон пяти запусков, пиксельная точность и средний IoU пяти редких классов. Время в последнем столбце относится только к 160 обновлениям головы на машине опыта. |
| [class-iou.csv](class-iou.csv) | IoU каждого класса, отдельно для каждой модели и инициализации. |
| [coverage.csv](coverage.csv) | Процент окон с достаточной площадью каждого класса для четырёх правил выборки. |
| [source-position-shares.csv](source-position-shares.csv) | Вероятность получить каждую исходную метку среди позиций обучения на 384 кадрах. Значения представлены долями единицы. |
| [gta-crop-counts.npz](gta-crop-counts.npz) | Для 24 966 кадров сохранены количества пикселей по классам в исходной маске и девяти окнах. Архив также содержит результаты контрольного пересчёта для 499 масок, идентификаторы кадров и SHA-256 исходных архивов. |
| [gta384.txt](gta384.txt) | Зафиксированный список кадров для обучения классификатора. |
| [transfer-counts.npz](transfer-counts.npz) | Покадровые матрицы ошибок всех моделей и счётчики диагностики учителя. Оси `counts` идут в порядке: стратегия источника, инициализация, целевой критерий, кадр, истинный класс, предсказанный класс. |

Метрика сначала вычисляется по суммарной матрице ошибок 500 кадров в одном запуске, затем усредняется по пяти запускам. Парная разность использует одинаковую инициализацию и одну стратегию источника. `frame_bootstrap.py` повторно выбирает кадры и пересчитывает эту разность при фиксированных моделях. Для терминов `uniform`, `rare_crop` и `balanced_pixel` в статье используются обозначения «Окно», «RCS» и «Баланс».

## Повторить обучение с исходных данных

Опыт выполнен на CPU в Python 3.10 с PyTorch 2.8 и torchvision 0.23. Для работы удобно иметь около 5 ГиБ свободного места. Основную часть занимает локальный кэш признаков, примерно 3,21 ГиБ. Два файла Cityscapes занимают вместе 139,73 МиБ, десять архивов масок GTA5 — около 704 МиБ. Из RGB-архивов GTA5 скрипт запрашивает по диапазонам только записи 384 выбранных изображений, проверяет их CRC и сохраняет уменьшенные кадры.

Использованы первая обучающая часть и вся валидация фиксированной редакции Cityscapes с полем `segmentation_19`. Для чтения только целевого набора достаточно команды `python study/fetch_data.py study/work/raw --parts city`. [Версия данных Cityscapes](https://huggingface.co/datasets/tanganke/cityscapes/tree/9489fa78507f939420ccb72670132c622180ccbf/data) · [Оригинальный Cityscapes](https://www.cityscapes-dataset.com/) · [Оригинальный GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/) · [Веса ResNet-34](https://download.pytorch.org/models/resnet34-b627a593.pth).

```bash
python -m pip install -r study/requirements.txt
python study/fetch_data.py study/work/raw
python study/prepare_target.py study/work/raw study/work/city
python study/prepare_source.py study/gta-crop-counts.npz study/work/raw study/work/gta
python study/encode.py study/work/gta study/work/city study/work/raw/resnet34-b627a593.pth study/work/features
python study/transfer.py study/gta-crop-counts.npz study/work/features study/work/city study/work/runs --shares study/work/source-position-shares.csv
python study/transfer.py study/gta-crop-counts.npz study/work/features study/work/city study/work/runs
python study/summarize.py --collect study/work/runs --archive study/work/recomputed.npz --tables --figures figures
```

Чтобы независимо пересобрать агрегаты всех масок GTA5, выполните `python study/measure_masks.py study/work/raw study/work/gta-crop-counts.npz`. Правила выборки и проверки масштаба реализованы в [sampling.py](sampling.py). Для быстрого прогона одного набора моделей у `transfer.py` есть аргументы `--rules uniform --seeds 17`. Для сборки полной таблицы нужны все три стратегии и пять инициализаций.

Эксперимент сравнивает целевые критерии при одинаковых данных и бюджете. Экстрактор фиксирован, учитель получается после 320 исходных шагов и сохраняет параметры при последующих 160 шагах ученика. GTA5 и Cityscapes приведены к общему пространству 19 меток. Модель получает метки источника и RGB обучающего Cityscapes. Маски валидации применяются при измерении IoU и при отдельной оценке точности учителя. Значения относятся к этому разрешению и протоколу подготовки данных.
