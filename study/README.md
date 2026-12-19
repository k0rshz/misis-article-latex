# Воспроизведение экспериментов GTA5 → Cityscapes

## Основная серия статьи

Вход 512×256, 1 792 размеченных кадра GTA5 и 2 975 RGB Cityscapes для обучения. Для оценки используются 256 других сцен GTA5 и все 500 кадров Cityscapes val. Одни и те же исходные кадры, начальные веса и расписание используются в ветвях каждой инициализации. Код обучения открывает только исходный размеченный и целевой RGB-пакеты. Эталон Cityscapes открывается отдельно, после обучения.

Из раздела «Парное сравнение 256×128 и 512×256» ниже нужны подготовленные пакеты в `$W/scale512`. Исторические компактные опыты приводятся для воспроизводимости прежних результатов. На GPU использовались Python 3.12, PyTorch 2.7.1+cu128 и Torchvision 0.22.1. Конфигурация CPU из requirements.txt относится к ранней серии. Для основной серии выполняются следующие команды на одной доступной GPU. Официальные веса ResNet-50 скачиваются непосредственно на вычислительный узел.

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
W=$(realpath study/work/gpu)
D="$W/scale512"
curl -fL https://download.pytorch.org/models/resnet50-11ad3fa6.pth -o "$D/resnet50-11ad3fa6.pth"
echo "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca  $D/resnet50-11ad3fa6.pth" | sha256sum -c
python study/train_scenes.py "$D" --size 1792 --encoder r50 --seeds 17 29 43 61 83 --modes source coral entropy consistency mix_source classmix mix_half_global mix_half_class
python study/train_scenes.py "$D" --size 1792 --encoder r34 --seeds 17 29 43 --modes source coral entropy consistency mix_source classmix
python study/paired_adaptation.py "$D" "$W/review"
python study/paired_adaptation.py "$D" "$W/review" --quota
python study/adaptation_domains.py "$D" "$W/review/adaptation-domains.png"
```

[Матрицы ошибок каждого кадра](adaptation-counts.npz) · [Счётчики дополнительного контроля](quota-counts.npz) · [Число выбранных пикселей по классам](quota-cost.json) · [Измерения времени](adaptation-cost.json) · [Поклассовые оценки](adaptation-classes.csv) · [Результаты по городам](adaptation-cities.csv) · [Диагностика начального учителя](adaptation-confidence.csv) · [Исправления и новые ошибки](adaptation-transitions.csv). В NPZ ключ задаёт архитектуру, инициализацию, метод и проверочную часть. Размерности — кадр, зона (внутренняя область и граница), истинный и предсказанный класс. Для уверенных пикселей исходного учителя сохранены суммарные матрицы по зонам. Суффикс `_transitions` описывает парное сравнение ResNet-50 до и после смешивания для каждого кадра, зоны и истинного класса. Последнее измерение содержит четыре счётчика в порядке «обе модели правы», «ошибка исправлена», «появилась ошибка», «обе ошиблись». Сырые фотографии и обученные веса в Git не загружаются. Результаты основной серии с 1 792 исходными кадрами можно пересчитать из опубликованных счётчиков командой `python study/adaptation_report.py study .` из корня репозитория.

## Покадровая устойчивость

[Скачать набор измерений](scene-stability.csv). В нём 4 500 строк для 500 фотографий Cityscapes val, трёх сопоставлений и трёх областей. Это производная разметка по результатам экспериментов, без исходных изображений и масок. Она сформирована после обучения и служит для анализа устойчивости. Пересчёт из двух архивов матриц ошибок выполняется командой `python study/scene_stability.py` из корня проекта.

При запуске программа также выводит распределение 500 кадров по числу улучшений из пяти пар запусков и покадровые разности для трёх примеров с рисунка 3. Для сравнения полной схемы с обучением на GTA5 в 120 случаях получено пять улучшений, в 297 случаях — ровно четыре. При сравнении поклассового отбора с общим в 252 случаях получено одно улучшение.

Одна строка соответствует снимку `scene`, области `region` (весь кадр, граница или внутренняя часть) и переходу от `baseline` к `method`. Поле `valid_pixels` задаёт число учитываемых пикселей. Столбцы `delta_17` … `delta_83` содержат разность числа правильных ответов в каждой паре запусков. При делении на `valid_pixels` получается изменение доли правильных ответов. Метка `gain` присваивается при пяти строго положительных разностях, `loss` при пяти отрицательных, `other` во всех остальных случаях.

Сравнения охватывают добавление меток фона к синтетической вставке (`mix_source` → `classmix`), полную схему относительно обучения только на GTA5 (`source` → `classmix`) и смену правила отбора при равном числе меток (`mix_half_global` → `mix_half_class`). На снимках из одной последовательности измерения могут быть связаны. Доли кадров с устойчивым выигрышем и mIoU по классам отвечают на разные вопросы.

## Состав обучающей выборки и проверка на новых городах

Набор A содержит 1 792 исходных кадра. Для независимого по идентификаторам набора B случайно выбраны ещё 1 792 сцены из десяти архивов GTA5 пропорционально остатку в каждом. Наборы A, B и 256 отложенных сцен попарно не пересекаются. Состав B задан в [списке по архивам](gta-extension.json). Функция `choose` в [коде загрузки](extend_source.py) воспроизводит отбор из счётчиков всех масок и списков A и отложенных сцен с фиксированным начальным состоянием генератора 20261205. Сравнение на A+B использует те же 800 и 520 обновлений, что и на A и B. Сохраняются разрешение, веса ImageNet и пять инициализаций. CORAL повторён для A+B.

В географическом контроле только набор A служит источником. Из официальной **обучающей** части Cityscapes выведены целиком Крефельд, Веймар и Штутгарт. Сеть и учитель не видят их фотографии во время этого обучения. Из исходных 18 городов остаются 15 для адаптации (2 538 кадров), ещё три служат проверкой (437 кадров). Они выбраны по числу доступных кадров перед оценкой. [Список контрольных фотографий](city-held.txt). Базовая модель и общая исходная точка учителя для каждого запуска взяты из обучения только на GTA5 A.

Для повторения нужны подготовленная папка `$W/scale512`, архивы разметки GTA5 в `$W` и исходный `gtFine_trainvaltest.zip` в `$W/scale512`. Следующие команды выполняются из корня репозитория в том же GPU-окружении. Папка `E` выделяется для этой серии. Большие файлы Cityscapes повторно используются через ссылки. Загрузчик обращается только к выбранным записям архивов GTA5 и сразу уменьшает RGB на вычислительном узле.

```bash
D="$W/scale512"
E="$W/diversity"
mkdir -p "$E" "$E/independent" "$E/geo/models"
python study/extend_source.py "$W" study/gta-extension.json "$E"
python study/extend_source.py "$E" study/gta-extension.json "$E/independent" --independent
python study/city_holdout.py "$D" "$E/geo"
for folder in "$E" "$E/independent"; do
    for name in target-train.npz target-val.npz source-val.npz resnet50-11ad3fa6.pth; do
        ln -sfn "$D/$name" "$folder/$name"
    done
done
for name in source1792.npz resnet50-11ad3fa6.pth; do ln -sfn "$D/$name" "$E/geo/$name"; done
for seed in 17 29 43 61 83; do
    for mode in warm source; do
        name="s1792-$seed-r50_$mode.pth"
        ln -sfn "$D/models/$name" "$E/geo/models/$name"
    done
done
python study/train_scenes.py "$E" --size 3584 --encoder r50 --seeds 17 29 43 61 83 --modes source coral mix_half_global mix_half_class
python study/train_scenes.py "$E/independent" --size 1792 --encoder r50 --seeds 17 29 43 61 83 --modes source mix_half_global mix_half_class
python study/train_scenes.py "$E/geo" --size 1792 --target-size 2538 --encoder r50 --seeds 17 29 43 61 83 --modes mix_half_global mix_half_class
python study/diversity_eval.py "$E" "$E/expanded-counts.npz" expanded
python study/diversity_eval.py "$E/independent" "$E/independent-counts.npz" independent
python study/diversity_eval.py "$E/geo" "$E/geography-counts.npz" geography
```

[Результаты всех запусков](diversity-runs.csv) · [Средние и парные разности](diversity-summary.csv) · [Охват классов GTA5](source-coverage.csv) · [Расстояния для 1 000 случайных подвыборок каждого размера](source-random-reference.csv) · [Частоты классов в проверочных городах](city-coverage.csv). В таблице GTA5 строки с суффиксом `_512` рассчитаны после уменьшения изображений, остальные относятся к исходным маскам. Общий mIoU рассчитывается по накопленным матрицам целой группы кадров. В разрезе городов используются классы с истинными пикселями в группе. Строки `without_` показывают оценку при исключении всех кадров одного города. В каждом сравнении обе модели оцениваются на одних и тех же кадрах и классах. Для пересчёта по опубликованным покадровым матрицам из корня репозитория выполните `python study/diversity_report.py study sections`.

## Ранние эксперименты

Первые три опыта рассчитаны на компактных изображениях 256×128. Четвёртый использует оригинальные PNG и общую оценку на сетке 512×256. В опыте с фиксированными признаками оценены 75 классификаторов. В отдельном опыте сквозного обучения оценены 33 модели. Все модели получают одни и те же 500 фотографий. Разметка реальных обучающих кадров не считывается. В компактном выпуске из 16 384 000 пикселей проверки 14 200 432 имеют метку одного из 19 классов и входят в матрицу ошибок. Исходные данные и веса моделей распространяют их авторы. В репозитории хранятся собственные измерения, индексы и скрипты.

## Пересчитать результаты без изображений

Команды выполняются из корня репозитория. Для пересчёта достаточно NumPy и Matplotlib. Для полного обучения зависимости перечислены в [requirements.txt](requirements.txt).

```bash
python -m pip install numpy==2.2.6 matplotlib==3.10.6
python study/sampling.py
python study/summarize.py --tables --figures figures
python study/frame_bootstrap.py
python study/summarize_scenes.py --tables
```

| Файл | Содержимое |
| --- | --- |
| [gpu-metrics.csv](gpu-metrics.csv) | Сквозное обучение. Результаты одиннадцати условий по трём инициализациям на GTA5 и Cityscapes. |
| [gpu-class-iou.csv](gpu-class-iou.csv) | IoU по каждому классу, домену, условию и инициализации в опыте на GPU. |
| [scene-counts.npz](scene-counts.npz) | Для сквозного опыта сохранены покадровые матрицы ошибок, счётчики внутри областей и у границ, предсказанные маски четырёх иллюстрируемых кадров. |
| [metrics.csv](metrics.csv) | mIoU по 19 классам, парный прирост и его выборочное стандартное отклонение, диапазон пяти запусков, пиксельная точность и средний IoU пяти редких классов. Время в последнем столбце относится только к 160 обновлениям головы на машине опыта. |
| [class-iou.csv](class-iou.csv) | IoU каждого класса, отдельно для каждой модели и инициализации. |
| [coverage.csv](coverage.csv) | Процент окон с достаточной площадью каждого класса для четырёх правил выборки. |
| [source-position-shares.csv](source-position-shares.csv) | Вероятность получить каждую исходную метку среди позиций обучения на 384 кадрах. Значения представлены долями единицы. |
| [gta-crop-counts.npz](gta-crop-counts.npz) | Для 24 966 кадров сохранены количества пикселей по классам в исходной маске и девяти окнах. Архив также содержит результаты контрольного пересчёта для 499 масок, идентификаторы кадров и SHA-256 исходных архивов. |
| [gta384.txt](gta384.txt) | Зафиксированный список кадров для обучения классификатора. |
| [transfer-counts.npz](transfer-counts.npz) | Покадровые матрицы ошибок всех моделей и счётчики диагностики учителя. Оси `counts` идут в порядке: стратегия источника, инициализация, целевой критерий, кадр, истинный класс, предсказанный класс. |

Метрика сначала вычисляется по суммарной матрице ошибок 500 кадров в одном запуске, затем усредняется по пяти запускам. Парная разность использует одинаковую инициализацию и одну стратегию источника. `frame_bootstrap.py` повторно выбирает кадры и пересчитывает эту разность при фиксированных моделях. Для терминов `uniform`, `rare_crop` и `balanced_pixel` в статье используются обозначения «Окно», «RCS» и «Баланс».

## Опыт на фиксированных признаках (CPU)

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

Опыт на фиксированных признаках сравнивает целевые критерии при одинаковых данных и бюджете. Экстрактор фиксирован, учитель получается после 320 исходных шагов и сохраняет параметры при последующих 160 шагах ученика. GTA5 и Cityscapes приведены к общему пространству 19 меток. Модель получает метки источника и RGB обучающего Cityscapes. Маски валидации применяются при измерении IoU и при отдельной оценке точности учителя. Значения относятся к этому разрешению и протоколу подготовки данных.

## Сквозное обучение сегментатора (одна GPU)

В этом опыте обучается ResNet-34 до третьего блока включительно и декодер трёх масштабов (8 318 403 параметра). Среда для расчёта — Linux x86-64, Python 3.12, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128 и одна NVIDIA A100. Загрузку, подготовку изображений и обучение удобно выполнять непосредственно на вычислительном узле. Для повторения достаточно клона репозитория и прямого доступа узла к источникам данных. Исходные кадры и контрольные точки не хранятся в Git.

```bash
python study/fetch_data.py study/work/raw --parts city city-rest gta weights
python study/prepare_target.py study/work/raw study/work/city-all --all-train
python study/prepare_source.py study/gta-crop-counts.npz study/work/raw study/work/gta --size 384
python study/pack_scenes.py study/work/gpu --source study/work/gta --target study/work/city-all
python study/prepare_source.py study/gta-crop-counts.npz study/work/raw study/work/gta --size 2048
python study/pack_scenes.py study/work/gpu --source study/work/gta
cp study/work/raw/resnet34-b627a593.pth study/work/gpu/
```

Список для малой выборки сохраняется перед расширением той же папки. При получении 2048 сцен ранее загруженные RGB повторно не скачиваются. `pack_scenes.py` помещает 256 отдельных кадров из добавленной части в проверку GTA5. Опубликованные идентификаторы позволяют воспроизвести это разделение. [1 792 обучающих кадра](gta1792.txt) · [256 проверочных кадров GTA5](gta-val256.txt).

Если первые 384 сцены уже собраны в `source384.npz`, скрипт `python study/collect_server.py study/work/gpu study/gpu-source-manifest.json` догружает остальные кадры непосредственно на узел и сам собирает расширенную и проверочную части GTA5. Размеры и идентификаторы соответствуют процедуре выше.

В GPU-окружении должны быть доступны torch, torchvision и NumPy. Укажите выделенную карту через `CUDA_VISIBLE_DEVICES`. Скрипт проверяет видимость одной карты и ограничивает память своего процесса. Для полного протокола выполните команды из корня репозитория.

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python study/train_scenes.py study/work/gpu --size 384 --modes source classmix
python study/train_scenes.py study/work/gpu --size 1792
python study/train_scenes.py study/work/gpu --size 1792 --weight-source --modes source entropy classmix
python study/evaluate_scenes.py study/work/gpu
python study/boundary_errors.py study/work/gpu
python study/summarize_scenes.py --collect study/work/gpu/evaluation --archive study/work/gpu/recomputed.npz --tables
python study/scene_figures.py study/work/gpu figures --results study/work/gpu/recomputed.npz
```

Каждая ветвь одной инициализации наследует одни и те же веса после 800 исходных шагов. Ветви выполняют ещё 520 шагов. `source` использует только разметку GTA5. `entropy` уменьшает нормированную энтропию ответа ученика с тем же правилом отбора по уверенности учителя. `consistency` учит модель на уверенных псевдометках преобразованной фотографии. `mix_source` считает дополнительную потерю только по исходной вставке на реальном фоне. В `classmix` к ней добавляются уверенные целевые пиксели. В `classmix496` используется только первая часть обучающих фотографий. Все остальные условия большой выборки используют 2 975 фотографий при адаптации. В дополнительной серии `--weight-source` меняет только исходную потерю на полном кадре GTA5. Веса обратно пропорциональны квадратному корню числа пикселей класса и ограничены относительно медианного класса интервалом 0,25–4. Варианты с префиксом `weighted_` сравниваются с `weighted_source` при расчёте прироста. При повторном запуске обучения завершённые контрольные точки пропускаются.

Рисунки с RGB служат иллюстрациями конкретных сравнений. Для городской проверки выбраны строки 49, 249 и 449 (счёт с нуля) и инициализация 17. Для отдельной проверки велосипеда добавлена первая строка, где этот класс занимает хотя бы 500 пикселей (строка 38). Маски предсказаны сохранёнными моделями. Скрипт строит цветовую легенду, карту исправленных и новых ошибок и изображение из первого фактического смешанного мини-пакета, сохранённое во время обучения. [Cityscapes](https://www.cityscapes-dataset.com/) · [Playing for Data / GTA5](https://download.visinf.tu-darmstadt.de/data/from_games/).

## Парное сравнение 256×128 и 512×256

Обе версии заново получают из оригинальных PNG GTA5 и Cityscapes. Сохраняются исходные списки сцен и порядок фотографий первого эксперимента. Для Cityscapes нужны архивы `leftImg8bit_trainvaltest.zip` и `gtFine_trainvaltest.zip`. Поместите их на вычислительный узел в каталог `$ARCHIVES`. Скрипт проверяет контрольные суммы и открывает только RGB обеих частей и эталонные маски части val. Исходные фотографии и архивы остаются на вычислительном узле. [Официальная выдача Cityscapes](https://www.cityscapes-dataset.com/downloads/).

Команды рассчитаны на подготовленную рабочую папку предыдущей серии. Для GTA5 в ней нужны десять ZIP с исходной разметкой, списки `source1792.txt` и `source-val.txt` и исходные компактные пакеты. Для новых весов и оценок используются отдельные папки.

```bash
W=$(realpath study/work/gpu)
mkdir -p "$W/scale256" "$W/scale512"
cp study/gpu-source-manifest.json "$W/"
python study/scale_source.py "$W" "$W/scale512"
python study/scale_target.py "$W" "$ARCHIVES" "$W/scale256" "$W/scale512"
ln -sf ../source1792.npz "$W/scale256/source1792.npz"
ln -sf ../source-val.npz "$W/scale256/source-val.npz"
for w in 256 512; do
    ln -sf ../resnet34-b627a593.pth "$W/scale$w/resnet34-b627a593.pth"
    python study/train_scenes.py "$W/scale$w" --size 1792 --modes source classmix
done
python study/scale_evaluate.py "$W"
python study/scale_diagnostics.py "$W"
```

`native256` и `native512` обозначают входы, непосредственно полученные из оригинала. `up256` — интерполяция входа 256×128 до 512×256. Одинаковая эталонная маска 512×256 используется во всех трёх случаях. Для основного сравнения берётся строка, в которой ширина обучения совпадает с шириной оригинального входа. Для отделения масштаба от детализации фиксируются веса и сопоставляются три входа. В таблице по городам среднее рассчитано для классов с ненулевым объединением в пределах данного города. Порог уверенности начального учителя задан заранее (0,90). Диагностика на val относится к оценкам классов, приведённым на общую сетку.

Для контроля одинакового вычислительного бюджета отдельная сеть получает RGB 256×128, увеличенный билинейно до 512×256 перед аугментацией. Сетка прямого и обратного проходов, исходные маски GTA5, сцены и оптимизатор такие же, как при обучении на RGB 512×256 из оригиналов. Контроль проверяется как на увеличенных старых входах, так и на детальных кадрах.

```bash
python study/scale_control.py "$W" prepare
python study/train_scenes.py "$W/scale-control" --size 1792 --modes source classmix --upsample-inputs
python study/scale_control.py "$W" evaluate
python study/scale_report.py study .
```

[Метрики 36 комбинаций весов и входов](scale-metrics.csv) · [Матрицы ошибок с разделением на границу и внутреннюю область](scale-counts.npz) · [IoU классов](scale-classes.csv) · [Результаты по городам](scale-cities.csv) · [Проверка на GTA5](scale-source.csv) · [Охват и точность начального учителя](scale-confidence.csv) · [Интерполяционный контроль](scale-interpolation-control.csv) · [Дискретизация эталона](scale-label-grid.csv). Порядок [2 975 обучающих](city-train-order.txt) и [500 проверочных](city-val-order.txt) фотографий совпадает между масштабами. [Проверка соответствия компактному выпуску](pairing.json).
