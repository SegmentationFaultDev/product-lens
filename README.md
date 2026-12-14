# Product Lens

По фотографии находит 10 похожих товаров в каталоге: CLIP, обучаемая контрастивная проекция и FAISS.

[Запустить локальное демо](#запуск) · [Метрики](reports/metrics.json) · [Три ошибки с фото](docs/errors.md)

![Реальный поиск в демо](docs/demo.gif)

## Результат

| Метод | Recall@1 | Recall@5 | Recall@10 | MRR |
| - | - | - | - | - |
| color_histogram | 22.08% | 34.58% | 43.75% | 0.2892 |
| clip | 30.83% | 52.92% | 60.83% | 0.4132 |
| clip_metric | 68.75% | 91.67% | 95.00% | 0.7874 |

Это **pilot на 1200 товарах** из начала первого parquet-shard Fashion Product Images Small,
а не результат на всём каталоге. Seed=42, разделение по `product id`: 720 train / 240 validation / 240 test.
Галерея содержит все 1200 исходных изображений. Query – изменённая копия исходного фото:
обрезка, поворот, яркость, JPEG. Для train и test используются разные товары;
пара query/gallery для test не участвует в обучении проекции. Точные списки ID – в release `split.json`.

Метрика считает восстановление **исходного товара**, а не качество всех семантически похожих рекомендаций.
Настоящие фотографии с телефона, новые ракурсы и размеченная релевантность похожих товаров здесь не проверялись.
Это ограничение особенно важно: высокий Recall@10 на преобразованиях не переносится автоматически на такие фото.

Проекция 512→128 обучается 100 шагов симметричного InfoNCE, температура 0,07,
пары исходное/изменённое изображение, отрицательные примеры внутри batch.
Замороженный CLIP не дообучается. На validation выбирается CLIP либо CLIP+проекция;
выбран `clip_metric`, затем ровно один раз считается итог на test.
FAISS `IndexFlatIP` ищет по нормализованным векторам, то есть по cosine similarity.
Цветовой бейзлайн – RGB-гистограмма 8×8×8, тот же набор query/gallery.

## Запуск

Репозиторий и release приватные. Нужен доступ к GitHub-аккаунту, Python 3.12,
[uv](https://docs.astral.sh/uv/getting-started/installation/) и [GitHub CLI](https://cli.github.com/).
Публичного развёртывания пока нет. GIF выше записан с работающего локального интерфейса.

```bash
gh auth login
gh repo clone SegFaultEnjoyer88005553535/product-lens
cd product-lens
uv sync --locked
gh release download v0.1.0 --pattern artifacts.tar.gz
tar -xzf artifacts.tar.gz
shasum -a 256 -c artifacts/SHA256SUMS
uv run python -m product_lens.demo
```

Открой http://127.0.0.1:7860. Демо содержит три готовых примера и не создаёт публичную ссылку.
На первом запуске Hugging Face скачает закреплённые версии базовых моделей.
Готовые обученные веса, тестовые данные и индексы лежат в приватном release;
в Git хранятся исходники, отчёты и медиа. Запускай команды из корня репозитория.

```bash
uv run uvicorn product_lens.api:app --host 127.0.0.1 --port 8000
```

API-документация: http://127.0.0.1:8000/docs. `/health` проверяет процесс;
модель загружается лениво при первом запросе. При отсутствии артефактов API отвечает 503.

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
docker build -t product-lens .
docker run --rm -p 127.0.0.1:8000:8000 product-lens
```

Dockerfile требует предварительно распакованные `artifacts/`. В Linux используется CPU PyTorch,
на macOS автоматически выбирается MPS, если он доступен. `uv.lock` фиксирует транзитивные зависимости.
Для GitHub Actions подготовлен workflow со стилем, тестами, проверкой release, повторной оценкой и сборкой контейнера.
Его загрузка пока ожидает дополнительного разрешения `workflow` в GitHub CLI; локальные проверки выполнены.
Базовые модели скачиваются из Hugging Face, интернет нужен для первого запуска и обучения.


## Повторить эксперимент

```bash
uv run python -m product_lens.train --items 1200
uv run python -m product_lens.evaluate
```

`evaluate` повторяет ранжирование по сохранённым признакам, без скачивания CLIP и повторного обучения.
`train` заново строит признаки, проекцию, индекс, примеры и отчёт.
Размер первого shard около 136 МБ; базовые веса CLIP скачиваются отдельно.
Для изоляции несовместимых OpenMP runtime PyTorch и FAISS на macOS индекс строится
и опрашивается в отдельном короткоживущем процессе. Это добавляет накладные расходы
на запрос; latency и пропускная способность для production не заявляются.
Тест отдельно проверяет реальное построение и поиск FAISS в этом процессе.

`POST /search`: JSON `image_base64` и `k` (1–10); ответ `results` с ID, названием,
категорией, относительным путём картинки и similarity. Принимаются изображения до 16 Мп;
base64 ограничен 4 млн символов. EXIF-ориентация учитывается. Некорректный запрос получает 422.
Число similarity не является вероятностью релевантности.

## Данные и лицензии

[Fashion Product Images Small, Param Aggarwal](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
– MIT согласно метаданным первоисточника Kaggle.
[Использованный parquet-зеркальный набор](https://huggingface.co/datasets/ashraq/fashion-product-images-small).
[CLIP / OpenAI](https://github.com/openai/CLIP) – MIT;
[закреплённые веса](https://huggingface.co/openai/clip-vit-base-patch32).
[FAISS](https://github.com/facebookresearch/faiss) – MIT.
Фото в примерах и release принадлежат исходному набору, код проекта – MIT.
Ревизии: [reports/metrics.json](reports/metrics.json).
