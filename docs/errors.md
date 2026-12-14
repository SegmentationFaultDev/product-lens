# Три реальные ошибки retrieval

Первые три случая test, где исходный товар не оказался на первом месте.

Ниже изменённый query, правильный исходный товар и top-1 модели. Близкий товар может быть полезной рекомендацией, но считается ошибкой по метрике exact-item recovery.

## Пример 1

Правильно: DKNY Women White Dial Watch NY8472 (ID 26351). Предсказано: Fossil Men Silver-Toned Dial Chronograph Watch FS4643 (ID 36902).

| Query | Правильный товар | Top-1 |
| - | - | - |
| ![](error-0-query.jpg) | ![](error-0-expected.jpg) | ![](error-0-predicted.jpg) |

## Пример 2

Правильно: Murcia Women Casual Black Handbag (ID 21946). Предсказано: Baggit Women Black Voodoo Gang Handbag (ID 47361).

| Query | Правильный товар | Top-1 |
| - | - | - |
| ![](error-1-query.jpg) | ![](error-1-expected.jpg) | ![](error-1-predicted.jpg) |

## Пример 3

Правильно: Rocia Women Beige Flats (ID 54120). Предсказано: Catwalk Women Bronze Heels (ID 43951).

| Query | Правильный товар | Top-1 |
| - | - | - |
| ![](error-2-query.jpg) | ![](error-2-expected.jpg) | ![](error-2-predicted.jpg) |

## Интерпретация

Преобразования меняют видимую форму и цвет. В каталоге есть визуально близкие товары: один тип одежды и похожие цвета не означают тот же ID. Нельзя по этому benchmark утверждать, что top-10 семантически нерелевантен. Следующая проверка – независимые фото и разметка релевантности человеком.
