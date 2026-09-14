# Дополнительная проверка v6: крупные сделки и множественный выбор

Это post-hoc диагностика уже рассчитанных 50 вариантов. Новых правил/порогов нет; selection.json не меняется. Дополнительные интервалы НЕ являются новым независимым тестом.

## Добавка относительно базового правила

На 2010–2023 рассчитаны одновременные приближённые 95% интервалы изменения среднего после 2× издержек: 48 небазовых вариантов, общий месячный bootstrap, 4000 повторов, max абсолютного центрированного стандартизованного отклонения. Поправка касается только этой серии и условна на уже сформированных наблюдениях.

| Вариант | Добавка net2 ATR | Одновременный 95% интервал |
|---|---:|---:|
| H1:samehour_vol1 | +0.0212 | -0.0371…+0.0795 |
| D1:vol_med1 | +0.0885 | -0.0204…+0.1974 |
| D1:short | +0.0194 | -0.2636…+0.3023 |

Положительная нижняя граница: ни у одного варианта.

## Стресс-проверка без лучших сделок

Удаляются лучшие положительные исходы, а не убытки. Лучший месяц определяется суммой net ATR. Это диагностический стресс, не новая модель исполнения.

| Вариант | Период | Исключение | N | Net ATR | Net2 ATR |
|---|---|---|---:|---:|---:|
| H1:base | Development | all | 616 | 0.0569 | -0.0181 |
| H1:base | Development | remove_best_one | 615 | 0.0528 | -0.0223 |
| H1:base | Development | remove_best_five_percent | 585 | -0.0065 | -0.0809 |
| H1:base | Development | remove_best_month | 612 | 0.0496 | -0.0256 |
| H1:base | Development | remove_USDCAD | 616 | 0.0569 | -0.0181 |
| H1:base | OldTest | all | 144 | 0.1601 | 0.0660 |
| H1:base | OldTest | remove_best_one | 143 | 0.1361 | 0.0420 |
| H1:base | OldTest | remove_best_five_percent | 136 | 0.0416 | -0.0516 |
| H1:base | OldTest | remove_best_month | 136 | 0.0793 | -0.0128 |
| H1:base | OldTest | remove_USDCAD | 128 | 0.1237 | 0.0332 |
| H1:samehour_vol1 | Development | all | 400 | 0.0754 | 0.0031 |
| H1:samehour_vol1 | Development | remove_best_one | 399 | 0.0691 | -0.0033 |
| H1:samehour_vol1 | Development | remove_best_five_percent | 380 | 0.0061 | -0.0650 |
| H1:samehour_vol1 | Development | remove_best_month | 397 | 0.0642 | -0.0083 |
| H1:samehour_vol1 | Development | remove_USDCAD | 400 | 0.0754 | 0.0031 |
| H1:samehour_vol1 | OldTest | all | 89 | 0.2377 | 0.1530 |
| H1:samehour_vol1 | OldTest | remove_best_one | 88 | 0.1997 | 0.1150 |
| H1:samehour_vol1 | OldTest | remove_best_five_percent | 84 | 0.1042 | 0.0204 |
| H1:samehour_vol1 | OldTest | remove_best_month | 82 | 0.1069 | 0.0251 |
| H1:samehour_vol1 | OldTest | remove_USDCAD | 79 | 0.1785 | 0.0984 |
| D1:base | Development | all | 219 | 0.2909 | 0.2755 |
| D1:base | Development | remove_best_one | 218 | 0.2710 | 0.2556 |
| D1:base | Development | remove_best_five_percent | 208 | 0.1426 | 0.1273 |
| D1:base | Development | remove_best_month | 209 | 0.2230 | 0.2075 |
| D1:base | Development | remove_USDCAD | 219 | 0.2909 | 0.2755 |
| D1:base | OldTest | all | 54 | 0.3883 | 0.3709 |
| D1:base | OldTest | remove_best_one | 53 | 0.3471 | 0.3297 |
| D1:base | OldTest | remove_best_five_percent | 51 | 0.2688 | 0.2516 |
| D1:base | OldTest | remove_best_month | 43 | 0.2308 | 0.2142 |
| D1:base | OldTest | remove_USDCAD | 48 | 0.3597 | 0.3431 |
| D1:vol_med1 | Development | all | 188 | 0.3795 | 0.3640 |
| D1:vol_med1 | Development | remove_best_one | 187 | 0.3568 | 0.3413 |
| D1:vol_med1 | Development | remove_best_five_percent | 178 | 0.2238 | 0.2083 |
| D1:vol_med1 | Development | remove_best_month | 178 | 0.3048 | 0.2891 |
| D1:vol_med1 | Development | remove_USDCAD | 188 | 0.3795 | 0.3640 |
| D1:vol_med1 | OldTest | all | 47 | 0.3805 | 0.3636 |
| D1:vol_med1 | OldTest | remove_best_one | 46 | 0.3329 | 0.3160 |
| D1:vol_med1 | OldTest | remove_best_five_percent | 44 | 0.2415 | 0.2248 |
| D1:vol_med1 | OldTest | remove_best_month | 38 | 0.2579 | 0.2417 |
| D1:vol_med1 | OldTest | remove_USDCAD | 42 | 0.3312 | 0.3151 |
| D1:short | Development | all | 110 | 0.3097 | 0.2949 |
| D1:short | Development | remove_best_one | 109 | 0.2701 | 0.2553 |
| D1:short | Development | remove_best_five_percent | 104 | 0.1309 | 0.1162 |
| D1:short | Development | remove_best_month | 102 | 0.1947 | 0.1797 |
| D1:short | Development | remove_USDCAD | 110 | 0.3097 | 0.2949 |
| D1:short | OldTest | all | 29 | 0.3706 | 0.3541 |
| D1:short | OldTest | remove_best_one | 28 | 0.2979 | 0.2814 |
| D1:short | OldTest | remove_best_five_percent | 27 | 0.2245 | 0.2084 |
| D1:short | OldTest | remove_best_month | 25 | 0.2092 | 0.1934 |
| D1:short | OldTest | remove_USDCAD | 24 | 0.3430 | 0.3277 |

Все 50 вариантов сохранены в postcheck_stress.csv и postcheck_incremental_simultaneous.csv. Параметры основных и теневых наблюдателей не менялись.
