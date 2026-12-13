# Avito DS Bootcamp — Item-to-Item (i2i) Recommender System

Двухэтапная production-ready рекомендательная система для предсказания объявлений, по которым покупатель впервые напишет продавцу (`first_text_message`) в течение 24 часов после момента отсечения (`t = 0`).

- **Публичный результат на Stepik (`requests.parquet`, 31 038 запросов)**: **`NDCG@10 = 0.16711`** (v6; локально `ALL VAL = 0.13824`, `NORM VAL = 0.17851`, `Zero-History VAL = 0.13351`).
- **Recall@100 стадии кандидатогенерации**: `0.3587` (ALL VAL) / `0.4140` (NORMAL USERS) / **`0.4457` Pool Recall@200** (~75% от теоретического потолка по тёплым объявлениям!).
- **Строгая защита от утечек (0% data leakage)**: оффлайн-индексы строятся строго `< t_cut - 6h`, почасовые nearline-индексы — строго `< floor_hour(anchor_view_offset_us)`, онлайн-история пользователя — строго `<= anchor_view_offset_us`.

---

## 1. Эволюция решения и метрики (локальная валидация + Stepik)

Валидационный срез полностью воспроизводит тест (`t_val = -24h`: `49 547` запросов в 6-часовом окне `[-30h, -24h]`, таргет `R_q` — допустимые `first_text_message` в `(-24h, 0]`, среднее `|R_q| = 2.762`). Дополнительно отслеживается срез **`NORM VAL` (`<= 6` запросов на юзера)**, соответствующий распределению реального `requests.parquet`.

| Итерация / Модель | ALL VAL NDCG@10 | NORM VAL NDCG@10 | ALL Recall@100 | NORM Recall@100 | Stepik Test NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Stage-1: User Revisit (causal) | 0.11786 | — | 0.21748 | — | — |
| Stage-1: **RP3beta `u2i`** (3-hop graph, ALL items) | 0.09844 | 0.13735 | 0.27733 | 0.31653 | — |
| Stage-1: **EASE `u2i`** (closed-form autoencoder) | 0.05545 | 0.07366 | 0.18727 | 0.22574 | — |
| Stage-1: **RP3beta `i2i`** (anchor 3-hop) | 0.03394 | 0.05982 | 0.12255 | 0.17820 | — |
| Stage-1: Combined v2 RRF (8 источников) | 0.11292 | — | 0.33914 | — | — |
| Stage-2 **v1** (82 фичи, 2 LightGBM) | 0.13118 | — | 0.34883 | — | — |
| Stage-2 **v2** (102 фичи, 4 LightGBM) | 0.13254 | 0.17279 | 0.34917 | 0.40048 | **0.16204** |
| Stage-2 **v3** (+ loc/5m i2i, XGB GPU + LGBM) | 0.13470 | 0.17431 | 0.35150 | 0.40325 | 0.15978 *(survivorship bias)* |
| Stage-2 **v4** (фикс survivorship bias + почасовой 48ч `nl_i2i` + веса юзеров + `Pure-i2i`) | 0.13664 | 0.17783 | 0.35445 | 0.41027 | 0.16185 |
| Stage-2 **v5** (+ **EASE** + **Directed Markov** + 4-дневный рефит на 14.9M строк) | 0.13714 | 0.17852 | 0.35518 | 0.41108 | **0.16627** *(+0.00442!)* |
| **Stage-2 v6 (+ RP3beta `i2i/u2i/ses` + Okapi BM25 + EASE top-2500 + 6-модельный рефит на 16.9M строк)** | **0.13824** | **0.17851** *(HR@10: **0.2939**)* | **0.35870** | **0.41397** *(Pool: **0.4457**)* | **0.16711** *(best)* |

> **Теоретический потолок Recall по истории**: на валидации **40.53%** целевых объявлений имеют ровно 0 событий до `t_val` (новые объявления, опубликованные уже в будущие 24 часа). Таким образом, потолок по «тёплым» объявлениям составляет **59.47%**, а наша 24-источниковая кандидатогенерация v6 (`NORM Pool Recall = 0.4457`) покрывает **~75%** всех теоретически восстановимых объявлений из каталога в 18.7 млн позиций.

---

## 2. Ключевые находки EDA и диагностики ошибок

1. **Структура данных**: `catalog.parquet` — 18.70 млн активных объявлений (27 микрокатегорий, 86 регионов, 3 943 локации); `history.parquet` — 103.24 млн событий за 28 дней (`view`: 91.2%, `favorite`: 7.1%, `first_text_message`: 1.7%).
2. **Декомпозиция таргета `R_q`**:
   - **20.74%** таргетных объявлений пользователь уже видел/добавлял в избранное до `t_val` (**16.87%** — строго до `anchor_view_offset_us`, **7.99%** — в избранном).
   - **83.53%** таргетных объявлений совпадают с якорным по точной **`location_id`** (не только по `region_id`).
3. **3 критических открытия, сформировавших финальную архитектуру v6**:
   - **Survivorship Bias `catalog.parquet` на историческом трейне**: `catalog.parquet` — срез активных объявлений на `t = 0`. При фильтрации исторических срезов `train_d2..d5` (`-2..-5 дней`) по будущему `catalog.parquet` быстро проданные горячие объявления исчезают из трейна, искажая фичи свежести (что вызвало просадку v3 на тесте). Решение: на `train_d2..d5` реконструируем исторически активный каталог на момент `t_cut` (айтемы с активностью за последние 10 дней), а на `val`/`test` фильтруем строго по `catalog.parquet`.
   - **14.46% холодных якорей на тесте (`4 487` из `31 038`)** не имеют событий `< -6h`, но 56.4% из них имеют события в `[-6h, anchor_view)`. Решение: **почасовой каузальный 48ч `nl_i2i` + `nl_u2i`** строго `< floor_hour(anchor_view_offset_us)`.
   - **32.93% запросов теста (`10 220` из `31 038`)** приходятся на юзеров с **нулевой** предыдущей историей в данной `(microcat_id, region_id)` (против 1.69% в наивном `val`). Решение: балансировка весов юзеров `1 / sqrt(u_reqs)` + выделенный **`Pure-i2i` ранжировщик на RTX 5070 GPU**, подмешиваемый с весом `0.25` (погрупповой z-score) на zero-history сегменте (подняло NDCG@10 на этом сегменте с `0.1189` до **`0.1335`**!).

---

## 3. Архитектура решения (v6)

### Stage 1 — 24-источниковая партиционированная кандидатогенерация (`src/candidates_v4.py`, `src/ease_markov.py`, `src/rp3_bm25.py`)
Все вычисления партиционированы по `(microcat_id, region_id)` (гарантия соблюдения ограничений по построению + ускорение >10×):
1. **User Revisit** (каузальный `<= anchor_view_offset_us`, исключая `first_text_message` по всей выданной истории).
2. **RP3beta (`i2i`, `u2i`, `30-min session`)** — 3-hop random walk на двудольном графе с штрафом популярности ($\alpha = 0.85, \beta = 0.35$) по **100% объявлений** (идеально покрывает длинный хвост).
3. **EASE (`i2i`, `u2i`)** — линейный автоэнкодер с закрытым аналитическим решением $B = I - P \cdot \text{diag}(1/\text{diag}(P))$, $P = (X^T X + \lambda I)^{-1}$ ($\lambda = 250$, топ-2500 айтемов в каждой из ~1 100 партиций).
4. **Okapi BM25 (`i2i`, `u2i`)** ($k_1 = 1.2, b = 0.75$) — IR-взвешивание матрицы взаимодействий.
5. **Directed Chronological Markov** — направленная матрица последовательных переходов `item_t → item_{t+1}, item_{t+2}` в окне 15 минут с затуханием $1 / (1 + \Delta t / 120\text{s})$.
6. **Multi-Window & Location Co-Visitation**: `i2i_cos`, `i2i_ses30`, `i2i_5m`, `i2i_v2m` (направленный `view → message/favorite`), `i2i_loc` (строго в той же `location_id`), `u2i_cos`, `u2i_5m`, `u2i_loc`, `umsg_i2i` (соседи от ранее написанных объявлений юзера).
7. **Почасовые каузальные nearline-источники (`< floor_hour`)**: `nl_i2i` (48ч), `nl_u2i` (48ч), `nl_loc`, `nl_reg` + оффлайн 7d популярность `pop_loc`, `pop_reg`.
- Объединение через масштабно-инвариантный **Reciprocal Rank Fusion (RRF)** до Top-200 кандидатов на запрос.

### Stage 2 — 175 строго каузальных фичей и 6-модельный кросс-семейный ансамбль (`src/features_v4.py`, `src/train_v6_super.py`, `src/refit_v6_only.py`)
- **Фичи (175)**: скоры, ранги, z-скоры и `score / max_in_request` по всем 24 источникам; глубокий `user-candidate` revisit (`uc_views`, `uc_favs`, `uc_is_fav`, `uc_n_days`, `uc_viewed_after_fav`, `uc_log_recency`, `uc_fav_fresh`); локационная аффинити (`same_location`, `u_loc_share`, кросс-фичи `same_location × RP3beta / EASE / i2i`); мультиоконная конверсионная воронка кандидата с байесовским сглаживанием (`c_msg_rate_3d/7d/28d`, `c_fav_rate_28d`, `c_msg_per_fav_28d`, `nl_msg_rate_6h`); свежесть и тренды (`c_age_days`, `c_recency_hours`, `nl_recency_min`, `c_last_msg_hours`, `c_view_trend`) и их внутризапросные ранги.
- **Ансамбль (дообучен на 4 самых свежих днях, 16.9 млн строк, `1.05 × best_iter`)**:
  - `XGBoost rank:ndcg` (RTX 5070 GPU, вес 0.40)
  - `XGBoost rank:pairwise` (RTX 5070 GPU, вес 0.05)
  - `XGBoost binary:logistic` (RTX 5070 GPU, вес 0.20)
  - `LightGBM LambdaRank` (вес 0.25)
  - `LightGBM ExtraTrees LambdaRank` (вес 0.10)
  - + выделенный `Pure-i2i XGBoost rank:ndcg` (GPU, вес `0.25` на запросах с `u_mr_uniq_items <= 1`, нормализованный погрупповым z-score).

---

## 4. Использование рекомендательной системы в продакшене (Avito-grade Design)

```mermaid
flowchart LR
    subgraph Offline["Offline Batch (каждые 4-6ч, Spark/Ray)"]
        H[(ClickHouse / Lake\nEvent Logs)] --> I2I["Построение индексов:\nEASE, RP3beta, BM25,\nMarkov, Session i2i\nпо (microcat, region)"]
        H --> STATS["Агрегация item-фичей\n1d/3d/7d/28d, CR, age"]
    end

    subgraph Nearline["Nearline Streaming (Kafka + Flink, < 5s)"]
        K[(Kafka Events\nview/fav/msg/close)] --> FL["Flink Job:\n- статус активности\n- 1h/6h счётчики & trending\n- 48h nearline i2i"]
    end

    subgraph Storage["Online Feature & Index Store"]
        R_I2I[(Redis / Aerospike\nTop-100 соседей per item)]
        R_ITEM[(Redis Feature Store\nItem stats, CR, status)]
        R_USER[(Redis User State\nRecent views/favs & messaged set)]
    end

    I2I --> R_I2I
    STATS --> R_ITEM
    FL --> R_ITEM
    FL --> R_USER

    subgraph Online["Online RecSys Service (SLA p99 < 50 ms)"]
        REQ["Запрос:\n(user_id, anchor_item_id)"] --> RET["Stage-1: Parallel Retrieval\nrevisit + EASE + RP3beta +\nBM25 + nl_i2i + trending (~10 ms)"]
        RET --> FILT["Filter + RRF -> Top-150\nactive & !messaged & !=anchor (~2 ms)"]
        FILT --> FEAT["Feature Assembly\nbatch MGET из Redis (~8 ms)"]
        FEAT --> RANK["Stage-2: GBDT Ranking\nTreelite / ONNX C++ (~4 ms)"]
        RANK --> RERANK["Stage-3: Re-ranking & Business\nMMR diversity, supply cap,\nfreshness & VAS auction (~3 ms)"]
        RERANK --> RESP["Top-10 Recommendations"]
    end

    R_I2I --> RET
    R_USER --> RET
    R_ITEM --> FEAT
```

### 4.1 Латентность, актуальность и Cold-Start
- **SLA `p99 < 50 ms` на CPU**: оффлайн-индексы EASE/RP3beta/BM25/Markov предрасчитываются в Top-100 списки соседей в Redis/Aerospike (в онлайне только O(1) `MGET`). Инференс Stage-2 через **Treelite / ONNX Runtime (C++)** на 150 кандидатах занимает ~3–5 мс (для жёсткого SLA можно дистиллировать ансамбль в 1 модель `XGBoost/LightGBM` — < 1.5 мс).
- **Мгновенная деактивация**: Kafka + Flink (< 5 сек) обновляют флаг активности объявления и добавляют `(user_id, item_id)` в Set написанных объявлений, исключая проданные и уже проконтактированные товары.
- **Cold-Start**:
  - *Холодный якорь* → `nl_i2i` (почасовой), `u2i` (`RP3beta`/`EASE`), `user_revisit`, `nl_loc`;
  - *Холодный юзер (32.9%)* → выделенный `Pure-i2i` ранжировщик + `RP3beta i2i` + `EASE i2i` + `nl_loc`;
  - *Новые объявления каталога (40.5% будущих таргетов)* → в проде добавляется контентный ANN-ретривер (HNSW/Faiss по мультимодальным эмбеддингам фото + заголовка + цены + гео) и nearline exploration-бустинг.

### 4.2 Почему рост офлайн `NDCG@10` ≠ рост в A/B (специфика C2C-классифайда Авито)
1. **Supply Constraint (ограничение предложения)**: в отличие от маркетплейсов с бесконечным стоком, на Авито большинство объявлений уникальны (1 товар = 1 продавец). Если модель максимизирует только `NDCG@10`, она перегрузит контактами топ-1% самых популярных объявлений: 50 покупателей напишут одному продавцу, товар купит первый, а 49 получат отказ.
2. **Позиционный bias и «зацикливание» на одном клике** (как описано в статье AvitoTech на Хабре): без слоя диверсификации один случайный просмотр забивает выдачу клонами, снижая полезность и вовлечённость.
3. **Stage-3 Re-ranking / Blender (решение в проде)**:
   - **MMR-диверсификация** по визуальным/ценовым кластерам и локациям + лимит **не более 2–3 объявлений одного продавца** в топ-10;
   - **Supply-aware damping**: понижение скора объявлений, уже получивших аномально много контактов за последний час (перераспределение лидов на недополучивших продавцов);
   - **Интеграция с монетизацией (VAS / платное продвижение)**: калиброванные вероятности `P(contact)` от нашей `binary`-модели напрямую используются в аукционе продвижения (`score = P(contact) + α · bid_VAS`).

### 4.3 Дизайн онлайн A/B-эксперимента и мониторинг
- **Рандомизация**:
  - Базовый онлайн-тест — сплит по `user_id` (50/50) с проверкой **SRM (Sample Ratio Mismatch)** и предварительным AA-тестом.
  - Из-за **network effects / каннибализации** на стороне предложения (покупатели из A и B конкурируют за одни и те же уникальные объявления) для финальной валидации крупных изменений — **кластерная рандомизация по `(region_id, microcat_id)`** или двухсторонний анализ метрик покупателей и продавцов.
- **Длительность и снижение дисперсии**: минимум **2 полных недельных цикла (14 дней)** для учёта недельной сезонности; применение **CUPED** (ковариата — число контактов пользователя за пред-экспериментальные 14 дней) для снижения дисперсии и ускорения детекции MDE.
- **Иерархия метрик**:
  - *Primary*: число покупателей с контактом (`contacted_buyers`), `first_text_message` на пользователя из блока i2i, конверсия в успешную сделку;
  - *Secondary (качество экосистемы)*: **Diversity** (число уникальных объявлений и продавцов, получивших контакт), доля контактов на свежие/холодные объявления (**Novelty**), распределение контактов по продавцам (индекс Джини);
  - *Guardrails*: `p99 latency < 50 ms`, доля неполных выдач (`< 10` айтемов), выручка от VAS-продвижения, жалобы/скрытия, мониторинг feature drift (PSI) и свежести оффлайн-индексов.

---

## 5. Структура репозитория и воспроизведение

```text
├── src/
│   ├── eda.py, eda_deep.py, eda_target.py  # EDA и декомпозиция таргета R_q
│   ├── metrics.py                          # Точный расчёт NDCG@10, Recall@K, HitRate@10
│   ├── dataset.py                          # Построение временных срезов val, train_d2..d5
│   ├── candidates_v4.py                    # 16 базовых + почасовых каузальных 48ч источников
│   ├── ease_markov.py                      # EASE (i2i/u2i) + Directed Chronological Markov
│   ├── rp3_bm25.py                         # RP3beta (user/session graph) + Okapi BM25
│   ├── features_v4.py                      # 175 строго каузальных фичей (без survivorship bias)
│   ├── build_v6_data.py                    # Сборка 5-дневного датасета v6
│   ├── train_v6_super.py                   # Валидация 6 моделей (RTX 5070 GPU + CPU) + подбор весов
│   ├── refit_v6_only.py                    # Финальный рефит 6 моделей на 4 свежих днях (16.9M строк)
│   └── predict_v6.py                       # Инференс + строгая проверка answer.csv / answer_extra.csv
├── answer.csv                              # Предикты для requests.parquet (31 038 запросов, 3.96 МБ)
├── answer_extra.csv                        # Предикты для requests_extra.parquet (539 098 запросов)
├── requirements.txt
└── README.md
```

```bash
pip install -r requirements.txt
python src/dataset.py
python src/build_v6_data.py
python src/train_v6_super.py
python src/refit_v6_only.py
python src/predict_v6.py --only-test   # answer.csv (requests.parquet)
python src/predict_v6.py               # answer_extra.csv + answer.csv (requests_extra.parquet)
```
