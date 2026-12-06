# LLM inference — учебный план на примере inferzero

Учебный план лежит в этом файле. Движок, на котором он построен, подключён сабмодулем в `inferzero/`.

```bash
git clone --recurse-submodules https://github.com/m4gshm/llm-understanding.git
```

Если репозиторий уже склонирован без сабмодуля:

```bash
git submodule update --init --recursive
```

Пути к файлам и команды в плане указаны относительно папки `inferzero/`.

## Сборка

```powershell
.\build.ps1
```

Скрипт сначала обновляет сабмодуль до свежего `main` (`git submodule update --remote`), затем собирает inferzero.

---

# План изучения инференса LLM на примере inferzero

Учебный план для начинающего. Главный принцип: **не читать `engine.h` сверху вниз**, а проследить один токен от входа до сэмплинга и на каждом шаге сверять GPU-код с понятным CPU-эталоном.

Ритм: 1–2 часа в день, около 4 недель. Каждый модуль по схеме **30 мин теории → 30 мин кода → 30 мин упражнения → чек-пойнт**.

---

## Оглавление

1. [База, которая нужна до старта](#база-которая-нужна-до-старта)
2. [Ресурсы по базе](#ресурсы-по-базе-где-взять-информацию)
3. [Карта файлов](#карта-файлов)
4. [Неделя 1. Вход и выход](#неделя-1-вход-и-выход-без-внутренностей-gpu)
5. [Неделя 2. Один forward pass](#неделя-2-один-forward-pass)
6. [Неделя 3. Выход и цикл](#неделя-3-выход-и-цикл)
7. [Неделя 4. Почему это быстро + проект](#неделя-4-почему-это-быстро--мини-проект)
8. [Чего не читать на старте](#чего-не-читать-на-старте)
9. [Полезные привычки](#полезные-привычки)

---

## База, которая нужна до старта

Не откладывайте старт на «выучу всё». Достаточно понимать:

- токен — это число, эмбеддинг — вектор;
- матричное умножение `y = W·x`;
- attention: Q, K, V, softmax, causal-маска;
- KV-кэш и почему генерация идёт токен за токеном;
- FFN / SwiGLU, residual, RMSNorm;
- logits → temperature / top-k / top-p → выбор токена;
- prefill (много токенов сразу) vs decode (один токен).

Если совсем с нуля: видео Karpathy «Let's build GPT» и одна обзорная статья про LLM inference. Дальше всё остальное добирается по этому репозиторию.

---

## Ресурсы по базе (где взять информацию)

Ссылки проверены 2026-12-06. YouTube может не открываться в рабочей сети — тогда ищите по названию видео.

**Минимальный набор на первую неделю (~3 часа):**

1. 🎬 Andrej Karpathy, «Let's build GPT: from scratch, in code, spelled out» — <https://www.youtube.com/watch?v=kCc8FmEb1nY>
2. 📖 Jay Alammar, «The Illustrated Transformer» — <https://jalammar.github.io/illustrated-transformer/>
3. 📚 Hugging Face LLM Course (как справочник) — <https://huggingface.co/learn/llm-course/chapter1/1>

### 1. Токены, эмбеддинги, `y = W·x`

- 🎬 Karpathy, «Let's build the GPT Tokenizer» — <https://www.youtube.com/watch?v=zduSFxRajkE>
- 📖 HF LLM Course, глава 1 (токенизация) — <https://huggingface.co/learn/llm-course/chapter1/1>
- 🔗 В репозитории: `src/tokenizer.h` (`encode:157`, `decode:220`), `Engine::embed` (`engine.h:1835`).

### 2. Attention: Q / K / V, softmax, causal-маска

- 📖 Jay Alammar, «The Illustrated Transformer» — <https://jalammar.github.io/illustrated-transformer/>
- 📄 «Attention Is All You Need», раздел 3.2 — <https://arxiv.org/abs/1706.03762>
- 📖 Lilian Weng, «The Transformer Family v2.0» — <https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/>
- 📄 GQA (почему `n_head_kv < n_head`) — <https://arxiv.org/abs/2305.13245>
- 📄 FlashAttention (почему attention считают блоками) — <https://arxiv.org/abs/2205.14135>
- 🔗 В репозитории: `ops_attn.cl` — `attn_fa:127` (промпт), `attn_decode:1001` (один токен).

### 3. KV-кэш

- 📝 NVIDIA, «Mastering LLM Techniques: Inference Optimization» — <https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/>
- 📄 PagedAttention / vLLM — <https://arxiv.org/abs/2309.06180>
- 📚 Документация vLLM — <https://docs.vllm.ai/en/latest/>
- 🔗 В репозитории: `Engine::snapshot` (`engine.h:1375`), `restore` (`engine.h:1455`), `tools/server_cache.h`.

### 4. FFN и SwiGLU

- 📄 «GLU Variants Improve Transformer» (SwiGLU, раздел 2) — <https://arxiv.org/abs/2002.05202>
- 🔗 В репозитории: `ops.cl` — `swiglu_quant:379`; CPU-эталон `ref_forward.cpp` — `silu:365`.

### 5. RMSNorm и residual

- 📄 «Root Mean Square Layer Normalization» — <https://arxiv.org/abs/1910.07467>
- 🔗 В репозитории: `ops.cl` — `rmsnorm_quant:108`; CPU-эталон `ref_forward.cpp` — `rmsnorm:358`.

### 6. Logits, temperature, top-k, top-p

- 📖 HF, «How to generate text» — <https://huggingface.co/blog/how-to-generate>
- 📄 Nucleus sampling (top-p) — <https://arxiv.org/abs/1904.09751>
- 🔗 В репозитории: `tools/sampler.h`; цикл `runz.cpp:344` (`top_k`) и `runz.cpp:356`.

### 7. Prefill vs decode и почему скорости разные

- 📄 «LLM Inference Unveiled: Survey and Roofline Model Insights» — <https://arxiv.org/abs/2402.16363>
- 📝 NVIDIA, «Mastering LLM Techniques: Inference Optimization» — <https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/>
- 🔗 В репозитории: `Engine::forward` (`engine.h:985`), `forward_layer_major` (`engine.h:1056`), таблица `pp` / `tg` в `README.md`.

### 8. Бонус: квантование (нужно уже в модуле 2)

- 📖 Maarten Grootendorst, «A Visual Guide to Quantization» — <https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization>
- 📖 llama.cpp, `tools/quantize` — <https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md>
- 📄 Спецификация GGUF — <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>
- 🔗 В репозитории: `src/quants.h` (`decode_sb:90`, `dequant_row:590`), `src/gguf.h`.

**Как искать самому:** к теме добавляйте `llama.cpp`, `ggml` или `huggingface` — так находятся практические объяснения, а не только статьи. Проверяйте дату: в LLM inference многое устаревает за год.

---

## Карта файлов

| Тема | Файл в репозитории |
|---|---|
| Токенизация | `src/tokenizer.h` |
| GGUF-формат | `src/gguf.h` |
| Кванты / декодирование весов | `src/quants.h` |
| Forward на CPU (эталон, читать первым!) | `tools/ref_forward.cpp` |
| Движок, forward, слои | `zero/engine.h` (`forward:985`, `run_layer:1915`) |
| Матричные умножения | `zero/gemm/`, `zero/kernels/gemm.cl`, `decode.cl` |
| Attention | `zero/kernels/ops_attn.cl`, `ops.cl` |
| MoE | `zero/kernels/moe.cl`, `zero/engine_moe.h` |
| Сэмплинг | `tools/sampler.h` |
| Цикл генерации / CLI | `zero/runz.cpp` |
| HTTP-сервер | `tools/server.cpp` |
| Документация | `docs/architecture.md`, `docs/lessons-intel-arc-igpu.md` |

---

## Неделя 1. Вход и выход (без внутренностей GPU)

### Модуль 0. Запустить и увидеть цифры

- **Теория:** что такое модель, промпт, генерация.
- **Код:** `README.md`, `docs/architecture.md` (первый раздел), `zero/runz.cpp` (`--help`).
- **Практика:**

  ```powershell
  .\setup.cmd
  bin\runz.exe --help
  bin\runz.exe <модель.gguf> --prompt "Hello" --n 16
  ```

- **Чек-пойнт:** понимаете, что такое `pp` (prefill) и `tg` (generation) в таблицах README.

### Модуль 1. Текст → токены → текст

- **Теория:** BPE, словарь, special-токены.
- **Код:** `src/tokenizer.h` — `init:121`, `encode:157`, `decode:220`, `bpe_word:586`.
- **Практика:** найти в `runz.cpp`, где промпт превращается в `std::vector<int>` и где ответ превращается обратно в текст.
- **Чек-пойнт:** можете объяснить, почему «токен» ≠ «слово» и где хранится таблица слияний.

### Модуль 2. Веса: GGUF и квантование

- **Теория:** зачем квантовать; блок и scale.
- **Код:** `src/gguf.h` (чтение файла и тензоров), `src/quants.h` — `decode_sb:90`, `dequant_value:318`, `dequant_row:590`.
- **Практика:** `tools/gguf_dump.cpp` — вывести тензоры модели. Найти Q4_0 и Q8_0, посмотреть размеры.
- **Чек-пойнт:** объясняете, почему Q4_0 занимает ~4.5 бита на вес, а не 4.

---

## Неделя 2. Один forward pass

### Модуль 3. Анатомия слоя

- **Теория:** порядок операций в трансформере.
- **Код (сначала CPU-эталон):** `tools/ref_forward.cpp` — `matmul:295`, `rmsnorm:358`, `silu:365`, `head:1581`. Затем GPU: `Engine::run_layer` (`engine.h:1915`), `embed` (`engine.h:1835`), `head_rows` (`engine.h:2215`).
- **Практика:** выписать на бумаге последовательность вызовов внутри `run_layer` для одного слоя.
- **Чек-пойнт:** можете назвать, где в коде residual, где норма, где QKV, где FFN.

### Модуль 4. Матричное умножение — сердце inference

- **Теория:** GEMM vs GEMV; почему генерация упирается в память, а prefill — в вычисления.
- **Код:** `Engine::matmul1` (`engine.h:1740`) → планировщик `zero/gemm/layer.h` → стратегии `zero/gemm/strategies/gemv.h` (один токен) и `strategies/tile.h` (промпт) → ядра `zero/kernels/gemm.cl:175` и `decode.cl:1243` (`gemv`).
- **Практика:** `bench/gemv_bench` — сравнить ядро с CPU.
- **Чек-пойнт:** объясняете, почему для 1 токена и для 1000 токенов выбираются разные ядра.

### Модуль 5. Attention и KV-кэш

- **Теория:** scores → softmax → weighted sum; causal mask; GQA; зачем KV-кэш.
- **Код:** `zero/kernels/ops_attn.cl` — `attn_fa:127` (промпт), `attn_decode:1001` (один токен), `attn_combine:1223`. Плюс `Engine::snapshot/restore` (`engine.h:1375`, `1455`).
- **Практика:** `bench/attn_dec_bench`.
- **Чек-пойнт:** объясняете, почему при генерации attention читает весь кэш, а не пересчитывает его.

---

## Неделя 3. Выход и цикл

### Модуль 6. FFN, SwiGLU и MoE

- **Теория:** FFN как «память» модели; SwiGLU; mixture-of-experts и роутер.
- **Код:** `ops.cl` — `swiglu_quant:379`; `zero/kernels/moe.cl` — `moe_route:77`, `moe_gateup:232`, `moe_down:335`, `moe_combine:374`; `zero/engine_moe.h`.
- **Практика:** найти, где выбираются top-k экспертов и как считается их вес.
- **Чек-пойнт:** объясняете, почему MoE быстрее dense при том же числе параметров.

### Модуль 7. От logits к тексту

- **Теория:** logits, softmax, temperature, top-k, top-p, greedy.
- **Код:** `tools/sampler.h`; цикл генерации `runz.cpp:344` (`top_k`) и `runz.cpp:356–360`.
- **Практика:** запустить с `--dump-logits` и найти в выводе распределение для последнего токена.
- **Чек-пойнт:** понимаете разницу между `argmax` и сэмплингом и почему `--dump-logits` детерминирован.

### Модуль 8. Prefill vs decode

- **Теория:** почему prefill в 10–100 раз быстрее на токен.
- **Код:** `Engine::forward` (`engine.h:985`), `forward_layer_major` (`engine.h:1056`), комментарий про чанки и layer-major.
- **Практика:** `runz --bench-pp` и обычная генерация; сравнить tok/s.
- **Чек-пойнт:** объясняете таблицу из README: «pp 8K 851 tok/s, tg 21.6 tok/s» — почему такая разница.

---

## Неделя 4. Почему это быстро + мини-проект

### Модуль 9. int8, DP4a и планировщик

- **Теория:** int8-активации со scale, DP4a (4 умножения за инструкцию), почему это быстрее float.
- **Код:** `docs/architecture.md` (начало), `zero/gemm/gemm_op.h`, `zero/gemm/kind.h`, `zero/kernels/gemm.cl`, `zero/engine_h8.h` (обзорно).
- **Практика:** прочитать `docs/before-after.md` — как измеряют каждое изменение.
- **Чек-пойнт:** объясняете, зачем активации квантуют в int8 и где хранятся масштабы.

### Модуль 10. Обзорно: кэши, спекуляция, multi-GPU

Только чтобы знать, что существует:

- prompt cache: `engine_sessions.h`, `tools/server_cache.h`;
- стриминг экспертов: `zero/xcache.h`, `zero/expert_store.h`;
- speculative decoding: `engine_drafters.h`;
- multi-GPU: `zero/mgpu/`.

### Итоговый проект (выбрать один)

1. **Измерение:** изменить один параметр (например, `ARC_ATTN_PLAN`) и сравнить KL и tok/s по методике `docs/before-after.md`.
2. **Чтение:** пройти `tools/ref_forward.cpp` и построчно сопоставить свой CPU-forward с `run_layer`.
3. **Мини-модель:** `tools/make_tiny_deepseek41.cpp` / `make_tiny_inkling2.cpp` — маленькая модель для быстрых экспериментов.
4. **Найденный баг/улучшение:** `tests/run_tests.ps1`, `QUEUE.md`.

---

## Чего не читать на старте

Не открывайте сейчас:

- `engine_ds41.h`, `engine_inkling.h`;
- `zero/mgpu/`, `zero/npu/`, `zero/xe2/`;
- серверные инструменты (`web_tools.h`, `server_*.h`);
- speech / vision (`whisper*`, `asr*`, `vision_*`, `audio_*`).

Это надстройки; они отвлекают от базы.

---

## Полезные привычки

- **Сначала `ref_forward.cpp`, потом ядро.** CPU-код читается как математика, GPU-код — как оптимизация той же математики.
- **Ищите по имени функции, а не читайте файл целиком** (`Select-String` / `grep`).
- **После каждого модуля — один замер или один вывод `--dump-logits`.** Иначе знания не закрепляются.
- **Сверяйтесь с `docs/architecture.md`** — он объясняет «почему», когда код показывает «как».

---

## Прогресс

- [ ] Модуль 0. Запуск и цифры
- [ ] Модуль 1. Токены
- [ ] Модуль 2. GGUF и кванты
- [ ] Модуль 3. Анатомия слоя
- [ ] Модуль 4. Матричные умножения
- [ ] Модуль 5. Attention и KV-кэш
- [ ] Модуль 6. FFN и MoE
- [ ] Модуль 7. Сэмплинг и цикл
- [ ] Модуль 8. Prefill vs decode
- [ ] Модуль 9. int8 и планировщик
- [ ] Модуль 10. Обзор продвинутого
- [ ] Итоговый проект
