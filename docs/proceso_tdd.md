# Proceso TDD — Proyecto M2: Nubbix Assist (RAG con búsqueda híbrida)

> **Documento de proceso.** Es la especificación que guió el desarrollo con Claude Code (TDD por fases): estaba
> en la raíz del repo como `CLAUDE.md` y se movió acá al cerrar el proyecto, para que no siga actuando como
> instrucción. Se conserva tal como se usó; las líneas **Estado final** marcan lo que cambió. Las decisiones
> finales y los resultados están en el [README](../README.md).

## Contexto
Proyecto integrador del Módulo 2 del curso de AI Engineering. Marcos define arquitectura, contratos y tests;
vos (Claude Code) escribís el código que los pasa. Metodología **TDD**: los tests en `tests/` ya están escritos
y son la especificación. Cada archivo de test tiene en su docstring el **contrato** (módulos, funciones, firmas)
que tenés que implementar.

Consigna resumida: chatbot que responde preguntas sobre `data/corpus/` (3 markdown: HR, IT, Finance) citando
chunks. Ingesta por comando (separada de la consulta), dos estrategias de chunking (`fixed`, `structure`),
Chroma local persistente (una colección por estrategia), búsqueda híbrida BM25 + vectorial con RRF,
respuesta JSON `{user_question, system_answer, chunks_related}`, golden dataset ≥25 preguntas, runner de evals
que mide retrieval (precision/recall/hit/MRR) y generación (groundedness con LLM-as-judge) por separado,
y rechazo honesto (bonus).

## Reglas
1. **No modifiques los tests** para que pasen. Si creés que un test está mal (contradice la consigna, es
   frágil o imposible), FRENÁ, explicá por qué y proponé el cambio exacto. Marcos decide.
2. Avanzá **por fases, en orden**. Al terminar cada fase: corré sus tests + todos los anteriores, mostrá el
   resultado, hacé un commit (`feat: ...` / `test: ...` / `fix: ...`) y esperá el OK antes de seguir.
3. Python 3.13, código simple y legible (Marcos viene de TypeScript): type hints, docstrings cortos, sin
   frameworks propios. Separá responsabilidades como indica el contrato.
4. Claves sólo por variables de entorno (`.env`, cargado con python-dotenv). Nunca en código ni en commits.
5. Los providers `fake` (embeddings y LLM) son parte del código productivo: permiten correr todo offline
   y en los tests. Tienen que ser deterministas.
6. Podés reutilizar el cliente LLM / backoff del Proyecto M1 (`../Proyecto-M1`) si encaja con el contrato
   `.generate(system, user) -> str`.

## Fases y comandos
| Fase | Tests | Entregable |
|---|---|---|
| 0 | — | `requirements.txt`, `.env.example`, `.gitignore`, `src/config.py`, `__init__.py` en `ingest/ src/ evals/` |
| 1 | `pytest tests/test_01_corpus.py` | `ingest/corpus.py` |
| 2 | `pytest tests/test_02_chunking.py` | `ingest/chunking.py` |
| 3 | `pytest tests/test_03_ingest.py` | `src/embeddings.py`, `src/vector_store.py`, `ingest/ingest.py` (CLI) |
| 4 | `pytest tests/test_04_retrieval.py` | `src/lexical.py`, `src/hybrid.py` |
| 5 | `pytest tests/test_05_generation.py` | `prompts/generation.yaml`, `prompts/judge_groundedness.yaml`, `src/generation.py` |
| 6 | `pytest tests/test_06_service.py` | `src/llm.py`, `src/service.py`, `src/main.py` (CLI) |
| 7 | `pytest tests/test_07_metrics.py` | `evals/metrics.py` |
| 8 | `pytest tests/test_08_dataset.py` | `evals/dataset.jsonl` + `evals/label_chunks.py` — **PAUSA: Marcos revisa cada pregunta** |
| 9 | `pytest tests/test_09_runner.py` | `evals/runner.py` |
| 10 | `pytest -m "not final"` | Corrida real con API, comparación de chunking, README |
| 11 | `pytest` (todo) + `RUN_INTEGRATION=1 pytest -m integration` | Entrega: borrar `data/chroma`, clonar limpio, ingestar, consultar, evaluar |

Suite completa offline: `pytest -m "not final"`. Los `integration` se saltean solos sin `RUN_INTEGRATION=1`.

## Decisiones por defecto (confirmar con Marcos en la fase indicada)
- **Fase 3 – Embeddings:** `openai` → `text-embedding-3-small` (1536 dims), espacio `cosine`,
  `embedding_function=None`. Alternativa `local`: `paraphrase-multilingual-MiniLM-L12-v2` (384, trunca a 128 tokens).
  Guardar modelo y dimensión en la metadata de la colección y validar al consultar que coincidan (si no, error claro).
- **Fase 2 – Parámetros:** `fixed` size=120 tokens, overlap=30 (25%) → ~27 chunks (cumple ≥20).
  `structure` max_tokens=350 → 18 chunks (1 por sección `##`). Tokenizer: tiktoken `cl100k_base`.
- **Fase 4 – Híbrida:** BM25Okapi (`rank_bm25`, k1=1.5, b=0.75), `candidates=20` por buscador, RRF k=60.
- **Fase 5/6 – LLM:** generación y juez con `gpt-4.1-mini` (o Haiku como en M1), `temperature=0`.
  El juez recibe SÓLO contexto + respuesta y devuelve `{"afirmaciones":[{"texto","respaldada"}]}`.
  Frase de rechazo fija: `No encontré esa información en la documentación oficial de Nubbix.`
- **Config por env:** `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `LLM_PROVIDER`, `LLM_MODEL`, `JUDGE_MODEL`,
  `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `CHROMA_DIR=data/chroma`, `STRATEGY` (la ganadora), `TOP_K=4`.

> **Estado final:** `fixed` 120/30 dio **24 chunks** (no ~27). Generación con `gpt-4.1-mini` y `temperature=0`;
> el juez es **`claude-haiku-5-5`** (otra familia que el generador), configurable con `JUDGE_PROVIDER`/`JUDGE_MODEL`,
> y sin `temperature` (los modelos 5.5 de Anthropic no la aceptan: se usa `effort`).

## Fase 8 — Golden dataset (importante)
- Proponé ≥27 preguntas (margen sobre 25) en `evals/dataset.jsonl` cubriendo: directa (≥3), sinonimo (≥4),
  termino_exacto (≥3: ExpenseHub, #people-avisos, CISO, USD 2000…), cruza_documentos (≥3: capacitación HR↔Finance,
  robo de notebook en viaje IT↔Finance, bono y home office HR↔Finance…), distractor (≥3: licencias parecidas,
  umbrales de compras, plazos 48h/24h/4h…), parcial (≥2: la documentación responde sólo una parte;
  evidencia de lo que sí está y hard_negative con lo que falta o confunde), fuera_de_alcance (≥3, con
  vocabulario que SÍ aparece en el corpus).
- `evidencia` = texto COPIADO textual del corpus (una oración/ítem por pieza), con alternativas si hace falta.
- `chunks_esperados` NO se escribe a mano: `python -m evals.label_chunks` lo completa desde la evidencia para
  cada estrategia (reescribe el jsonl). Volver a correrlo si cambian los parámetros de chunking.
- Después de generarlo, **mostrale a Marcos una tabla id / tipo / pregunta / evidencia** y esperá su revisión.
  La consigna exige que él valide cada etiqueta.

> **Estado final:** el tipo **`parcial`** no estaba en la versión inicial del contrato: se agregó durante la revisión
> del dataset (cambio autorizado del test). El golden quedó en 43 preguntas.

## Fase 10 — Comparación y README
1. `python -m ingest.ingest --strategy all --reset`
2. `python -m evals.runner --strategies fixed structure --top-k 4` (mismo dataset y top_k para ambas).
   Correr también `--mode vector` y `--mode lexical` sobre la estrategia ganadora para mostrar que la híbrida aporta.
3. Elegir estrategia por **recall** (métrica principal), luego MRR; precision como costo. Desagregar por tipo.
4. README con: setup, uso (comando + JSON real de ejemplo), corpus, chunking (parámetros + tabla comparativa +
   decisión con trade-offs), decisiones técnicas (modelo, dims, métrica, Chroma, RRF y parámetros), evals de
   retrieval y generación, rechazo honesto (ejemplo), limitaciones, uso de IA.
   Los números del README tienen que salir de `evals/results/latest.json` (lo verifica `test_readme_coincide_con_el_runner`).
5. La sección **Uso de IA** la escribe Marcos con sus palabras: dejá un placeholder con estas preguntas guía:
   qué le pediste a la IA, qué decidiste vos, qué corregiste, qué tests escribiste primero, qué aprendiste.

## Extra credit (sólo después de la Fase 11 y con OK de Marcos)
Re-ranking con cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) o multi-query: medir delta de
métricas y latencia p50/p95 contra el pipeline base, con criterios escritos antes de correr.

> **Estado final:** no se hizo.
