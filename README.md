# Nubbix Assist — RAG con búsqueda híbrida

Asistente de conocimiento interno para empleados de Nubbix: responde preguntas sobre las políticas de RRHH, IT y
Finanzas **citando los fragmentos de la documentación** de los que sale cada dato, y **se abstiene** cuando la
documentación no tiene la respuesta.

```
$ python -m src.main "¿Con cuánta anticipación tengo que pedir las vacaciones?"
→ "Tenés que ingresar la solicitud de vacaciones en el portal de People con al menos 15 días de anticipación [hr_policies.md_0]."
```

Proyecto integrador del Módulo 2 (AI Engineering). Pipeline: **ingesta** por comando (dos estrategias de chunking,
Chroma persistente) → **consulta** híbrida BM25 + vectorial fusionada con RRF → **generación** con citas y rechazo
honesto → **evaluación** de retrieval y generación por separado sobre un golden dataset de 43 preguntas.

**Resultado:** chunking por estructura + búsqueda híbrida: recall@4 = 1.00, MRR = 0.95, faithfulness = 0.97,
citas válidas 100%, rechazo correcto 5/5, 1 rechazo indebido en 38, **score del evaluador 9.6/10**
(sección [Evals](#9-evals)).

## Índice
1. [Setup](#1-setup) · 2. [Uso](#2-uso) · 3. [Corpus](#3-corpus) · 4. [Arquitectura](#4-arquitectura) ·
5. [Chunking](#5-chunking) · 6. [Búsqueda híbrida](#6-búsqueda-híbrida) · 7. [Decisiones técnicas](#7-decisiones-técnicas) ·
8. [Rechazo honesto](#8-rechazo-honesto) · 9. [Evals](#9-evals) · 10. [Diagnóstico de fallas](#10-diagnóstico-de-fallas) ·
11. [Limitaciones](#11-limitaciones) · 12. [Prompts versionados](#12-prompts-versionados) · 13. [Tests](#13-tests) ·
14. [Estructura](#14-estructura) · 15. [Uso de IA](#15-uso-de-ia)

---

## 1. Setup

Requisitos: Python 3.13, una API key de OpenAI (embeddings y generación) y una de Anthropic (juez de los evals).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS: cp .env.example .env
# completar OPENAI_API_KEY y ANTHROPIC_API_KEY en .env
```

Configuración (`.env`, ver `.env.example`; nunca se versiona):

| variable | default | para qué |
|---|---|---|
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `openai` / `text-embedding-3-small` | embeddings (`openai`, `local`, `fake`) |
| `LLM_PROVIDER` / `LLM_MODEL` | `openai` / `gpt-4.1-mini` | generación (`openai`, `anthropic`, `fake`) |
| `JUDGE_PROVIDER` / `JUDGE_MODEL` | `anthropic` / `claude-haiku-5-5` | juez de groundedness (otra familia que el generador) |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | — | sólo las del proveedor que se use |
| `CHROMA_DIR` | `data/chroma` | índice persistente |
| `STRATEGY` | `structure` | estrategia por defecto al consultar (la elegida en la sección 5) |
| `TOP_K` | `4` | chunks que recibe el LLM |

Los providers `fake` (embedder por hash y LLM que cita el primer chunk) son deterministas y no usan red: permiten
correr todo el pipeline y la suite de tests offline. `EMBEDDING_PROVIDER=local` (sentence-transformers,
`paraphrase-multilingual-MiniLM-L12-v2`) es opcional y **no se instala por defecto** (trae torch, ~1 GB):
`pip install sentence-transformers`; si falta, el error dice el comando.

## 2. Uso

```bash
# 1) Ingesta (separada de la consulta): una colección de Chroma por estrategia
python -m ingest.ingest --strategy all --reset          # fixed | structure | all

# 2) Consulta: stdout = sólo el JSON; logs y errores a stderr
python -m src.main "¿Con cuánta anticipación tengo que pedir las vacaciones?"
python -m src.main "..." --strategy fixed --top-k 4 --mode hybrid     # mode: hybrid | vector | lexical
python -m src.main "..." --verbose        # además imprime `meta` (detalle de la consulta) en stderr

# 3) Evaluación
python -m evals.evaluador "¿Con cuánta anticipación tengo que pedir las vacaciones?"   # {"score", "reason"}
python -m evals.runner --strategies fixed structure --top-k 4
python -m evals.runner --strategies structure --mode vector --skip-generation --output evals/results/ablation_vector.json
```

Salida real (`docs/ejemplos/vacaciones.json`, con API): **exactamente las tres claves de la consigna**.

```json
{
  "user_question": "¿Con cuánta anticipación tengo que pedir las vacaciones?",
  "system_answer": "Tenés que ingresar la solicitud de vacaciones en el portal de People con al menos 15 días de anticipación [hr_policies.md_0].",
  "chunks_related": [
    {
      "chunk_id": "hr_policies.md_0",
      "source": "hr_policies.md",
      "section": "Licencias y Vacaciones",
      "content": "Políticas de Recursos Humanos - Nubbix > Licencias y Vacaciones\n\nTodos los empleados con más de 6 meses en Nubbix tienen derecho a 14 días corridos de vacaciones anuales. Las solicitudes deben ingresarse en el portal de People con al menos 15 días de anticipación.\nExisten licencias especiales remuneradas:\n- Nacimiento o adopción: 15 días corridos para el progenitor no gestante.\n- Matrimonio: 10 días corridos.\n- Fallecimiento de familiar directo (padres, hijos, cónyuge): 3 días hábiles.\n- Días por estudio: Hasta 10 días al año para exámenes universitarios (máximo 2 días por examen).",
      "score": 0.03278688524590164
    }
  ]
}
```

- `user_question`, `system_answer`, `chunks_related[{chunk_id, source, section, content, score}]`: contrato de la
  consigna, sin claves extra. `chunks_related` trae **sólo los chunks citados** en la respuesta (en orden de cita);
  vacío en un rechazo.
- **`score` es el puntaje RRF, no una similitud.** Con k=60 y 20 candidatos por buscador va de 1/80 = 0.0125
  (20° en un solo buscador) a 2/61 ≈ 0.0328 (1° en vectorial y en BM25). Sólo ordena; no es una probabilidad.
- **El detalle de cada consulta no va en la respuesta**: se agrega a `logs/consultas.jsonl` (gitignored, una línea
  por consulta) y, con `--verbose`, se imprime también en stderr como `{"meta": {...}}`. Trae los chunks
  recuperados con su posición en cada buscador, su similitud coseno y si se citaron, las citas inventadas
  descartadas, la versión del prompt, uso/costo de cada llamada al LLM y latencias:

```json
{"meta": {"prompt_version": "v2", "refusal": false, "invalid_citations": [], "uncited": false,
  "retrieved": [
    {"chunk_id": "hr_policies.md_0", "score": 0.0328, "vector_rank": 1, "lexical_rank": 1, "similarity": 0.54, "cited": true},
    {"chunk_id": "hr_policies.md_4", "score": 0.0320, "vector_rank": 3, "lexical_rank": 2, "similarity": 0.42, "cited": false},
    "..."],
  "strategy": "structure", "mode": "hybrid", "top_k": 4, "embedding_model": "text-embedding-3-small",
  "llm_calls": [{"provider": "openai", "model": "gpt-4.1-mini", "prompt_tokens": 1016, "completion_tokens": 30,
                 "latency_s": 2.0, "attempts": 1, "cost_usd": 0.00045}],
  "cost_usd": 0.00045, "latency_total_s": 3.67}}
```
(Redondeado; el registro tiene los valores completos.) Si el registro no se puede escribir, la consulta igual
responde y queda un warning en stderr.

Códigos de salida de `src.main`: 0 ok · 1 configuración (API key, provider) · 2 pregunta vacía o argumentos
inválidos · 3 índice inexistente o de otro modelo de embeddings (el mensaje dice el comando de ingesta) ·
**4 proveedor no disponible tras los reintentos** (LLM o embeddings; stderr dice cuál, p. ej. `no se pudo contactar
al proveedor openai (embeddings) después de 4 intentos; último error: Connection error.`), sin JSON a medias en
stdout. `evals.evaluador`: los mismos, más 5 si el juez no devuelve un veredicto válido. `ingest.ingest`: 0 ok ·
1 error de configuración, de índice o de red.

## 3. Corpus

Tres documentos provistos por la consigna, en `data/corpus/`, **sin modificar** (un test verifica su sha256 y
`.gitattributes` evita conversiones de fin de línea):

| documento | secciones `##` | temas |
|---|---|---|
| `hr_policies.md` | 6 | licencias y vacaciones, home office, enfermedad, cumpleaños, feriados, beneficios |
| `it_manual.md` | 6 | accesos, equipos, contraseñas y MFA, datos y backups, soporte, offboarding |
| `finance_processes.md` | 6 | reintegros, compras, haberes, capacitación, bonos, facturación |

Lo que importa para el diseño: es un corpus **chico** (~2.7 KB por documento), con **listas** de ítems parecidos
(licencias, umbrales de compras), muchos **números que se repiten con otro significado** (90 días de contraseña y
de backups; 48 horas de denuncia policial y de certificado médico; 14 días de vacaciones y de trabajo remoto) y
**términos exactos** que la búsqueda semántica trata mal (#people-avisos, ExpenseHub, CISO, USD 2000).

## 4. Arquitectura

```
data/corpus/*.md
   │  ingest/corpus.py      carga + título (H1) + sha256
   │  ingest/chunking.py    fixed | structure
   │  src/embeddings.py     text-embedding-3-small (lotes, reintentos)
   ▼  ingest/ingest.py      upsert idempotente en Chroma (data/chroma, colección nubbix_{estrategia})
──────────────────────────────── consulta ────────────────────────────────
pregunta ─► src/hybrid.py  ─┬─ vectorial: Chroma (coseno) ─┐
                            └─ léxica: BM25 (src/lexical.py)┴─► RRF (k=60) ─► top-4
         ─► src/generation.py  prompt (prompts/generation.yaml) + LLM (src/llm.py) ─► citas validadas
         ─► src/service.py / src/main.py  ─► JSON
──────────────────────────────── evaluación ──────────────────────────────
evals/dataset.jsonl ─► evals/runner.py ─► retrieval (evals/metrics.py) + generación + juez ─► evals/results/*.json
```

La consulta **nunca reindexa**: abre la colección existente, verifica que el embedder sea el mismo con que se
indexó y sólo embebe la pregunta.

## 5. Chunking

### Parámetros

| estrategia | cómo corta | parámetros | chunks | tokens mín/prom/máx |
|---|---|---|---|---|
| `fixed` | ventanas de tokens con solapamiento, slice crudo del texto (no sabe de markdown) | 120 tokens, overlap 30 (25%), tiktoken `cl100k_base` | **24** | 73 / 116 / 120 |
| `structure` | un chunk por sección `##`, con la ruta `Título > Sección` como primera línea; si supera el tope se parte por párrafos y luego por líneas enteras | máx. 350 tokens | **18** | 85 / 130 / 168 |

Los `chunk_id` son `{documento}_{n}` (deterministas: el golden dataset puede referirlos). Cada chunk guarda en la
metadata documento, sección, estrategia, hash del documento y cantidad de tokens.

### Diagnóstico de los cortes (antes de medir)

- **La lista de licencias especiales** (`hr_policies.md`): `fixed` corta `hr_policies.md_0` en
  "- Fallecimiento de familiar directo" (ítem a la mitad, sin "Días por estudio") y `hr_policies.md_1` arranca
  en " días corridos para el progenitor no gestante." (sin "Nacimiento o adopción: 15"). **Ningún chunk `fixed`
  tiene las 4 licencias juntas**; en `structure` están las 4 en `hr_policies.md_0`.
- **3 de las 80 líneas del corpus no quedan enteras en ningún chunk `fixed`** (oraciones largas que el overlap
  de 30 tokens no alcanza a cubrir): el crédito de capacitación USD 500 (cortado en "Expense|Hub"), los feriados
  puente y el equipo de reemplazo en viaje.
- **Metadata de sección en `fixed`:** un chunk puede empezar en una sección y terminar en otra
  (`hr_policies.md_1` = final de Licencias + inicio de Home Office) y `section` sólo registra donde **empieza**.
  `fixed` también corta encabezados ("## Lic") y arrastra el H1 crudo.
- **`structure` nunca activa la partición por bloques en este corpus:** la sección más grande tiene 168 tokens
  contra un tope de 350. La partición sólo se ejercita en los tests (`max_tokens=40`).

### Comparación (`evals/results/latest.json`: híbrida, top_k=4, 38 preguntas con evidencia)

| estrategia | precision@4 | **recall@4** | hit rate | **MRR** | faithfulness | tokens LLM por consulta |
|---|---|---|---|---|---|---|
| fixed | 0.36 | **0.96** | 1.00 | 0.81 | 0.93 | 957 |
| structure | 0.30 | **1.00** | 1.00 | **0.95** | 0.97 | 1007 |

Recall / MRR por tipo de pregunta:

| tipo (n) | fixed | structure |
|---|---|---|
| directa (7) | 1.00 / 0.93 | 1.00 / 1.00 |
| sinonimo (8) | 1.00 / 0.79 | 1.00 / 0.88 |
| termino_exacto (4) | 1.00 / 1.00 | 1.00 / 1.00 |
| **cruza_documentos (5)** | **0.69** / 0.70 | **1.00** / 1.00 |
| distractor (12) | 1.00 / 0.72 | 1.00 / 0.92 |
| parcial (2) | 1.00 / 1.00 | 1.00 / 1.00 |

### Decisión: `structure`

Aplicando los criterios escritos y commiteados **antes** de correr ([`docs/criterios_fase10.md`](docs/criterios_fase10.md)):

1. **Recall@4 (principal):** 1.00 vs 0.96 → diferencia 0.04, mayor que el umbral de empate de 0.03 (≈ 1 pregunta).
   Gana `structure` sin necesidad de desempate.
2. **Restricción de faithfulness:** la ganadora no puede tener más de 0.05 menos que la otra → 0.97 vs 0.93: cumple.
3. **MRR** (desempate, no hizo falta): también `structure`, 0.95 vs 0.81. `fixed` deja la evidencia 2ª–4ª en 13
   preguntas, `structure` en 4; sobre todo distractores: el chunk vecino que habla de otro plazo/monto le gana el primer puesto.
4. **Por tipo:** `fixed` sólo pierde recall en **cruza_documentos** (G-03 0.60, G-32 0.50, G-39 0.33): sus
   chunks chicos de un mismo documento compiten entre sí y la pieza del segundo documento queda fuera del top-4.
   En el resto de los tipos empatan en recall y `structure` ordena mejor.
5. **Precision** se reporta como costo, no decide: el techo es ≈ 0.25 con 1 chunk útil y k=4. `fixed` tiene más
   (0.36) porque, por el overlap, una misma pieza de evidencia está en dos chunks vecinos y los dos cuentan como
   útiles. `structure` usa ~5% más tokens por consulta (chunks más largos), irrelevante sin empate.

### ¿Por qué `structure` tiene 18 chunks y no 20?

La consigna pide al menos 20 chunks: `fixed` tiene 24 y cumple. `structure` tiene 18 porque el corpus tiene
**18 secciones `##`** y ninguna supera el tope de 350 tokens. Para que `structure` llegue a 20 habría que bajar
el tope **por debajo del tamaño de las secciones** y forzar cortes dentro de ellas. Se midió (retrieval, híbrida,
top_k=4, mismo golden; `python -m ingest.ingest --strategy structure --max-tokens N` en un `CHROMA_DIR` aparte):

| `structure` | chunks | precision@4 | recall@4 | MRR | lista de licencias en un chunk | qué cambia |
|---|---|---|---|---|---|---|
| **tope 350 (entregada)** | **18** | 0.30 | **1.00** | **0.95** | ✅ | — |
| tope 155 (mínimo para llegar a 20) | 20 | 0.30 | 1.00 | 0.94 | ❌ | G-20 baja de 2° a 3° |
| tope 120 | 30 | 0.30 | 0.97 | 0.86 | ❌ | G-21 pierde la evidencia; 8 preguntas bajan en el ranking |

(`evals/results/chunking_structure_155.json` y `chunking_structure_120.json`.)

- El **primer** corte que hace falta para pasar de 18 a 20 ya **parte la lista de licencias especiales**
  (`hr_policies.md_0`, 155 tokens): el mismo defecto que llevó a descartar `fixed`.
- No mejora ninguna métrica: con 20 chunks el MRR baja 0.01 y con 30 baja el recall y el MRR (los pedazos de una
  sección compiten entre sí y la pieza correcta queda fuera del top-4, igual que le pasa a `fixed` en `cruza_documentos`).
- **Se mantienen 18 chunks**: en este corpus la unidad natural es la sección, y partirla sólo para llegar a un
  número empeora el sistema. Con un corpus más grande `structure` superaría los 20 sin cambiar nada.

## 6. Búsqueda híbrida

Dos buscadores sobre la misma colección, fusionados con **Reciprocal Rank Fusion**:
`score(d) = Σ 1 / (60 + rank(d))`. RRF usa sólo posiciones: la similitud coseno (0–1) y el puntaje BM25 (sin
tope) no son comparables, y sumarlos exigiría normalizar y elegir pesos. Un chunk bien rankeado en ambos le gana a
uno que es 1° en uno solo.

Modos sobre la estrategia ganadora (`structure`, sin generación; `evals/results/ablation_*.json`):

| modo | precision@4 | recall@4 | MRR | recall sinonimo | MRR termino_exacto |
|---|---|---|---|---|---|
| **hybrid** | 0.30 | **1.00** | 0.95 | 1.00 | **1.00** |
| vector | 0.30 | 1.00 | **0.97** | 1.00 | 0.75 |
| lexical | 0.27 | 0.91 | 0.85 | **0.75** | 1.00 |

- **La vectorial rescata sinónimos.** G-07 "¿Qué app tengo que usar para el **2FA**?": la léxica tiene recall
  **0.00** (el documento dice "Autenticación de Dos Factores (MFA)", no comparte términos); vectorial e híbrida
  1.00. Igual G-08 ("la **compu** de la empresa" vs. "el equipo asignado") y G-20.
- **La léxica rescata términos exactos.** G-43 "¿Qué se publica en **#nubbix-family**?": la vectorial pone el
  chunk correcto 2° (rr 0.50), la léxica y la híbrida 1°. Igual G-40 (**#it-ops**). En `fixed` es más claro: la
  vectorial directamente **pierde** la pieza de G-43 (recall 0.50) y la híbrida la recupera (1.00).
- **Lectura honesta:**
  - En `structure` la **vectorial sola tiene mejor MRR** (0.97 vs 0.95): BM25 sube distractores en G-02, G-08,
    G-20 y G-27 y baja el chunk correcto al 2° puesto (sigue en el top-4, el recall no cambia).
  - La híbrida se mantiene por el criterio 2 (recall ≥ mejor modo individual − 0.03: 1.00 ≥ 0.97) y por
    **robustez ante términos exactos** (MRR 1.00 vs 0.75 en termino_exacto), no porque mejore la métrica total
    en este corpus.
  - En `fixed` la híbrida **empeora** el recall frente a la vectorial (0.96 vs 0.97): en G-03 y G-39 BM25 empuja
    chunks del mismo documento y la pieza del otro documento sale del top-4.

### Stemming (experimento descartado)

BM25 con stemming Snowball en español (`--stem`, apagado por defecto). Criterio: se adopta sólo si sube el recall
de las preguntas `sinonimo` y no baja el total.

| configuración | recall total | recall sinonimo | MRR |
|---|---|---|---|
| structure híbrida | 1.00 | 1.00 | 0.95 |
| structure híbrida **+ stem** | 1.00 | 1.00 | 0.95 |
| structure léxica | 0.91 | 0.75 | 0.85 |
| structure léxica **+ stem** | 0.93 | 0.75 | 0.88 |
| fixed híbrida + stem (referencia) | 1.00 (vs 0.96) | 1.00 | 0.87 |

(Corridas sin generación: `evals/results/stemming_hybrid.json` y `evals/results/stemming_lexical.json`.)

**Descartado:** en la ganadora el recall de sinónimos ya era 1.00 y no puede subir; incluso en la léxica sola no
cambia (los sinónimos de este dataset son otras palabras, no flexiones: "2FA"/"MFA", "compu"/"equipo"). Snowball
une singular/plural ("vacación"/"vacaciones") pero no "enfermo"/"enfermedad" (`enferm` vs `enfermed`). Queda
documentado: en `fixed` sí habría subido el recall total (0.96 → 1.00). `snowballstemmer` no está en
`requirements.txt` (se importa sólo con `--stem`).

## 7. Decisiones técnicas

| tema | decisión | por qué |
|---|---|---|
| Embeddings | `text-embedding-3-small`, **1536 dims**, en lotes de 100 ordenados por `index` | multilingüe, barato (USD 0.02/M tokens; indexar el corpus entero cuesta ≈ USD 0.0001) |
| Métrica | **coseno** (`hnsw.space=cosine`); el JSON devuelve similitud = 1 − distancia | la estándar para embeddings de texto normalizados |
| Vector DB | **Chroma** persistente local (`data/chroma`), una colección `nubbix_{estrategia}`, `embedding_function=None` | sin servidor; los embeddings los calcula el proyecto, así el modelo es explícito y el mismo en ingesta y consulta |
| Modelo en el índice | modelo y dimensión en la metadata de la colección; si no coinciden al consultar → error claro con el comando de reindexado | mezclar modelos no falla en Chroma, sólo devuelve basura |
| HNSW | **`ef_search=100`** explícito | con 18–24 chunks la búsqueda es exacta en la práctica; es el default de Chroma 1.5.9, se fija para no depender de él |
| Robustez de la consulta | `VectorStore.query` reordena por similitud, deduplica y deja un warning si Chroma devuelve algo incompleto/desordenado | un test intermitente (2 fallas en ~83 corridas, sin reproducir) |
| Ingesta | idempotente: upsert por `chunk_id` + borrado de chunks obsoletos; `--reset` para empezar de cero | reingestar no duplica ni deja restos de parámetros viejos |
| BM25 | `BM25Okapi` (k1=1.5, b=0.75), en memoria desde los chunks del índice al consultar; minúsculas, sin tildes, stopwords en español que **conservan siglas** (vp, mfa, aws, cfo, it, usd); **sin stemming** (sección 6) | términos exactos; el índice léxico no necesita persistirse con 18–24 chunks |
| Fusión | **RRF k=60**, **20 candidatos** por buscador, top_k=4 | k del paper/clase; 20 ≈ todo el índice, así la fusión no pierde candidatos |
| Generación | **gpt-4.1-mini**, `temperature=0`, cita `[chunk_id]` por dato; citas a ids no recuperados se quitan y se registran | barato y suficiente para extraer y citar; las citas se leen del texto, no pueden desalinearse |
| Juez | **claude-haiku-5-5** (otra familia que el generador, para evitar autoevaluación), recibe **sólo contexto + respuesta** | los modelos 5.5 de Anthropic **no aceptan `temperature`** (400): la variabilidad se acota con `effort` (low al generar, medium al juzgar) y con la caché |
| Caché de evals | respuestas y veredictos en `evals/cache/` (gitignored), clave = pregunta + estrategia + modo + top_k + chunks recuperados + versión de prompt + modelo; `--no-cache` la saltea | el juez no es determinista: recalcular métricas no vuelve a pagar ni cambia los números |
| Reintentos | 4 intentos con backoff exponencial 1–2–4 s + jitter, respeta `Retry-After`, tope 30 s; los SDK con `max_retries=0`; igual para LLM y embeddings | la red de desarrollo tiraba "Connection error" seguido; un error en una pregunta queda registrado y no corta la corrida de evals |
| Configuración | todo por variables de entorno (`.env`, python-dotenv); claves nunca en código ni commits (un test lo verifica) | |

## 8. Rechazo honesto

Si el contexto recuperado no tiene **nada** que responda, el modelo responde exactamente
`No encontré esa información en la documentación oficial de Nubbix.`, sin citas; si responde sólo una parte,
contesta lo que sí está y aclara "La documentación no especifica …" (nunca la frase de rechazo en una respuesta
parcial). `is_refusal` compara el texto normalizado completo, no "contiene". Si la búsqueda no devuelve chunks,
no se llama al LLM.

Ejemplo real (G-05, `docs/ejemplos/estacionamiento.json`):

```json
{
  "user_question": "¿Nubbix tiene estacionamiento para empleados en la oficina?",
  "system_answer": "No encontré esa información en la documentación oficial de Nubbix.",
  "chunks_related": []
}
```

Lo recuperado igual queda en el registro (`--verbose` / `logs/consultas.jsonl`):

```json
{"meta": {"refusal": true, "retrieved": [
  {"chunk_id": "hr_policies.md_0", "score": 0.0328, "vector_rank": 1, "lexical_rank": 1},
  {"chunk_id": "it_manual.md_5", "score": 0.0315, "vector_rank": 5, "lexical_rank": 2},
  {"chunk_id": "hr_policies.md_1", "score": 0.0315, "vector_rank": 4, "lexical_rank": 3},
  {"chunk_id": "hr_policies.md_3", "score": 0.0306, "vector_rank": 3, "lexical_rank": 8}], "...": "..."}}
```

La búsqueda **siempre** devuelve 4 chunks, con scores altos incluso para una pregunta fuera de alcance (comparte
"empleados" y "oficina" con el corpus): el rechazo **no puede** ser un umbral de score, lo decide el LLM leyendo
el contexto. En la suite: **rechazo correcto 5/5** (estacionamiento, mudanza, gimnasio, adelanto de sueldo,
mascotas).

## 9. Evals

### Golden dataset (`evals/dataset.jsonl`)

43 preguntas, **revisadas una por una por Marcos** (corrigió G-03, G-24 y G-39, reclasificó G-31 como distractor y G-33/G-34
como `parcial`, un tipo que se agregó al contrato) y **congeladas** antes de la corrida real:

| directa | sinonimo | termino_exacto | cruza_documentos | distractor | parcial | fuera_de_alcance |
|---|---|---|---|---|---|---|
| 7 | 8 | 4 | 5 | 12 | 2 | 5 |

Después de congelado, se corrigió sólo el texto de referencia de G-30 en la revisión final de Marcos; no afecta métricas. La tabla de revisión completa está en [`docs/revision_dataset.md`](docs/revision_dataset.md).

- La **evidencia** de cada pregunta es el **fragmento mínimo y único** del corpus que la responde (ej. "al menos
  15 días de anticipación"), una pieza por dato. Con la línea completa, `fixed` perdería por construcción del
  dataset (corta oraciones largas) y no por retrieval.
- `chunks_esperados` no se escribe a mano: `python -m evals.label_chunks` lo calcula por estrategia desde la
  evidencia (y reporta piezas no únicas o partidas: 0 y 0).
- Cada pregunta tiene `hechos_clave` (montos, plazos, canales, roles) y, en distractores y parciales, un
  `hard_negative` (el dato vecino que confunde o lo que falta).

### Métricas (Clase 5)

- **Retrieval** (sin LLM; sólo preguntas con evidencia): un chunk es útil si contiene completa alguna alternativa de
  una pieza de evidencia. precision@k (útiles / k), recall@k (piezas cubiertas / piezas), hit rate, MRR.
- **Generación:** faithfulness (juez: fracción de afirmaciones atómicas respaldadas por el contexto; el juez nunca ve
  la referencia y no se llama en los rechazos), validez de citas (respuestas sin citas inventadas), hechos clave
  presentes, rechazo correcto (fuera de alcance rechazadas) y rechazo indebido (con respuesta, rechazadas).

### Resultados de generación (`evals/results/latest.json`)

| métrica | fixed | **structure** | objetivo (`docs/criterios_fase10.md`) |
|---|---|---|---|
| faithfulness | 0.93 | **0.97** | ≥ 0.90 ✅ |
| validez de citas | 1.00 | **1.00** | ≥ 0.95 ✅ |
| hechos clave | 0.94 | **0.96** | — |
| rechazo correcto | 1.00 | **1.00** (5/5) | ≥ 0.80 ✅ |
| rechazo indebido | 0.00 | **0.03** (1/38) | ≤ 0.10 ✅ |
| respuestas juzgadas | 38 | 37 | |
| latencia p50 / p95 de generación | 1.17 s / 3.32 s | **1.11 s / 5.02 s** | |
| costo generación / juez | USD 0.0186 / 0.0164 | USD 0.0194 / 0.0155 | |

Recall@4 de la ganadora: 1.00 (objetivo ≥ 0.90 ✅). La latencia **incluye las esperas de los reintentos**: durante la
corrida hubo varios "Connection error" recuperados con backoff; la respuesta más lenta tardó 11.2 s (G-28, `structure`). **Costo de la corrida completa** (43
preguntas × 2 estrategias, generación + juez): ≈ **USD 0.07**. Una consulta con la CLI: ≈ USD 0.0005 y 2–4 s.

**Reproducibilidad.** Los números oficiales son los de `evals/results/latest.json` (corrida del 2026-11-28,
12:07 UTC, commiteada en `501b867`). Una corrida desde cero en un clon limpio (verificación de entrega, sin caché) dio retrieval
idéntico y los mismos hechos clave, citas y rechazos; la faithfulness cambió menos de lo que vale una respuesta
(structure 0.97 → 0.96, fixed 0.93 → 0.95). **Ni el juez ni el generador son deterministas**: gpt-4.1-mini con
`temperature=0` redactó distinto 11 de las 43 respuestas de `structure` (mismos datos, otra redacción), y el juez
cambió el veredicto de 2. La decisión de la sección 5 no cambia.

### Evaluador: `{"score": 0..10, "reason": "..."}`

`evals/evaluador.py` resume cada respuesta en un puntaje de 0 a 10 con su motivo. **No suma otra llamada al
LLM**: combina las métricas que ya calcula el proyecto.

| caso | score |
|---|---|
| respuesta, con referencia del golden | `10 · (0.6·faithfulness + 0.2·citas + 0.2·hechos_clave)` |
| respuesta, sin referencia (consulta en vivo) | `10 · (0.75·faithfulness + 0.25·citas)` |
| rechazo de una pregunta fuera de alcance (o sin referencia) | 10 |
| rechazo indebido · respuesta a una pregunta fuera de alcance | 0 |

`citas` vale 1 si la respuesta cita al menos un chunk y ninguna cita fue inventada. Faithfulness pesa más porque
inventar un dato de la empresa es la falla más cara. El `reason` nombra las afirmaciones que el juez no respaldó,
las citas descartadas y los hechos clave que faltan. Si el juez no devuelve un JSON válido, no se inventa un
puntaje (`None`, exit 5 en la CLI).

```
$ python -m evals.evaluador "¿Con cuánta anticipación tengo que pedir las vacaciones?"
{"score": 10, "reason": "2/2 afirmaciones respaldadas por el contexto. Citas válidas (hr_policies.md_0)."}
```

El runner agrega `generation.evaluacion` a cada pregunta y el promedio en `generation.score`. Con las mismas
respuestas y veredictos de la corrida oficial (desde la caché, sin costo; `evals/results/evaluador.json`):

| | fixed | **structure** |
|---|---|---|
| score promedio (43 preguntas) | 9.5 | **9.6** |
| preguntas con score < 9 | 9 | 3 |

Las 3 de `structure` son las mismas fallas de la sección 10: G-33 (0, rechazo indebido), G-34 (7, «no se liquida
con el aguinaldo») y G-30 (6, el desacuerdo conocido del juez). El score no reemplaza las métricas por separado:
sirve para ordenar respuestas y encontrar rápido las que hay que revisar.

### Calibración del juez

10 respuestas (35 afirmaciones) revisadas por Marcos ([`docs/calibracion_juez.md`](docs/calibracion_juez.md)):
3 elegidas a propósito (G-10 de `fixed`, G-30, G-34) y 7 al azar con semilla fija.

- **Acuerdo: 33/35 afirmaciones y 8/10 respuestas.**
- Los **2 desacuerdos están en los casos elegidos a propósito**; en las 7 al azar el acuerdo fue **100%** (26/26).
  - G-10 #1 "Podés gastar hasta $25,000 ARS": el juez dijo *no respaldada*; está textual ("monto máximo diario
    permitido … $25,000 ARS").
  - G-30 #2 "No podés usar el crédito de capacitación para un curso de cocina": el juez dijo *no respaldada*; se
    deduce sin agregar nada ("cursos, certificaciones y libros de tecnología" + "no se reembolsan cursos que no
    estén relacionados con la función").
- En el caso difícil coinciden: G-34 "no se liquida con el aguinaldo" → no respaldada para ambos.
- **Lectura:** el juez acierta en afirmaciones textuales y falla en paráfrasis e inferencias simples, siempre
  hacia el lado estricto. **Implicación:** la faithfulness de 0.97 puede estar levemente **subestimada**. Con n=10,
  la muestra no es representativa de los casos difíciles.

## 10. Diagnóstico de fallas

Tabla de la Clase 5: ¿el chunk correcto estaba en el top-k? → si no, falla de **retrieval**; si estaba y la
respuesta está mal, falla de **generación** (o del juez).

| caso | retrieval | respuesta | diagnóstico |
|---|---|---|---|
| **G-33** (parcial) "Tengo 4 meses en la empresa, ¿cuántos días de vacaciones me corresponden?" | ✅ `hr_policies.md_0` 1° (recall 1.00) | rechazo: "No encontré esa información…" | **generación**: la regla de respuesta parcial no se aplicó; debía decir "con más de 6 meses corresponden 14 días; no especifica qué pasa con menos". Único rechazo indebido. |
| **G-34** (parcial) "¿El bono por desempeño se paga junto con el aguinaldo?" | ✅ recall 1.00 | "No, … se liquida con el sueldo de junio y diciembre, **no con el aguinaldo**" | **generación — alucinación con suerte**: el modelo agrega un dato plausible del contexto argentino (el SAC se paga en junio y diciembre) que la documentación no dice. El juez y Marcos coinciden: no respaldada. Es justo el `hard_negative` del dataset. |
| **G-30** (cruza) "¿Puedo usar el crédito de capacitación para un curso de cocina?" | ✅ recall 1.00 | "…no podés usar el crédito para un curso de cocina" | **juez**: inferencia válida marcada como no respaldada (faithfulness 0.50 en esa respuesta). Desacuerdo confirmado en la calibración. |
| **G-10** (`fixed`) "¿Cuánto puedo gastar por día en comidas cuando viajo?" | ✅ | "hasta $25,000 ARS por día" (correcta) | **juez**: marcó "Podés gastar hasta $25,000 ARS" como no respaldada aunque está textual. |

G-33 y G-34 quedan como **trabajo futuro** (no se hizo una v3 del prompt para no iterar sobre el mismo dataset con
el que se mide): reforzar la regla de respuesta parcial con un ejemplo con marcadores, y prohibir explícitamente
afirmaciones sobre conceptos que el contexto no nombra.

## 11. Limitaciones

- **Saturación del retrieval.** Con 18 chunks y top_k=4, cada consulta recibe el **22% del corpus**: es fácil
  llegar a recall 1.00 y eso **comprime las diferencias** entre configuraciones. MRR las separa mejor (0.95 vs
  0.97 vs 0.85 entre modos), por eso se reporta siempre junto al recall.
- **Juez no determinista y calibrado con n=10.** Los números salen de una corrida cacheada; otra corrida puede
  mover la faithfulness ±1 respuesta. La calibración muestra un sesgo estricto (sección 9).
- **Dataset de 43 preguntas** (38 con evidencia): **1 pregunta ≈ 2.6 puntos** de recall; diferencias menores a
  0.03 se tratan como empate. Algunos tipos tienen n muy chico (parcial 2, termino_exacto 4).
- **Corpus chico y estático:** 3 documentos sin versiones ni actualizaciones; no se probó ingesta incremental
  con documentos nuevos ni con un corpus donde `structure` tenga que partir secciones largas.
- **G-29** ("¿Cuánto tengo por año para capacitación y cómo rindo un curso?") es `cruza_documentos`, pero la
  sección de Finance casi alcanza sola para responderla (también dice "USD 500 anuales", con otra redacción): un
  recall parcial ahí sería del etiquetado por fragmento textual, no del retrieval.
- **Ambigüedad de la política:** "monto máximo **diario** … para almuerzo/cena" no deja claro si el tope es por día
  o por comida; el sistema responde la lectura literal (por día). Es una consulta para llevar a People, no algo
  que el RAG pueda resolver.
- **Métricas por texto:** `hechos_clave` busca el dato literal ("15 días de anticipación"); una paráfrasis
  correcta ("dos semanas antes") cuenta como faltante.
- **Mejora futura — derivar en lugar de sólo abstenerse:** Cuando la documentación no tiene la respuesta (o la tiene parcial), el asistente podría derivar al área responsable (People, IT o Finance) en lugar de sólo abstenerse. No se implementó para no cambiar el prompt después de medir.

## 12. Prompts versionados

Los prompts viven en `prompts/*.yaml` con `version`, y la versión viaja en `meta.prompt_version` y en la
configuración de cada corrida de evals.

| prompt | versión | cambio |
|---|---|---|
| `generation` | v1 | reglas: sólo contexto, cita por dato, frase de rechazo fija y sola, respuestas parciales con "La documentación no especifica…", voseo rioplatense |
| `generation` | **v2** | el ejemplo de respuesta usaba un dato real del corpus ("10 días corridos por matrimonio"), que además es una pregunta del golden: si el retrieval fallaba, el modelo podía copiar el dato del ejemplo y la falla quedaba escondida (alucinación con suerte). v2 usa marcadores: "Te corresponden N días corridos de licencia por \<motivo\> [hr_policies.md_0]". Regla: los ejemplos nunca llevan datos del corpus. |
| `judge_groundedness` | v1 | afirmaciones atómicas (un dato por afirmación), respaldada sólo si el contexto la dice o se deduce sin agregar nada; no cuenta "La documentación no especifica…", la frase de rechazo ni las citas; salida JSON `{"afirmaciones":[{"texto","respaldada"}]}` |

## 13. Tests

Metodología TDD: los tests de `tests/test_0N_*.py` son la especificación (contratos de módulos y firmas) y se
escribieron antes del código; los `test_0Nb_*_extra.py` son tests propios agregados en cada fase (bordes del
rechazo y las citas, reintentos con red simulada, caché del juez, Chroma devolviendo resultados raros).
`test_11_devolucion_extra.py` cubre los ajustes de la devolución: salida con exactamente tres claves, registro
y `--verbose`, evaluador `{score, reason}` y `--max-tokens` en la ingesta.
El proceso completo (fases, reglas y comandos) está en [`docs/proceso_tdd.md`](docs/proceso_tdd.md).

```bash
pytest -m "not final" --junitxml=.pytest-report.xml   # suite offline (providers fake, sin red)
pytest -m final                                        # entrega: README coherente con evals/results/latest.json
RUN_INTEGRATION=1 pytest -m integration                # contra las APIs reales (requiere índice y claves)
```

## 14. Estructura

```
ingest/        corpus.py · chunking.py · ingest.py (CLI de ingesta)
src/           config.py · embeddings.py · vector_store.py · lexical.py · hybrid.py
               generation.py · llm.py · service.py · main.py (CLI de consulta)
prompts/       generation.yaml · judge_groundedness.yaml
evals/         dataset.jsonl · label_chunks.py · metrics.py · evaluador.py · runner.py · results/*.json
docs/          proceso_tdd.md · criterios_fase10.md · calibracion_juez.md · revision_dataset.md · ejemplos/*.json
data/corpus/   los 3 documentos (data/chroma/ se genera con la ingesta y no se versiona)
logs/          consultas.jsonl: detalle (`meta`) de cada consulta de la CLI (no se versiona)
tests/         contratos por fase + tests propios
```

## 15. Uso de IA

### Cómo trabajé
Usé dos herramientas con roles distintos:
- **Claude (Cowork)**, en un proyecto con el material del módulo, para diseñar la arquitectura, escribir los contratos y los tests de cada fase, revisar cada entrega y redactar las instrucciones para la otra IA.
- **Claude Code**, para implementar el código dentro del repo.

Mi rol fue el de arquitecto y QA: definir qué se construye y cómo se valida, tomar las decisiones y revisar los resultados contra el corpus. Prácticamente no escribí código a mano; lo leí, lo entendí y lo aprobé o lo mandé a corregir.

### Tests primero
Antes de que existiera una línea de código, armé con Claude una suite de tests dividida en 10 fases, con el contrato de cada módulo (funciones, firmas, formatos) escrito en el docstring de cada test. Claude Code tenía prohibido modificar esos tests: si uno le parecía mal, tenía que frenar, explicar por qué y esperar mi decisión. Al cerrar cada fase corría todos los tests anteriores, hacía un commit y esperaba mi OK.

Esta metodología atrapó errores reales, incluidos errores de la propia IA:
- El test de "preguntas que cruzan documentos" frenó una corrección del dataset que había propuesto Claude (Cowork) y yo había aprobado en G-03: al sacar una pieza de evidencia, la pregunta dejaba de cruzar IT y Finance. Claude Code frenó, explicó el problema y propuso agregar una pieza de Finance.
- Clonar el repo limpio en otra carpeta hizo fallar dos tests que dependían de una librería instalada sólo en el entorno de desarrollo (snowballstemmer).
- Un test intermitente de la búsqueda vectorial llevó a blindar `VectorStore.query` y a registrar el error completo en un XML para poder diagnosticarlo.

### Decisiones que tomé yo
- **Entregar el M2 en un repo propio.** Había una versión anterior del RAG sin commitear dentro del repo del M1. La saqué de ahí para no alterar la entrega del M1 (quedó respaldada en una rama local) y la usé sólo como referencia.
- **Revisión del golden dataset.** Revisé las 43 preguntas contra el corpus y corregí G-03 (la pregunta no coincidía con la evidencia), G-24 y G-39. En G-24 mi primera lectura fue "aprobación del VP o del Manager"; al volver al documento vi que la política exige las dos, y que justamente ahí está el distractor.
- **Criterios antes de medir.** Los criterios para elegir la estrategia de chunking, la búsqueda híbrida y el stemming quedaron escritos y commiteados antes de correr los evals con las APIs reales.
- **No cambiar el prompt después de ver los resultados.** Las fallas de G-33 y G-34 quedaron como limitación documentada, en lugar de hacer una v3 del prompt a medida del dataset.
- **Calibración del juez.** Marqué a mano 35 afirmaciones del juez. En G-34 mi primera reacción fue que el bono sí podía coincidir con el aguinaldo por cómo se paga en Argentina; busqué la ley (Ley 27.073: vencimientos el 30/06 y el 18/12) y entendí que eso no importa para la métrica: la faithfulness mide sólo contra el contexto, y el contexto no menciona el aguinaldo. También detecté una ambigüedad real de la política: si el tope de $25,000 en viajes es por día o por comida.

### Qué corregí o rechacé de lo que propusieron las IAs
- De Claude (Cowork): una estimación de chunks que no coincidía con la realidad (27 estimados, 24 reales), y un commit de destino equivocado para limpiar el repo del M1 (638e648 en lugar de la entrega, 655b76c). Claude Code lo detectó antes de tocar nada y confirmé el correcto.
- De Claude Code: un borrador de criterios de decisión armado por su cuenta; lo reemplacé por los criterios definidos antes de medir.

### Prompts principales
Los prompts del sistema (generación y juez) están versionados en `prompts/`. Para el desarrollo, los pedidos a Claude Code fueron por fase: el contrato a cumplir, las decisiones ya tomadas, qué mostrar al terminar y qué no tocar sin mi OK (tests, dataset congelado, push).

### Qué aprendí
- Un RAG se evalúa por etapas: si el retrieval no trae la evidencia, ningún prompt lo arregla.
- La faithfulness no es correctitud: un modelo puede acertar con conocimiento propio y eso, con datos de la empresa, es inventar.
- Etiquetar el dataset por evidencia textual, y no por id de chunk, es lo que permite comparar estrategias de chunking con la misma regla.
- Un LLM como juez también se equivoca y hay que calibrarlo; y ni el generador ni el juez son deterministas, aun con temperature 0.
- Las decisiones se toman con criterios escritos antes de ver los números.
