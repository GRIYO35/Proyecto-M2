# Criterios de decisión — Fase 10
Escritos y commiteados antes de correr la suite con API real (Clase 5: criterios antes de mirar los números).

## Condiciones comunes
- Dataset: evals/dataset.jsonl congelado en dc8f77a (43 preguntas; 38 con evidencia).
- top_k = 4 en todas las comparaciones. Modo hybrid salvo que se indique.
- Embeddings text-embedding-3-small; generación gpt-4.1-mini (prompt generation v2); juez claude-haiku-5-5 (prompt judge v1).

## 1. Estrategia de chunking (fixed vs structure)
- Métrica principal: recall@4 total. Desempate: MRR.
- Si la diferencia de recall es < 0.03 (≈ 1 pregunta con n=38) se considera empate: gana la de menor costo (menos chunks y menos tokens de contexto por consulta).
- Restricción: la faithfulness de la ganadora no puede ser más de 0.05 menor que la de la otra.
- La precision se reporta como costo (techo estructural con 1 chunk útil y k=4 ≈ 0.25), no decide.
- Se reportan resultados por tipo de pregunta y se comentan los tipos donde cada estrategia gana o pierde.

## 2. Búsqueda híbrida
- Sobre la estrategia ganadora: hybrid vs vector vs lexical (--skip-generation).
- Se reporta por tipo dónde la léxica rescata (termino_exacto) y dónde la vectorial rescata (sinonimo), con al menos un ejemplo concreto de cada caso.
- La híbrida se mantiene si su recall total es ≥ al del mejor modo individual menos 0.03; si no, se documenta y se discute.

## 3. Stemming (experimento)
- Se adopta sólo si sube el recall de las preguntas sinonimo y no baja el recall total.
- Si no cumple, queda documentado como descartado con sus números.

## 4. Objetivos de calidad (se reportan, no deciden la comparación)
- recall@4 ≥ 0.90 · faithfulness ≥ 0.90 · validez de citas ≥ 0.95 · rechazo correcto ≥ 0.80 · rechazo indebido ≤ 0.10.
- Si alguno no se cumple, el README lo dice y diagnostica con la tabla de la Clase 5 si la falla es de retrieval o de generación.

## 5. Reglas
- El dataset no se modifica para mejorar resultados; sólo se corrige una etiqueta mal puesta, documentándolo.
- Cualquier desvío de estos criterios se escribe en el README con su motivo.
