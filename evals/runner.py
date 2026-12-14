"""Suite de evaluación de Nubbix Assist: retrieval y generación por separado, por estrategia.

Retrieval (sin LLM): precision@k, recall@k, hit rate y MRR contra la evidencia textual del golden.
Generación: faithfulness (juez LLM sobre contexto + respuesta, nunca la referencia), hechos clave,
validez de citas y tasas de rechazo correcto / indebido. El juez no se llama en los rechazos.

Caché (sólo si se pasa `cache_dir`; la CLI lo hace salvo --no-cache): respuestas y veredictos
se guardan en evals/cache/ con una clave que incluye pregunta, estrategia, chunks recuperados,
versión de prompt y modelo. Recalcular métricas no vuelve a pagar al generador ni al juez, y
como el juez no es determinista, los números no cambian entre corridas sobre las mismas respuestas.

Uso:
    python -m evals.runner [--strategies fixed structure] [--top-k 4] [--mode hybrid]
                           [--skip-generation] [--no-cache] [--output evals/results/latest.json]
                           [--dataset evals/dataset.jsonl]
"""

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from evals.evaluador import puntuar
from evals.metrics import (aggregate, citations_valid, faithfulness_from_verdict, key_facts_score,
                           retrieval_metrics)
from ingest.chunking import STRATEGIES
from src.config import ROOT, get_settings
from src.embeddings import get_embedder
from src.generation import format_context, generate_answer, is_refusal, load_prompt, render
from src.hybrid import MODES, HybridRetriever
from src.llm import usage_since

log = logging.getLogger("runner")

DEFAULT_DATASET = ROOT / "evals" / "dataset.jsonl"
DEFAULT_OUTPUT = ROOT / "evals" / "results" / "latest.json"
DEFAULT_CACHE = ROOT / "evals" / "cache"


# ------------------------------------------------------------------ helpers
def load_dataset(path: Path) -> list[dict]:
    """Lee el golden dataset (jsonl)."""
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def percentile(values: list[float], p: float) -> float | None:
    """Percentil por rango más cercano (p en 0..100); None si no hay valores."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def _model_name(llm) -> str:
    """Identificador del modelo de un LLM (los fakes de los tests no tienen `model`)."""
    return f"{getattr(llm, 'provider', type(llm).__name__)}:{getattr(llm, 'model', type(llm).__name__)}"


class Cache:
    """Caché en disco de respuestas y veredictos: un JSON por clave."""

    def __init__(self, root: Path | None):
        """Args:
        root: carpeta de la caché; None la desactiva.
        """
        self.root = Path(root) if root else None
        self.hits = 0

    @staticmethod
    def key(**parts) -> str:
        """Hash estable de las partes que determinan el resultado."""
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:32]

    def get(self, kind: str, key: str) -> dict | None:
        """Lee una entrada (None si no hay caché o no existe)."""
        if not self.root:
            return None
        path = self.root / kind / f"{key}.json"
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def put(self, kind: str, key: str, value: dict) -> None:
        """Guarda una entrada (no hace nada si la caché está desactivada)."""
        if self.root:
            (self.root / kind).mkdir(parents=True, exist_ok=True)
            (self.root / kind / f"{key}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ por pregunta
def _generate(q: dict, chunks: list, llm, prompt: dict, cache: Cache, base_key: dict) -> dict:
    """Genera (o lee de caché) la respuesta de una pregunta."""
    key = Cache.key(kind="gen", **base_key, prompt=prompt["version"], model=_model_name(llm))
    cached = cache.get("generation", key)
    if cached:
        return cached | {"from_cache": True}
    n0 = len(getattr(llm, "calls_log", []))
    t0 = time.perf_counter()
    out = generate_answer(q["pregunta"], chunks, llm, prompt)
    calls = usage_since(llm, n0)
    res = {
        "answer": out["system_answer"],
        "cited_ids": [c["chunk_id"] for c in out["chunks_related"]],
        "invalid_citations": out["meta"]["invalid_citations"],
        "refusal": is_refusal(out["system_answer"]),
        "uncited": out["meta"]["uncited"],
        "latency_s": time.perf_counter() - t0,
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in calls),
    }
    cache.put("generation", key, res)
    return res | {"from_cache": False}


def _judge(answer: str, chunks: list, judge_llm, judge_prompt: dict, cache: Cache) -> dict:
    """Pide (o lee de caché) el veredicto de groundedness: sólo contexto + respuesta."""
    context = format_context(chunks)
    key = Cache.key(kind="judge", answer=answer, context=context, prompt=judge_prompt["version"],
                    model=_model_name(judge_llm))
    cached = cache.get("judge", key)
    if cached:
        return cached | {"from_cache": True}
    n0 = len(getattr(judge_llm, "calls_log", []))
    raw = judge_llm.generate(judge_prompt["system"], render(judge_prompt["user_template"], answer=answer, context=context))
    calls = usage_since(judge_llm, n0)
    res = {"verdict": raw, "faithfulness": faithfulness_from_verdict(raw), "cost_usd": sum(c["cost_usd"] for c in calls)}
    cache.put("judge", key, res)
    return res | {"from_cache": False}


def evaluate_question(q: dict, strategy: str, retriever: HybridRetriever, top_k: int, mode: str, *,
                      llm=None, judge_llm=None, prompts: dict | None = None, cache: Cache | None = None) -> dict:
    """Evalúa una pregunta: retrieval siempre; generación y juez si se pasa `llm`.

    Returns:
        Registro por pregunta: id, tipo, retrieved_ids, expected_ids, retrieval (o None) y, si
        hubo generación, generation con respuesta, citas, rechazo, faithfulness, hechos clave,
        costo y latencia. Los errores del LLM quedan en `generation.error` (no cortan la corrida).
    """
    cache = cache or Cache(None)
    t0 = time.perf_counter()
    chunks = retriever.search(q["pregunta"], top_k=top_k, mode=mode)
    rec = {
        "id": q["id"], "tipo": q["tipo"], "fuera_de_alcance": q["fuera_de_alcance"],
        "retrieved_ids": [c.chunk_id for c in chunks],
        "expected_ids": q.get("chunks_esperados", {}).get(strategy, []),
        "retrieval": retrieval_metrics([c.content for c in chunks], q["evidencia"], top_k),
        "retrieval_latency_s": time.perf_counter() - t0,
        "generation": None,
    }
    if llm is None:
        return rec

    base_key = {"question": q["pregunta"], "strategy": strategy, "mode": mode, "top_k": top_k,
                "retrieved": rec["retrieved_ids"]}
    try:
        gen = _generate(q, chunks, llm, prompts["generation"], cache, base_key)
    except Exception as e:  # un fallo de red no tiene que tirar la corrida entera
        log.error("%s [%s] generación falló: %s", q["id"], strategy, e)
        rec["generation"] = {"error": f"{type(e).__name__}: {e}", "refusal": False}
        return rec

    gen["citations_valid"] = citations_valid(gen["cited_ids"], rec["retrieved_ids"]) and not gen["invalid_citations"]
    gen["key_facts"] = None if q["fuera_de_alcance"] else key_facts_score(gen["answer"], q["hechos_clave"])
    gen["faithfulness"] = None
    if not gen["refusal"] and judge_llm is not None:  # una abstención no tiene afirmaciones que juzgar
        try:
            j = _judge(gen["answer"], chunks, judge_llm, prompts["judge"], cache)
            gen.update(faithfulness=j["faithfulness"], verdict=j["verdict"], judge_cost_usd=j["cost_usd"],
                       judged=True, judge_from_cache=j["from_cache"])
        except Exception as e:
            log.error("%s [%s] juez falló: %s", q["id"], strategy, e)
            gen.update(judged=False, judge_error=f"{type(e).__name__}: {e}")
    if judge_llm is not None:
        gen["evaluacion"] = puntuar(respuesta=gen["answer"], veredicto=gen.get("verdict"), ids_citados=gen["cited_ids"],
                                    ids_recuperados=rec["retrieved_ids"], citas_descartadas=gen["invalid_citations"],
                                    hechos_clave=q["hechos_clave"], fuera_de_alcance=q["fuera_de_alcance"])
    rec["generation"] = gen
    return rec


# ------------------------------------------------------------------ resúmenes
def summarize_retrieval(records: list[dict]) -> tuple[dict, dict]:
    """Promedios de retrieval (total y por tipo), con los nombres del contrato."""
    def rename(agg: dict) -> dict:
        return {"precision": agg.get("precision"), "recall": agg.get("recall"), "hit_rate": agg.get("hit"),
                "mrr": agg.get("rr"), "n": agg["n"]}

    total = rename(aggregate([r["retrieval"] for r in records]))
    by_type = {}
    for tipo in dict.fromkeys(r["tipo"] for r in records):
        rows = [r["retrieval"] for r in records if r["tipo"] == tipo and r["retrieval"] is not None]
        if rows:
            by_type[tipo] = rename(aggregate(rows))
    return total, by_type


def summarize_generation(records: list[dict]) -> dict:
    """Métricas de generación de una estrategia.

    faithfulness: promedio de los veredictos válidos (None si no se juzgó nada).
    citation_validity: fracción de respuestas (no rechazo) sin citas inventadas.
    key_facts: promedio de hechos clave en preguntas con respuesta en la documentación.
    correct_refusal_rate: fracción de fuera_de_alcance rechazadas.
    false_refusal_rate: fracción de preguntas con respuesta que se rechazaron.
    score: promedio del evaluador 0-10 (evals/evaluador.py) sobre todas las preguntas evaluadas.
    """
    gens = [(r, r["generation"]) for r in records if r["generation"] is not None]
    answered = [g for _, g in gens if "error" not in g and not g["refusal"]]
    judged = [g for g in answered if g.get("judged")]
    faith = [g["faithfulness"] for g in judged if g["faithfulness"] is not None]
    out_of_scope = [g for r, g in gens if r["fuera_de_alcance"]]
    in_scope = [g for r, g in gens if not r["fuera_de_alcance"]]
    ok = [g for _, g in gens if "error" not in g]
    latencies = [g["latency_s"] for g in ok]  # la latencia original queda guardada en la caché
    rate = lambda xs, pred: sum(pred(x) for x in xs) / len(xs) if xs else None
    scores = [g["evaluacion"]["score"] for _, g in gens if g.get("evaluacion")]
    return {
        "score": sum(scores) / len(scores) if scores else None,
        "n_score": len(scores),
        "faithfulness": sum(faith) / len(faith) if faith else None,
        "citation_validity": rate(answered, lambda g: g["citations_valid"]),
        "key_facts": aggregate([{"k": g.get("key_facts")} for g in in_scope if "error" not in g]).get("k"),
        "correct_refusal_rate": rate(out_of_scope, lambda g: g.get("refusal", False)),
        "false_refusal_rate": rate(in_scope, lambda g: g.get("refusal", False)),
        "uncited_rate": rate(answered, lambda g: g["uncited"]),
        "n_judged": len(judged),
        "n_judge_unparsed": sum(1 for g in judged if g["faithfulness"] is None),
        "n_errors": sum(1 for _, g in gens if "error" in g or g.get("judge_error")),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "cost_generation_usd": sum(g.get("cost_usd", 0) for g in ok),
        "cost_judge_usd": sum(g.get("judge_cost_usd", 0) for g in judged),
    }


# ------------------------------------------------------------------ API
def run_evals(strategies: list[str], top_k: int, *, dataset_path: Path | str = DEFAULT_DATASET,
              persist_dir: Path | str | None = None, embedder=None, llm=None, judge_llm=None,
              skip_generation: bool = False, mode: str = "hybrid", cache_dir: Path | str | None = None,
              stem: bool = False) -> dict:
    """Corre la suite para cada estrategia con el mismo dataset y top_k.

    Args:
        strategies: estrategias a evaluar.
        top_k: chunks recuperados por pregunta (el mismo para todas).
        dataset_path: golden dataset.
        persist_dir: índice de Chroma (None = CHROMA_DIR).
        embedder: el de la ingesta (None = EMBEDDING_PROVIDER).
        llm: generador (None = LLM_PROVIDER); no se usa con skip_generation.
        judge_llm: juez (None = JUDGE_PROVIDER).
        skip_generation: sólo retrieval (sin llamadas a LLM).
        mode: "hybrid" | "vector" | "lexical".
        cache_dir: carpeta de caché; None = sin caché.
        stem: BM25 con stemming (experimento descartado, ver README §6).

    Returns:
        {"config": {...}, "results": {estrategia: {retrieval, retrieval_by_type, generation, per_question}}}.
    """
    if mode not in MODES:
        raise ValueError(f"Modo desconocido {mode!r}")
    settings = get_settings()
    persist_dir = Path(persist_dir) if persist_dir is not None else settings.chroma_dir
    embedder = embedder or get_embedder()
    dataset = load_dataset(Path(dataset_path))
    if not skip_generation:
        from src.llm import get_judge_llm, get_llm

        llm = llm or get_llm()
        judge_llm = judge_llm or get_judge_llm()
    prompts = {"generation": load_prompt("generation"), "judge": load_prompt("judge_groundedness")}
    cache = Cache(cache_dir)

    report = {
        "config": {
            "top_k": top_k, "mode": mode, "stem": stem, "n_questions": len(dataset), "embedding_model": embedder.model_name,
            "dataset": str(dataset_path), "strategies": list(strategies),
            "llm": None if skip_generation else _model_name(llm),
            "judge": None if skip_generation else _model_name(judge_llm),
            "prompt_generation": prompts["generation"]["version"], "prompt_judge": prompts["judge"]["version"],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "results": {},
    }
    for strategy in strategies:
        retriever = HybridRetriever(persist_dir, strategy, embedder, stem=stem)
        records = []
        for i, q in enumerate(dataset, 1):
            records.append(evaluate_question(q, strategy, retriever, top_k, mode, llm=None if skip_generation else llm,
                                             judge_llm=judge_llm, prompts=prompts, cache=cache))
            log.info("[%s] %d/%d %s", strategy, i, len(dataset), q["id"])
        retrieval, by_type = summarize_retrieval(records)
        report["results"][strategy] = {
            "retrieval": retrieval,
            "retrieval_by_type": by_type,
            "generation": None if skip_generation else summarize_generation(records),
            "per_question": records,
        }
    report["config"]["cache_hits"] = cache.hits
    return report


def _cell(key: str, value) -> str:
    """Formato de una celda de la tabla de generación: enteros tal cual, costos con 5 decimales."""
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    if key == "score":
        return f"{value:.1f}/10"
    return f"{value:.5f}" if "cost" in key else f"{value:.2f}"


def format_summary(report: dict) -> str:
    """Tabla resumen (markdown) para stdout."""
    fmt = lambda v: "—" if v is None else f"{v:.2f}"
    cfg = report["config"]
    lines = [f"top_k={cfg['top_k']} · mode={cfg['mode']} · stem={cfg.get('stem', False)} · {cfg['n_questions']} preguntas · embeddings={cfg['embedding_model']}",
             "", "| estrategia | precision | recall | hit_rate | mrr | n |", "|---|---|---|---|---|---|"]
    for s, r in report["results"].items():
        m = r["retrieval"]
        lines.append(f"| {s} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['hit_rate'])} | {fmt(m['mrr'])} | {m['n']} |")
    lines += ["", "Recall por tipo:", "| tipo | " + " | ".join(report["results"]) + " |",
              "|---|" + "---|" * len(report["results"])]
    types = list(dict.fromkeys(t for r in report["results"].values() for t in r["retrieval_by_type"]))
    for t in types:
        lines.append(f"| {t} | " + " | ".join(fmt(r["retrieval_by_type"].get(t, {}).get("recall")) for r in report["results"].values()) + " |")
    if any(r["generation"] for r in report["results"].values()):
        keys = ["score", "faithfulness", "citation_validity", "key_facts", "correct_refusal_rate", "false_refusal_rate",
                "n_judged", "n_errors", "latency_p50_s", "latency_p95_s", "cost_generation_usd", "cost_judge_usd"]
        lines += ["", "| generación | " + " | ".join(report["results"]) + " |", "|---|" + "---|" * len(report["results"])]
        for k in keys:
            vals = [r["generation"].get(k) if r["generation"] else None for r in report["results"].values()]
            lines.append(f"| {k} | " + " | ".join(_cell(k, v) for v in vals) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI del runner.

    Returns:
        0 ok; 1 error de configuración o de índice.
    """
    parser = argparse.ArgumentParser(description="Evalúa retrieval y generación por estrategia.")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--top-k", type=int, default=None, help="default: TOP_K del .env")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--skip-generation", action="store_true", help="sólo retrieval, sin LLM")
    parser.add_argument("--no-cache", action="store_true", help="regenera respuestas y veredictos")
    parser.add_argument("--stem", action="store_true", help="BM25 con stemming (experimento)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        report = run_evals(args.strategies, args.top_k or get_settings().top_k, dataset_path=args.dataset,
                           skip_generation=args.skip_generation, mode=args.mode, stem=args.stem,
                           cache_dir=None if args.no_cache else DEFAULT_CACHE)
    except Exception as e:  # índice faltante, mismatch de embedder, API key...
        log.error("%s: %s", type(e).__name__, e)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(format_summary(report))
    print(f"\nReporte completo: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
