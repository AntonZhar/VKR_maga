"""
Запускает полное baseline-сравнение и выводит сводную таблицу метрик.

Использование:
    python scripts/run_experiments.py
    python scripts/run_experiments.py --limit 200
    python scripts/run_experiments.py --limit 200 --clusters 5
    python scripts/run_experiments.py --keywords-only
    python scripts/run_experiments.py --clustering-only
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from loguru import logger


def print_table(title: str, data: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    for k, v in data.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"      {kk:<30} {vv}")
        else:
            print(f"  {k:<32} {v}")


def main():
    parser = argparse.ArgumentParser(description="Baseline vs Graph experiments")
    parser.add_argument("--limit", type=int, default=200, help="Число новостей (default: 200)")
    parser.add_argument("--clusters", type=int, default=None, help="Фиксировать число кластеров")
    parser.add_argument("--keywords-only", action="store_true")
    parser.add_argument("--clustering-only", action="store_true")
    parser.add_argument("--summarization-only", action="store_true")
    parser.add_argument("--output", type=str, default=None, help="Сохранить результаты в JSON")
    args = parser.parse_args()

    # ── Загрузка данных ──
    logger.info(f"Loading {args.limit} news from DB...")
    from database.database import SessionLocal
    from database.repository import NewsRepository
    db = SessionLocal()
    news_list = NewsRepository(db).get_all(limit=args.limit)
    db.close()
    logger.info(f"Loaded {len(news_list)} news")

    logger.info("Loading graph...")
    from graph.serializer import load_graph
    G = load_graph(max_age_minutes=None)
    if G is None:
        logger.error("Graph not found. Run: python scripts/test_graph.py --save")
        sys.exit(1)
    logger.info(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    results = {}

    # ── Ключевые слова ──
    if args.keywords_only or not (args.clustering_only or args.summarization_only):
        logger.info("\n--- Keywords comparison ---")
        from baseline.tfidf_keywords import extract_keywords_tfidf_batch
        from analysis.keywords import extract_keywords
        from baseline.evaluator import evaluate_keywords

        baseline_kws = extract_keywords_tfidf_batch(news_list, top_k=10)
        graph_kws = {}
        for news in news_list:
            nid = news.id
            kws = extract_keywords(G, nid, top_k=10)
            if kws:
                graph_kws[nid] = kws

        kw_metrics = evaluate_keywords(baseline_kws, graph_kws, news_list)
        results["keywords"] = kw_metrics
        print_table("KEYWORDS: TF-IDF baseline vs PageRank+TF-IDF (graph)", kw_metrics)

    # ── Суммаризация ──
    if args.summarization_only or not (args.keywords_only or args.clustering_only):
        logger.info("\n--- Summarization comparison ---")
        from baseline.lead3_summary import summarize_lead_batch
        from analysis.summarizer import summarize
        from baseline.evaluator import evaluate_summaries

        baseline_sums = summarize_lead_batch(news_list, n_sentences=3)
        graph_sums = {n.id: summarize(n.text, n_sentences=3) for n in news_list if n.text}

        annotations_path = ROOT / "data" / "annotations" / "reference_summaries.json"
        if annotations_path.exists():
            r_baseline = evaluate_summaries(baseline_sums, annotations_path)
            r_graph    = evaluate_summaries(graph_sums, annotations_path)

            results["summarization"] = {
                "baseline_lead3": r_baseline,
                "graph_lexrank":  r_graph,
            }
            print_table("SUMMARIZATION: Lead-3 baseline", r_baseline)
            print_table("SUMMARIZATION: LexRank (graph)", r_graph)
        else:
            logger.warning(
                "No annotations found. Fill data/annotations/reference_summaries.json "
                "and re-run. (python scripts/generate_annotations.py)"
            )

    # ── Кластеризация ──
    if args.clustering_only or not (args.keywords_only or args.summarization_only):
        logger.info("\n--- Clustering comparison ---")
        from baseline.kmeans_clustering import cluster_kmeans, get_inertias
        from analysis.clustering import cluster_documents
        from baseline.evaluator import evaluate_clustering

        kmeans_labels   = cluster_kmeans(news_list, n_clusters=args.clusters)
        spectral_labels = cluster_documents(G, n_clusters=args.clusters,
                                            news_ids=[n.id for n in news_list])

        km_metrics  = evaluate_clustering(kmeans_labels, news_list)
        sp_metrics  = evaluate_clustering(spectral_labels, news_list)

        results["clustering"] = {
            "baseline_kmeans":  km_metrics,
            "graph_spectral":   sp_metrics,
        }

        print_table("CLUSTERING: K-Means baseline (TF-IDF)", km_metrics)
        print_table("CLUSTERING: SpectralClustering (graph)", sp_metrics)

        # Elbow curve для K-Means
        logger.info("Computing elbow curve (k=2..15)...")
        inertias = get_inertias(news_list, k_range=range(2, 16))
        results["kmeans_elbow"] = inertias
        print("\n  K-Means Elbow (k → inertia):")
        for k, inertia in sorted(inertias.items()):
            bar = "█" * int(inertia / max(inertias.values()) * 30)
            print(f"    k={k:2d}  {inertia:>10.0f}  {bar}")

    # ── Сохранение ──
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = ROOT / "data" / "annotations" / "experiment_results.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\nResults saved to: {out_path}")

    print(f"\n{'=' * 60}")
    print("  DONE. Results saved to:", out_path)
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
