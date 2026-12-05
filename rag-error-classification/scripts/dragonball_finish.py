import logging
import pathlib

import hydra
from omegaconf import OmegaConf

from autoeval.errorclassification import conceptvalidator as cv
from autoeval.errorclassification import ground_truth_chunks as gt
from autoeval.errorclassification import rulebased_error_classification as rb
from autoeval.llm_evaluator.model import LlmEvaluator
from base import component
from base import artifact as art


@hydra.main(version_base=None, config_path="../conf/",
            config_name="config-dragonball")
def main(config):
    for name in config.loggers_disabled:
        logging.getLogger(name).disabled = True
    cfg = OmegaConf.to_object(config.rag)
    ec = cfg.error_classification
    out = pathlib.Path("outputs")
    out = out / cfg.data.corpus_name / config.artifact_run_name

    chunks = art.DocumentDatasetArtifact.from_config(cfg)
    queries = art.QueryDatasetArtifact.from_config(cfg)
    (processed,) = component.CitationExtractor.dry_run(out)
    _, retrieved, _ = component.Searcher.dry_run(out)
    (llmeval,) = LlmEvaluator.dry_run(out)
    rerank_order, _ = component.Reranker.dry_run(out)
    (gt_chunks,) = gt.GroundTruthChunks.dry_run(out)

    validator = cv.ConceptValidator(
        out_path=out,
        openai_model_name=ec.model_name,
        ground_truth_threshold=ec.ground_truth_chunk_threshold,
        queries=queries,
        chunks=chunks,
        llmeval_results=llmeval,
        ground_truth_chunks=gt_chunks,
    )
    (concepts,) = validator.run(save=True, dry=False)

    classifier = rb.RuleBasedErrorClassification.from_config(
        out_path=out,
        config=cfg,
        queries=queries,
        chunks=chunks,
        processed_output=processed,
        reranked_order=rerank_order,
        retrieved_chunks=retrieved,
        llmeval_results=llmeval,
        ground_truth_chunks=gt_chunks,
        validated_concepts=concepts,
    )
    classifier.run(save=True, dry=False)


if __name__ == "__main__":
    main()
