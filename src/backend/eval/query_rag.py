#!/usr/bin/env python3
import argparse
import json
import logging
import os
from typing import Dict, Optional

from em2mem.embedding import EmbeddingModel
from em2mem.llm import LLMModel, PromptTemplateManager
from em2mem.memory import EM2Memory, transform_timestamp

from harnesses.em2mem_online.query.long_term_io import (
    build_episodic_caption_file_map,
    build_episodic_sidecar_file_maps,
    build_until_timestamp,
    filter_existing_files,
    infer_visual_evidence_file,
    load_json,
    resolve_semantic_path,
    summarize_retrieved_items,
    summarize_selected_events,
    summarize_semantic_facts,
)


def parse_choices(args: argparse.Namespace) -> Optional[Dict[str, str]]:
    choices: Dict[str, str] = {}
    if args.choice_a:
        choices["A"] = args.choice_a
    if args.choice_b:
        choices["B"] = args.choice_b
    if args.choice_c:
        choices["C"] = args.choice_c
    if args.choice_d:
        choices["D"] = args.choice_d
    return choices or None


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run a single RAG query with EM2Memory.")
    parser.add_argument("--subject", type=str, default="A1_JAKE")
    parser.add_argument("--retriever-model", type=str, default="gpt-5")
    parser.add_argument("--respond-model", type=str, default="gpt-5")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--until-date", type=str, default="DAY1")
    parser.add_argument("--until-time", type=str, default="11193000")
    parser.add_argument("--episodic-top-k", type=int, default=5)
    parser.add_argument("--semantic-top-k", type=int, default=8)
    parser.add_argument("--visual-top-k", type=int, default=3)
    parser.add_argument("--episodic-caption-root", type=str, required=True)
    parser.add_argument("--episodic-sidecar-root", type=str, required=True)
    parser.add_argument("--semantic-root", type=str, required=True)
    parser.add_argument("--visual-root", type=str, default=None)
    parser.add_argument("--visual-evidence-file", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--choice-a", type=str, default="")
    parser.add_argument("--choice-b", type=str, default="")
    parser.add_argument("--choice-c", type=str, default="")
    parser.add_argument("--choice-d", type=str, default="")
    parser.add_argument("--answer-mode", type=str, default="open_ended", choices=["auto", "open_ended", "multiple_choice"])
    args = parser.parse_args()

    embedding_model = EmbeddingModel()
    retriever_llm_model = LLMModel(model_name=args.retriever_model)
    respond_llm_model = LLMModel(model_name=args.respond_model, fps=1)
    prompt_template_manager = PromptTemplateManager()

    episodic_cache_tag = os.path.basename(os.path.normpath(args.episodic_caption_root))
    em2mem_memory = EM2Memory(
        embedding_model=embedding_model,
        retriever_llm_model=retriever_llm_model,
        respond_llm_model=respond_llm_model,
        prompt_template_manager=prompt_template_manager,
        max_rounds=1,
        max_errors=3,
        episodic_cache_tag=episodic_cache_tag,
    )
    em2mem_memory.set_retrieval_top_k(
        episodic=args.episodic_top_k,
        semantic=args.semantic_top_k,
        visual=args.visual_top_k,
    )

    try:
        episodic_caption_files = filter_existing_files(
            build_episodic_caption_file_map(args.episodic_caption_root, args.subject)
        )
        if "30sec" not in episodic_caption_files:
            raise FileNotFoundError("30sec caption file is required.")

        episodic_triplet_files, episodic_graph_files = build_episodic_sidecar_file_maps(
            args.episodic_sidecar_root,
            args.retriever_model,
        )
        episodic_triplet_files = filter_existing_files(episodic_triplet_files)
        episodic_graph_files = filter_existing_files(episodic_graph_files)

        semantic_results = load_json(resolve_semantic_path(args.semantic_root, args.retriever_model))

        visual_evidence_file = infer_visual_evidence_file(
            episodic_caption_root=args.episodic_caption_root,
            subject=args.subject,
            user_specified=args.visual_evidence_file,
        )
        visual_evidence_data = load_json(visual_evidence_file or episodic_caption_files["30sec"])

        visual_embeddings_path = None
        if args.visual_root:
            candidate_visual_path = os.path.join(args.visual_root, "visual_embeddings.pkl")
            if os.path.exists(candidate_visual_path):
                visual_embeddings_path = candidate_visual_path

        em2mem_memory.load_episodic_captions(caption_files=episodic_caption_files)
        if episodic_triplet_files or episodic_graph_files:
            em2mem_memory.load_episodic_sidecar(
                triplet_files=episodic_triplet_files,
                graph_files=episodic_graph_files,
            )
        em2mem_memory.load_semantic_triples(data=semantic_results)
        em2mem_memory.load_visual_clips(
            embeddings_path=visual_embeddings_path,
            clips_data=visual_evidence_data,
        )

        until_time = build_until_timestamp(args.until_date, args.until_time)
        choices = parse_choices(args)
        qa_result = em2mem_memory.answer(
            query=args.query,
            choices=choices,
            until_time=until_time,
            answer_mode=args.answer_mode,
        )

        selected_events = summarize_selected_events(em2mem_memory, qa_result.selected_doc_ids)
        supporting_semantic_facts = summarize_semantic_facts(em2mem_memory, qa_result.semantic_fact_ids)
        retrieved_items_summary = summarize_retrieved_items(qa_result)

        result = {
            "query": args.query,
            "choices": choices or {},
            "question_type": "multiple_choice" if choices else "open_ended",
            "answer_mode_requested": args.answer_mode,
            "answer_mode_used": qa_result.answer_mode,
            "qa_template_name": qa_result.qa_template_name,
            "answer": qa_result.answer,
            "answer_text": qa_result.answer,
            "num_rounds": qa_result.num_rounds,
            "round_history": qa_result.round_history,
            "selected_event_doc_ids": qa_result.selected_doc_ids,
            "selector_reason": qa_result.selector_reason,
            "supporting_semantic_fact_ids": qa_result.semantic_fact_ids,
            "visual_event_image_counts": qa_result.visual_event_image_counts,
            "evidence_summary": {
                "num_selected_events": len(qa_result.selected_doc_ids),
                "num_supporting_semantic_facts": len(qa_result.semantic_fact_ids),
                "num_visual_images": sum(qa_result.visual_event_image_counts.values()),
                "num_retrieved_items": len(qa_result.retrieved_items),
            },
            "selected_events": selected_events,
            "supporting_semantic_facts": supporting_semantic_facts,
            "retrieved_items_summary": retrieved_items_summary,
            "until_timestamp": until_time,
            "until_timestamp_str": transform_timestamp(str(until_time)),
            "episodic_caption_root": args.episodic_caption_root,
            "episodic_sidecar_root": args.episodic_sidecar_root,
            "semantic_root": args.semantic_root,
            "visual_evidence_file": visual_evidence_file,
        }

        print(json.dumps(result, ensure_ascii=False, indent=2))

        if args.output_json:
            os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
    finally:
        try:
            em2mem_memory.cleanup()
        except Exception:
            pass


if __name__ == "__main__":
    main()
