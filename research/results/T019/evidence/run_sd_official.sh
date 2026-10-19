#!/bin/bash
# T003: official ag2ai/SimpleDoc pipeline with Qwen3.5-9B (both retrieval & QA)
# Official defaults from scripts/run_simpledoc.sh: max_iter 3, max_pages 10,
# max_page_retrieval 30, --extract_text, image_dpi 150.
# Only changes: models -> docmemo-model (our vLLM Qwen3.5-9B), local endpoints.
cd /home/yzx/doct/artifacts/SimpleDoc
exec env -u http_proxy -u https_proxy -u all_proxy CUDA_VISIBLE_DEVICES=1 HF_HOME=/home/yzx/doct/artifacts/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=/home/yzx/doct/artifacts/SimpleDoc \
  /home/yzx/doct/artifacts/envs/docmemo/bin/python pipeline/run_simpledoc_chat.py \
  --input_file data/MMLongBench/samples.json \
  --output_file /home/yzx/doct/mpdoc-lab/research/results/T003/sd_official_results.json \
  --summaries_dir outputs/qwen35_9b/summaries \
  --data_base_path data/MMLongBench/documents \
  --retrieval_model docmemo-model \
  --qa_model docmemo-model \
  --api_key_file /home/yzx/doct/artifacts/secrets/api_key \
  --cache_seed 42 \
  --base_url_retrieval http://127.0.0.1:8000/v1 \
  --base_url_qa http://127.0.0.1:8000/v1 \
  --retrieval_prompt_file prompts/page_retrieval_prompt.txt \
  --qa_prompt_file prompts/doc_qa_prompt.txt \
  --max_tokens_retrieval 32768 \
  --max_tokens_qa 2048 \
  --image_dpi 150 \
  --extract_text \
  --max_iter 3 \
  --max_pages 10 \
  --max_page_retrieval 30 \
  --use_embedding_based_retrieval
