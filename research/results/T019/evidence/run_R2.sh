#!/bin/bash
# R2: SimpleDoc with Qwen3.5-9B for retrieval+QA, DocMemo summaries, T=0.6, max_iter 3
cd /home/yzx/doct/mpdoc-lab
exec env -u http_proxy -u https_proxy -u all_proxy PYTHONPATH=/home/yzx/doct/mpdoc-lab \
  /home/yzx/doct/artifacts/envs/mpdoc/bin/python \
  /home/yzx/doct/mpdoc-lab/pipeline/run_simpledoc_chat.py \
  --input_file "$1" \
  --output_file "/home/yzx/doct/mpdoc-lab/research/results/T002/$2_results.json" \
  --summaries_dir /home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries \
  --data_base_path /home/yzx/doct/mpdoc-lab/data/MMLongBench/documents \
  --retrieval_model docmemo-model --qa_model docmemo-model \
  --api_key_file /home/yzx/doct/artifacts/secrets/api_key \
  --base_url_retrieval http://127.0.0.1:8000/v1 \
  --base_url_qa http://127.0.0.1:8000/v1 \
  --retrieval_prompt_file /home/yzx/doct/mpdoc-lab/prompts/page_retrieval_prompt.txt \
  --qa_prompt_file /home/yzx/doct/mpdoc-lab/prompts/doc_qa_prompt.txt \
  --query_top_pages_file /home/yzx/doct/mpdoc-lab/data/MMLongBench/query_top_pages/top_pages_k30_full.json \
  --embeddings_dir /home/yzx/doct/mpdoc-lab/data/MMLongBench/embeddings \
  --max_tokens_retrieval 4096 --max_tokens_qa 2048 \
  --image_dpi 150 --max_iter 3 --max_pages 9 --max_page_retrieval 30 \
  --cache_seed 42 --retrieval_temperature 0.6
