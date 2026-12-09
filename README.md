# Qwen3 Post-Training and QA Reliability

A Qwen3-4B work sample for studying how **parameter-efficient fine-tuning, retrieval, and confidence-based abstention** affect open-domain question answering. The pipeline prepares TriviaQA data, trains LoRA or 4-bit QLoRA adapters, and evaluates answer quality alongside the trade-off between answering more questions and making fewer errors.

## Project results

| Open-domain QA metric | Baseline | After prompt and training iterations |
| --- | ---: | ---: |
| F1 | 45% | 60% |
| ROUGE | 40% | 55% |

These are project-reported experiment results. The original evaluation artifacts and run settings for these scores are outside this repository. The project also explored Direct Preference Optimization (DPO) with multiple sampled answers ranked into preference pairs. The public implementation below covers supervised fine-tuning, retrieval, and selective QA.

## Workflow

```mermaid
flowchart TD
    Data["TriviaQA train and validation splits"] --> Train["Qwen3-4B LoRA or 4-bit QLoRA"]
    Train --> Infer["Batch QA inference"]
    Base["Base Qwen3-4B"] --> Infer
    Index["Optional FAISS retrieval and reranking"] --> Infer
    Infer --> Score["Answer scoring and risk–coverage evaluation"]
```

| Component | Implementation |
| --- | --- |
| Data preparation | The [TriviaQA converter](src/data/prepare_triviaqa_for_sft.py) creates instruction–answer records, evaluation JSONL files, and split statistics. |
| Parameter-efficient training | The [LoRA](configs/train/sft_lora_qwen3_4b_triviaqa.yaml) and [QLoRA](configs/train/sft_qlora_qwen3_4b_triviaqa.yaml) recipes share rank-8 adapters and use LLaMA-Factory. The QLoRA recipe adds 4-bit bitsandbytes quantization. Both recipes specify DeepSpeed ZeRO-2, validation-loss checkpoint selection, and early stopping. |
| Controlled inference comparisons | [Batch inference](src/inference/batch_infer.py) exposes four modes on the same evaluation file: base model, fine-tuned model, base model with retrieval, and fine-tuned model with retrieval. The retrieval path supports [FAISS indexing](src/rag/build_index.py) and optional [cross-encoder reranking](src/rag/rerank.py). |
| Selective QA | [Token log probabilities](src/eval/uncertainty.py) provide confidence signals such as mean or minimum log probability. The [evaluator](src/eval/run_eval.py) supports fixed thresholds and target coverage, with an optional stricter threshold for examples labeled out of distribution. Reports include exact match, character F1, ROUGE-L, and risk–coverage metrics. |

## Try the evaluator without a GPU

The two synthetic predictions below show how a fixed confidence threshold affects coverage. With a threshold of −2.0, the evaluator accepts the first prediction and abstains on the second.

```bash
demo_dir=$(mktemp -d)
cat > "$demo_dir/predictions.jsonl" <<'JSONL'
{"id":"1","gold_answer":"Paris","prediction":"Paris","token_logprobs":[-0.2]}
{"id":"2","gold_answer":"Madrid","prediction":"Barcelona","token_logprobs":[-3.0]}
JSONL

python -m src.eval.run_eval \
  --predictions_file "$demo_dir/predictions.jsonl" \
  --output_dir "$demo_dir/eval" \
  --uncertainty_enabled --selective_enabled --selective_threshold -2.0

cat "$demo_dir/eval/selective_metrics.json"
```

## Train on TriviaQA

Use Python 3.11+ and a CUDA environment with LLaMA-Factory, DeepSpeed, and the dependencies for your selected recipe. Install the repository's retrieval and data utilities with `bash scripts/env/install_deps.sh`. The converter also requires `datasets` and `pyarrow`.

1. Prepare the TriviaQA `rc.nocontext` Parquet files. The converter expects `train-*.parquet`, `validation-*.parquet`, and `test-*.parquet`.
2. In the training YAML, set `model_name_or_path` to your Qwen3-4B-Instruct-2507 weights or Hub model ID. Run from the repository root so LLaMA-Factory can resolve [the dataset registry](data/dataset_info.json) and the DeepSpeed configuration.
3. Set the visible CUDA device IDs for your environment and launch the training wrapper.

```bash
python -m src.data.prepare_triviaqa_for_sft --data_dir /path/to/rc.nocontext

bash scripts/train/train_sft.sh \
  configs/train/sft_lora_qwen3_4b_triviaqa.yaml qwen3_lora_triviaqa 0,1,2,3
```

The training YAML sets the checkpoint directory under `runs/`. For evaluation, use [batch inference](src/inference/batch_infer.py) to generate predictions from `data/processed/eval/triviaqa_test_eval.jsonl`, then pass the resulting JSONL to the evaluator. For retrieval modes, build an index from your corpus first. Use `--output_token_logprobs` at inference time to enable confidence analysis on saved predictions.

## Related work sample

[Agentic Enterprise RAG](https://github.com/ShellyLeee/agentic-enterprise-rag) focuses on evidence retrieval, query rewriting, and abstention for long enterprise documents.
