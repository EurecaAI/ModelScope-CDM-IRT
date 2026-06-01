# SGCA 能力分析项目

本项目把原始脚本整理成一个可运行的 Python 包，用于 **SAE-ARD-NMF 多热能力分组**，并支持从原始 HuggingFace 数据目录重新抽取 Qwen-Scope SAE 表征、聚类并生成 Q 矩阵。

## 项目内容

- `sgca_capability/features.py`  
  流式读取 SGCA 的 `sae_vector_chunks`，按 view-layer block 选择 SAE 特征，构造特征矩阵，并生成带 IDF 权重的稀疏 NMF 输入。

- `sgca_capability/nmf.py`  
  ARD 风格的欧式距离 NMF 实现。

- `sgca_capability/grouping.py`  
  负责 soft score 归一化、多热 membership 构建、弱分组/冗余分组剪枝，以及 coverage repair。

- `sgca_capability/outputs.py`  
  负责写出 Q 矩阵、分组摘要、分组特征、分组文件、taxonomy 和报告。

- `sgca_capability/pipeline.py`  
  统一 CLI，支持完整构建，以及从已缓存 sparse matrix 重新运行。

- `sgca_capability/token_sae_redundancy.py`  
  项目包内的 token-SAE 冗余分析实现，包含原始脚本中的数据集读取、GPU 抽取、checkpoint、分片、merge、相似度表、PCA 图和 token-SAE 聚类诊断输出。

- `sgca_capability/hf_qmatrix.py`  
  从原始 `hf_data` 读取数据，调用 Qwen 模型和 SAE 权重抽取样本表征，再执行多类聚类和 Q 矩阵生成。

- `scripts/build_hf_qmatrix.py`  
  从原始 HF 数据生成 SAE chunk、聚类结果和 Q 矩阵的入口脚本。

- `scripts/finalize_hf_qmatrix_run.sh`  
  多 GPU 分片抽取完成后，自动等待、合并 shard、聚类并生成 Q 矩阵。

- `original_scripts/`  
  原始上传脚本保留在这里，仅作为参考，不作为当前流程的运行入口。

## original_scripts 功能归并对应表

`original_scripts/` 只能作为参考。实际运行时请使用下面这些项目代码入口：

```text
original_scripts/sgca_sae_ard_nmf_multihot_original.py
  -> sgca_capability.pipeline
  -> scripts/sgca_sae_ard_nmf_multihot.py

original_scripts/rerun_cached_matrix_with_coverage_repair_original.py
  -> sgca_capability.pipeline --mode rerun-cached
  -> sgca_capability.rerun_cached_matrix_with_coverage_repair
  -> scripts/rerun_cached_ard_nmf.py

original_scripts/token_sae_redundancy_original.py
  -> sgca_capability.token_sae_redundancy
  -> scripts/token_sae_redundancy.py
```

也就是说，`original_scripts` 不再作为调用脚本使用；它只是校验行为和输出格式时的参考版本。

## 安装

推荐在项目根目录安装：

```bash
cd /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT
python -m pip install -e .
```

如果不使用 editable install，也可以：

```bash
cd /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT
python -m pip install -r requirements.txt
export PYTHONPATH=$PWD
```

用于跑 Qwen-Scope 抽取的 conda 环境是：

```bash
/home/jiangbaoyang/anaconda3/envs/qwenscope/bin/python
```

## 标准 SGCA 输入目录格式

完整 pipeline 默认期望输入目录中存在：

```text
<output_dir>/run_config.json
<output_dir>/sae_vector_chunks/chunk_*.npz
```

`run_config.json` 至少应包含：

```json
{
  "effective_views": ["sample"],
  "effective_layers": [0, 1]
}
```

每个 chunk 文件中应包含：

```text
records                         JSON 字符串 object array
act__{view}__layer{layer}        float array [rows, sae_width]
```

## 运行完整 Q 矩阵 pipeline

如果已经有标准 SGCA 输出目录，可以直接运行：

```bash
python -m sgca_capability.pipeline \
  --output-dir /path/to/sgca_output \
  --mode full \
  --features-per-block 512 \
  --feature-selection variance \
  --n-groups-max 256 \
  --sample-topk-features 256 \
  --df-min-count 5 \
  --df-max-frac 0.40 \
  --ard-max-iter 500 \
  --ard-warmup-iter 60 \
  --ard-lambda 0.08 \
  --membership-quantile 0.90 \
  --min-group-size 10
```

输出会写到：

```text
<output_dir>/ard_nmf_sae_multihot_groups/
```

## 从缓存 sparse matrix 重新运行

如果 `ard_nmf_input_n*_d*_top*.npz` 和 `selected_column_df_idf.csv` 已经存在，只想重新跑 ARD-NMF 或 coverage repair，可以使用：

```bash
python -m sgca_capability.pipeline \
  --output-dir /path/to/sgca_output \
  --mode rerun-cached \
  --n-groups-max 256 \
  --sample-topk-features 256 \
  --ard-max-iter 500 \
  --ard-warmup-iter 60
```

也可以用脚本入口：

```bash
python scripts/rerun_cached_ard_nmf.py --output-dir /path/to/sgca_output
```

如果缓存矩阵或输出目录不是默认位置，也支持原始 rerun 脚本里的参数：

```bash
python scripts/rerun_cached_ard_nmf.py \
  --output-dir /path/to/sgca_output \
  --matrix-path /path/to/ard_nmf_input_n88003_d3072_top256.npz \
  --out-dir /path/to/sgca_output/ard_nmf_sae_multihot_groups \
  --selected-column-meta /path/to/selected_column_df_idf.csv
```

## Smoke test

```bash
bash tests/test_smoke.sh
```

该测试会创建一个 toy SGCA 输出目录，先跑完整 pipeline，再从缓存 sparse matrix 重新运行一次。

## 主要输出文件

```text
q_matrix_soft_ard_nmf_sae.csv
q_matrix_hard_nmf_sae.csv
q_matrix_long_ard_nmf_sae.csv
ard_nmf_group_summary.csv
ard_nmf_group_features.csv
ard_nmf_component_diagnostics.csv
item_group_membership_summary.csv
coverage_repair_audit.csv
COVERAGE_REPAIR_REPORT.json
ard_nmf_matrices.npz
ARD_NMF_SAE_MULTIHOT_REPORT.md
```

## 说明

- 当前 package pipeline 负责 SAE-ARD-NMF 能力分组和缓存 rerun repair。
- token-SAE 冗余分析已经迁入 `sgca_capability.token_sae_redundancy`；它仍依赖较重的可选库，如 `torch`、`transformers`、`av` 等，建议在 `qwenscope` 环境里运行。
- 当前从 HF 数据重新生成 Q 矩阵时，应使用 `scripts/build_hf_qmatrix.py` 或 `sgca_capability.hf_qmatrix`，不要直接调用 `original_scripts/`。

## token-SAE 冗余分析

如果需要复现原始 token-SAE 冗余分析输出，使用项目入口：

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/home/jiangbaoyang/anaconda3/envs/qwenscope/bin/python scripts/token_sae_redundancy.py \
  --output-dir /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/redundancy_results/token_sae_eval_clean \
  --model /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/Qwen3.5-2B-Base \
  --sae-path /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100 \
  --layers 10 \
  --overwrite
```

该入口会写出 `summary.csv`、`token_sae_scope_records.jsonl`、`raw_inference_records.jsonl`、`token_sae_vector_chunks/`、token-SAE 相似度表、PCA 图和 `sample_clusters_token_sae.csv` 等原始同类产物。

## 从原始 HF 数据生成 Q 矩阵

下面的命令会从 `/home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_data` 重新处理数据，不复用旧的 QwenScope 输出。默认排除 `Cheers-Training-Data`，使用 `qwenscope` conda 环境，并通过 `--require-cuda` 强制使用 GPU。

先进入项目目录：

```bash
cd /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT
```

### 单卡一条龙版本

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/home/jiangbaoyang/anaconda3/envs/qwenscope/bin/python scripts/build_hf_qmatrix.py \
  --mode all \
  --hf-data-root /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_data \
  --exclude-dataset Cheers-Training-Data \
  --output-dir /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run_new \
  --model /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/Qwen3.5-2B-Base \
  --sae-path /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100 \
  --layers 0,4,8,12,16,20 \
  --media-mode metadata \
  --require-cuda
```

### 推荐的多卡分片版本

使用 GPU 1 到 GPU 7 跑 7 个 shard：

```bash
cd /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT

BASE=/home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run_new_sharded
mkdir -p "$BASE/logs"

for i in 0 1 2 3 4 5 6; do
  gpu=$((i+1))
  tmux new-session -d -s mscdm_qm_s${i} -c /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT \
    "env CUDA_VISIBLE_DEVICES=${gpu} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    /home/jiangbaoyang/anaconda3/envs/qwenscope/bin/python scripts/build_hf_qmatrix.py \
      --mode extract \
      --hf-data-root /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_data \
      --exclude-dataset Cheers-Training-Data \
      --output-dir ${BASE}/shard_${i} \
      --model /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/Qwen3.5-2B-Base \
      --sae-path /home/jiangbaoyang/HuggingFace-Download-Accelerator/hf_hub/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100 \
      --layers 0,4,8,12,16,20 \
      --media-mode metadata \
      --record-chunk-size 512 \
      --checkpoint-every 200 \
      --sample-shard-index ${i} \
      --sample-shard-count 7 \
      --require-cuda \
      > ${BASE}/logs/shard_${i}.log 2>&1"
done
```

然后启动自动合并、聚类和 Q 矩阵生成：

```bash
tmux new-session -d -s mscdm_qm_finalize -c /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT \
  "/usr/bin/bash scripts/finalize_hf_qmatrix_run.sh \
  /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run_new_sharded \
  /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run_new_merged"
```

查看进度：

```bash
nvidia-smi
tmux ls
tail -f /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run_new_sharded/logs/shard_0.log
tail -f /home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run_new_sharded/logs/finalize.log
```

最终 Q 矩阵输出目录：

```text
/home/jiangbaoyang/GitHub/ModelScope-CDM-IRT/hf_data_qmatrix_run_new_merged/ard_nmf_sae_multihot_groups/
```

这个 package-native runner 会重新写出 `sae_vector_chunks/`、`qwen_scope_multiclass_clusters.csv`，以及 `ard_nmf_sae_multihot_groups/q_matrix_*`。默认优先读取 Parquet/JSON/JSONL，并跳过容易重复的 CSV/TSV 导出文件；只有显式传入 `--include-csv-tsv` 时才会读取 CSV/TSV。`original_scripts/` 只作为参考，不作为运行入口。

## 心理测量后分析：IRT 和 CDM

生成 `q_matrix_hard_nmf_sae.csv` 后，可以结合模型或人工的作答结果，继续分析 item 质量。

默认 response CSV 格式如下：

```csv
respondent_id,item_id,score
model_a,0,1
model_a,1,0
model_b,0,1
```

- `respondent_id`：模型、运行、标注者或 examinee 的 id。
- `item_id`：默认应与 Q 矩阵中的 `run_row_id` 对齐。如果使用 `sample_id` 或其他 id，可以通过 `--q-item-col` 和 `--response-item-col` 指定。
- `score`：二值正确性。非二值分数会按 `--binarize-threshold` 二值化。

同时运行 IRT 和 CDM：

```bash
python -m sgca_capability.psychometrics \
  --q-matrix /path/to/sgca_output/ard_nmf_sae_multihot_groups/q_matrix_hard_nmf_sae.csv \
  --responses /path/to/responses.csv \
  --out-dir /path/to/sgca_output/psychometrics \
  --analysis all \
  --irt-model 2pl \
  --cdm-model dina \
  --cdm-max-attributes 12
```

IRT 输出：

```text
psychometrics/irt/irt_item_parameters.csv
psychometrics/irt/irt_respondent_abilities.csv
psychometrics/irt/irt_summary.json
psychometrics/irt/IRT_REPORT.md
```

CDM 输出：

```text
psychometrics/cdm/cdm_item_parameters.csv
psychometrics/cdm/cdm_respondent_mastery_probabilities.csv
psychometrics/cdm/cdm_attribute_summary.csv
psychometrics/cdm/cdm_latent_classes.csv
psychometrics/cdm/cdm_summary.json
psychometrics/cdm/CDM_REPORT.md
```

注意：CDM 会枚举潜在 mastery states，因此 attribute 数量必须较小。可以使用 `--cdm-max-attributes`，或者传入一组缩减后的能力分组列。IRT 可以直接处理更多 item；CDM 通常应在经过命名或验证的能力分组子集上运行。

## Toy 心理测量 smoke test

```bash
bash tests/test_smoke.sh
python examples/make_toy_responses.py \
  --q-matrix /tmp/sgca_capability_smoke/sgca_output/ard_nmf_sae_multihot_groups/q_matrix_hard_nmf_sae.csv \
  --out /tmp/sgca_capability_smoke/responses.csv
python -m sgca_capability.psychometrics \
  --q-matrix /tmp/sgca_capability_smoke/sgca_output/ard_nmf_sae_multihot_groups/q_matrix_hard_nmf_sae.csv \
  --responses /tmp/sgca_capability_smoke/responses.csv \
  --out-dir /tmp/sgca_capability_smoke/psychometrics \
  --analysis all \
  --cdm-max-attributes 5 \
  --irt-max-iter 300 \
  --cdm-max-iter 100
```
