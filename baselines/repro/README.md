# Qilin 官方基线 2、3、4 单卡复现

基于官方提交 `299c02667e1dc98dd8e62aa5e13a8e04a9d0363b`，在
`zgc-v100-test-clone-1` 的一张 V100 32 GiB 上顺序运行 Search 和 Recommendation。
2 为 BERT Cross-Encoder，3 为 DCN-V2，4 为 Qwen2-VL-7B。
DPR 作为 DCN 的上游阶段单独训练和生成向量。
使用公开基座权重重训。仓库公开的配置没有给出足以精确还原论文的终止步数与作者 checkpoint。

## 目录和执行命令

- 仓库 `/root/lixuanlin/project1/baseline/Qilin`
- 原始表 `/root/lixuanlin/data/qilin/datasets`，按 split 读取原始 Parquet。
- 封面 `/root/lixuanlin/data/qilin/image`。按原始 `image_path` 取首图，无路径继续用官方白图。
- 权重 `/root/lixuanlin/models/qilin-official`。
- 运行产物 `/root/lixuanlin/project1/runs/qilin-234/<run-id>`。队列、命令、分阶段日志、实际 YAML、权重、逐候选预测、指标、完成标记均保存在此。

```bash
cd /root/lixuanlin/project1/baseline/Qilin
tmux new-session -d -s qilin-baselines-234   'cd /root/lixuanlin/project1/baseline/Qilin/baselines && bash repro/queue.sh v100-20261208 all'
```

`all` 先逐场景验证 Cross、上游 DPR、DCN、VLM-7B，再按 Cross → VLM-7B →
DPR/向量/DCN 的顺序执行正式任务。如果两场景文本冒烟已通过、7B 下载仍在进行，
队列会先正式训练 Search Cross，避免下载时 V100 闲置。随后恢复 VLM 冒烟，已完成的
Search Cross 会跳过。每个阶段退出成功并生成 `complete` 后才继续。
同一个 run ID 重跑会复用通过阶段、保留失败尝试目录。运行日志会记录提交号和准确命令。
用 `smoke` 或 `full` 可以只运行对应阶段。

## 环境与公开权重

使用工程仓库现成的 Python 3.10.22、PyTorch 2.9.1+cu128、Transformers 4.57.3。
附加包由 `uv pip install --target` 安装在运行目录的 `setup/site` 与 `setup/aio`，
运行时由 `PYTHONPATH` 加载。附加包与命令详见 `setup/env.log`。
主包版本为 datasets 3.6.0、Accelerate 1.11.0、PEFT 0.18.0、bitsandbytes 0.48.2、
torch-optimizer 0.3.0、pytorch-ranger 0.1.1、editdistance 0.8.1、rank-bm25 0.2.2、
jieba 0.42.1、psutil 7.1.3、dill 0.3.8、multiprocess 0.70.16、xxhash 3.5.0、
fsspec 2025.3.0、aiohttp 3.13.2。

公开基座为 `google-bert/bert-base-chinese` 和 `Qwen/Qwen2-VL-7B-Instruct`。
服务器直连 Hugging Face 受限，先用 `hf-mirror.com` 的 `hf download`，
参数为 `--include '*.json' '*.safetensors' 'vocab.txt' 'merges.txt' 'tokenizer.model' --max-workers 3`。
镜像吞吐较慢时分段下载并传回服务器。只有在权重 SHA-256 与官方 LFS 元数据一致后，
才写入记录仓库、revision 和权重校验值的 `.repro-ready`。
队列自身也可调用 `bash repro/weights.sh <本地模型名>` 续传缺失权重。
固定公开 revision 分别为 BERT `8f23c25b06e129b6c986331a13d8d025a92cf0ea`
与 Qwen2-VL `eed13092ef92e448dd6875b2a00151bd3f7db0ac`。

## 训练和评测口径

| 阶段 | Search / Rec 每批请求 | 正式训练轮数 | 数值精度 |
|---|---:|---:|---|
| BERT Cross | 32 / 32 | 3 | FP16 AMP |
| BERT DPR（仅为 DCN 生成输入） | 16 / 16 | 2 | FP16 AMP |
| DCN-V2 | 128 / 16 | 10 | FP32 |
| Qwen2-VL-7B | 2 / 2 | 2 | 4-bit 基座、FP16 AMP |

种子及 Python 哈希种子均为 2026，CUDA_VISIBLE_DEVICES 默认为 0。优化器、学习率、
负样本数、输入截断及 LoRA 超参沿用来源 YAML。DPR 在单卡关闭跨卡负样本。
Search VLM 沿用 Search 的数据、prompt 和超参配置，骨干换成与论文一致的
Qwen2-VL-7B。Rec VLM 沿用现有 7B 配置及最近点击封面设置。

正式运行按固定预算从头训练，测试集只在训练完成后用于评测。每个 epoch 保存最新权重。
DCN 用每个场景自己训练的双塔做 attention-mask mean pooling，最大长度 256，
批量 128。按笔记和请求原始行序生成 768 维 float32 向量文件。
冒烟测试用两个成功的 optimizer update、评测该场景前两个请求；
DCN 临时从对应冒烟 DPR 权重按需计算特征。冒烟指标仅验证程序正确性。

正式评测保留官方 `search_results`、`rec_results`、qrels 和 MRR/MAP 指标函数，
覆盖 Search 6,192、Rec 11,115 请求。每个阶段检查逐请求候选覆盖，包括原始重复项，
并另存前 1,000 个请求的同口径指标。官方评测器已按遍历顺序将请求 ID 映射到
qrels 的行号。此前对“直接跑会因 ID 不同产生全零指标”的判断有误。

## 兼容改动

- 将数据读取接到本地 Parquet，并保留行序。VLM 读取 `image_path` 的实际根目录。
- DPR 评测接受 Search 单条字典或 Rec batch size 1 返回的列表，保留原始候选及打分。
- DPR 的负样本条件由 `click != 0` 改为 `click == 0`，保存 tokenizer 以便 DCN 复用训练权重。
- 使用官方 DPR 生成的文本向量补齐 DCN 输入，DCN 在没有作者权重时明确从头初始化。
- Cross 和 VLM 的分类头加入优化器。默认 AdamW 改用 PyTorch AdamW，
  让 Search VLM 单卡运行不依赖 DeepSpeed CUDA 扩展。其他原配 Lamb 优化器照用。
- VLM 以 FP16 加载 4-bit 权重，按真实图像 patch 数切分评测批次，每次给 GPU 2 条候选。
- `run.py` 调用官方模型、数据处理器、单步训练及评测器，另外控制可结束的训练轮数、
  明确禁用测试集择优、验证覆盖和保存运行参数。生成的 YAML 和权重存于运行目录。

## 服务器下载续传

普通镜像下载吞吐不足时，通过 `qilin234-qwen-ranges` tmux 会话用
ModelScope 的 HTTP Range 并发续传。先复用现有镜像 partial 的完整块，
切分为 2 MiB 区间，超时后从该区间已收到的位置续传。最终逐一核对五个分片与 Hugging Face 固定 revision 的 SHA-256，一致才发布权重。

```bash
cd /root/lixuanlin/project1/baseline/Qilin
tmux new-session -d -s qilin234-qwen-ranges \
  'cd /root/lixuanlin/project1/baseline/Qilin/baselines && python3 -u repro/fetch_qwen_ranges.py /root/lixuanlin/models/qilin-official/Qwen2-VL-7B-Instruct --workers 8 > /root/lixuanlin/project1/runs/qilin-234/setup/qwen-ranges.log 2>&1'
```

## 2026-12-08 运行记录

- 18:27 启动 `qilin-baselines-234`，run ID `v100-20261208`。Search 和 Rec 的
  Cross、DPR、DCN 冒烟均留有 `STAGE_OK`，每个阶段完成两次真实参数更新，并核对了两条请求的全部候选。
- 首次 Rec DPR 冒烟在评测中因重复包裹 batch 失败。提交 `8527fe3` 修复后，用同一 run ID 续跑并通过，
  原失败尝试保留在运行目录。18:39 用 `staggered` 窗口续跑，从通过的冒烟阶段之后继续。
- Search Cross 正式任务已进入训练。7B 公开基座仍由镜像后台下载，完整校验结束后由队列启动 Search 和 Rec VLM 冒烟。
- 实际会话 `qilin-baselines-234:staggered`，入口为
  `bash repro/queue.sh v100-20261208 all`。范围续传日志为 `setup/qwen-ranges.log`。
  曾以单分片试验 Xet 加速并停止该试验，未用它发布权重。
- 用已发布的 7B tokenizer 和 processor 预检查了两场景训练、评测各一条真实请求的图像 patch 数与占位符数量。
  Transformers 4.57.3 在此环境默认使用 fast image processor，版本差异可能影响与作者分数的逐位对照。

## 2026-12-09 恢复 Search VLM 第 11,680 步失败

原运行目录 `v100-20261208` 的两场景 Cross 结果和 VLM 失败现场继续保存。恢复队列先跑
Search/Rec 各自的 DPR、全量文本向量和 DCN-V2，再分别验证和正式重跑 Search/Rec VLM。
独立路线或场景失败时，队列记录 `ROUTE_FAILED` 并继续其余独立阶段，最终返回非零。
每个 GPU 阶段开始前等待 V100 连续三次无计算进程，采样间隔 10 秒。此轮不停止其他任务。

```bash
cd /root/lixuanlin/project1/baseline/Qilin/baselines
bash repro/recover.sh v100-recovery-20261209
```

会话 `qilin-v100-recovery-20261209`，运行目录
`/root/lixuanlin/project1/runs/qilin-234/v100-recovery-20261209`。从 `queue.log`
看进度，用阶段日志看每 50 步和失败信息。也可以传第二个参数 `dcn-only`、`vlm-only`
或 `vlm-check`，分别执行 DCN 路线、VLM 路线或只验证 VLM 两场景。同一 run ID
会复用完成阶段和可恢复的 VLM 状态，也会复用已经完成的向量文件。

VLM 保留官方 Qwen2-VL-7B 权重、4-bit FP4 与 LoRA、输入和损失；
V100 恢复配置将 4-bit 量化计算及其余模块使用 FP32，关闭 FP16 AMP。
Search/Rec 每批仍为 2 个请求。原因是旧运行的 FP16 溢出待证实，先采用
一个稳定性对照；这个配置的 GPU 验证门槛是每场景两次更新后退出，再加载到
四次更新并对头两条测试请求评分。正式 Search 和 Rec 使用独立全量阶段，Search 从零重训。
每 500 次有效更新和每轮结束保存 `resume.pt`，包含 LoRA/分类头、
优化器、调度器、scaler（若启用）、随机数与数据游标。固定每轮请求排列，
加载同一份配置和公开基座后，从下一未完成批次继续。支持代码用 CPU 单元测试比对中断
与不中断的 batch、scheduler 和模型参数。前向检查像素、视觉输出、文本末层、logits
与 loss，非 AMP 路径还检查反传后的梯度范数。失败记录保存在阶段的 `failures.jsonl`。
