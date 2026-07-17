# 事后轨迹重构与动态张量重塑 (Hindsight Trajectory Reconstruction) 完整指南

本文档详细介绍了在 EasyR1 强化学习对齐训练中实现的**事后轨迹重构（Hindsight Trajectory Reconstruction）**、**组内半数拦截（Half Interception）**与**动态张量重塑（Tensor Reshaping）**的完整技术方案与运行流程。

---

## 1. 核心问题与动机

在基于 GRPO（Group Relative Policy Optimization）的强化学习训练中，模型（Actor）需要针对同一图像输入生成 $G$ 条轨迹（Rollout）。然而，在训练初期或当策略发生局部崩溃时，所有生成的轨迹可能都无法符合预期：
- **打分表现极差**：生成的质量评分与真实的人类主观评分（Ground Truth）存在巨大偏差（例如误差全部大于 0.75）。
- **格式崩溃**：输出无法产生正确的 `<think>` 思考链或 `<answer>` 标签。

这会导致以下负面影响：
1. **梯度破坏**：全组轨迹都很差时，策略梯度（Policy Gradient）优化会引入破坏性的噪声梯度，导致模型难以收敛。
2. **训练停滞**：模型无法在正确的探索路径上获取正向反馈。

为了解决这个问题，我们引入了**事后轨迹重构手术（HTR）**：在 Rollout 采样后、Policy Loss 计算前，对低质量的生成轨迹进行拦截，并通过大模型 API 场外援助生成“转折句”圆回真实分数，强制进行正向对齐。

同时为了保留 RL 对比学习的优势，我们采用**半数拦截策略**：即在一组内都很差的时候，调用 API 修改其中的**一半**（预测误差最大的一半），剩下的一半保持不变，以提供多样化的正负梯度反馈。

---

## 2. 完整流程图解

```
                     vLLM Rollout 采样 (每张图 G=8 条轨迹)
                                   │
                                   ▼
                   提取预测分数并计算预测误差 (Score Gap)
                                   │
         ┌─────────────────────────┴─────────────────────────┐
         ▼                                                   ▼
 【触发拦截】min(Error) > 0.75                         【正常流程】存在良好轨迹
  (整组表现都很差)                                      (无需干预)
         │                                                   │
         ▼                                                   ▼
 1. 按误差降序排序 G 个 Rollout，挑选 worst 一半                     │
 2. 提取这半数 Rollout 的原始思维链 <think>                         │
 3. 异步并行调用大模型 API (GPT-4o/Qwen)：                           │
    - 喂入【原始思考】+【真实分数】                                   │
    - 生成英文因果转折词/句                                          │
 4. 轨迹嫁接 (Grafting)：                                            │
    在 </think> 前强行插入转折句，并将分数强行替换为真实主观标签          │
 5. 修改记录写入本地日志 `api_grafting_records.jsonl`                │
         │                                                   │
         └─────────────────────────┬─────────────────────────┘
                                   │
                                   ▼
 6. 动态张量重塑与重排 (Tensor Reshaping & Padding)
    - 调用 Tokenizer 对变长响应进行重新 Tokenize
    - 动态更新 input_ids、attention_mask、response_mask 和 position_ids
    - 重新右 Pad 齐平张量形状，防止网络前向传播崩溃 (CUDA Mismatch)
                                   │
                                   ▼
                          Actor 策略梯度更新
```

---

## 3. 技术实现细节

所有的修改与实现都在 [`ray_trainer.py`](file:///d:/西北工业大学/科研/代码/EasyR1_LQ/verl/trainer/ray_trainer.py) 中完成。主要包含以下步骤：

### 3.1 鲁棒的响应解析 (Robust Response Parsing)
我们不依赖硬编码的正则匹配，而是使用两段式宽松正则匹配，同时兼容了带 `\boxed{}` 和不带 `\boxed{}` 的答案：
- 提取思考块：`<think>(.*?)</think>`
- 提取打分块：`<answer>\s*(?:\\boxed\{)?([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}?\s*</answer>`

若模型输出的格式有破损，提取器会自动降级将除标签外的文本作为原始思考链，避免抛出异常。

### 3.2 异步 API 场外援助 (Concurrent Async API Calls)
我们使用内置 of `aiohttp` 异步 HTTP 客户端并行发起网络请求，避免单线程同步调用产生的严重阻塞：
- **模型设定**：默认调用 `gpt-4o` 级别的大模型，支持通过环境变量 `OPENAI_API_MODEL` 和 `OPENAI_API_BASE_URL` 进行切换。
- **并发机制**：通过 `asyncio.gather` 并行处理整个 Batch 中所有触发拦截的 Rollout。无论触发多少条，网络总延迟仅相当于单次 API 响应时间（通常为 1-1.5 秒）。
- **容错降级**：当网络超时或 API Key 无效时，自动使用精心设计的本地默认转折句作为 Backup，确保训练不中断。

### 3.3 半数拦截与轨迹嫁接 (Half Interception & Trajectory Grafting)
当判定某组图片的全部 $G$ 个 Rollout 都有 `error > 0.75` 时：
1. **排序与筛选**：计算每个 Rollout 的预测分数与 Ground Truth 的绝对误差，按误差从大到小降序排列，筛选出前 $G // 2$ 个预测最差的 Rollout。
2. **API 修改与嫁接**：仅对选中的这半数 Rollout 调用 API 重构思考轨迹，将其响应重构为符合规范的格式：
   ```xml
   <think>
   [模型自己生成的原始思考文本]
   [API 生成的英文转折词，例如: But on second thought, the generation blur is mild...]
   </think>
   <answer>\boxed{[真实主观标签分数]}</answer>
   ```
3. **其余半数保持不变**：剩下的另半数较优（但依然很差）的 Rollout 不进行 API 调用和轨迹修改，作为 RL 算法对比学习的负样本保留。

### 3.4 修改过程记录 (Logging to JSONLines)
对于每次成功进行 API 修改的轨迹，程序会将相关记录实时安全追加写入工作区根目录下的 `api_grafting_records.jsonl`。记录字段包括：
- `global_step`: 当前训练的全局 Step 步数。
- `group_idx`: 样本组索引。
- `sample_idx`: 样本在 Batch 内的索引。
- `image_info`: 触发拦截的图片路径或元信息。
- `ground_truth_score`: 图片的真实主观标签分数。
- `original_output`: 模型自己生成的破损或错误的原始输出。
- `api_modified_output`: 经 API 重构并嫁接后的最终输出。

### 3.5 动态张量重塑 (Tensor Reshaping & Re-padding)
由于插入了变长转折句，响应的 Token 长度发生了改变。若不重塑张量形状，PyTorch 的前向传播和 Advantage 计算会发生 CUDA 维度冲突。
1. **重新 Tokenize**：调用 Tokenizer 对所有样本（包括修改 and 未修改的）的 Response 重新编码为 Token ID 列表。
2. **重新右 Pad Response**：计算当前 Batch 中重构后的 `max_response_len`，使用 `pad_token_id`（若未定义则使用 `eos_token_id`）将所有 Response 右对齐。
3. **重构 Response Mask**：重新调用 `VF.get_response_mask` 计算准确的掩码，剔除 Pad 占位符。
4. **拼接 Sequence Tensors**：
   - `input_ids` = `torch.cat([prompts, new_responses], dim=-1)`
   - `attention_mask` = `torch.cat([prompts_attention_mask, new_response_mask], dim=-1)`（保留原 Prompt 处的左 Pad）
5. **MRope 位置编码重建 (MRope Position IDs Reconstruction)**：
   Qwen-VL / Qwen3-VL 采用多模态旋转位置编码（MRope，形状为 `(batch_size, 4, seq_len)` 或 2D `(batch_size, seq_len)`）。我们保留 Prompt 部分的 Position IDs 不动，针对 Response 部分采用累加增量的方式重建位置编码，支持 2D 和 3D MRope 布局，保证三维旋转矩阵正确对齐。

---

## 4. 日志解析与分析脚本

我们提供了一个脚本 `scripts/parse_grafting_records.py`，用于在训练期间或训练结束后解析 `api_grafting_records.jsonl`：

### 运行分析脚本
```bash
python scripts/parse_grafting_records.py --file api_grafting_records.jsonl --output-md api_grafting_summary.md
```
- **输出报告**：运行后会在同级目录下生成 `api_grafting_summary.md`，提供清晰易读的表格和详细的前 10 条原始对比 vs API 修改对比记录。
- **命令行打印**：命令行会输出修改的总数以及最新修改的几个样本详情。

## 5. 环境变量与预算/配置说明

### 环境变量
启动训练前，您需要在终端中配置以下环境变量来启用 API 场外援助（系统已在 `main.py` 中做了特殊处理，会自动将这些环境变量传递并同步给 Ray 分布式集群的所有工作节点）：

```bash
# 启用阿里云百炼/Dashscope API 所需的 API Key（系统会优先读取 DASHSCOPE_API_KEY）
export DASHSCOPE_API_KEY="your-dashscope-api-key-here"

# 兼容百炼服务的 base_url 与模型名称（默认为 qwen3.6-plus）
export OPENAI_API_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export OPENAI_API_MODEL="qwen3.6-plus"
```

### 预算控制参数 (YAML / 命令行)
为了防止在 RL 训练初期模型输出极不稳定、各样本误差均很大时大量消耗 API 额度，系统引入了**起步步数限制**与**单步调用上限**机制。您可以在配置文件（如 yaml）的 `trainer` 段中或者通过命令行覆盖这两个参数：

- **`trainer.surgery_start_step`** (默认: `0`): 轨迹重构开始的 global step。在小于此步数时，不调用 API。如果想要彻底从第 1 步起就进行重构（但依靠单步上限控制额度），保持默认值 `0` 即可。
- **`trainer.max_grafts_per_step`** (默认: `4`): 每步最多发起的 API 调用次数上限。当符合拦截条件的候选样本数超出此值时，系统会对所有候选样本按**绝对误差降序排序**，并仅对误差最大（预测最糟糕）的前 `max_grafts_per_step` 个样本发起 API 重构。

### 运行说明
修改后的训练脚本可以直接通过 `examples/agiqa20k_qwen2_5_vl_3b_grpo_lora_resample_prompt2.sh` 运行，系统会自动输出包含当前配置的重构统计日志：
```
[trajectory_surgery] step=1, groups=16, intercepted_groups=3, intercepted_responses=4, skipped_format=0, skipped_label=0 (start_step=0, max_grafts=4)
```
