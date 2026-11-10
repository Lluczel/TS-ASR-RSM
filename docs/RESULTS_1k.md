# 1k 规模实验：设置、流程与结果分析

本文档汇总当前阶段（1k 训练混音）的实验设置、训练与评测流程、指标定义和结果分析。运行命令见 `docs/RUNNING.md`，项目背景见 `docs/proposal_detailed.pdf`。

---

## 1. 任务与研究问题

**任务：目标说话人语音识别（Target-Speaker ASR, TS-ASR）。** 输入为两人重叠说话的混合音频 $x$ 和目标说话人的声纹 $r_i$（x-vector），输出目标说话人的转写 $y_i$。

**已知问题：说话人混淆（speaker confusion）。** 模型正确识别了语音内容，但转写的是干扰说话人的话。交叉熵（CE）只要求 $p_\theta(y_i \mid x, r_i)$ 高，并不要求"换成干扰说话人的声纹 $r_j$ 后， $y_i$ 的概率下降"。因此 CE 不直接惩罚模型忽略声纹的行为。

**本项目的方法：Reference-Swap Margin（RSM）损失。** 对同一段混合音频，分别用目标声纹 $r_i$ 和干扰声纹 $r_j$ 为目标文本 $y_i$ 打分，要求前者至少高出 margin $m$：

$$
\mathcal{L} = \mathcal{L}_{\text{CE}}(y_i \mid x, r_i) + \lambda \cdot \max\bigl(0,\ m - q_\theta(y_i \mid x, r_i) + q_\theta(y_i \mid x, r_j)\bigr)
$$

其中 $q_\theta$ 是文本 token 的平均对数概率（单位 nats/token）， $\mathcal{T}$ 为文本 token 的位置集合：

$$
q_\theta(y \mid x, r) = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \log p_\theta(y_t \mid y_{\lt t}, x, r)
$$

**研究问题：** 在相同架构、数据和训练流程下，加入 RSM 是否能降低 confusion rate，同时不损害 WER？

---

## 2. 数据

### 2.1 来源与构造

| 项目 | 说明 |
|---|---|
| 源语音 | LibriSpeech：train-clean-100、dev-clean、test-clean（16 kHz，朗读语音） |
| 混合方式 | 使用官方 Libri2Mix 元数据（说话人配对和增益），复现 `mix_clean`： $x = \operatorname{pad}(g_1 s_1) + \operatorname{pad}(g_2 s_2)$，即各源乘以增益后补零到较长源的长度再相加（"max" 模式），不加噪声 |
| 说话人声纹 | SSL_for_multitalker 预提取的 512 维 x-vector，每个说话人一个（约 15 s 注册语音） |
| 说话人重叠 | LibriSpeech 三个子集的说话人互不重叠，dev/test 上的说话人在训练中都没有出现过 |

### 2.2 规模

从 Libri2Mix 各子集中以固定种子（seed 0）随机抽取：

| 子集 | Libri2Mix 总量 | 本实验使用 | 查询数（每条混音 2 个） |
|---|---|---|---|
| train | 13,900 | 1,000 | 2,000 |
| dev | 3,000 | 500 | 1,000 |
| test | 3,000 | 3,000（全部） | 6,000 |

**查询（query）** 指一个（混合音频，目标说话人）对。每条混合音频生成两个查询 $(x, r_1, y_1)$ 和 $(x, r_2, y_2)$，两个说话人轮流作为目标。manifest 中同一混合音频的两个查询相邻排列。

### 2.3 为什么 test 比 train 大

常见的 80/10/10 比例，适用于研究者自己从同一个数据池中切分数据的情况。这里的情况不同：

1. **划分是基准数据集预先规定的。** Libri2Mix 的 train/dev/test 分别来自 LibriSpeech 的不同子集，说话人互不重叠。test 中的数据不能挪去训练，否则 test 就不再是"未见过的说话人"，结果也无法与文献比较。
2. **test 使用完整的官方测试集**（3,000 条混音），以便与 TS-Whisper 等文献直接比较。
3. **train 是出于计算成本而做的子采样**，只用了 13,900 条中的 1,000 条，这是当前阶段的主要限制。test 的大小并不影响训练能用多少数据：train 和 test 来自不同的数据池，test 再小也不会让 train 变大。
4. **评测集越大，估计越精确。** 在 CR ≈ 7–10% 时，1,000 个查询的标准误约为 0.9 个百分点，6,000 个查询约为 0.35 个百分点。本项目要检测的差异只有几个百分点，所以需要足够大的 test 集。

### 2.4 输入长度

Whisper 的输入窗口为 30 s，即 3000 个 mel 帧（帧移 10 ms）。mel 谱前插入 2 个零帧作为说话人占位，再补齐或截断到 3000 帧，所以音频的最大可用长度为 $30 - 0.02 = 29.98$ s。

---

## 3. 模型

| 组件 | 说明 | 参数量 |
|---|---|---|
| Whisper-small | OpenAI 预训练权重，全部冻结 | 约 244M（不训练） |
| LoRA | rank $r = 4$，作用于所有注意力的 query/value 投影，共 72 个 Linear：编码器自注意力 12 层，解码器自注意力 12 层，解码器交叉注意力 12 层；`lora_alpha` 使用 loralib 默认值 1 | $72 \times (4 \cdot 768 + 768 \cdot 4) = 442{,}368$ |
| q/v 偏置 | 上述 72 个层的 bias 设为可训练 | $72 \times 768 = 55{,}296$ |
| 说话人投影 $W_s$ | Linear $\mathbb{R}^{512} \to \mathbb{R}^{768}$ | $512 \times 768 + 768 = 393{,}984$ |
| **合计可训练** | | **891,648（0.89M）** |

LoRA 层的输出为 $h = W_0 u + \frac{\alpha}{r} B A u$，其中 $W_0$ 冻结， $A \in \mathbb{R}^{4 \times 768}$， $B \in \mathbb{R}^{768 \times 4}$， $\alpha / r = 1/4$。

**说话人注入（沿用 TS-Whisper）：** 2 个零 mel 帧经过 conv2（stride 2）后，在编码器中对应 1 帧。前向 hook 用 $W_s r + b_s$ 覆盖这一帧，模型再通过注意力在整段音频上使用这一信息。

**初始状态（zero-shot）：** LoRA 的 $B$ 初始化为 0，一开始不改变模型输出； $W_s$ 随机初始化（seed 42）。因此 zero-shot 等价于"Whisper-small 加上一个不携带有效说话人信息的注入帧"，它是所有训练实验共同的起点。

---

## 4. 训练

### 4.1 目标序列

- 文本：LibriSpeech 转写，转为小写，不含时间戳。
- 解码器输入：`<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>` 加上文本 token。
- $\mathcal L_{\text{CE}}$ 对所有预测位置取平均，包括特殊 token 和 `<|endoftext|>`，与 TS-Whisper 官方实现一致。
- $q_\theta$ 只对文本 token 的位置 $\mathcal{T}$ 取平均。因此 $\mathcal L_{\text{CE}} \neq -q_\theta$。

### 4.2 RSM 的实现

- 把同一段 mel 复制一份，分别配上 $r_i$ 和 $r_j$（**同一混合音频中干扰说话人的声纹**），组成大小为 $2B$ 的 batch，一次前向同时得到 $q_\theta(y_i \mid x, r_i)$ 和 $q_\theta(y_i \mid x, r_j)$。两个分支都参与反向传播。
- 若 $y_i = y_j$，该样本不计入 RSM 项。
- 超参数： $\lambda = 0.3$， $m = 0.5$ nats/token。这两个值是事先选定的，没有在 dev 上调过。 $m = 0.5$ 对应每个 token 的概率比 $e^{0.5} \approx 1.65$。
- Baseline 即 $\lambda = 0$，除此之外架构、数据、样本顺序、优化器和学习率调度完全相同。

### 4.3 Epoch 的含义

**一个 epoch 是对全部训练数据的一次完整遍历**：2,000 个训练查询（1,000 条混音，每条 2 个目标说话人）。batch size 为 1，所以一个 epoch 就是 2,000 次参数更新。10 个 epoch 共 20,000 次更新。

10 个 epoch 不是 10 个独立训练的模型，而是**同一条训练轨迹上的 10 个快照**。第 $e$ 个 epoch 的 checkpoint 是在第 $e-1$ 个 epoch 的权重基础上再训练一遍得到的，相当于已经把训练集完整看过 $e+1$ 遍。不同 epoch 之间只有三点差别：

| 差别 | 说明 |
|---|---|
| 已训练的步数 | 第 $e$ 个 epoch 结束时，累计更新了 $2000 \cdot (e+1)$ 次 |
| 样本顺序 | 每个 epoch 重新打乱，打乱方式由 $(\text{seed}, e)$ 决定 |
| 学习率 | 唯一会变化的超参数，由 StepLR 控制： $\eta_e = 10^{-3} \cdot 0.1^{\lfloor e/5 \rfloor}$，即 epoch 0–4 为 $10^{-3}$，epoch 5–9 为 $10^{-4}$ |

**为什么要从中挑一个 epoch（early stopping）：** 训练集上的损失通常会一直下降，但模型到了后期可能开始记忆训练样本（过拟合），dev 上的效果不再提升，甚至变差。每个 epoch 结束后都在 dev 上评测一次，选出 dev 上最好的那个快照，就是用 dev 来决定"训练到哪里停下"。

### 4.4 优化设置与运行环境

| 设置 | 取值 |
|---|---|
| 优化器 | AdamW， $\eta = 10^{-3}$（与 TS-Whisper 官方 LoRA 脚本一致），其余为 PyTorch 默认值 |
| 学习率调度 | StepLR，step 5， $\gamma = 0.1$ |
| Epoch / batch | 10 个 epoch，batch size 1，不做梯度累积 |
| Dropout | Whisper 保持 eval 模式（Whisper 本身不使用 dropout） |
| 种子 | seed 42，决定 $W_s$ 的初始化和每个 epoch 的样本顺序。baseline 与 RSM 的样本顺序完全相同，中断后续跑的顺序也与一次跑完相同 |
| Checkpoint | 每个 epoch 保存 `epochN.pt`（只含可训练参数），以及续跑用的 `last.pt` |

本文报告了两次运行。两次的代码、数据、种子和超参数完全相同，只有硬件和数值精度不同：

| 运行 | GPU | 训练精度 | 每个 epoch 耗时（Baseline / RSM） |
|---|---|---|---|
| 运行 A | Tesla T4 | fp32 | 14.2 / 24.2 min |
| 运行 B | L40S | bf16 autocast | 1.6 / 1.7 min |

硬件不是本研究的变量。列出它是为了可复现，也因为两次运行之间的差异可以用来粗略估计训练过程本身的波动（7.1.5）。RSM 每步的前向 batch 为 $2B$，在 T4 上每个 epoch 耗时约为 baseline 的 1.7 倍。

---

## 5. 评测

### 5.1 解码

贪心解码（temperature 0），语言固定为英文，不输出时间戳，batch 16。GPU 上权重保持 fp32，激活使用 fp16 autocast。

### 5.2 指标

记评测集共有 $K$ 个查询。对第 $k$ 个查询， $\hat y_k$ 为模型输出， $y_k^{\text{tgt}}$ 和 $y_k^{\text{int}}$ 分别为目标和干扰说话人的参考文本， $S_k, D_k, I_k$ 为 $\hat y_k$ 相对 $y_k^{\text{tgt}}$ 的替换、删除、插入词数， $N_k$ 为 $y_k^{\text{tgt}}$ 的词数。计算前，所有文本都经过 Whisper 的 `EnglishTextNormalizer` 归一化。

**Corpus WER**（主要指标，长句权重大）：

$$
\text{WER}_{\text{corpus}} = \frac{\sum_{k=1}^{K} (S_k + D_k + I_k)}{\sum_{k=1}^{K} N_k}
$$

**Mean utterance WER**（TS-Whisper 论文的口径）：

$$
\text{WER}_{\text{utt}} = \frac{1}{K} \sum_{k=1}^{K} \frac{S_k + D_k + I_k}{N_k}
$$

**Confusion rate**（"听错人"的频率）：

$$
\text{CR} = \frac{1}{K} \sum_{k=1}^{K} \mathbf{1}\bigl[\text{WER}(\hat{y}_k, y_k^{\text{int}}) < \text{WER}(\hat{y}_k, y_k^{\text{tgt}})\bigr]
$$

如果输出与声纹无关，同一混音的两个查询会得到相同的输出，其中恰好一个被判为混淆，此时 $\text{CR} \approx 0.5$。

### 5.3 模型选择与报告流程

1. **训练期间**：每个 epoch 结束后，只在**前 400 个 dev 查询**（200 条混音）上解码，记录到 `epochs.jsonl`。
2. **选 epoch**： $e^{\ast} = \arg\min_e \mathrm{WER_{corpus}}^{(400)}(e)$。
3. **报告 dev 结果**：用 $e^{\ast}$ 的 checkpoint 在**完整 dev**（1,000 个查询，500 条混音）上解码。
4. **显著性检验**：用 `compare.py` 对两个最终模型做配对 bootstrap（5.4）。
5. **test 集**：所有设计决定完成后，每个最终系统只运行一次。

**选择偏差：** 第 1 步的 400 个查询包含在第 3 步的 1,000 个查询中，所以报告的 dev 数字略偏乐观。两个系统采用相同的选择规则，这一偏差对两者的影响大致相当。

### 5.4 配对 bootstrap（`compare.py`）

- 系统 A（baseline）和 B（RSM）在同一批混音上解码，可以逐条配对。
- 重采样单位是**混合音频**，因为同一混音的两个查询共享音频，彼此相关。
- 对 $M = 500$ 条混音有放回地重采样 $n = 10{,}000$ 次，每次计算 $\Delta = \mathrm{metric_B} - \mathrm{metric_A}$，取 2.5% 和 97.5% 分位数作为 95% 置信区间。
- `p_b_better` $= \frac{1}{n} \sum_{b=1}^{n} \mathbf{1}[\Delta^{(b)} < 0]$。1 − `p_b_better` 可以近似看作单侧 p 值。
- **局限：** bootstrap 只反映 **dev 样本**带来的不确定性，不反映**训练过程**的随机性（初始化、样本顺序、数值误差）。后者需要用多个种子来评估。

---

## 6. 结果

### 6.1 主结果：完整 dev（1,000 个查询，按前 400 个查询选 epoch）

| 系统 | 运行 | $e^{\ast}$ | Corpus WER (%) | Mean utt. WER (%) | CR (%) |
|---|---|---|---|---|---|
| Zero-shot（未训练） | — | — | 68.68 | 89.08 | 49.8 |
| Baseline（ $\lambda = 0$） | A | 8 | 24.90 | 28.67 | 9.6 |
| + RSM（ $\lambda = 0.3$， $m = 0.5$） | A | 6 | **22.18** | **26.12** | **7.4** |
| Baseline（ $\lambda = 0$） | B | 8 | 25.72 | 29.22 | 11.1 |
| + RSM（ $\lambda = 0.3$， $m = 0.5$） | B | 7 | **21.70** | **25.21** | **5.8** |
| Baseline，两次运行均值 | | | 25.31 | 28.95 | 10.35 |
| + RSM，两次运行均值 | | | **21.94** | **25.67** | **6.60** |

### 6.2 显著性： $\Delta = \text{RSM} - \text{Baseline}$（配对 bootstrap， $n = 10{,}000$，按混音重采样）

| 运行 | 指标 | $\Delta$ | 相对变化 | 95% 置信区间 | P(RSM 更好) |
|---|---|---|---|---|---|
| A | Corpus WER | −2.73 个百分点 | −10.9% | [−4.49, −1.01] | 0.998 |
| A | CR | −2.2 个百分点（96 → 74 个查询） | −22.9% | [−3.8, −0.7] | 0.997 |
| B | Corpus WER | −4.02 个百分点 | −15.6% | [−6.30, −1.43] | 0.998 |
| B | CR | −5.3 个百分点（111 → 58 个查询） | −47.7% | [−7.1, −3.6] | 1.000 |

两次运行中，两个指标的 95% 置信区间都不包含 0。

### 6.3 两次运行的逐 epoch 对比（前 400 个 dev 查询）

下表列出每个 epoch 上 RSM 减 baseline 的差值，单位为百分点。这一比较对每个 epoch 分别进行，不依赖 epoch 的选择。

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | epoch 5–9 均值 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ΔWER，运行 A | −9.52 | −6.12 | −2.42 | −0.16 | 0.00 | −1.49 | −3.35 | −0.85 | +0.08 | −1.08 | −1.34 |
| ΔWER，运行 B | −6.62 | −3.32 | −6.76 | −5.24 | −13.64 | −3.36 | −4.51 | −3.67 | −2.10 | −3.91 | −3.51 |
| ΔCR，运行 A | −9.50 | −5.25 | −2.75 | +0.50 | −1.25 | −2.25 | −3.50 | −2.00 | −1.25 | −3.00 | −2.40 |
| ΔCR，运行 B | −6.00 | −2.75 | −4.00 | −4.75 | −13.00 | −4.25 | −5.00 | −5.50 | −3.75 | −4.50 | −4.60 |

两次运行在 $e^{\ast}$ 处的结果：

| 运行 | Baseline $e^{\ast}$：WER / CR (%) | RSM $e^{\ast}$：WER / CR (%) |
|---|---|---|
| A | 8：23.96 / 9.75 | 6：22.22 / 7.25 |
| B | 8：23.58 / 10.25 | 7：20.11 / 5.00 |


### 6.4 训练动态（运行 B，每个 epoch 训练集上的平均值）

定义 $\Delta q = q_\theta(y_i \mid x, r_i) - q_\theta(y_i \mid x, r_j)$（日志中的 `q_gap`），RSM 项为 $\max(0, m - \Delta q)$ 在样本上的均值。

| epoch | Baseline $\mathcal L_{\text{CE}}$ | RSM $\mathcal L_{\text{CE}}$ | RSM 项 | $\Delta q$（nats/token） |
|---|---|---|---|---|
| 0 | 0.495 | 0.510 | 0.387 | +0.17 |
| 2 | 0.288 | 0.319 | 0.082 | +1.29 |
| 5 | 0.125 | 0.136 | 0.029 | +1.93 |
| 9 | 0.065 | 0.076 | 0.006 | +2.80 |

Baseline 训练时不计算 $\Delta q$。RSM 项是逐样本 hinge 的平均值， $\Delta q$ 是逐样本差值的平均值。 $\Delta q$ 的均值远大于 $m$，并不意味着每个样本都满足 margin。

---

## 7. 分析

### 7.1 任务层面的分析（与 RSM 无关）

**7.1.1 训练使模型学会了利用声纹。** CR 从 zero-shot 的 49.8% 降到 baseline 的 9.6%，WER 从 68.7% 降到 24.9%。zero-shot 时注入的是随机投影，输出与声纹基本无关，所以 $\text{CR} \approx 0.5$。这与 5.2 节的分析一致，也说明数据和评分流程是正确的。这一结果表明，0.89M 参数的 LoRA 加投影，足以让冻结的 Whisper 利用一个注入帧完成说话人选择。

**7.1.2 Zero-shot 的错误主要来自"转写了错误的人"，而不是识别能力不足。** Whisper 在干净的单人 LibriSpeech 上 WER 只有几个百分点。zero-shot 的 WER 高达 68.7%，主要是因为对每条混音，模型只转写其中一个说话人（通常是能量更大或说得更长的那个），所以大约一半的查询答错了人。训练后，CR 降到 10% 左右，WER 也随之大幅下降。

**7.1.3 两种 WER 的差距反映了错误的分布。** $\mathrm{WER_{utt}}$ 始终高于 $\mathrm{WER_{corpus}}$（zero-shot 时为 89.1% 对 68.7%），说明错误集中在短句上：目标句短、干扰句长时，一旦混淆，插入错误会使单句 WER 远超 100%。这类查询在 $\mathrm{WER_{utt}}$ 中与长句权重相同。因此报告结果时应同时给出两种口径，并说明与论文比较时使用 $\mathrm{WER_{utt}}$。

**7.1.4 数据规模是当前的主要瓶颈。** 训练 $\mathcal L_{\text{CE}}$ 从约 0.5 持续降到 0.07，而 dev WER 在 epoch 5 之后基本不再下降（运行 A 的 baseline 在 epoch 5–9 一直处于 24–25.6%）。训练损失下降而泛化不再提升，这是典型的过拟合信号。1k 训练集只占 train-clean-100 混音的 7%。训练说话人来自 train-clean-100（共 251 人），1k 条混音中每个说话人平均只出现约 8 次（ $2000 / 251$）。声纹投影能从中学到的说话人差异有限，这可能限制它对未见说话人的泛化能力。

**7.1.5 优化过程噪声大。** 运行 B 的 baseline 在 epoch 4 出现一次明显退化（WER 36.15%，CR 20.25%），学习率在 epoch 5 降为 $10^{-4}$ 后恢复；运行 A 没有出现这一现象。两次运行的唯一差别是数值精度，这说明在 $\eta = 10^{-3}$、batch size 1 的设置下，微小的数值差异就足以改变训练轨迹。因此，同一配置下单次运行的结果有几个百分点的波动是正常的。

**7.1.6 与 TS-Whisper 论文的对比只能作为合理性检查。** 论文在完整的 13,900 条混音上训练，在 test-clean 上报告 19.06% WER（ $\mathrm{WER_{utt}}$），zero-shot 为 92.24%。本实验的 zero-shot $\mathrm{WER_{utt}}$ 为 89.08%（dev），量级一致；baseline 为 28.67%，在训练数据只有论文 7% 的条件下是合理的。但评测集（dev 与 test）和训练规模都不同，不能直接比较数值。

### 7.2 RSM 的分析

**7.2.1 效果大小与统计显著性。** 在完整 dev 上，两次运行中 RSM 都显著降低了 CR 和 WER（6.2）。CR 的相对下降在运行 A 中为 22.9%（9.6% → 7.4%），在运行 B 中为 47.7%（11.1% → 5.8%）；WER 的相对下降分别为 10.9% 和 15.6%。两次运行的平均 CR 从 10.35% 降到 6.60%，即约三分之一的混淆被消除。CR 的绝对降幅只有几个百分点，是因为 baseline 的 CR 本身已经较低。

两次运行的效果大小相差一倍以上（ΔCR 为 −2.2 与 −5.3），两个置信区间几乎没有重叠。这说明效果的**方向**是稳定的，但**大小**受训练随机性影响很大，见 7.2.6 第 1 点。

**7.2.2 效果不依赖 epoch 的选择。** RSM 和 baseline 选出的 epoch 不同（6 与 8）。为了排除"RSM 只是碰巧选到了更好的 epoch"这一解释，6.3 节对每个 epoch 分别比较：
- 运行 B 中，RSM 在全部 10 个 epoch 上的 WER 和 CR 都低于 baseline。
- 运行 A 中，RSM 在 10 个 epoch 中有 9 个 CR 更低，唯一的例外是 epoch 3（+0.50）；WER 在 8 个 epoch 上更低，另外 2 个基本持平。
- 学习率降低后（epoch 5–9），两次运行的平均 ΔCR 分别为 −2.4 和 −4.6 个百分点。

注意：相邻 epoch 来自同一条轨迹，彼此高度相关，不能当作 10 次独立的观测。

**7.2.3 RSM 的收益在训练早期最大，后期缩小。** 两次运行中 RSM 的收益都在 epoch 0 最大（ΔCR 为 −9.5 和 −6.0），之后逐渐缩小，在运行 A 中稳定在约 −2 个百分点。这说明 RSM 的作用至少有一部分是**加快了模型学会利用声纹的速度**，而不完全是提高了最终能达到的水平。由此得到一个必须验证的假设：**训练数据更多、训练更充分时，baseline 可能缩小与 RSM 的差距。** 这需要在更大的训练集上检验（8.2）。

**7.2.4 RSM 的 margin 很快被满足。** 运行 B 中， $\Delta q$ 从 0.17 上升到 2.80 nats/token，即正确声纹下每个 token 的几何平均概率约为错误声纹下的 $e^{2.8} \approx 16$ 倍。RSM 项从 0.39 降到 0.006，第 2 个 epoch 之后已经很小。这说明 $m = 0.5$ 对大多数样本很快就满足了，hinge 在中后期基本不再产生梯度，这与 7.2.3 中"收益集中在早期"的现象一致。因此，更大的 $m$ 有可能让 RSM 在训练后期继续起作用，这是参数扫描的首要方向。

**7.2.5 代价。**
- **训练拟合：** 同一 epoch 下，RSM 的训练 $\mathcal L_{\text{CE}}$ 略高于 baseline（epoch 9：0.076 对 0.065），但 dev WER 更低。这说明 RSM 牺牲了少量训练集拟合，换来了更好的泛化，这与正则化的作用相符。
- **计算：** 每步前向的 batch 翻倍。在 GPU 算力不足的环境下，每个 epoch 的训练时间约为 baseline 的 1.7 倍；推理时没有额外开销。

**7.2.6 现有证据不能支持的结论（批判性评估）。**
1. **训练随机性尚未量化。** 两次运行使用同一种子，只有数值精度不同，但同一系统在完整 dev 上的 CR 就相差约 1.5 个百分点（baseline 9.6% 与 11.1%，RSM 7.4% 与 5.8%），RSM 的效果大小也相差一倍以上。bootstrap 的置信区间不包含这部分随机性。两次运行的方向一致，说明 RSM 的收益很可能真实存在，但效果大小需要用多个种子来估计。
2. **缺少 baseline 的 $\Delta q$。** 训练时只对 RSM 计算了 $\Delta q$，所以无法说明 RSM 是否真的比 baseline 更大程度地拉开了正确声纹与错误声纹之间的差距。baseline 在训练中可能也自然学到了较大的 $\Delta q$。需要用两个系统的 checkpoint 在 dev 上计算 $\Delta q$ 才能比较。
3. **WER 收益的来源不明。** WER 的下降可能完全来自混淆减少（一次混淆贡献的错误接近整句词数），也可能部分来自未混淆查询的识别更准确。这需要对 WER 做分解（8.3）。
4. **超参数和负样本只验证了一种设置。** 目前只有 $\lambda = 0.3$、 $m = 0.5$ 和"同一混音中的干扰者"作为负样本。尚不清楚收益对这些选择是否敏感。
5. **场景较简单。** 干净的两人混音中 baseline 的 CR 只有约 10%，RSM 的提升空间有限。RSM 在混淆更常见的场景下（同性别说话人、能量接近、有噪声、三人混音）是否收益更大，目前还没有数据。

---

## 8. 后续计划（计划）

> **注：** 本节是实验计划，尚未执行。各项实验的结果会在完成后补充到第 6 节和第 7 节。

### 8.1 原则

- 本项目的贡献是**损失函数**，所以模型结构保持为 TS-Whisper 的设置不变。每组比较中只改变 RSM 相关的设置。
- 先量化训练随机性，再改变数据规模或场景。否则无法判断变化是来自设置还是来自噪声。
- 所有选择只依据 dev。test 对每个最终系统只运行一次。

### 8.2 实验（按阶段）

| 阶段 | 实验 | 回答的问题 | 大致开销（L40S） |
|---|---|---|---|
| 1 | 准备 5k 训练数据（登录节点，CPU） | 为阶段 4 做准备，与阶段 2、3 并行 | 无 GPU 开销，约数小时 |
| 2 | 1k，3 个种子 × {baseline, RSM}（新增 seed 1、2） | RSM 的收益是否超出训练随机性（7.2.6 第 1 点） | 4 次新运行 × 约 20 min |
| 2 | 用各 checkpoint 在 dev 上计算 $\Delta q$，并做 WER 分解 | 7.2.6 第 2、3 点；不需要重新训练 | 每个约 5 min |
| 3 | 1k 参数扫描，第一步：固定 $\lambda = 0.3$， $m \in \lbrace 1.0, 2.0 \rbrace$ | margin 饱和问题（7.2.4）； $m = 0.5$ 已有结果 | 2 次运行 × 约 20 min |
| 3 | 1k 参数扫描，第二步：用第一步选出的 $m$， $\lambda \in \lbrace 0.1, 1.0 \rbrace$ | RSM 权重的影响 | 2 次运行 × 约 20 min |
| 3 | 随机负样本消融（`--negative random`） | "同一混音中的干扰者"作为负样本是否关键 | 约 20 min |
| 4 | 5k 确认：baseline、RSM $(0.3, 0.5)$，以及 1k 上表现最好的 1–2 个组合，各 1 个种子 | 1k 上的参数排序在 5k 上是否成立 | 3–4 次运行 × 约 1.5 h |
| 5 | 5k 最终结果：选定组合与 baseline 各 3 个种子（复用阶段 4 已完成的那一次） | 收益能否随数据规模保持（7.2.3 的假设）；这是最终报告的主结果 | 约 4 次新运行 × 约 1.5 h |
| 5 | 按条件分组分析：同性别 / 异性别、能量差、长度差 | RSM 的收益是否集中在难样本上（7.2.6 第 5 点）；不需要重新训练 | 只需 CPU |
| 5 | test 集（6,000 个查询），每个最终系统一次 | 最终结论 | 每个约 10 min |

总计约 15 GPU 小时。如果阶段 3 显示不同 $m$ 之间差别不大，阶段 4 只跑 baseline 和 $(0.3, 0.5)$。

**参数扫描的设计说明：**

- **每个组合都训练满 10 个 epoch。** 3 个 epoch 的短跑不包含学习率下降。由于 RSM 的收益集中在训练早期（7.2.3），短跑会系统性地偏向"早期收敛快"的组合，而这正是需要与"最终效果更好"区分开的情况。
- **候选值 $m$ 取得更大。** 训练到第 2 个 epoch 时， $\Delta q$ 的均值已达 1.29，因此 $m = 0.25$ 只会比 $0.5$ 更早被满足，信息量很小。
- **分两步扫描**（先 $m$ 后 $\lambda$），把 8 次运行减少到 4 次。前提是 $\lambda$ 与 $m$ 之间没有很强的交互作用。
- **先在 1k 上扫描，再在 5k 上确认。** 1k 的成本约为 5k 的五分之一，足以判断参数调整的方向。但最优参数可能随数据规模改变（例如 5k 每个 epoch 的步数是 1k 的 5 倍，margin 可能更早被满足），所以只在 5k 上验证少数几个候选组合，而不是重新做完整扫描。1k 与 5k 的结果放在一起，还能回答 RSM 的收益是否随数据规模保持。
- **选择标准（只看 dev）：** 在 WER 不高于 baseline 的前提下，选 CR 最低的组合。每个组合只有一个种子，单次运行有 2–5 个百分点的波动，因此应看整体趋势（例如" $m$ 越大越好"），而不是只看单个最小值。

### 8.3 判定标准（事先约定）

在最终规模、3 个种子下，如果满足以下两点，就认为 RSM 有效：
1. CR 的种子均值低于 baseline，并且在 test 集上配对 bootstrap 的 95% 置信区间不包含 0；
2. WER 不劣于 baseline，即 ΔWER 置信区间的上界不超过 +0.5 个百分点（这一容差需要在实验前由小组确定）。

如果收益随数据规模增大而消失，这本身也是有意义的负面结果：说明 RSM 主要加快了收敛，而不是提高了最终性能。

<!-- ---

## 9. 可直接用于报告的表述（草稿）

> We fine-tune Whisper-small with rank-4 LoRA and an x-vector speaker projection (0.89M trainable parameters) on 1,000 clean Libri2Mix training mixtures for 10 epochs, selecting the epoch with the lowest corpus WER on the first 400 dev queries. On the full dev set (1,000 queries), the CE baseline reduces corpus WER from 68.7% (zero-shot) to 24.9% and speaker confusion from 49.8% to 9.6%. Adding the RSM loss ( $\lambda = 0.3$, $m = 0.5$) further reduces WER to 22.2% ( $-2.7$ points, 95% CI $[-4.5, -1.0]$) and confusion to 7.4% ( $-2.2$ points, 95% CI $[-3.8, -0.7]$) under a paired bootstrap over mixtures. A second run that differs only in numerical precision shows a larger improvement (WER 25.7% → 21.7%, confusion 11.1% → 5.8%, both significant), so the direction of the effect is consistent while its magnitude varies between runs. The improvement holds at nearly every epoch, not only at the selected one. The gain is largest early in training and the margin term is almost always satisfied after two epochs, which suggests that RSM partly accelerates the learning of speaker conditioning; whether the gain persists with more training data, and across random seeds, is the main question for the final report. -->
