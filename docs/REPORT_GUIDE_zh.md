# Final report：还要写和改的部分

Overleaf：https://www.overleaf.com/project/6afb69910ed37ea39ffe70d9 。截止 12/4。

下面只列要点、数字和参考，不是现成段落。按课程 AI 政策，结果解读和结论要用我们自己的话写。
Overleaf 里对应位置都标了 `[TEAM]` 或 `[CHECK]`，注释里有数字。正文上限 5 页，现在还剩约 1 页。
数字都来自 `docs/WORKPLAN.md`。

## 要写的部分

### 1. 1k Results（表 1、表 2 下面，约 8–10 行）
- 3 个 seed 都显著变好：ΔWER −7.21、−2.99、−8.72；均值 28.30 ± 3.76 → 21.99 ± 0.85。
- 提升来自少听错人：听错人比例 13.07% → 6.77%；两个系统都没听错人的句子，ΔWER 是
  +0.02、+0.00、−0.08，CI 都含 0。
- RSM 跨 seed 更稳（std 0.85 vs 3.76）。
- λ、m 不敏感：没有设置稳定地比 (0.3, 0.5) 好；m=1.0 在 seed 1 显著更好，到 seed 3 反过来
  （+3.16 [+1.51, +4.88]）。表 2 是单 seed，要注明。
- random negative 无效（+0.72 [−1.49, +2.94]），但 gap 0.51 → 2.29。说明 gap 大不等于少听错人，
  要拿同一段混合里的真正干扰者做对比。
- 1k 的分组分析（T14，2 seeds）可以一句带过：同性别 −11.43，不同性别 +0.50（不显著）。
  主要分析放在 5k test 上（见下面的 Analysis）。

### 2. 5k Results（表 3、表 4 下面，约 8–10 行）
- dev：15.86 ± 0.46 → 15.40 ± 0.24（−0.46），没有 seed 显著。
- test：18.70 ± 0.26 → 17.95 ± 0.75（−0.75），三个 seed 都更低（−1.83、−0.10、−0.31），只有
  seed 1 显著。
- test 听错人比例在 seed 1、3 显著下降（−1.03、−1.27），seed 2 没区别（+0.23）。
- RSM 在 test 上跨 seed 的 std（0.75）约是 baseline（0.26）的 3 倍，和 1k 相反。
- 提升变小的主线：baseline 听错人比例从 1k 的约 13% 降到 5k 的约 4.5%，RSM 能纠正的错少了。
- 注意措辞：不要写 "consistently improves"；CI 只反映评测采样，不反映训练随机性；
  test 比 dev 高约 3 个点（说话人不同），跨 split 只比较差值。

### 3. Analysis：RSM 在哪些情况下有用（5k test，T15，约 6 行或一张小表）
数据来自 WORKPLAN 的 "Test analysis (T15)"，3 个 seed 合并，每个 seed 6,000 queries。
- baseline 剩下的听错人几乎都在难分辨的情况：93.65% 是同性别混合，74.52% 在 x-vector 最相似
  的三分之一。
- RSM 恰好在这些组降低听错人：同性别 −1.56 [−2.21, −0.91]，最相似三分之一 −2.02 [−2.86, −1.22]；
  不同性别（+0.17）和最不相似的三分之一（+0.15）几乎不会听错人，也没有变化。
- 目标说话人更小声（−0.87）和更大声（−0.91）时听错人都下降，所以提升不依赖音量差。
- WER 下降不是因为失控输出变少（57.3 → 54.3 每 seed），其余句子的 WER 也下降（17.25 → 16.38）。
- 注意：合并 seed 后 CI 不含 0，但 seed 2 在任何组都没有提升，不能消除 seed 依赖。
  F/F、M/M、长度这些行是众多分组中的几个，只能算观察。
- 可以做一张小表：all / same sex / different sex / most similar / least similar 五行，列出
  ΔWER 和 Δconfusion。放不下就进附录，正文引一句。

### 4. Introduction 末尾的主要发现（2–3 句）
1k 大幅且显著的提升（主要是少听错人）；random negative 无效；5k 提升变小且依赖 seed。
措辞要和 Results、Abstract 一致。

### 5. Abstract（最后写，150–200 词）
任务 → speaker confusion 问题 → RSM 一句话讲清楚 → 实验（Libri2Mix 1k/5k，3 seeds，dev 选参，
test 只用一次）→ 1k 和 5k 各一个数字 → 一句结论。

### 6. Conclusion, Future Work（约 8–10 行）
- 最重要的结论，以及 RSM 在什么条件下有用、为什么提升会变小。
- 局限：3 个 seed；训练子集；干净的两人朗读语音；只有 Whisper-small；CI 不覆盖训练随机性。
- Future work 选 2–3 个：更多 seed；完整 train-clean-100；有噪声或三人混合（Libri3Mix、WHAM!）；
  只对容易混淆的样本（同性别、x-vector 相似）加 RSM 或加大权重。

### 7. Related work 补一段（训练目标方面）
说清楚 RSM 和这些工作的区别：它们在说话人表示上做对比，或压低某个输出的概率；RSM 比较的是
同一个目标转写在真实说话人特征和交换后的特征下的得分。候选参考（**凭记忆列出，加进
references.bib 前请找原文核对**）：
- Kanda et al., "Auxiliary Interference Speaker Loss for Target-Speaker Speech Recognition",
  Interspeech 2019。也利用干扰说话人训练 TS-ASR，和我们最接近。
- Delcroix et al., SpeakerBeam（ICASSP 2018，target speaker extraction and recognition）。
- Welleck et al., "Neural Text Generation with Unlikelihood Training", ICLR 2020。
- Schroff et al., FaceNet（triplet loss），CVPR 2015。margin 形式的来源。

## 要改或核对的部分

- **Related work `[CHECK]`**：对照原论文核对 TS-Whisper 和 SQ-Whisper 的描述。
- **Contributions**：按 WORKPLAN 任务分配起草的，三人确认，并补上谁写了训练和评估代码。
- **AI Disclosure**：每人核对是否符合自己的使用情况，用了其他工具要加上。
- **页数**：写完超过 5 页的话，把表 2 或分析表移到附录（附录不计页数）。
- **提交前**：搜索清掉所有 `[TEAM]`、`[CHECK]`；每个表在正文里都有 `Table~\ref{}`；邀请 CA 和 TA
  进 GitHub repo。
