# Final report 还缺什么、写什么（写作建议）

Overleaf：https://www.overleaf.com/project/6afb69910ed37ea39ffe70d9 。截止 12/4。

这份文件只列要点、数字和要回答的问题，不是现成的段落。按课程 AI 政策（模板里也写着），
结果解读和结论必须由我们自己写，所以下面每一节请用自己的话写成英文。写完可以让 AI 帮忙改语法、压篇幅。

## 现状

- 已完成：标题和作者、Introduction 前三段、Related work（两段）、Dataset、Methods、
  1k 的 Setup 和表 1、表 2，5k 的 Setup 和表 3、表 4，Contributions 和 AI Disclosure 的初稿。
- 编译 0 错误。正文结束在第 4 页，**正文上限 5 页，还剩大约 1 页**。Contributions、
  AI Disclosure 和 References 不计入页数。
- 还缺：Abstract、Intro 末尾的主要发现、1k Results、5k Results、Conclusion，Related work 还要补一段。
  这些位置在 Overleaf 里都是 `[TEAM]`，注释里有对应的数字。

建议的篇幅分配（合计约 1 页）：Abstract 约 150–200 词；Intro 补 2–3 句；1k Results 约 8–10 行；
5k Results 约 8–10 行；Analysis 可选，约 6 行或一张小表；Conclusion 约 8–10 行。超页就把
表 2 或分析表移到附录（附录不计页数）。

## 建议分工（可改）

T16 原计划是：A 写 method 和 sweeps，B 写 data 和 5k，C 写 results 和 analysis。
具体到现在缺的部分：

| 部分 | 建议 | 依赖 |
|---|---|---|
| 1k Results | A（Joye） | 无 |
| 5k Results | B（Yufei） | 无 |
| Analysis（性别、相似度） | C（Minglang） | T15 在 5k 上重跑 `analyze.py` |
| Related work 补一段 | 谁有空谁写 | 无 |
| Intro 主要发现、Abstract、Conclusion | 最后一起写，或一人起草、另两人改 | 以上全部 |

## 1. 1k Results（表 1、表 2 下面）

要回答的问题：
1. RSM 在 1k 上是不是每个 seed 都更好？好多少？
2. 提升来自哪里：是少听错人，还是整体识别变准了？
3. λ 和 m 敏感吗？为什么最后选 (0.3, 0.5)？
4. random negative 说明了什么？gap 变大为什么没用？

可用的事实：
- 3 个 seed 的 ΔWER 分别是 −7.21、−2.99、−8.72，CI 都不含 0。均值 28.30 ± 3.76 → 21.99 ± 0.85。
- 听错人比例 13.07% → 6.77%。只看两个系统都没听错人的 query，ΔWER 是 +0.02、+0.00、−0.08，
  CI 都含 0。所以**提升几乎全部来自听错人的减少**，这是最有力的一句。
- RSM 的跨 seed 方差比 baseline 小（0.85 vs 3.76），即训练更稳定。
- 扫参：没有哪个 λ 或 m 稳定地比 (0.3, 0.5) 好。唯一显著的单 seed 胜出（m=1.0，seed 1）
  到 seed 3 反过来了（+3.16 [+1.51, +4.88]）。
- random negative：ΔWER +0.72 [−1.49, +2.94]，听错人 14.6% vs 14.1%，和 baseline 没区别。
  但 gap 从 0.51 涨到 2.29。m=2.0 的 gap 最大，也不是最好的。结论方向：gap 大不等于少听错人；
  要用同一段混合音频里真正的干扰者做对比才有用。

注意：
- 表 2 只有 seed 1，写的时候说明是单 seed。
- "significant" 只用在 CI 不含 0 的地方。

## 2. 5k Results（表 3、表 4 下面）

要回答的问题：
1. 数据多了 5 倍，RSM 还有用吗？
2. dev 和 test 的结论一致吗？
3. 为什么提升比 1k 小很多？

可用的事实：
- dev：15.86 ± 0.46 → 15.40 ± 0.24（−0.46），3 个 seed 都没有显著。
- test：18.70 ± 0.26 → 17.95 ± 0.75（−0.75）。3 个 seed 都更低（−1.83、−0.10、−0.31），
  但只有 seed 1 显著。
- test 上听错人比例在 seed 1 和 3 显著下降（−1.03、−1.27），seed 2 没区别（+0.23）。
- 只看两个系统都没听错人的 query 的 ΔWER：seed 1 是 −0.89，seed 3 是 +0.50。seed 3 少了
  听错人，但其他句子略变差。
- RSM 在 test 上的跨 seed 方差（0.75）约是 baseline（0.26）的 3 倍，和 1k 正好相反。
- baseline 的听错人比例：1k dev 约 13%，5k dev 约 4.5%。数据多了以后，baseline 自己就学会了
  分辨说话人，RSM 能纠正的错少了。这是解释提升变小的主线。
- test WER 比 dev 高约 3 个点（两个系统都是），因为说话人不同。跨 split 只比较差值，不比较绝对值。

注意：
- 不要写 "RSM consistently improves at 5k"。比较稳妥的说法是"均值上小幅改善，主要来自更少的
  听错人，但大小依赖 seed"。
- bootstrap CI 只反映评测采样，不反映训练随机性（Setup 里已经写了，Results 里可以再点一下）。
- test 只跑了一次，任何选择都没有用 test。这一点是加分项，可以提一句。

## 3. Analysis（可选，看篇幅）

1k 上的分析已经有了（WORKPLAN T14，2 个 seed）：
- 同性别混合：WER 40.16 → 28.73（−11.43），听错人 22.48% → 11.76%。
- 不同性别：基本没区别（+0.50 [−0.60, +1.66]）。
- x-vector 最相似的三分之一：−12.05；最不相似的三分之一：+0.07。

结论方向：RSM 的提升集中在两个说话人声音相似、最容易听错的情况。这和"RSM 纠正的是听错人"
是一致的，可以放在 1k Results 里一两句，或者单独一小段配一张小表。

如果 Minglang 在 T15 用 5k 的 final runs 重跑了 `analyze.py`，就用 5k 的数字。没有的话就注明
"on the 1k runs, two seeds"。

## 4. Introduction 末尾的主要发现（2–3 句）

写三件事：1k 上大幅且显著的提升（主要是少听错人）；random negative 无效；5k 上提升变小且依赖
seed。顺序和措辞要和 Results、Abstract 一致。

## 5. Abstract（最后写，一段）

结构建议：任务（TS-ASR，一句）→ 问题（speaker confusion，CE 没有直接惩罚它）→ 方法（RSM，
一句话讲清楚 margin 是在比什么）→ 实验（Libri2Mix，1k/5k，3 seeds，dev 选参，test 只用一次）
→ 结果（1k 和 5k 各一个数字）→ 结论（一句：什么时候有用）。

## 6. Conclusion, Future Work and Code

- 总结：最重要的一个结论是什么？在什么条件下 RSM 有用？
- 为什么有效、为什么提升会变小（参考上面 1k 和 5k 的主线）。
- 局限性：只有 3 个 seed；用的是训练子集；只有干净的两人朗读语音；只有 Whisper-small；
  CI 不覆盖训练随机性；分析只在 1k 上做（如果 T15 没重跑）。
- Future work 可以挑 2–3 个：更多 seed；完整 train-clean-100；有噪声或三人混合（例如 Libri3Mix、
  WHAM!）；只对容易混淆的样本（同性别、x-vector 相似）加 RSM，或给它们更大的权重。
- 代码链接已经填了。提交前记得邀请 CA 和 TA 进 GitHub repo。

## 7. Related work 要补的一段

现在只有 TS-Whisper、SQ-Whisper、x-vector 和 LoRA。建议补一段"训练目标"方面的工作，并说清楚
RSM 和它们的区别。以下是候选，**每一条都要先找到原文核对作者、年份、会议，再加进 references.bib**：

- Kanda et al., "Auxiliary Interference Speaker Loss for Target-Speaker Speech Recognition",
  Interspeech 2019：同样利用干扰说话人的信息来训练 TS-ASR，和我们最接近，最值得引用和比较。
- Delcroix et al., SpeakerBeam 系列（例如 ICASSP 2018 的 target speaker extraction and
  recognition）：经典的用说话人特征做 target speaker 提取和识别的方法。
- Welleck et al., "Neural Text Generation with Unlikelihood Training", ICLR 2020：直接压低
  不想要的输出的概率，可以和 RSM 的 hinge 对比。
- triplet 或 margin 类损失（例如 FaceNet，Schroff et al., CVPR 2015）：RSM 的 margin 形式来源。

区别可以从这个角度写：上面这些方法要么在说话人表示上做对比，要么压低某个输出的概率；RSM 比较的是
同一个目标转写在真实说话人特征和交换后的特征下的得分。

还有一个 `[CHECK]`：对照原论文核对 Related work 里对 TS-Whisper 和 SQ-Whisper 的描述。

## 8. 提交前检查清单

- [ ] 所有 `[TEAM]`、`[CHECK]` 都处理掉（在 Overleaf 里搜索）。
- [ ] 正文不超过 5 页（Conclusion 在第 5 页内结束）。
- [ ] 文中提到的每个表都有引用（Table~\ref{...}），每个数字都能在 WORKPLAN 或日志里找到。
- [ ] Contributions 和 AI Disclosure 三个人都确认过。
- [ ] 邀请 CA 和 TA 进 GitHub repo。
