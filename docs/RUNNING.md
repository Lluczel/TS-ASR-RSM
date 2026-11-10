# 在 FarmShare 和 Google Colab 上运行（仅供参考）

- **FarmShare**：用于正式实验。存储是持久的，任务通过 Slurm 提交，关掉电脑后任务照常运行。
- **Colab**：用于快速试验和小规模实验。会话断开后机器会被清空，所有需要保留的文件都必须存到 Google Drive。

代码以 `main` 分支为准。仓库是私有的：在 FarmShare 上用 SSH key 访问 GitHub，在 Colab 上用 token 访问。

## A. FarmShare

FarmShare 上各个位置的用途（[官方文档](https://docs.farmshare.stanford.edu/)）：

| 位置 | 说明 | 用途 |
|---|---|---|
| 本地电脑 | 终端或浏览器 | `ssh`、OnDemand、把结果拷回本地 |
| 登录节点（`rice-*`） | `ssh` 登录后所在的节点；多人共用，没有 GPU | 编辑文件、`git`、安装环境、下载数据、`sbatch` 提交任务 |
| 计算节点（GPU 节点为 `oat-*`） | 只能通过 Slurm 使用 | 训练和评测 |
| `~`（home，50 GB，有备份） | 持久保存 | 代码、venv、`exp/` 实验结果 |
| `/scratch/users/$USER` | 空间大；90 天未访问的文件会被清除 | 数据集（可以重新生成） |

### A1. 登录

```bash
ssh <sunetid>@login.farmshare.stanford.edu      # SUNet 密码 + Duo；不支持 SSH key 登录
```

也可以用浏览器：<https://ondemand.farmshare.stanford.edu/> → Clusters → *FarmShare Shell Access*。
第一次使用任何 OnDemand 应用之前，必须先用这种方式登录一次 shell，否则任务会报 "Invalid account or account/partition combination"。

`login.farmshare` 每次可能分配到不同的 `rice-*` 节点。tmux 会话只存在于创建它的那个节点上，要接回会话时，先 `ssh rice-XX` 到对应节点。

下载等耗时较长的操作要在 `tmux` 里运行，这样连接断开后不会中断，详见 A10。

### A2. 获取代码（只需一次）

```bash
ssh-keygen -t ed25519 -C "farmshare"   # 一路回车使用默认设置
cat ~/.ssh/id_ed25519.pub              # 把输出添加到 GitHub → Settings → SSH and GPG keys
git clone git@github.com:Lluczel/TS-ASR-RSM.git ~/TS-ASR-RSM
cd ~/TS-ASR-RSM
```

之后用 `git pull` 更新代码。Slurm 任务在**开始运行时**才读取代码，所以排队期间执行 `git pull`，任务会用到新代码。
要对比的几个实验（例如 baseline 和 RSM）应当用同一版代码运行。

### A3. Python 环境（只需一次）

FarmShare 推荐使用 `uv`，但它不一定在 `PATH` 里。FarmShare 上没有 `sudo`，也不能用 `snap`。可以用以下任一方式在不需要 root 的情况下获取 uv：

```bash
module spider uv && module load uv                    # 如果 FarmShare 提供 uv 模块
curl -LsSf https://astral.sh/uv/install.sh | sh       # 否则安装到 ~/.local/bin（注意必须加 | sh）
source ~/.local/bin/env
```

如果 `curl` 安装失败，可以先建一个小 venv，用 pip 安装 uv：

```bash
python3 -m venv ~/.uv-tool && ~/.uv-tool/bin/pip install uv
mkdir -p ~/.local/bin && ln -sf ~/.uv-tool/bin/uv ~/.local/bin/uv && export PATH="$HOME/.local/bin:$PATH"
```

创建项目环境。Python 固定用 3.11，因为 PyTorch 对最新版 Python 的支持通常会滞后。
venv 路径必须是 `~/venvs/tsasr`，因为 sbatch 脚本会激活这个路径。

```bash
cd ~/TS-ASR-RSM
uv venv --seed --python 3.11 ~/venvs/tsasr      # --seed 会在 venv 里装上 pip
source ~/venvs/tsasr/bin/activate
uv pip install -r requirements.txt
python -c "import torch, whisper; print(torch.__version__)"    # 检查安装是否成功
```

如果不用 uv，也可以用系统自带的 Python 3.12：

```bash
python3 -m venv ~/venvs/tsasr && source ~/venvs/tsasr/bin/activate && pip install -r requirements.txt
```

Linux 上默认的 `torch` wheel 自带 CUDA，在 GPU 节点上可以直接使用。

> 如果出现 `error: externally-managed-environment`，说明当前的 `pip` 是系统 Python 的 pip（Ubuntu 24.04 的 PEP 668 限制）。
> 通常是因为 venv 里没有 pip。改用 `uv pip install ...`，或者用 `--seed` 重建 venv。不要加 `--break-system-packages`。

### A4. 数据（只需一次，在登录节点的 tmux 里运行，约 1–3 小时）

```bash
source ~/venvs/tsasr/bin/activate && cd ~/TS-ASR-RSM
./scripts/farmshare/prepare_data.sh               # 1000 train / 500 dev / 3000 test 个混音
NTRAIN=5000 ./scripts/farmshare/prepare_data.sh   # 以后需要更大的训练集时再运行
```

- 数据写入 `/scratch/users/$USER/tsasr-data`：约 7 GB 的 LibriSpeech，加上生成的混音。
- 耗时主要取决于从 openslr.org 下载的网速。中断后重新运行即可：已完成的部分会跳过，未下载完的文件会续传。
- 脚本还会把 Whisper-small 的权重缓存到 `~/.cache/whisper`，GPU 任务运行时就不用再下载。
- 运行结束时会打印三个 manifest 的行数。每个混音对应两条 query，所以行数应为 2000、1000、6000。
- 传输大量数据时，建议使用数据传输节点：`ssh dtn.farmshare.stanford.edu`。

### A5. 检查 GPU（交互式，约 5 分钟）

```bash
sinfo -p gpu -o "%N %G %l"        # GPU 节点、GPU 型号和数量、该分区允许的最长运行时间
salloc -p gpu -q gpu -G 1 -c 4 --mem=32G -t 00:30:00
nvidia-smi                        # 此时已在 GPU 节点上
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
exit                              # 释放 GPU，否则会一直占用配额
```

如果 GPU 是 A100、H100、L4、L40S 或 RTX 30xx/40xx（支持 bf16），在下面的训练命令里加 `EXTRA=--amp`，可以提速。
如果 `salloc` 被拒绝，用 `sacctmgr show assoc user=$USER format=account,partition,qos` 查看你可以使用的账户、分区和 QOS。

### A6. 冒烟测试（几分钟，加上排队时间）

```bash
cd ~/TS-ASR-RSM && mkdir -p logs
sbatch -t 00:15:00 --export=ALL,NAME=smoke,LAMBDA=0.3,EPOCHS=1,EXTRA="--amp --max_steps 50 --max_dev 20" \
  scripts/farmshare/train.sbatch
squeue -u $USER                          # 状态 PD = 排队，R = 运行中
tail -f logs/tsasr-train-<jobid>.out     # 任务开始运行后才会生成日志文件
```

日志最后会输出一行包含 `dev_corpus_wer` 的 JSON，说明流程已经跑通。只训练了 50 步，所以 WER 约 70%、`dev_confusion_rate` 约 0.5 都是正常的。
如果要重新跑冒烟测试，先 `rm -rf exp/smoke`。否则 `--resume` 会认为训练已经完成，直接跳过。

### A7. 正式训练

在 L40S 上，RSM 稳定运行时约 13 步/秒。1k 混音的一个 epoch 是 2000 步，约 2.5 分钟；10 个 epoch 约半小时。
`train.sbatch` 默认的时间上限是 8 小时，这远超实际需要，而上限越短排队越快，所以建议用 `-t` 指定：

| 规模 | 建议的 `-t` |
|---|---|
| 1k 混音，10 个 epoch | `01:00:00` |
| 1k 混音，3 个 epoch（参数扫描） | `00:30:00` |
| 5k 混音，10 个 epoch | `03:00:00` |

```bash
sbatch -t 01:00:00 --export=ALL,NAME=baseline_1k,LAMBDA=0,EXTRA=--amp scripts/farmshare/train.sbatch
sbatch -t 01:00:00 --export=ALL,NAME=rsm_l0.3_m0.5_1k,LAMBDA=0.3,MARGIN=0.5,EXTRA=--amp scripts/farmshare/train.sbatch
```

每个 epoch 结束时，程序会：

- 保存 `exp/<NAME>/epoch<N>.pt`，并更新 `last.pt`；
- 在前 400 条 dev query 上解码一次，把 dev WER 和 confusion rate 追加到 `exp/<NAME>/epochs.jsonl`；
- 每一步的 CE、RSM 和 q_gap 记录在 `train_log.jsonl`。

如果任务因超时被终止，用同样的命令重新提交即可，`--resume` 会从最后一个完成的 epoch 继续。续跑后的数据顺序与一次跑完时完全相同。

λ/m 参数扫描：

```bash
for l in 0.1 0.3 1.0; do for m in 0.25 0.5 1.0; do
  sbatch -t 00:30:00 --export=ALL,NAME=pilot_l${l}_m${m},LAMBDA=$l,MARGIN=$m,EPOCHS=3,EXTRA=--amp \
    scripts/farmshare/train.sbatch
done; done
```

更大的训练集要配合 `NTRAIN` 使用，例如 `NTRAIN=5000`，前提是 A4 已经生成了 `train-5000.jsonl`。

### A8. 评测

checkpoint 只能根据 `epochs.jsonl` 里的 `dev_corpus_wer` 来选，**不能看 test 的结果**。查看 dev WER 最低的 epoch：

```bash
python -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1])]; b=min(r,key=lambda x:x['dev_corpus_wer']); print('epoch', b['epoch'], b)" \
  exp/baseline_1k/epochs.jsonl
```

**dev 集完整评测**（Milestone 的 Table 1）。用 `SPLIT` 指定 manifest，输出写到 `exp/<NAME>/<SPLIT>.jsonl`，日志末尾会打印汇总指标：

```bash
sbatch -t 00:30:00 --export=ALL,NAME=baseline_1k,CKPT=epoch9.pt,SPLIT=dev-500 scripts/farmshare/eval.sbatch
sbatch -t 00:30:00 --export=ALL,NAME=rsm_l0.3_m0.5_1k,CKPT=epoch9.pt,SPLIT=dev-500 scripts/farmshare/eval.sbatch
```

**zero-shot**（不加载 checkpoint）。`eval.sbatch` 要求提供 `CKPT`，所以 zero-shot 用 `srun` 直接运行：

```bash
mkdir -p exp/zeroshot && source ~/venvs/tsasr/bin/activate
srun -p gpu -q gpu -G 1 -c 4 --mem=32G -t 00:20:00 \
  python evaluate.py --manifest /scratch/users/$USER/tsasr-data/manifests/dev-500.jsonl --out exp/zeroshot/dev-500.jsonl
```

**test 集**：每个最终系统只运行一次。`SPLIT` 默认就是 `test-3000`。

```bash
sbatch --export=ALL,NAME=baseline_1k,CKPT=epoch9.pt scripts/farmshare/eval.sbatch
sbatch --export=ALL,NAME=rsm_l0.3_m0.5_1k,CKPT=epoch9.pt scripts/farmshare/eval.sbatch
python compare.py exp/baseline_1k/test-3000.jsonl exp/rsm_l0.3_m0.5_1k/test-3000.jsonl   # 在登录节点运行，只用 CPU
```

上面例子里的 `epoch9.pt` 要换成你实际选出的 epoch。

### A9. 把结果拷回本地

在本地电脑上运行：

```bash
rsync -av <sunetid>@login.farmshare.stanford.edu:TS-ASR-RSM/exp/ ./exp/ --exclude '*.pt'
```

也可以通过 OnDemand 的 Files 应用下载。

### A10. 常用命令

**Slurm 任务管理**

| 命令 | 作用 |
|---|---|
| `squeue -u $USER` | 查看自己的任务。`ST` 列：`PD` 排队，`R` 运行，`CG` 正在结束 |
| `squeue -u $USER --start` | 查看排队任务的预计开始时间（仅供参考） |
| `scontrol show job <jobid>` | 查看任务详情：`Reason`（排队原因）、`TimeLimit`、`StartTime` 等 |
| `sprio -j <jobid>` | 查看任务优先级的组成 |
| `sacct -u $USER -S today --format=JobID,JobName%20,State,Elapsed,ExitCode` | 查看今天所有任务，包括已结束的 |
| `sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode` | 查看某个任务的最终状态、耗时和内存峰值 |
| `scancel <jobid>` | 取消一个任务 |
| `scancel -u $USER` | 取消自己的全部任务 |
| `scancel -u $USER -t PD` | 只取消还在排队的任务 |
| `sinfo -p gpu -o "%N %G %t %l"` | GPU 节点、GPU 型号、节点状态（`idle` 空闲，`mix`/`alloc` 已被占用）、时间上限 |
| `squeue -p gpu -t PD \| head` | 查看 GPU 分区的排队情况 |

常见的排队原因（`squeue` 的 `NODELIST(REASON)` 列）：

| 原因 | 含义 |
|---|---|
| `Priority` | 前面有优先级更高的任务。缩短 `-t` 可以提高被插空调度（backfill）的机会 |
| `Resources` | 当前没有满足要求的空闲资源 |
| `QOSMaxGRESPerUser` 等 `QOS*` | 已达到个人配额上限，例如已有任务在占用 GPU |

**日志和结果**

| 命令 | 作用 |
|---|---|
| `tail -f logs/tsasr-train-<jobid>.out` | 实时查看训练日志（`Ctrl-C` 只是退出查看，不影响任务） |
| `cat exp/<NAME>/epochs.jsonl` | 每个 epoch 的 dev 指标 |
| `ls exp/<NAME>` | 查看已保存的 checkpoint |

**tmux**

| 命令 | 作用 |
|---|---|
| `tmux new -s tsasr` | 新建名为 `tsasr` 的会话 |
| `Ctrl-b d` | 暂时离开会话，里面的程序继续运行 |
| `tmux attach -t tsasr` | 重新进入会话（要在创建会话的那个 `rice-*` 节点上运行） |
| `tmux ls` | 列出当前节点上的会话 |

### A11. 常见问题

| 现象 | 原因和处理 |
|---|---|
| `curl ... install.sh` 运行后只输出一段脚本 | 漏了 `\| sh`，见 A3 |
| `error: externally-managed-environment` | venv 里没有 pip，见 A3 末尾的说明 |
| 提交后 `logs/` 里找不到日志文件 | 任务还在排队（`PD`），开始运行后才会生成日志 |
| 任务一直 `PD (Priority)` | GPU 正被他人占用。缩短 `-t`，用 `sinfo` 查看是否有空闲节点 |
| `already completed N epochs` | 这个 `NAME` 的实验已经跑完。要重跑，先删除 `exp/<NAME>` |
| `salloc` 结束后忘记 `exit` | 会一直占用 GPU 配额，也会降低你后续任务的优先级 |
| 训练正常，之后报 `FileNotFoundError: .../xvec/.../*.npy` 或找不到 wav | `/scratch` 会删除 90 天内未修改的文件；旧版 `download_data.sh` 解压时保留了压缩包里的旧时间戳，导致文件被立即清除。`git pull` 后删除缺失的目录（如 `$DATA/xvec`）并重新运行 `download_data.sh` |

## B. Google Colab

所有步骤都在 [`notebooks/colab_train.ipynb`](../notebooks/colab_train.ipynb) 里完成。
Colab 会话结束后机器会被清空，所以需要保留的文件都存在 Google Drive 的 `MyDrive/ts-asr-rsm/` 下：数据 tar 包、各个实验目录、dev/test 的输出。
数据只需在便宜的 CPU 运行时上准备一次，之后每次使用 GPU 时只需解压 tar 包，然后训练。

| notebook 中的节 | 内容 | 运行时 | 耗时 |
|---|---|---|---|
| 0. Setup | 检查 GPU（同时决定是否加 `--amp`）、挂载 Drive、克隆 `main` 分支、安装依赖 | 任意 | 约 2 分钟 |
| 1. Settings | 路径和数据规模（1000 / 500 / 3000 个混音） | 任意 | – |
| 2. Data | 第一次：下载并生成混音，打包存到 Drive；之后：解压 tar 包 | 第一次用 CPU | 第一次 1–2 小时，之后几分钟 |
| 3. Smoke test | 50 步 RSM 训练和 20 条 dev query 解码 | GPU | 几分钟 |
| 4. Zero-shot | 用未训练的模型评测完整 dev 集 | GPU | 约 5 分钟 |
| 5. Train | 依次训练 baseline（λ = 0）和 RSM（λ = 0.3，m = 0.5），各 10 个 epoch，带 `--resume` | GPU | 见 B5 |
| 6. Dev results | 选出每个实验的最佳 epoch，输出 Milestone 的结果表 | GPU | 约 10 分钟 |
| 7. Test set | 只用于最终系统；默认关闭（`RUN_TEST = False`） | GPU | 约 10 分钟 |

### B1. 一次性准备（约 10 分钟）

1. **GitHub token**：GitHub → Settings → Developer settings → Personal access tokens → *Fine-grained tokens* → Generate new token。
   *Repository access* 选 *Only select repositories* → `TS-ASR-RSM`；*Permissions → Contents* 选 *Read-only*。
   有效期要覆盖整个项目周期。生成后复制 token。
   fine-grained token 只能访问创建者本人名下的仓库。仓库协作者需要改用 *classic* token（勾选 `repo` 权限），或者请仓库所有者提供 token。
2. **打开 notebook**：<https://colab.research.google.com> → File → Open notebook → *GitHub* 标签页，勾选 *Include private repos* 并完成授权。
   依次选择仓库 `Lluczel/TS-ASR-RSM`、分支 `main`、文件 `notebooks/colab_train.ipynb`。
   然后选 File → *Save a copy in Drive*，以后可以直接从 Drive 打开。
3. **保存 token**：在 notebook 左侧栏点钥匙图标 → *Add new secret*。名称填 `GH_TOKEN`，值填 token，并打开 *Notebook access*。
4. **Drive 空间**：数据 tar 包约 2–3 GB，每个实验的 checkpoint 约 40 MB，至少要留 5 GB 空闲空间。

notebook 克隆的是第 0 节 `BRANCH` 变量指定的分支（`main`），所以代码修改要先 push 到 `main`，Colab 上才能用到。

### B2. 准备数据（只需一次，CPU 运行时，约 1–2 小时）

1. Runtime → Change runtime type → **CPU**。准备数据不需要 GPU，CPU 运行时几乎不消耗 compute units。
2. Runtime → **Run all**，在弹出的窗口中允许访问 Google Drive。
3. 第 2 节会下载约 7 GB 的 LibriSpeech、生成混音、缓存 Whisper 权重。完成时会输出：
   - `Saved /content/drive/MyDrive/ts-asr-rsm/data_cache_1000_500_3000.tar`；
   - 三个 manifest 的行数：train 2000、dev 1000、test 6000 条 query；
   - 最长混音的时长，必须不超过 29.98 秒。
4. 随后第 3 节会报错 `Switch to a GPU runtime` 并停止，这是预期行为。

如果下载过程中会话断开，重新 Run all 即可。由于机器已被清空，下载会从头开始。
如果 x-vector 下载失败并提示 Google Drive 配额限制（"Too many users have viewed or downloaded this file"），等一段时间后重新 Run all。

### B3. 运行实验（GPU 运行时）

1. Runtime → Change runtime type → **GPU**。优先选 **L4** 或 **A100**：它们支持 bf16，notebook 会自动加 `--amp`。
   T4 也可以用，但不加 `--amp`，速度明显更慢（见 B5）。第一个单元格会输出分配到的 GPU 型号，以及 AMP 是否开启。
2. Runtime → **Run all**。notebook 会依次：
   - 解压数据 tar 包（几分钟）；
   - 运行冒烟测试，最后必须输出一行包含 `dev_corpus_wer` 的 JSON。只训练 50 步，所以 WER 约 70%、`dev_confusion_rate` 约 0.5 都是正常的；
   - 用未训练的模型解码 dev 集（zero-shot）；
   - 依次训练 baseline 和 RSM。每个 epoch 结束时输出一行 JSON，包含前 400 条 dev query 上的 `dev_corpus_wer` 和 `dev_confusion_rate`，并把 `epochN.pt` 存到 Drive；
   - 输出 dev 结果表（第 6 节）。
3. 运行期间保持浏览器标签页打开，电脑不要休眠。没有 Colab Pro+ 时，关闭标签页或电脑休眠都会导致会话结束。
4. **断开后**重新连接并 Run all：数据会从 Drive 重新解压，冒烟测试很快，zero-shot 已有结果时会跳过，训练从最后一个完成的 epoch 继续。
   续跑后的数据顺序与一次跑完时完全相同，最多只损失正在进行的那个 epoch。

### B4. Milestone 结果

第 6 节为每个系统输出一行，可以直接填进 Table 1：

| 行 | 数据来源 |
|---|---|
| Zero-shot (untrained) | `exp/zeroshot/dev-500.jsonl` |
| Baseline (λ = 0), epoch N | `exp/baseline_1k/dev-500-epochN.jsonl` |
| + RSM (λ = 0.3, m = 0.5), epoch N | `exp/rsm_l0.3_m0.5_1k/dev-500-epochN.jsonl` |

- **Dev WER (%)** 是 corpus WER，也就是报告的主要指标；*Mean utt. WER* 是 TS-Whisper 论文使用的指标；*Dev confusion (%)* 是说话人混淆率。
- 最佳 epoch 是按前 400 条 dev query（200 个混音）上的 `dev_corpus_wer` 选出的，表中的数字则是在全部 1000 条 dev query（500 个混音）上解码得到的。报告中两点都要写明。
- 结果表上方的逐 epoch 表格就是学习曲线，其中 `train_seconds` 是 GPU 训练时间。要同时记录使用的 GPU 型号。
- 所有文件都在 Google Drive 的 `MyDrive/ts-asr-rsm/exp/` 下，可以直接下载，也可以在之后的会话中继续使用。
- 这里的 λ = 0.3、m = 0.5 是预先设定的，没有经过调参。Milestone 中要说明这一点；只用 dev 集的参数扫描在之后进行。

### B5. 耗时和 compute units

目前唯一实测的速度来自 FarmShare 的 L40S：RSM 稳定运行时约 13 步/秒。
每个 epoch 结束时显示的速度包含启动时间，会偏低，所以要看 epoch 进行中进度条显示的速度。
下表中其他 GPU 的数据都是估计值，请在训练开始后的几分钟内对照进度条核实。

| GPU | RSM，1k 混音的 1 个 epoch（2000 步） | baseline + RSM，各 10 个 epoch |
|---|---|---|
| L40S（FarmShare 实测） | 约 2.5 分钟 | 约 45 分钟 |
| A100 | 与 L40S 接近 | 约 45 分钟–1 小时 |
| L4 | 约 5–8 分钟 | 约 1.5–2.5 小时 |
| T4（不支持 bf16） | 约 10–20 分钟 | 约 3–6 小时 |

baseline 每步做一次前向计算，RSM 做两次，所以 baseline 的每个 epoch 会快一些。
每小时消耗多少 compute units 取决于 GPU 型号，并且会变化；连上 GPU 后，Colab 的资源面板会显示当前的消耗速率。
按 2026 年底的费率，整套 Milestone 实验（数据、冒烟测试、zero-shot、两个实验、dev 结果表）在 L4 或 T4 上大约消耗 5–20 个 units。
5k–10k 混音、多个种子的最终实验所需的计算量要大得多，应在 FarmShare 或 AWS 上运行。

### B6. 常见问题

| 现象 | 处理方法 |
|---|---|
| `GH_TOKEN` 报 `SecretNotFoundError` 或 `NotebookAccessError` | 添加 secret（B1 第 3 步），并打开 *Notebook access* |
| `git clone` 报 403 或 "not found" | token 已过期，或没有访问该仓库的权限（见 B1 第 1 步） |
| 第 2 节报 `AssertionError: ... is missing` | 数据准备失败。往上找到第一个报错，处理后重新 Run all |
| 报 `Switch to a GPU runtime` | 当前是 CPU 运行时，按 B3 第 1 步切换 |
| `already completed 10 epochs` | 该实验已经完成。要从头重新训练，删除 `MyDrive/ts-asr-rsm/exp/` 下对应的目录 |
| Drive 空间不足 | 删除旧的实验目录，或不再使用的数据规模对应的 tar 包 |

免费版 Colab 只提供 T4，有使用时长限制，空闲几小时或连续使用约 12 小时后会断开。
