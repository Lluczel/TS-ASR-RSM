# Running on FarmShare and Google Colab

Use **FarmShare** for the real experiments: persistent storage, batch jobs that run while your laptop is off.
Use **Colab** for quick tries; sessions disconnect and local disk is wiped, so keep results in Google Drive.

The repo is private, so both places need GitHub access (SSH key on FarmShare, a token on Colab).

## A. FarmShare

Where things run on FarmShare ([official docs](https://docs.farmshare.stanford.edu/)):

| Place | What it is | Use it for |
|---|---|---|
| Your laptop | Terminal or browser | `ssh`, OnDemand, copying results back |
| Login node (`rice-*`) | Where `ssh` lands; shared, no GPU | Editing, `git`, installing, downloading data, `sbatch` |
| Compute node (GPU nodes are `oat`) | Reached only through Slurm | Training and evaluation |
| `~` (home, 50 GB, backed up) | Persistent | Code, venv, `exp/` results |
| `/scratch/users/$USER` | Large; files untouched for 90 days are purged | Datasets (re-creatable) |

### A1. Log in
```bash
ssh <sunetid>@login.farmshare.stanford.edu      # SUNet password + Duo; SSH keys are not accepted
```
Alternatively use the browser: <https://ondemand.farmshare.stanford.edu/> → Clusters → *FarmShare Shell Access*.
Do this shell login once before starting any OnDemand app, or jobs fail with "Invalid account or account/partition combination".

Long downloads should survive a dropped connection, so run them inside `tmux`
(`tmux new -s tsasr`; detach with `Ctrl-b d`; reattach with `tmux attach -t tsasr`).

### A2. Get the code (once)
```bash
ssh-keygen -t ed25519 -C "farmshare"   # press Enter for defaults
cat ~/.ssh/id_ed25519.pub              # add it at GitHub → Settings → SSH and GPG keys
git clone git@github.com:Lluczel/TS-ASR-RSM.git ~/TS-ASR-RSM
cd ~/TS-ASR-RSM
```
Later, run `git pull` to get updates.

### A3. Python environment (once)
FarmShare recommends `uv`, but it may not be on your `PATH`. You cannot use `sudo` or `snap` there.
Get uv in one of these ways, without root:
```bash
module spider uv && module load uv                 # if FarmShare provides a uv module
# otherwise install it into ~/.local/bin:
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
```
Then create the environment. Pin Python 3.11, because PyTorch wheels lag the newest Python release.
```bash
uv venv --python 3.11 ~/venvs/tsasr
source ~/venvs/tsasr/bin/activate
uv pip install -r requirements.txt
```
If uv is unavailable, the system Python 3.12 works too. Keep the path `~/venvs/tsasr`, because the sbatch scripts activate the venv there.
```bash
python3 -m venv ~/venvs/tsasr && source ~/venvs/tsasr/bin/activate && pip install -r requirements.txt
```
Check the install: `python -c "import torch, whisper; print(torch.__version__)"`.
The default Linux `torch` wheel includes CUDA, so it works on the GPU nodes.

### A4. Data (once, about 1–2 h, on the login node inside tmux)
```bash
source ~/venvs/tsasr/bin/activate && cd ~/TS-ASR-RSM
./scripts/farmshare/prepare_data.sh            # 1000 train / 500 dev / 3000 test mixtures
# later, a bigger training set:
NTRAIN=5000 ./scripts/farmshare/prepare_data.sh
```
This writes about 7 GB of LibriSpeech plus the generated mixtures to `/scratch/users/$USER/tsasr-data`.
It also caches the Whisper-small weights in `~/.cache/whisper`.
For very large transfers, `ssh dtn.farmshare.stanford.edu` (the data transfer node) is preferred.

### A5. Check the GPU (interactive, about 5 min)
```bash
sinfo -p gpu -o "%N %G %l"        # GPU nodes, GPU type/count, max job time on this partition
salloc -p gpu -q gpu -G 1 -c 4 --mem=32G -t 00:30:00
nvidia-smi                        # now running on a GPU node
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
exit                              # release the GPU
```
If `nvidia-smi` shows an A100, L4, H100 or RTX 30xx/40xx GPU, add `EXTRA=--amp` (bf16) to the training jobs below for speed.
If `salloc` is rejected, run `sacctmgr show assoc user=$USER format=account,partition,qos` to see what you may use.

### A6. Smoke test (about 15 min)
```bash
cd ~/TS-ASR-RSM && mkdir -p logs
sbatch -t 00:30:00 --export=ALL,NAME=smoke,LAMBDA=0.3,EPOCHS=1,EXTRA="--max_steps 50 --max_dev 20" \
  scripts/farmshare/train.sbatch
squeue -u $USER                    # PD = waiting, R = running
tail -f logs/tsasr-train-<jobid>.out
```

### A7. Real runs
```bash
sbatch --export=ALL,NAME=baseline_1k,LAMBDA=0 scripts/farmshare/train.sbatch
sbatch --export=ALL,NAME=rsm_l0.3_m0.5_1k,LAMBDA=0.3,MARGIN=0.5 scripts/farmshare/train.sbatch
```
Each epoch writes `exp/<NAME>/epoch<N>.pt`, appends to `exp/<NAME>/epochs.jsonl` (dev WER and confusion) and `train_log.jsonl`, and updates `last.pt`.
If a job hits its time limit, submit the same command again; `--resume` continues from the last finished epoch.
To request a longer limit, use `-t` up to the `%l` value from `sinfo`.

For the λ/m pilot, loop over values:
```bash
for l in 0.1 0.3 1.0; do for m in 0.25 0.5 1.0; do
  sbatch --export=ALL,NAME=pilot_l${l}_m${m},LAMBDA=$l,MARGIN=$m,EPOCHS=3 scripts/farmshare/train.sbatch
done; done
```
To cancel a job, run `scancel <jobid>`.

### A8. Evaluate and compare
Pick each run's checkpoint by best `dev_corpus_wer` in `epochs.jsonl` (never by test).
```bash
sbatch --export=ALL,NAME=baseline_1k,CKPT=epoch9.pt scripts/farmshare/eval.sbatch
sbatch --export=ALL,NAME=rsm_l0.3_m0.5_1k,CKPT=epoch9.pt scripts/farmshare/eval.sbatch
python compare.py exp/baseline_1k/test-3000.jsonl exp/rsm_l0.3_m0.5_1k/test-3000.jsonl   # on the login node, CPU only
```

### A9. Copy results to your laptop
Run this on your laptop:
```bash
rsync -av <sunetid>@login.farmshare.stanford.edu:TS-ASR-RSM/exp/ ./exp/ --exclude '*.pt'
```
Or download them through the OnDemand Files app.

## B. Google Colab

Open [`notebooks/colab_train.ipynb`](../notebooks/colab_train.ipynb) in Colab (File → Open notebook → GitHub tab, tick "Include private repos").
Set Runtime → Change runtime type → **GPU**, then run the cells from the top. The notebook:

1. Mounts Google Drive (`MyDrive/ts-asr-rsm` holds everything that must survive a disconnect).
2. Clones the repo using a GitHub token saved in Colab Secrets as `GH_TOKEN`.
   Create a fine-grained token with read-only *Contents* access to this repo.
3. On the first run, downloads the data and builds mixtures, then saves them to Drive as a tar.
   Later sessions only extract that tar.
4. Trains baseline and RSM with `--exp_dir` on Drive and `--resume`.
   After a disconnect, re-run all cells and training continues from the last epoch.
5. Evaluates and compares.

Free-tier Colab gives a T4, has usage caps, and can disconnect after a few hours idle or about 12 h total.
The T4 has no bf16, so do not pass `--amp` there; it is slower but fits.
Use Colab for smoke tests and small pilots; run the 5k–10k-mixture experiments on FarmShare.
