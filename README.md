# MemoryCard 使用指南

在仓库根目录执行以下命令。官方环境建议使用 Linux 或 WSL 和 Python 3.11。两个环境各用一个虚拟环境，各自采集轨迹、构建记忆库和评测。

## 1. 安装和准备数据

**ALFWorld**

```bash
python3.11 -m venv "$HOME/.venvs/memorycard-alf"
source "$HOME/.venvs/memorycard-alf/bin/activate"
python -m pip install -r requirements/alfworld.txt
export ALFWORLD_DATA="$HOME/.cache/alfworld"
alfworld-download
```

已有数据时，把 `ALFWORLD_DATA` 指向包含 `json_2.1.1/` 和 `logic/` 的目录，跳过下载。

**AppWorld**

```bash
python3.11 -m venv "$HOME/.venvs/memorycard-app"
source "$HOME/.venvs/memorycard-app/bin/activate"
python -m pip install -r requirements/appworld.txt
appworld install
export APPWORLD_ROOT="$HOME/appworld"
```

将 `APPWORLD_ROOT` 改为本地官方数据根目录。确认其中有 `data/datasets/`、`data/tasks/`、`data/base_dbs/` 和 `data/api_docs/`。仓库的 `data/tasks/` 只包含任务清单。

两个安装命令均会自动安装 `requirements/common.txt` 中的公共依赖。每次打开新终端，重新激活对应环境并设置数据路径。

## 2. 设置模型

在 Bash 中输入密钥，输入时不会回显。

```bash
read -rsp "DeepSeek API key: " DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
echo
```

在 [公共配置](configs/common.yaml) 确认接口地址和模型名。默认模型别名为 `deepseek-flash`，如服务端使用其他名称，请在采集前修改。采集、建库和评测均会调用模型并产生费用。

## 3. 采集与建库

在对应环境中选择一组命令。完整采集对每个训练任务独立执行 D、P、V 各一次。ALFWorld 有 3,553 个训练任务，AppWorld 有 90 个。可用 `--workers 4` 并行执行，默认单进程。

**ALFWorld**

```bash
python collect_memorycard.py alfworld
python build_memorycard.py alfworld
```

**AppWorld**

```bash
python collect_memorycard.py appworld
python build_memorycard.py appworld
```

默认输出在 `data/memorycard/<环境名>/` 下。`runs.json` 记录三组轨迹的本地路径，`bank.json` 是评测时加载的冻结记忆库。`bank.work/` 保存建库进度和每题的候选卡片、引用、编辑记录及跳过原因。三组中任一组遇到基础设施错误时，该题不参与建库。

如需先控制费用，可限制训练任务数，并用独立路径保存小规模运行。以下命令只采集前 10 题，再评测两个任务。

```bash
python collect_memorycard.py alfworld --limit 10 --output data/memorycard/small/runs.json
python build_memorycard.py alfworld --runs data/memorycard/small/runs.json --output data/memorycard/small/bank.json
python run_alfworld.py smoke --seed-file data/memorycard/small/bank.json
```

已有索引或记忆库不会被覆盖。需要重新建库时，指定新的 `--output`，再通过 `--seed-file` 加载对应文件。

## 4. 评测与查看结果

每个任务由 N 独立执行一次。默认在开始时使用 BM25 检索最多 3 张同环境卡片。可在 [ALFWorld 评测配置](configs/experiments/alfworld_memorycard_eval.yaml) 或 [AppWorld 评测配置](configs/experiments/appworld_memorycard_eval.yaml) 调整 `top_k`、注入字符上限 `max_chars` 和 `seed_file`。

```bash
# ALFWorld Seen / Unseen
python run_alfworld.py full --split eval_in_distribution
python run_alfworld.py full --split eval_out_of_distribution

# AppWorld Normal / Challenge
python run_appworld.py full --split test_normal
python run_appworld.py full --split test_challenge
```

如需指定任务，从 [任务清单](data/tasks/) 复制对应的任务 ID。

```bash
python run_appworld.py tasks --split test_normal --task-id TASK_ID
```

命令结束时输出运行目录，默认在 `data/runs/<日期>/` 下。

| 文件 | 用途 |
| --- | --- |
| `summary.json` | 查看 `metrics.SR` 或 `metrics.TGC`、`metrics.SGC`（百分比），以及 `mean_online_tokens` 和 `avg_steps` |
| `episodes.jsonl` | 查看每题的成败和终止原因 |
| `steps.jsonl` | 查看每步动作、观察和注入的卡片 |
| `reflections.jsonl` | 查看每题检索到的卡片 ID 和实际注入的 ID |
| `memory.seed.json` | 查看本次评测使用的记忆库快照 |

分组指标只覆盖本次选中的任务。报告完整场景完成率时请运行 `full`，并确认 `metrics.coverage` 为 1。运行记录可能包含任务信息，分享前请检查内容。

## 5. 恢复进度

- 采集中断后，使用原参数加 `--resume`，例如 `python collect_memorycard.py alfworld --resume`。会复用索引中已完成的策略，重新运行未登记的策略。若第一次策略尚未完成且没有索引，直接重跑原命令。
- 建库中断后，保持输入和输出路径不变，重新执行原建库命令。程序检查来源与建库代码指纹后，从最近完成的任务继续。
- 评测中断后，使用 `python run_alfworld.py --resume 运行目录` 或 `python run_appworld.py --resume 运行目录`。恢复时使用原配置、任务清单和记忆库快照。
