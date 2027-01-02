# A3 AI Training (Python)

这是 `docs/ai-training-design.md` 的 Python 参考实现，不是完整规则引擎。真实训练时，规则状态、合法动作和 cheating-free observation 应由现有 TypeScript 引擎导出，或由经过差分测试的 Python/Rust 模拟器实现。

## 目录

```text
training/
  a3_ai/
    schema.py     观察、动作、卡牌/玩家/动作特征布局
    features.py   单样本/批次编码、动作 mask、策略目标归一化
    model.py      实体 Transformer、动作编码器、分阶段策略头、价值/排名/奖励/信念头
    losses.py     policy/value/round_reward/step_reward/rank/belief/entropy 线性组合损失
    evaluate.py   加载 checkpoint 做离线与强度评估
    pimc.py       PIMC/MCTS 骨架，依赖 GameEnv 适配器
    selfplay_data.py  JSONL 读取与按阶段分组
    train.py      随机批次冒烟 / --data 真实数据 / --config 配置训练
    train_from_jsonl.py 真实自博弈 JSONL 的独立训练入口
    train_loop.py 配置驱动训练、verify、checkpoint、dashboard
    config.py     JSON 配置加载与校验
    verify.py     训练轮数/verify patience/LR reduce 控制器
    benchmark.py  离线 holdout benchmark
    strength_benchmark.py  调用 TS 对 heuristic 的强度 benchmark
    dashboard.py  无依赖 HTTP dashboard
    model_server.py 本地模型推理服务（给 TS benchmark 用）
    runtime.py     显存探测（mem_get_info）与训练单实例锁
  bridge/
    legalActions.ts  全阶段合法动作枚举与动作特征
    observation.ts   cheating-free Observation 特征导出
    selfplay.ts      使用现有 TS 规则引擎生成自博弈 JSONL
    searchSelfplay.ts rollout 搜索改进的自博弈（软目标，可超越教师）
    rollout.ts        确定化 + rollout 评估核心（基础策略可插拔：启发式 / 模型）
    searchPolicy.ts   推理侧搜索：模型策略选候选、rollout 期望得分做最终选择
    reward.ts        局面价值与一步收益标签
    modelClient.ts   模型服务 HTTP 客户端（动作裁剪、重试、argmax）
    harness.ts       模型座位与启发式座位同桌的对局逻辑
    teacher.ts       启发式教师的动作解析（推理侧与数据生成侧共用一份）
    gameLoop.ts      对局循环纯函数（行动座位 / 阶段 / 施加动作）
    cli.ts           命令行解析与搜索超参默认值（读 configs/search.defaults.json）
    benchmark.ts     模型 vs heuristic 强度 benchmark
    duel.ts          模型 A vs 模型 B 的直接配对 harness
    heuristicBaseline.ts 纯 heuristic 对照组（强度基线）
    tsconfig.json    独立 typecheck 配置（allowImportingTsExtensions）
  configs/
    search.defaults.json 推理侧搜索超参的唯一来源（rollouts/topK/priorWeight/maxActions）
    train.local.json 本机 RTX 4060 训练配置（CUDA + round/step reward）
    train.json       本地小步数配置
    train.server.json 服务器长训练配置
    train.server.lowmem.json 小内存服务器配置
    train.server.cli.json 纯命令行训练（不开放 dashboard/model 端口）
    train.server.tiny.json 极小内存诊断配置（20 步、batch=1）
    smoke.json       3 步端到端冒烟配置
    smoke.cli.json   3 步纯命令行冒烟配置
    smoke.local.json 5 步 CUDA/AMP 冒烟配置
    smoke.local.big.json 3 步 d256/6/batch32 GPU 显存测试
    smoke.local.first.json 20 步 CUDA 冒烟（首个 checkpoint 用，带动作数上限）
    train.local.first.json 首个可用 checkpoint 配置（batch=8、动作数上限 256）
  scripts/
    check_server_env.sh 服务器环境检查
    run_server_train.sh 生成数据并启动服务器训练
    serve_model.py      独立启动 checkpoint 模型服务（给强度对比用）
    compare_strength.py 模型 vs 启发式的配对强度对比
    eval_strength.py   起模型服务 + 跑 compare_strength + 收尾（可透传推理侧搜索参数）
    concat_jsonl.py    合并并行生成的数据分片
    measure_latency.py  推理延迟与峰值显存测量
    profile_tribute_latency.py 贡牌阶段耗时分解（传输 vs 推理）
    inspect_action_counts.py 各阶段合法动作数分布
    stress_model_server.py 用最大观测压测模型服务
    summarize_strength_runs.py 汇总多次强度对比结果
    run_strength_suite.py 800 局配对评估的分片并行执行（共用一个模型服务）
    compare_models.py    模型 vs 模型的直接配对与判定
    check_batching_consistency.py 合批推理与单请求推理的结果一致性检查
    measure_server_latency.py 模型服务 HTTP 往返延迟与耗时分解
    measure_throughput.py   模型服务在 N 个并发客户端下的吞吐
    measure_predict_latency.py 进程内推理延迟（不含 HTTP）
    port_utils.py       端口选择（Windows 会保留动态端口段，固定端口常被占用）
    server_utils.py     驱动脚本共享工具（模型服务生命周期、健康检查、计划解析、搜索默认值）
    diagnostics/
      analyze_weakness.py  策略/value/rank 头的只读体检
      analyze_strength.py  离线强度统计
      serve_policy_variant.py 可改策略偏置的诊断模型服务
  tests/
    test_model.py 形状、mask、softmax、反向传播测试
    test_features.py collate 向量化与旧实现逐元素等价测试
    test_pimc.py  PIMC 规划器冒烟测试
    test_training_controls.py 配置、split、verify 控制测试
```

## 安装

```bash
pip install -r training/requirements.txt
```

本机已检测到 RTX 4060 Laptop 8GB、i7-14650HX、16GB RAM；`train.local.json` 使用 CUDA。CUDA 13 对应安装：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
```

验证：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 运行

从项目根目录执行：

```bash
python -m training.a3_ai.train --steps 10 --batch-size 4 --actions 8
```

测试：

```bash
python -m unittest discover -s training/tests -t . -v
npx tsc -p training/bridge/tsconfig.json --noEmit
```

## 真实自博弈数据

用现有 TypeScript 规则引擎跑启发式 AI 自博弈，导出 JSONL：

```bash
npm run selfplay -- --matches 1 --target 5 --max-rounds 8 --max-samples 300 --out training/data/selfplay.jsonl
```

- `target=1` 只会打一局，通常没有贡牌/回牌/领回样本；
- 想覆盖 `return`/`pick`，用 `target=5` 或更高，让长局进入第二局及以后；
- `reveal` 样本只在有独食的局出现，数量天然较少；
- 当前策略目标是启发式 AI 的 one-hot 选择，用于打通数据链路；正式训练应替换为 PIMC/IS-MCTS 搜索访问分布。

用导出的数据做最小一步训练：

```bash
python -m training.a3_ai.train --data training/data/selfplay.jsonl --batch-size 8 --steps 1
```

`training/a3_ai/train_from_jsonl.py` 是同一逻辑的独立入口：

```bash
python -m training.a3_ai.train_from_jsonl --data training/data/selfplay.jsonl --batch-size 8 --steps 1
```

脚本会按 `play/return/pick/reveal` 分组，每组取一个小 batch，四个阶段共享一次优化器 step。输出示例：

```text
loaded samples: {'reveal': 1, 'play': 191, 'return': 5, 'pick': 13}
step 0001 total_loss=14.3168
  reveal: loss=1.8180 policy=0.4601 ...
  play: loss=3.1254 policy=1.9963 ...
  return: loss=6.5043 policy=5.5341 ...
  pick: loss=2.8691 policy=1.5766 ...
```

## 奖励与损失设计

自博弈样本新增两个主要奖励标签：

- `round_reward`：本局实际排名收益，来自 `scoreRound` 的分数增量，按 `delta / 4` 归一化到 0..1；
- `step_reward`：一步局势变化收益，来自启发式局面价值的 before/after 差 × 4，裁剪到 -1..1。

模型新增两个头：

```text
round_reward_head  -> sigmoid，预测本局排名收益
step_reward_head   -> tanh，预测一步局势变化收益
```

损失是配置化的线性组合：

```text
L = w_policy   * policy_loss
  + w_value    * final_match_value_loss
  + w_score    * match_score_loss
  + w_round    * round_reward_loss
  + w_step     * step_reward_loss
  + w_rank     * final_rank_loss
  + w_belief   * identity_belief_loss
  - w_entropy  * policy_entropy
  + weight_decay * ||theta||^2
```

`train.local.json` 的主权重：

```json
"round_reward": 1.5,
"step_reward": 2.0,
"policy": 0.5,
"value": 0.3
```

即本局排名收益和一步局势收益是主目标，策略模仿降为辅助。

## 配置驱动训练

本机 RTX 4060 配置：`training/configs/train.local.json`。  
服务器配置：`training/configs/train.server.json`。  
所有路径相对仓库根目录；端口、步数、verify 条件、benchmark 参数都在 JSON 里改。

本机训练：

```powershell
cd D:\A3Cards

# 重新生成带 round_reward / step_reward 的数据（已有数据可跳过）
npm run selfplay -- --matches 20 --target 5 --max-rounds 8 --max-samples 5000 --out training/data/selfplay.jsonl

python -m training.a3_ai.train --config training/configs/train.local.json
```

或直接：

```powershell
powershell -ExecutionPolicy Bypass -File training\scripts\run_local_train.ps1
```

`train.local.json` 默认：

```text
RTX 4060 8GB, d_model=256, 6 层, batch=32, eval_batch=16
AMP/TF32 开启
max_samples=4000, max_steps=10000
verify_metric=strength.win_rate, verify_interval=200
dashboard=8765, model_server=8766
```

如果 GPU OOM，先降 `batch_size` 到 16、`eval_batch_size` 到 8；再降 `d_model` 到 192 或层数到 4。
本机训练建议直接用 `train.local.first.json`（已内置动作数上限与显存预检），见上面的“本机 GPU 显存治理”。

```bash
python -m training.a3_ai.train --config training/configs/train.json
```

常用入口：

```bash
# 训练结束仍保留 dashboard，按 Ctrl-C 退出
python -m training.a3_ai.train --config training/configs/train.json --keep-dashboard

# 3 步端到端冒烟（dashboard + model server + strength benchmark）
python -m training.a3_ai.train --config training/configs/smoke.json
```

### 训练停止/调整条件

`training` 配置：

| 字段 | 作用 |
|---|---|
| `max_steps` | 硬上限，达到即停 |
| `verify_interval` | 每隔多少步跑一次 holdout benchmark |
| `verify_patience` | 连续多少次 verify 未提升后触发调整 |
| `min_delta` | 视为“提升”的最小幅度 |
| `verify_metric` | 用于 verify 的指标，如 `policy_top1`、`value_mae`、`strength.win_rate` |
| `verify_mode` | `max` 或 `min` |
| `target_metric_value` | 达到该值立即停止；`null` 表示不启用 |
| `lr_decay_factor` | 触发调整时学习率乘数 |
| `max_lr_drops` | 最多降多少次学习率；用完后再触发 patience 就早停 |
| `holdout_ratio` | 验证集比例 |
| `max_actions` | 单个样本的合法动作数上限；`null` 表示不截断（见“本机 GPU 显存治理”） |
| `min_free_vram_mb` | 启动前要求的最小空闲显存；不足直接退出 |

行为：

```text
每 verify_interval 步：
  跑 holdout benchmark + 可选 strength benchmark
  记录 metrics.jsonl / dashboard / checkpoint
  指标提升 → 保存 best.pt
  连续 verify_patience 次未提升 → 降 LR
  降 LR 次数用完仍无提升 → 早停
  达到 max_steps → 正常结束
  达到 target_metric_value → 立即结束
```

### 纯命令行训练（不开放端口）

如果不想用 SSH 隧道连接 dashboard，用：

```bash
python -m training.a3_ai.train \
  --config training/configs/train.server.cli.json
```

该配置：

```json
"dashboard": { "enabled": false },
"benchmark": { "strength_enabled": false }
```

不会启动 8765 dashboard，也不会启动 8766 model server。训练过程中：

- 每 `log_every` 步输出 loss/policy/value/LR/RSS；
- 每 `verify_interval` 步输出完整 holdout benchmark；
- 结束/早停/信号中断都会写 `summary.json`；
- 异常会写 `status=error` 的 summary 并打印 `[train] ERROR`；
- `SIGINT`/`SIGTERM` 会在当前 step 后停止，`stop_reason=signal_2/15`。

常见 `stop_reason`：

```text
max_steps                    达到最大步数
target_metric_reached        达到 target_metric_value
verify_patience_exhausted    patience 和 LR reduce 次数都用完
signal_2                     Ctrl-C
signal_15                    SIGTERM
error_<Exception>            未捕获异常，summary 中带 error
```

快速验证纯 CLI（3 步，不开放端口）：

```bash
python -m training.a3_ai.train --config training/configs/smoke.cli.json
```

### Dashboard 与模型服务

- Dashboard：`http://127.0.0.1:8765/`（`configs/train.json`）
- 模型服务：`http://127.0.0.1:8766/predict`（只给本地 benchmark 用）
- `dashboard.enabled=false` 时不启动 dashboard；`benchmark.strength_enabled=false` 时不启动 model server，也不会占用 8765/8766。
- 服务器配置把 dashboard 绑到 `0.0.0.0:8765`；建议用 SSH 隧道访问，不要直接暴露公网：

```bash
ssh -L 8765:127.0.0.1:8765 user@your-server
# 浏览器打开 http://127.0.0.1:8765/
```

Dashboard 每 `refresh_seconds` 秒拉一次 `/metrics.json`，显示 `policy_top1`、`policy_nll`、`value_mae`、`round_reward_mae`、`step_reward_mae`、`rank_acc`、`identity_acc`、strength `win_rate`、`avg_rank`、`avg_score_diff` 等。

独立模型服务（`python -m training.scripts.serve_model`）的行为约定：

- `POST /predict` 合批推理：队列有上限（`--max-queue-size`，默认 64），单个请求等待
  上限 `--request-timeout`（默认 120 秒），超时返回错误而不是无限期挂住调用方；
- `GET /health` 除了 `ok` 还会返回 `batches` / `requests` / `queue_depth`，方便确认合批效果；
- `--no-keep-alive` 关掉「GPU 空闲时保持频率」的线程（它会一直占着 GPU，训练时别开）；
- 端口用 `training/scripts/port_utils.py` 动态取（Windows 会保留动态端口段）。

### Benchmark

离线 benchmark（holdout）：

- `policy_top1`：模型 argmax 与目标动作一致率；
- `policy_nll`：策略交叉熵；
- `policy_entropy`：策略熵；
- `value_mae` / `value_rmse`：长局价值误差；
- `round_reward_mae`：本局排名收益误差；
- `step_reward_mae`：一步局势变化收益误差；
- `score_mae`：得分差误差；
- `rank_acc`：名次预测准确率；
- `identity_acc`：♠A/♠3 归属预测准确率；
- 按 `play/return/pick/reveal` 分阶段统计。

强度 benchmark（`training/bridge/benchmark.ts`）：

- 模型占一个座位，其余座位用当前启发式 `AiPlayer`；
- 每个 game 轮换模型座位；
- 输出 `win_rate`、`top2_rate`、`avg_rank`、`avg_score_diff`、`model_errors`；
- 通过本地 model server 推理，不读取隐藏手牌。

### 查看训练效果

每次 run 目录里有：

```text
config.json      本次训练配置（评估时用它复现同一份 holdout split）
metrics.jsonl    每步/每次 verify 记录
best.pt          按 verify_metric 选出的最佳 checkpoint
last.pt          最后一次 verify 的 checkpoint
summary.json     最终指标和 stop_reason
```

离线评估：

```bash
RUN=training/runs/a3-ai-server-cli-20261114-233631

python -m training.a3_ai.evaluate \
  --checkpoint "$RUN/best.pt" \
  --config "$RUN/config.json" \
  --skip-strength
```

同时跑模型 vs 启发式强度 benchmark：

```bash
python -m training.a3_ai.evaluate \
  --checkpoint "$RUN/best.pt" \
  --config "$RUN/config.json" \
  --strength-games 20 \
  --model-port 8776
```

对比最终 checkpoint：

```bash
python -m training.a3_ai.evaluate \
  --checkpoint "$RUN/last.pt" \
  --config "$RUN/config.json" \
  --strength-games 20 \
  --model-port 8776
```

指标解释：

- `policy_top1`：与启发式 one-hot 目标的一致率，不等于真实强度；
- `policy_nll`：策略交叉熵；
- `value_mae` / `score_mae`：长局价值和得分差误差；
- `round_reward_mae` / `step_reward_mae`：本局排名与一步局势收益误差；
- `rank_acc`：名次预测准确率；
- `identity_acc`：♠A/♠3 归属准确率；
- `strength.win_rate`：模型座位最终第一的比例；
- `top2_rate`、`avg_rank`、`avg_score_diff`：强度和稳定性；
- `model_errors` 必须为 0，否则 benchmark 不有效。

注意：评估时用 run 目录里的 `config.json`，不要用后来改过的 `train.server.cli.json`，否则 holdout split 和 max_samples 可能不一致。

### 服务器迁移

```bash
# 服务器上，项目目录 /opt/a3cards
cd /opt/a3cards

# 1. 环境检查
bash training/scripts/check_server_env.sh

# 2. Python 依赖
python3 -m pip install -r training/requirements.txt

# 3. 生成自博弈数据（20 局、目标 5 分，覆盖 return/pick）
npm run selfplay -- \
  --matches 20 --target 5 --max-rounds 8 --max-samples 5000 \
  --out training/data/selfplay.jsonl

# 4. 长训练 + dashboard
bash training/scripts/run_server_train.sh
# 或
python3 -m training.a3_ai.train --config training/configs/train.server.json
```

建议用 `tmux`/`screen`/systemd 跑长训练：

```bash
tmux new -s a3train
cd /opt/a3cards-training
bash training/scripts/run_server_train.sh
# Ctrl-B D 脱离，tmux attach -t a3train 回来
```

如果 `tmux new -s a3train` 直接显示 `[exited]`：

```bash
tmux -V
echo "$TMUX"
tmux ls
```

- `$TMUX` 非空说明你已经在 tmux 里，不要嵌套，直接在当前窗口运行训练；
- `tmux ls` 没有 session 时用 detached 方式：

```bash
tmux new-session -d -s a3train
tmux attach -t a3train
```

- 如果只是想在当前 SSH 终端看输出，不需要 tmux；保持 SSH 连接即可：

```bash
python -m training.a3_ai.train \
  --config training/configs/train.server.cli.json
```

产物：

```text
training/runs/<run_name>-<timestamp>/
  config.json
  metrics.jsonl
  best.pt
  last.pt
  summary.json
```

`training/data/` 和 `training/runs/` 已在 `training/.gitignore` 中忽略。

### 本机 GPU 显存治理（本机 OOM 修复）

2026-11-15 的三次本地训练（`training/runs/a3-ai-local-20261115-*`）全部以 CUDA OOM 结束，
原因是训练启动时显存已被其他进程占满，报错里的进程显存数字（`17179869184.00 GiB`）是 Windows
驱动上报溢出后的错误值，不能采信。现在训练进程自带以下保护：

1. **启动前显存预检**：用 `torch.cuda.mem_get_info()` 读取空闲显存，低于
   `training.min_free_vram_mb`（默认 2048MB）直接退出，并提示先关闭占用显存的程序，
   不再等到第 N 步才 OOM。
2. **单实例锁**：`training/runs/.train.lock` 记录 pid，上一次 run 没退干净时会直接拒绝启动，
   避免多个训练进程叠加占用显存。
3. **动作数上限**：合法动作数直接决定显存峰值（`collate` 按批内最大动作数填充）。
   `training.max_actions`（默认 `null` 表示不限制）会在数据加载阶段截断超长动作列表，
   **策略目标动作永远保留**，其余按原顺序补足；截断统计会打印并写进 `summary.json`。
4. **按动作数分桶采样**：每步从动作数接近的桶里取 batch，避免单个离群样本把整批撑大。
5. **显存日志**：`metrics.jsonl` 的每步记录包含 `cuda_alloc_mb` / `cuda_reserved_mb` /
   `cuda_max_alloc_mb`，`summary.json` 记录整轮峰值。

`return` 阶段的合法动作是组合爆炸的：贡牌时要把手里所有可选牌的所有组合列出来，
一个样本曾出现 167,960 个合法动作。动作数上限就是为这种情况准备的。

```bash
# 冒烟（20 步，batch=2，动作数上限 64）
python -m training.a3_ai.train --config training/configs/smoke.local.first.json

# 首个可用 checkpoint（200 步，batch=8，动作数上限 256）
python -m training.a3_ai.train --config training/configs/train.local.first.json

# 或者用脚本（会先打印显存占用并设置 expandable_segments）
powershell -ExecutionPolicy Bypass -File training\scripts\run_local_train.ps1 training/configs/train.local.first.json
```

已产出的首个 checkpoint：

```text
training/runs/a3-ai-first-20261231-193111/
  best.pt / last.pt / config.json / metrics.jsonl / summary.json
  policy_top1 0.6338 (step 50) -> 0.6763 (step 150)
  cuda_max_alloc_mb ≈ 96MB
```

评估：

```bash
python -m training.a3_ai.evaluate \
  --checkpoint training/runs/a3-ai-first-20261231-193111/best.pt \
  --config training/runs/a3-ai-first-20261231-193111/config.json \
  --skip-strength
```

注意：`policy_top1` 只表示“和启发式 one-hot 目标一致的比例”，不代表强度；
真正的强度要看 `strength.win_rate`，而且必须配对照组和置信区间。

### 强度对比：从“弱于启发式”到“显著强于启发式”

`training/bridge/heuristicBaseline.ts` 生成“纯启发式对照组”，
`training/scripts/compare_strength.py` 用同种子、同座位轮换做配对比较
（`eval_strength.py` 会自动起停模型服务，并可透传推理侧搜索参数）：

```bash
# 单个 checkpoint + 推理侧搜索（rollouts=0 即纯策略）
python training/scripts/eval_strength.py \
  --checkpoint training/runs/a3-ai-v4-search-20270101-111009/best.pt \
  --games 120 --seeds 11 --search-rollouts 6 --search-topk 6 --search-prior 0.15 \
  --out training/strength/final_v4s6_seed11.json

# 汇总（配对统计）
python training/scripts/summarize_strength_runs.py \
  --runs training/strength/final_v4s6_seed*.json
```

#### 迭代记录（同口径配对评估）

| 版本 | 方法 | 胜率（模型 / 基线） | 结论 |
|---|---|---|---|
| v1 `a3-ai-first` | 纯 one-hot 模仿 + 四相位均分采样 + 200 步 | 800 局 0.2587 / 0.3200 | 显著弱于基线 |
| v2 `a3-ai-v2` | policy 主导损失 + 相位按样本采样 + warmup/cosine + 6 万样本（holdout top1 0.689→0.867） | 180 局 0.206 / 0.350 | 模仿更准，强度更差 |
| v3 `a3-ai-v3-warm` | 在 rollout 搜索改进的软目标上微调 | 180 局 0.372 / 0.350 | 与基线打平 |
| v4 `a3-ai-v4-search` | 更大更高质量的搜索目标数据（3.7 万样本，rollout 8） | — | 供推理侧搜索使用 |
| **v4 + 推理侧搜索** | 模型策略选候选 + 共享确定化世界的 rollout 评估 | **800 局 0.554 / 0.320** | **显著强于基线** |

最终 800 局（seed150 40 + seed777 160 + seeds 11/22/33/44/55 各 120）：

```text
model    win_rate=0.554  avg_rank=1.630
baseline win_rate=0.320  avg_rank=2.279
配对名次：模型胜 373 / 平 326 / 基线胜 101
符号检验 n=474 k=101 双尾 p<0.0001
配对 Bootstrap 95% CI（胜率差）= [+0.1913, +0.2750]
```

**置信区间不含 0 且远高于 0：模型 + 推理侧搜索显著强于启发式 `AiPlayer`。**

三条关键结论：

1. 纯模仿的上限就是教师：把 holdout `policy_top1` 从 0.689 提到 0.867，胜率反而从 0.256 掉到 0.206
   —— 模型在“该过牌 / 该出牌”上更自信地犯错。
2. 要突破上限必须换目标：`searchSelfplay.ts` 用确定化 + 启发式 rollout 评估候选动作，
   把 Q 值 softmax 作为软目标，模型学到的是比教师更好的动作。
3. 推理侧再叠一层共享确定化世界的 rollout 搜索（`searchPolicy.ts`）收益最大，
   因为候选之间用同一批世界评估，Q 差值方差小得多。

> 口径说明：2v2 团队计分下同队可以并列第一，“4 人局随机水平 = 0.25”不成立；
> 这里比较的是**全启发式基线的实测胜率**，不是理论随机水平。
> 置信区间为**配对** bootstrap（同一局内模型与基线对比），不可与非配对区间混用。

当前对局里的机器人仍是启发式 `AiPlayer`；模型 + 搜索尚未接入线上对局，
评估口径见 `training/bridge/benchmark.ts --search-*`。

#### 评估脚本的硬约束（改脚本前先读这段）

- **搜索超参只有一个来源**：`training/configs/search.defaults.json`
  （`rollouts 6 / topK 6 / priorWeight 0.15 / maxActions 24`）。TypeScript 侧由
  `training/bridge/cli.ts` 读取，Python 侧由 `training/scripts/server_utils.py:search_defaults()`
  读取。改超参只改这个 JSON，不要在脚本里另写默认值。
- **`duel.ts --games` 必须是 4 的倍数**：A 坐 `i%4`、B 坐 `(i+1)%4`，只有 4 的倍数
  才能让两个模型各自覆盖全部四个座位；否则直接报错退出，不做静默偏置。
- **`run_strength_suite.py` 不覆盖已有结果文件**：`training/strength/*.json` 是提交进
  仓库的证据，同名重跑需要显式 `--force`；`--plan` 里出现重复 seed 会直接报错
  （两个分片会写同一个文件，把 JSON 截断）。
- **`compare_strength_pair.py` 会校验两次评估的计划一致**（seeds / games_per_seed /
  target / max_rounds）：计划不同的两次运行不能配对，CI 没有意义。
- **模型服务的生命周期由 `server_utils.model_server()` 统一管理**：上下文退出即回收
  服务进程，健康检查失败也会回收；不要在脚本里自己 `Popen` 再单独写 `finally`。
- **配对统计只有一份实现**：`training/a3_ai/strength_stats.py:report_paired()`。
  「CI 下界 > 0 才算更强」这个判据在 `compare_models.py`、`compare_strength_pair.py`、
  `summarize_strength_runs.py`、`compare_strength.py` 里都走它，不要各写各的。

### M2：把 M1 的搜索决策蒸馏进网络，再做策略迭代

M1 之后的两步：

1. **蒸馏**：让 M1-sys（网络 + 推理侧搜索）自己走出状态分布，把它的**搜索后决策**
   （`argmax(Q + priorWeight·log p)`）做成软目标，训一个只靠网络就能复刻搜索决策的
   新模型 M2。软目标 = `0.8·softmax(scores/0.5) + 0.2·oneHot(参考动作)`。
2. **策略迭代**：把 rollout 的基础策略从启发式 M0 换成 M2-net，重新生成数据再训一版
   （M2 v2）。rollout 基础策略越强，「对候选取期望得分 argmax」的改进下界越高。

数据生成（`gen_m2_data.py` 负责并行分片 + 合并，分片增量落盘）：

```bash
# 阶段 2：蒸馏 M1-sys 的决策（rollout 基础策略仍是启发式 M0）
python training/scripts/gen_m2_data.py \
  --checkpoint training/runs/a3-ai-v4-search-20270101-111009/best.pt \
  --workers 4 --max-samples 12000 --behavior model-search --teacher model \
  --rollout-policy teacher --rollouts 6 --max-candidates 6 \
  --out training/data/m2_v1.jsonl

# 阶段 4：rollout 基础策略换成 M2-net（策略迭代）
python training/scripts/gen_m2_data.py \
  --checkpoint training/runs/a3-ai-m2-20270101-224301/best.pt \
  --workers 4 --max-samples 2600 --behavior model-search --teacher model \
  --rollout-policy model --rollout-model-calls 1 --rollouts 6 --max-candidates 6 \
  --out training/data/m2_v2.jsonl
```

> 数据分片先写 `*.jsonl.partial`，整轮跑完再改名：中途失败不会毁掉上一份数据集，
> 被杀掉的进程也留下已经写完的部分。
>
> rollout 评估里同一批确定化世界是**并发**评估的（`rollout.ts:evaluateInWorlds`），
> 否则模型 rollout 路径全串行，服务端合批失效：同一份配置（M2 v2 参数、单 worker）
> 实测 49.3 s → 24.1 s，统计结果（searched / improved / mean_q_gain）完全一致。

训练：v4 热启动 → M2（`train.m2.json`，1500 步、lr 2e-4）；M2 → M2 v2
（`train.m2v2.json`，600 步、lr 1e-4）。

```bash
python -m training.a3_ai.train --config training/configs/train.m2.json
python -m training.a3_ai.train --config training/configs/train.m2v2.json
```

评估（800 局：seed150 40 + seed777 160 + seeds 11/22/33/44/55 各 120，对手恒为 M0）：

```bash
python training/scripts/run_strength_suite.py \
  --checkpoint training/runs/a3-ai-m2v2-20270102-000708/best.pt \
  --plan 40:150,160:777,120:11,120:22,120:33,120:44,120:55 \
  --tag m2v2net --workers 3

# 同计划两次评估的配对比较
python training/scripts/compare_strength_pair.py \
  --label-a M2v2-sys --label-b M1-sys --a .../m2v2sys_seed*.json --b .../final_v4s6_seed*.json

# 两个模型直接同桌（两个模型服务分别坐不同座位）
python training/scripts/compare_models.py \
  --checkpoint-a <M2 v2> --checkpoint-b <v4> \
  --search-a-rollouts 6 --search-b-rollouts 6 --workers 3 \
  --out training/strength/duel_m2v2sys_vs_m1sys.json
```

| 版本 | 推理时是否搜索 | 胜率（模型 / 基线 M0） | 配对 95% CI | 平均名次 |
|---|---|---|---|---|
| M0 启发式 | — | 0.320 | — | 2.279 |
| M1-net（v4 纯网络） | 否 | 0.340 | [-0.0175, +0.0575] | 2.186 |
| M1-sys（v4 + 搜索） | 是 | 0.554 | [+0.1913, +0.2750] | 1.630 |
| M2-net（蒸馏 M1-sys） | 否 | 0.489 | [+0.1275, +0.2088] | 1.765 |
| M2-sys（M2 + 搜索） | 是 | 0.600 | [+0.2388, +0.3213] | 1.561 |
| M2 v2-net（策略迭代） | 否 | 0.557 | [+0.1950, +0.2800] | 1.663 |
| **M2 v2-sys（策略迭代 + 搜索）** | 是 | **0.611** | **[+0.2500, +0.3325]** | 1.570 |

同计划下的配对比较（`compare_strength_pair.py`）：

| 比较 | 胜率差 | 配对 95% CI | 结论 |
|---|---|---|---|
| M2-net vs M1-net | +0.1487 | [+0.1100, +0.1875] | 显著更强 |
| M2-sys vs M1-sys | +0.0462 | [+0.0100, +0.0825] | 显著更强（p=0.022） |
| M2 v2-net vs M1-net | +0.2175 | [+0.1763, +0.2587] | 显著更强 |
| **M2 v2-sys vs M1-sys** | **+0.0575** | **[+0.0200, +0.0950]** | **显著更强（p=0.024）** |
| M2 v2-net vs M1-sys | +0.0037 | [-0.0375, +0.0450] | 打平（纯网络追平带搜索的系统） |

直接同桌（两个模型坐不同座位，800 局）：

| 对局 | 胜率 A / B | 胜率差 | 配对 95% CI | 结论 |
|---|---|---|---|---|
| M2-net vs M1-net | 0.415 / 0.276 | +0.1388 | [+0.0875, +0.1888] | 显著更强 |
| M2 v2-net vs M1-net | 0.449 / 0.299 | +0.1500 | [+0.0988, +0.2012] | 显著更强 |
| **M2 v2-sys vs M1-sys（都带搜索）** | **0.484 / 0.424** | **+0.0600** | **[+0.0050, +0.1150]** | **显著更强（计划判据）** |
| M2 v2-net vs M1-sys（一方带搜索） | 0.443 / 0.434 | +0.0088 | [-0.0463, +0.0650] | 打平：纯网络追平带搜索的系统 |

#### 推理耗时（单客户端顺序决策，RTX 4060）

| 版本 | 模型往返 | 搜索 rollout | 合计/决策 |
|---|---|---|---|
| M1-sys（rollouts 6 / topK 6 / prior 0.15 / maxActions 24） | 51.0 ms | 14.3 ms | **65.3 ms** |
| M2 v2-net（纯网络，不跑搜索） | 40.7 ms | 0 | **40.7 ms** |

搜索本身只是 ~14 ms/决策（本地 CPU），大头是模型往返；M2 v2-net 把这层开销也省了。

四条结论：

1. **纯网络也能追平搜索系统**：M2 v2-net 推理时不跑任何搜索，胜率 0.557，
   与带搜索的 M1-sys（0.554）配对 CI [-0.0375, +0.0450]（打平）；两个模型直接
   同桌时 CI [-0.0463, +0.0650]（同样打平）。搜索的强度被蒸馏进了权重，
   而且每决策还省掉 ~25 ms 的 rollout 开销。
2. **策略迭代确实抬高了下界**：rollout 基础策略从 M0 换成 M2-net 后，蒸馏出的
   纯网络从 0.489 提到 0.557（+0.068）。
3. **计划判据达成**：M2 v2-sys 显著强于 M1-sys——同计划配对 CI 下界 +0.0200 > 0，
   两个模型直接同桌的配对 CI 下界 +0.0050 > 0，两条口径都判「M2 更强」。
4. **先验权重会失效**：M2-net 的先验已经接近教师，再叠搜索的边际收益很小
   （0.557 → 0.611），搜索的价值主要体现在「把不确定的地方补上」，
   而不是「纠正网络的系统性偏差」。

> 口径说明：M2 v2 的数据量只有 1.08 万条（rollout 里要跑模型，比蒸馏阶段贵
> 约 7 倍），训练是从 M2 v1 热启动的微调；若要把 M2 v2 当最终版本，建议再跑一轮
> 更大规模的数据生成。

#### 搜索预算已经饱和（计划阶段 4 第 12 条的负面结果）

把推理侧搜索从 `rollouts 6 / topK 6` 提到 `rollouts 12 / topK 8`（其余不变），
M2 v2-sys 在 seed777(160) + seed11(120) 上胜率差 **+0.0071**，
配对 95% CI [-0.0536, +0.0679]（不含 0 也不显著），即**没有收益**。

原因和上一条结论一致：先验（网络自己的策略分布）已经接近教师的决策分布，
搜索的价值主要是「把不确定的地方补上」而不是「纠正网络的系统性偏差」，
继续加算力换不来强度。要再往上走，得改搜索本身（value 头叶子评估、2-ply），
或者把 rollout 基础策略换成更强的策略再蒸馏一轮。

### 推理延迟（RTX 4060，分块打分 + 向量化 collate 后）

每个决策的总耗时 = 特征构造 + 分块前向 + softmax：

```text
actions      p50        p95     peak_gpu_mb
      4     4.9ms      6.6ms           30.9
     16     4.5ms      6.5ms           30.9
     64     4.6ms      6.2ms           30.9
    256     4.7ms      6.6ms           32.0
   1024     8.4ms     10.5ms           36.7
  16796    28.8ms     33.5ms           60.7
 167960   223.6ms    237.3ms          135.9
```

`return`（贡牌）阶段的合法动作是组合爆炸的，最大实测 167,960 个。
其中模型前向只占 423ms、特征构造 335ms，**真正的开销是传输**：
请求 JSON 有 25.30 MiB（每个动作带 25 维特征），响应 policy 3.69 MiB。

贡牌阶段耗时分解（`profile_tribute_latency.py`，167,960 动作）：

```text
client json.loads       =  614 ms   ← 客户端，发生在请求之前
--- 以下都在 HTTP 往返之内 ---
server observation parse =  901 ms
server collate          =  335 ms
model forward chunked   =  423 ms
response json encode    =  113 ms
HTTP 传输开销            =  493 ms
------------------------------------
HTTP 往返合计            = 2264 ms
```

进一步提速的顺序：① 让客户端只传动作类型+牌 id，特征在 Python 侧算（能砍掉大部分
25.30 MiB）；② 响应只回 top-k 动作而不是完整 policy；③ 根本上限制贡牌阶段的合法动作枚举。

辅助脚本：

```bash
# 推理延迟与峰值显存
python training/scripts/measure_latency.py \
  --checkpoint <run>/best.pt \
  --action-counts 4,16,64,256,1024,16796,167960

# 贡牌阶段耗时分解
python training/scripts/profile_tribute_latency.py --checkpoint <run>/best.pt

# 各阶段合法动作数分布
python training/scripts/inspect_action_counts.py --max-actions 256

# 用数据里最大的观测压测模型服务
python training/scripts/stress_model_server.py --url http://127.0.0.1:8777/predict

# 汇总多次强度对比（读 compare_strength.py --out 写出的结果文件）
python training/scripts/summarize_strength_runs.py --runs training/strength/*.json
```

### 小内存服务器 / OOM

如果训练进程在第一步左右被 `killed`，先确认是否 OOM：

```bash
free -h
dmesg -T | tail -50
journalctl -k --since "15 min ago" | tail -50
cat /sys/fs/cgroup/memory.max 2>/dev/null
cat /sys/fs/cgroup/memory.events 2>/dev/null
```

使用低内存配置：

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2

python -m training.a3_ai.train \
  --config training/configs/train.server.lowmem.json
```

低内存配置会：

- 模型从 `d_model=192/4 层` 降到 `128/2 层`；
- `batch_size` 从 32 降到 8；
- 最多加载 2500 条样本；
- strength benchmark 从 20 局降到 8 局。

仍然 OOM 时先用极小配置定位：

```bash
python -m training.a3_ai.train \
  --config training/configs/train.server.tiny.json
```

该配置 `d_model=64 / 1 层 / batch=1 / 200 样本 / 20 步`。

如果 tiny 也被 `killed`，先测 PyTorch 导入本身的内存：

```bash
python - <<'PY'
import resource, torch
print("torch", torch.__version__, "threads", torch.get_num_threads())
print("maxrss_mb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
PY
```

并检查 cgroup：

```bash
free -h
cat /sys/fs/cgroup/memory.max 2>/dev/null
cat /sys/fs/cgroup/memory.current 2>/dev/null
cat /sys/fs/cgroup/memory.events 2>/dev/null
dmesg -T | tail -50
```

如果 `memory.max` 只有 512M/1G，PyTorch 本身就可能接近上限；需要加 swap 或换更大内存实例，单纯改模型参数不一定够。

### 2G 内存的关键点：eval batch

训练时日志里的 `loaded samples=2500` 表示 `max_samples` **仍然是 2500**，不是 1000。检查：

```bash
grep -n '"batch_size"\|"eval_batch_size"\|"max_samples"' \
  training/configs/train.server.cli.json
```

`train.server.cli.json` 现在使用：

```json
"batch_size": 8,
"eval_batch_size": 8,
"max_samples": 2000
```

`eval_batch_size` 是 holdout benchmark 的 batch。之前它被硬编码为至少 32，在 play 阶段动作数很多时会造成明显内存峰值。现在改为独立配置。

重新跑后应看到：

```text
[train] loaded samples=2000
[train] max_steps=... batch=8 eval_batch=8 max_samples=2000
[verify] start step=... holdout=400 eval_batch=8 rss=...MB
```

如果仍然 OOM，再降：

```json
"eval_batch_size": 2,
"max_samples": 500
```

## JSONL 字段

每一行对应一个决策点：

```text
phase       play / return / pick / reveal
global      48 维全局特征
cards       52 × 32 卡牌特征
players     4 × 24 玩家特征
actions     合法动作列表（type/cards/feats/legal）
policy      one-hot 或搜索策略目标，长度同 actions
value       长局收益，[-1, 1]
score       得分差，[-1, 1]
rank        0..3 名次
round_reward 本局排名收益，[0, 1]
step_reward  一步局势变化收益，[-1, 1]
identity    [2][4] ♠A/♠3 归属标签
```

`training/bridge/observation.ts` 只使用自己手牌、公开出牌、余牌数、公开身份/贡牌信息和公开分数；不会读取其他玩家隐藏手牌或隐藏队伍分组。`identity` 只作为训练标签，不进入 Observation。

## 核心用法

```python
from training.a3_ai.features import collate
from training.a3_ai.losses import LossWeights, compute_loss
from training.a3_ai.model import A3PolicyValueNet

batch = collate(observations, policy_targets=search_policy, value_targets=values)
model = A3PolicyValueNet()
output = model(
    batch.global_feats,
    batch.card_feats,
    batch.player_feats,
    batch.action_type,
    batch.action_card_mask,
    batch.action_feats,
    batch.phase,
)
loss, metrics = compute_loss(output, batch, LossWeights())
```

策略输出：

```python
probs = masked_softmax(output.logits, batch.action_mask, temperature=1.0)
```

`probs` 只覆盖当前合法动作；非法动作永远为 0。规则引擎仍是最终裁判。

## 与 TypeScript 引擎对接

需要新增/复用一个规则适配层，输出：

1. `Observation`
   - 只包含该玩家可见信息；
   - 52 张牌的 `card_feats`；
   - 4 个玩家的 `player_feats`；
   - 当前阶段。
2. `Action[]`
   - 当前所有合法动作；
   - 每个动作带 `ActionType`、牌 id、动作特征；
   - `legal=False` 的动作不应由引擎返回，模型侧仍会 mask。
3. 目标
   - `policy_targets`：搜索访问分布或启发式策略；
   - `value_targets`：队伍/独食最终收益；
   - `rank_targets`：名次；
   - `identity_targets`：♠A/♠3 归属（辅助任务）。

建议先做一个 Node/TS 自博弈 worker，把每个决策点写成 JSONL：

```text
observation tensors + legal actions + search policy + outcome
```

Python 训练进程读取 JSONL/Parquet，训练完成后导出 ONNX 给 Node/浏览器推理。

## PIMC 适配器

`pimc.py` 的 `GameEnv` 需要实现：

```python
determinize(observation, rng) -> world
current_seat(world) -> int
legal_actions(world) -> Sequence[Action]
apply(world, action) -> world
is_terminal(world) -> bool
returns(world) -> Sequence[float]  # 每个座位的最终收益
observation(world, seat) -> Observation
```

`determinize` 必须只依据公开信息采样隐藏手牌/身份，不能把真实隐藏状态泄露给模型。`value_transform` 用于把当前行动者视角的网络价值转换成根玩家视角。

## 重要约束

- 模型不能读取其他玩家手牌、未公开的 `teams.groups` 或真实身份牌归属。
- 规则动作 mask 是安全底线，模型不能绕过。
- 训练模拟器必须与 `src/game/` 的 TS 引擎做差分测试。
- 线上推理要放 worker thread / Web Worker，避免阻塞动画和事件循环。
