# shein-ai-o1 · O1 爆品早知道

2026 SHEIN AI 创新挑战赛 · 全球智能运营赛道 · 单人参赛方案（队伍 magnesium037，完赛未获奖）。

> **EN** — Solo entry for the 2026 SHEIN AI Innovation Challenge (Global Intelligent Operations track, problem O1: early hit-product prediction). A leakage-safe dual-head three-way ensemble — full-feature LightGBM + feature-masked cold-start expert + SciPy multinomial logistic regression with TF-IDF OOF features and hierarchical empirical-Bayes priors — producing a per-item ranking `score` and a cost-sensitive allow/reject `decision`. Rolling time-series validation under the official `evaluate.py` protocol: **0.33830** mean objective across three folds (B05, the fold closest to test: 0.38097). CPU-only, deterministic, ~129 s. Run: `cd 凹算法 && pip install -r requirements.txt && python predict.py --data-dir data --out submission.csv` — competition data is not redistributed here. Full documentation below is in Chinese.

<img src="完赛证书.jpg" width="360" alt="完赛证书">

## 一句话方案

解耦双头三路集成冷启动预测：全特征 LightGBM + 特征遮蔽冷启动专家 + SciPy L2 多分类逻辑回归（融合词/字符 TF-IDF OOF 与层次 EB 先验）；严格批次防穿越；纯等权 Bayes 决策（`λ = 0`）。

- **排序分 `score`**：类目逆频加权头（`0.80`）与纯等权头（`0.20`）期望增益融合，对齐官方 `0.8` 主营类目宏平均 + `0.2` 冷启动池 NDCG。
- **决策 `decision`**：纯等权头输出无偏后验概率，按官方代价矩阵计算放行/驳回期望代价，阈值固定 Bayes `λ = 0`。
- **防穿越**：有监督标签先验、词+二元组 TF-IDF OOF 与字符 Ridge OOF 严格仅用 `batch < 当前批`；无标签协变量按 `batch <= 当前批`；无监督 SVD 仅在训练集拟合。

## 推理流水线

```
data-dir ──discover_tables──▶ 四张表(train/test/shop_hist/category_trend)
        ──prepare_dataset──▶ 特征矩阵 + 标签(仅训练)
        ──train_predict_ensemble──▶ 五档概率 p(n×5) + 分数 score∈[0,1]
        ──main──▶ margin = p·(c_reject − c_allow) ──▶ decision 放行/驳回
                                    └──▶ submission.csv (item_id, score, decision)
```

（公开测试集 `n = 3000`；`margin >= 0` 即放行的期望代价不高于驳回，判 `放行`。）

## 关键本地结果（滚动时间折）

客观分 = `0.6 × NDCG部分 + 0.4 × 决策得分`，官方 `evaluate.py` 口径（`MIN_GROUP = 20`）：

| 训练 → 验证 | 客观分 | 平均代价 | NDCG 部分 | 决策分 |
|---|---:|---:|---:|---:|
| B01–B02 → B03 | `0.31178` | `1.2547` | `0.4930` | `0.0399` |
| B01–B03 → B04 | `0.32214` | `1.2529` | `0.4458` | `0.1366` |
| B01–B04 → B05 | **`0.38097`** | `1.1928` | `0.4669` | `0.2521` |
| **三折均值** | **`0.33830`** | **`1.2335`** | **`0.4686`** | **`0.1429`** |

公开集提交 3,000 行，放行 1,799 / 驳回 1,201。按赛规第 10 条，含原始 `item_id` 的提交文件不对外公开，封版工件 SHA-256 见[校验清单](报名材料/submission_artifact_hashes.json)。

> **口径声明**：除特别注明外，本仓库所有数字一律为官方 `evaluate.py` 并组口径（`MIN_GROUP = 20`）。另存在一个本地未并组口径（`min_group = 1`，三折均值 `0.33748`），仅用于迭代期的消融对照——两者差异来自官方把小样本主营类目并入 `"其他"` 组，并非两套结果，对照明细见[技术方案第 3 节](报名材料/技术方案.md)。

## 仓库结构

```
凹算法/     代码与验证产物（predict.py 是终评入口，另两个 py 是本地脚手架）
  ├─ predict.py              终评跑：读 --data-dir，写 item_id,score,decision
  ├─ rolling_validate.py     本地量尺：B03/B04/B05 三折滚动验证
  ├─ validate_assumptions.py 加特征前的探路：看字段与档位有没有相关
  ├─ README.md               无人值守凹算法的搜索协议（留/回滚判据）
  └─ artifacts/              三折报告、爬山日志（含负结果）、模型对比
报名材料/   技术方案、作品说明单、AI 协作记录等报名文稿
```

## 复现

**数据不在本仓库**——比赛数据归主办方所有，不再分发。需自行取得数据后放入 `凹算法/data/`，然后：

```bash
cd 凹算法
pip install -r requirements.txt
python predict.py --data-dir data --out submission.csv   # 纯 CPU 确定性复现，约 129s
python rolling_validate.py                               # 本地三折验分
```

产物在 `凹算法/artifacts/rolling_validation_report.json`。

## 文档索引

- [技术方案](报名材料/技术方案.md)：完整方法、特征清单、消融与代价归因
- [AI 协作记录](报名材料/AI协作记录.md)：人机分工、关键实验与纠偏
- [作品说明单](报名材料/作品说明单.md)：提交版摘要与工件校验哈希
- [爬山日志](凹算法/artifacts/hillclimb_log.md)：每轮改动的留/回滚记录，含确认过的负结果
