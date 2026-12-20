# shein ai · O1 爆品早知道

```
报名材料/   问卷文稿与公开 CSV
凹算法/     代码、数据、验证产物
```

分支：`submit/o1-package`

终评组织者只跑 `凹算法/predict.py`。另外两个 py 是本地脚手架，不上交也没用。

## 三个 Python 文件

| 文件 | 跑不跑 | 干什么 |
|---|---|---|
| `凹算法/predict.py` | 终评跑；本地也跑 | 读 `--data-dir`，写 `item_id,score,decision` |
| `凹算法/rolling_validate.py` | 只本地 | 把 B03/B04/B05 当测试集，调用 `predict.py` 里的函数打分 |
| `凹算法/validate_assumptions.py` | 只本地 | 不训那四路模型，只看字段和档位有没有相关 |

`predict.py` 里真正决定分数的是两个函数，`main` 只串线：

- `prepare_dataset`：造特征（白名单在文件顶部 `NUM_FEATURES` / `CAT_FEATURES`；零件函数在 83–568 行）
- `train_predict_ensemble`：四路模型和加权

`rolling_validate.py` 是量尺：改完跑它，看三折客观分。  
`validate_assumptions.py` 是加特征之前的探路：相关/AUC 没信号，就别往白名单里塞。

复现提交：

```bash
cd 凹算法
pip install -r requirements.txt
python predict.py --data-dir data --out submission.csv
```

本地验分：

```bash
cd 凹算法
python rolling_validate.py
```

产物在 `凹算法/artifacts/rolling_validation_report.json`。看每个 fold 里 `production_rank020_within_cate` 的 `calculated_objective`。

## 无人值守怎么凹

判据只用滚动三折，不用公开榜 CSV（B06 本地没有标签）。一折大约 20–60 秒，三折一轮大约 2–4 分钟。

每轮只改一件事，改完跑 `rolling_validate.py`，按规则留或回滚。不要同时改特征和加权，否则分涨了也不知道是谁的。

**准许改**

- `prepare_dataset` 和它调用的零件（EB、TF-IDF、组内排名、白名单列）
- `train_predict_ensemble` 里的权重、树参数、某路开不开

**不准改**

- `main` 的读写和提交格式
- 用 `batch >= 当前批` 的标签/统计（穿越）
- 把 `item_id`、行号当特征
- 在验证折上搜决策 `lambda`（现在固定 0）

**一轮流程**

1. 记下当前 `predict.py` 和三折客观分（B03 / B04 / B05）
2. 写下一刀假设（例如：冷启动新店权重 0.45→0.50，或加一列组内价格排名）
3. 只改对应函数
4. 跑 `python rolling_validate.py`
5. 读新的 `rolling_validation_report.json`
6. 留或回滚，把结果追加到 `凹算法/artifacts/hillclimb_log.md`
7. 重复

**留下的条件（同时满足）**

- 三折 `calculated_objective` 平均上升
- 没有任何一折下降超过 0.01
- B05（最接近测试）不下降

否则 `git checkout -- 凹算法/predict.py` 回滚，记一笔失败，换下一刀。

**建议搜索顺序**

1. `train_predict_ensemble` 的加权：冷启动 0.45/0.15、线性 0.15、LambdaMART 0.20（改完最快看到分）
2. 加/删 `NUM_FEATURES` 里已经造出来但没进模型的列，或组内排名列
3. 新特征：先 `validate_assumptions.py` 看相关，再写进 `prepare_dataset`

**停**

连续 8 轮没有留下的改动，或三折平均客观分连续两轮下降，停。  
人回来说一声停即可。
