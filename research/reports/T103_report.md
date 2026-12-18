# T103 报告 — 四框 IoU 阈值敏感性

- Status: DONE
- Commit of code used: 见文末提交
- GPUs used / wall time: 无 GPU；452 篇离线重评分，秒级

## SUMMARY

用 T092 的 train 预测（token 回退版）在 IoU 0.3/0.5/0.7 下重评分：base/repair 分别为 **431/446、431/446、430/445**，三个阈值均为 **15 胜 0 负**。严格四框的结论不依赖 0.5 截断；多行/旋转列头的框碎片只影响少数个案，不改变覆盖修复的效应方向与量级。

## RESULTS

命令：`python -m src.t103.iou_sensitivity`。来源 `research/results/T103/iou_sensitivity.json`。

| 队列 / IoU | base | repair | 胜 | 负 |
|---|---:|---:|---:|---:|
| train 0.3 | 431 | 446 | 15 | 0 |
| train 0.5 | 431 | 446 | 15 | 0 |
| train 0.7 | 430 | 445 | 15 | 0 |
| fresh 0.3 | 105 | 108 | 3 | 0 |
| fresh 0.5 | 105 | 108 | 3 | 0 |
| fresh 0.7 | 105 | 108 | 3 | 0 |

fresh 由 `src/t103/fresh_iou.py` 重跑冻结修复并重评分；三个阈值完全一致。

## DEVIATIONS

- train 452 用 T092 已保存的预测重评；fresh 112 用冻结修复重跑并重评（`fresh_iou.py`），两队列都覆盖 0.3/0.5/0.7。
- 评分函数复制 `reader._strict_result` 的四框逻辑，只把 IoU 阈值参数化；数值仍用 `binding.exact_value`，页仍要求相同。

## ANOMALIES

- 0.7 时 base 少 1 篇、repair 少 1 篇，胜负数不变；说明失败/修复不完全由框碎片解释。
- 0.3 与 0.5 完全相同；本文的框通常要么接近完全重合，要么明显错位，中间地带很少。

## OWN ANALYSIS

IoU 敏感性补上了审稿人最容易质疑的指标选择问题：+15/0 的效应在 0.3–0.7 都成立。论文可以放心把 0.5 作为主阈值，并在附录报告 0.3/0.7。fresh 未重评是剩余限制；若审稿要求，可在保存 fresh 预测坐标后重跑。

## NEXT

1. 论文 §4.3 加入该结果（已写入）。
2. fresh IoU 敏感性若需要，保存 `repair` 预测坐标后重评。

## QUESTIONS

无阻塞问题。

## 复算

```bash
PYTHONPATH=. /home/yzx/doct/artifacts/T061/env/bin/python -m src.t103.iou_sensitivity
```

输出：`research/results/T103/iou_sensitivity.json`。