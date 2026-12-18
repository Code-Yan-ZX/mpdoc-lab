# node01 → 本机迁移记录（2026-12-17）

用户直接指令：把 `yzx@58.198.176.189:/home/yzx/doct/mpdoc-lab` 上的新工作数据迁移到本机。
经用户确认方向为 **远端 node01 → 本机**，范围为 research/ 与代码、未提交日志/中间文件、
artifacts 与 Python 环境。本文件记录实际执行内容、核对方式与未迁入部分。

## 环境对照

| | node01（源） | 本机（目标） |
|---|---|---|
| 主机 | node01, Linux 5.15 | 4×RTX 4090 24 GB, Linux 5.4 |
| OS / glibc | Ubuntu 22.04.5 / 2.35 | Ubuntu 18.04.6 / **2.27** |
| 工作区 | `/home/yzx/doct/mpdoc-lab` | `/home/yzx/doct/mpdoc-lab` → `/DataDisk2/yzx/doct/mpdoc-lab` |
| 磁盘余量（迁移前） | `/home` 46 TB 可用 | `/DataDisk2` **26 GB 可用（已 100% 使用）** |

登录方式：用户提供一次性密码，仅使用该密码一次安装本机公钥
（`~/.ssh/id_ed25519.pub` → node01 `authorized_keys`）。密码未被重试，也未尝试任何其他密码；
后续全部操作使用公钥认证。密码未写入仓库或任何文件。

## Git 历史

node01 的 `codex/t060-eight-ideas-batch` 领先本地 12 个提交（远端 HEAD `cdccbbba`）：

```
cdccbbba T090: validate traceable header-to-value binding in continued tables
ef62eb6f T064: checkpoint 587 outputs and audit execution failures
9b138180 T064: record passed interface gate and full-run GPU queue
d4640a36 T064: dispatch persistent full run and record first GPU owner
a4b2b430 T064: freeze complete 1091-question paired reproduction
6d2b6898 T064: prepare full author-agent reproduction with durable queue
779fe6e1 T063: reproduce official agent and audit checkpoint comparison
3e8eee44 T063: freeze official agent comparison before inference
9fe50de8 T063: verify released checkpoint and seal preflight receipts
331bc38c T063: enforce native input identity and complete processor checks
0a0b9b80 T063: prepare official InSight-doc reproduction and CPU audits
e87c5ba0 T062: test complementary exploration and close at interface gate
```

执行：

```
git fetch --no-tags ssh://yzx@58.198.176.189/home/yzx/doct/mpdoc-lab \
  codex/t060-eight-ideas-batch:refs/remotes/node01/t060
git merge -X theirs refs/remotes/node01/t060
```

- 本地分支原有 T061 两个提交（`1d4bf382`、`f3845d75`）及本次迁移前快照
  `ec0d4fa6` 均保留在历史中。
- 合并基为 `adc1d2dc`（T060）。两侧共同修改的受跟踪文件只有
  `research/STATUS.md`、`research/USER_DIRECTIVES.md`；按“远端更新”用 `-X theirs` 取远端版本。
  node01 的 STATUS 已包含其 T061（2026-11-18）完成结算，本机 2026-11-13 的 T061 RUNNING
  记录被其取代；本机 2026-11-13 的 T061 用户指令仍保存在提交 `f3845d75` 的历史中，
  当前 `USER_DIRECTIVES.md` 保留 node01 的版本并追加本次迁移条目。
- 合并提交：`2827f8e2`。

## 工作区（未提交/未跟踪文件）

node01 `git status -uall`（排除旧 `research/results/T029*`，本机已有）共 3221 个文件、
385 MB。按该清单 rsync 到本机后核对：

- `research/results/T061..T090` 文件清单：远端 1404 个全部到位；差异仅远端
  `__pycache__/*.pyc`（不迁入）与本机原有 T061 额外文件（保留）。
- 关键文件 sha256 与远端一致：`research/STATUS.md`、`research/USER_DIRECTIVES.md`、
  `research/reports/T090_report.md`、`research/protocols/T090_paper_evidence.md`。
- 随机抽取 20 个 results 文件 sha256 与远端一致。
- T090 artifacts 首次同步漏了 251 个文件（6.9 MB），复查 size 差后重新 rsync 补齐；
  补齐后远端与本机目录一致。

## artifacts

本机与 node01 的 `artifacts/models`（312 个文件）及 `artifacts/{datasets,data}`
（557 个文件）经全量文件清单（路径+大小）比对 **完全一致**，未重复传输。

新增任务 artifacts 已同步（排除项见下）：

```
T060 T062 T063 T064 T065 T066 T067 T068 T069 T070 T071 T072 T073
T075 T076 T077 T078 T079 T080 T081 T082 T083 T084 T085 T087 T088 T089 T090
```

为适应磁盘空间，以下大目录**未迁入**：

| 目录 | 大小 | 说明 |
|---|---|---|
| `T063/models/` | 17.0 GB | InSight-doc-8B 权重，可重新下载 |
| `T079/corpus/` | 2.3 GB | T079 语料 |
| `T083/OvisOCR3/` | 1.7 GB | OvisOCR3 权重 |
| `envs/docmemo/` | 6.0 GB | Python 环境 |
| `envs/mineru/` | 7.0 GB | Python 环境 |

node01 的 `T061/`（353 MB，2026-11-18 等变一致性实验产物）以
`artifacts/T061_node01/` 迁入，未覆盖本机 `artifacts/T061/`（本机该目录 7.0 GB，
是 2026-11-13 T061 的隔离环境与产物，两者是不同实验）。
注意：node01 的 T061 结果路径仍写作 `artifacts/T061/...`，若要在本机重放需要改路径或做符号链接。

### T061 代码/结果的同名冲突（已处理）

node01 工作区里有一份**未跟踪**的 T061 实现（`src/t061/`、`scripts/t061_launch.sh`、
`research/results/T061/`、`research/reports/T061_report.md`），与本机已提交的 T061（十项思路版）
同名但内容不同。按远端状态清单 rsync 时它覆盖了本机 4 个受跟踪文件。处理：

1. 将来自 node01 的 56 个同名文件移到
   `artifacts/T061_node01/code/`（保留其代码、报告和结果）；
2. `git checkout HEAD -- src/t061 scripts/t061_launch.sh research/results/T061 research/reports/T061_report.md`
   恢复本机 T061 版本。

因此当前仓库的 T061 代码/报告/结果仍是本机 2026-11-13 版本，node01 的 T061 版本在
`artifacts/T061_node01/code/`，两者未混在一起。恢复后 `git diff HEAD` 对这四个路径为空，
`import src.t061.common` 正常；完整 unittest 套件在 180 s 超时内未跑完，未作为迁移验证结论。

历史任务 artifacts（本机原本没有）因磁盘不足**未迁入**，远端仍保留，主要有：
`T029_r2` 34 GB、`hf_cache` 16.5 GB、`T021` 10.8 GB、`T037` 9.0 GB、`T053` 8.3 GB、
`T048` 3.6 GB、`T045` 3.4 GB、`T047` 3.3 GB、`T039` 2.6 GB、`T032` 2.5 GB、
`T046` 2.3 GB、`T051` 2.0 GB，以及 T017–T059 其余目录。本机原有的
`DocLens`、`molorag`、`pagecache`、`SimpleDoc` 等未改动。

## Python 环境

已复制 `artifacts/envs/mpdoc`（8.5 GB）和 `artifacts/envs/doclens`（274 MB），
路径与原机一致（`/home/yzx/doct/artifacts/envs/...`，本机经 symlink 落到 DataDisk2）。

**可用性实测：**

- `envs/doclens/bin/python`：3.6.9，可启动。
- `envs/mpdoc/bin/python`：**无法在本机运行**：
  `/lib/x86_64-linux-gnu/libc.so.6: version 'GLIBC_2.28' not found`。
  本机实际 glibc 为 2.27（Ubuntu 18.04），node01 为 2.35（Ubuntu 22.04）。
  该环境的 torch 2.13 / transformers 5.17 / vllm 0.30 轮子要求新 glibc，直接拷贝不可用。

结论：跨机拷贝的 Python 环境只能作参考，后续实验必须在本机重建环境。
本机现有可用的 T061 隔离环境为 `artifacts/T061/env`（Python 3.12 / torch 2.5.1 / CUDA 12.1）。

## 磁盘结果

迁移前 `/DataDisk2` 可用 26 GB；迁移后可用约 **4.4 GB**。本次迁入约
12 GB 新任务 artifacts + 8.8 GB 环境 + 约 0.2 GB 仓库对象/工作区文件。

## 未执行 / 边界

- 未向 GitHub 推送，未改写 node01 的任何文件或分支。
- 未迁移 node01 上的凭据文件（`.deepseek_api_key` 等）与 `artifacts/secrets`。
- 未迁移 `envs/docmemo`、`envs/mineru` 及上述历史 artifacts（磁盘不足）。
- 本机原有 T061 实验分支、T061_r2 结果与 `artifacts/T061` 未删除、未覆盖。

## 复现命令

```bash
# git
git fetch --no-tags ssh://yzx@58.198.176.189/home/yzx/doct/mpdoc-lab \
  codex/t060-eight-ideas-batch:refs/remotes/node01/t060
git merge -X theirs refs/remotes/node01/t060

# 工作区文件（在 node01 生成清单后）
ssh yzx@58.198.176.189 'cd /home/yzx/doct/mpdoc-lab && git status --porcelain=v1 -z -uall \
  | tr "\0" "\n" | grep -v "^.. research/results/T029" | sed "s/^...//"' > /tmp/node01_files.txt
rsync -az --files-from=/tmp/node01_files.txt \
  yzx@58.198.176.189:/home/yzx/doct/mpdoc-lab/ /DataDisk2/yzx/doct/mpdoc-lab/

# artifacts / envs
rsync -a yzx@58.198.176.189:/home/yzx/doct/artifacts/T090/ /DataDisk2/yzx/doct/artifacts/T090/
rsync -aH yzx@58.198.176.189:/home/yzx/doct/artifacts/envs/mpdoc \
  /DataDisk2/yzx/doct/artifacts/envs/
```