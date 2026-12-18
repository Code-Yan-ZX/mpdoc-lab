# T064：官方 InSight-doc 全量受控复现

## SUMMARY

状态 **INCOMPLETE**；2182/2182个终态结果，2182/2182个标签，完整计划每组1091题、133个物理PDF。

## RESULTS

base: 已知正确326，已结清1089/1091，完整分母界限[0.29880843263061413, 0.3006416131989001]；准确率未报告；insight: 已知正确572，已结清1090/1091，完整分母界限[0.5242896425297892, 0.5252062328139322]；准确率未报告。未结清或未进入正式；仅报告完整1091分母差值界限[22.36480293308891, 22.639780018331805]pp，不以已完成子集冒充全量。

已知执行失败（按冻结终答覆盖计0）：base 304、insight 2；unknown仍为null。技术接口题包括在1091中，不额外重跑。分组与14题T063暴露/1077题历史remainder诊断见summary.json，均非新独立测试。

## DEVIATIONS

源纠正：{"mi_phone.pdf": {"n_pages": 37, "pdf_path": "/home/yzx/doct/artifacts/T064/source_corrections/mi_phone.pdf", "pdf_sha256": "c5feec13dc1033920affd4fb6dff558d265f917fd19aaa21fe39ce15b31a1712", "provenance": {"author_commit": "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384", "bytes": 24877442, "full_135_identity_audit": "/home/yzx/doct/artifacts/T064/source_audit/github_all_pdf_identity_audit.json", "git_blob_sha1": "0322b63e1aa0b578b27a9746f2bb0eb86da733d5", "hf_lfs_sha256": "c5feec13dc1033920affd4fb6dff558d265f917fd19aaa21fe39ce15b31a1712", "hf_revision": "2ff6aa9237fc777b6627dc57a486e9225ac5fb86", "url": "https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/data/documents/mi_phone.pdf"}, "reason": "official-source correction"}}。正确mi_phone仅用于T064，两组相同；旧T053/T063结果未改。与历史9B管线还存在模型、Agent、输入和来源差异，不能作单一因果比较。

本轮native引擎图片上限512、GPU memory utilization .80；作者256K/Ray/原依赖和原论文评价器与本地128K/native vLLM/standing评价存在偏离。预检最长初始输入122987 token，131072上下文剩余8085 token，原作者clamp会相应限制响应；CPU完整页编码通过不表示468页已在GPU完成，实际执行状态以终态和native记录为准。

## ANOMALIES

原生合同失败request IDs：[]。没有终态的计划身份仍计入1091完整分母；裁判或生成unknown保持null。

Native物理调用9687次，received 9687；输入token {'total': 124349756, 'known_subtotal': 124349756, 'known': 9687, 'unknown': 0}，输出token {'total': 1309781, 'known_subtotal': 1309781, 'known': 9687, 'unknown': 0}。裁判物理调用1876次，未决0，失败/未知3。owner累计秒{'total': 94730.88564137556, 'known_subtotal': 94730.88564137556, 'known': 5, 'unknown': 0}；最终workflow wall秒None，当前观察elapsed秒249158.41459703445。生成请求时间、含模型加载的owner时间与wall分别记账；workflow_complete尚未存在时，wall为null，elapsed只是本次离线分析快照；未知usage不作0。

## OWN ANALYSIS

这比较作者checkpoint与原8B在同一作者核心中的表现；没有加入或验证我们的互补探索、对称破缺或等变创新，没有zoom消融。数据全部历史曝光，训练重合未知，不主张独立泛化或外部SOTA。

## QUESTIONS

公开checkpoint的训练重合与新机制收益均未由此实验识别；本轮不自动扩展实验。

全部计数、分层、界限、配对CSV、原生/裁判wire与owner来源见[summary](/home/yzx/doct/mpdoc-lab/research/results/T064/summary.json)。冻结计划SHA `e877cd62aa2235d631118f6aaceec57cce1b32742300f2980a05968bd96ca050`。本报告由无模型/API/GPU调用的离线analyze生成。
