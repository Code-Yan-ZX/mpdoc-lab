"""Resolve SDP module identities and a design-only research boundary on CPU."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T027"
CARD = ROOT / "research/methods/SDP.md"

MODULES = [
    dict(id="page_summary_resource", name="离线页摘要", origin="DocMemo预处理流程（只复用静态产物）",
         stage="offline_resource", inputs="PDF页图像、可提取页文字", outputs="物理页码→静态页摘要",
         symbols=[("/home/yzx/doct/artifacts/DocMemo/preprocess/generate_summaries.py", "summarize_page")],
         note="不是DocMemo记忆模块；生成成本未计入历史在线成本。"),
    dict(id="candidate_retrieval", name="ColQwen2.5候选页召回", origin="既有ColQwen2.5多向量检索＋本地离线缓存读取",
         stage="offline_producer_online_lookup", inputs="原问题、文档页embedding", outputs="候选物理页top30",
         symbols=[("preprocess/generate_query_top_pages.py", "main"), ("agent/retriever_agent.py", "_load_query_top_pages_cache"),
                  ("agent/retriever_agent.py", "custom_generate_reply")],
         note="工作配置在线读取既有结果，不运行新的编码器；缓存文件不是新的召回算法。"),
    dict(id="summary_selection", name="SimpleDoc摘要导航选页", origin="继承SimpleDoc流程和导航提示",
         stage="online", inputs="原问题、候选页摘要（按物理页数字排序）", outputs="所选页码、问题相关导航概述",
         symbols=[("modules/step02_page_retrieval.py", "query_llm_for_page_retrieval"),
                  ("modules/step02_page_retrieval.py", "extract_relevant_pages"),
                  ("modules/step02_page_retrieval.py", "extract_document_summary")],
         note="同样属于SD；不是SDP新增选页算法。"),
    dict(id="visual_qa", name="SimpleDoc所选页多模态QA", origin="继承SimpleDoc ReasoningAgent及QA核心",
         stage="online", inputs="原问题、所选PDF页图像、页号、导航概述、可用页文字",
         outputs="QA原始回复、终答或继续检索请求",
         symbols=[("agent/reasoning_agent.py", "custom_generate_reply"),
                  ("modules/step03_target_page_qa.py", "convert_pdf_pages_to_base64_images"),
                  ("modules/step03_target_page_qa.py", "query_llm_with_images")],
         note="历史无text_doc缓存时页文字为空；不能写成每题都实际输入了PDF文字。"),
    dict(id="controller", name="SimpleDoc交替调度", origin="继承普通GroupChat controller",
         stage="execution", inputs="检索Agent与QA Agent的消息", outputs="按聊天消息预算交替调度",
         symbols=[("pipeline/groupchat_controller.py", "create_groupchat")],
         note="max_iter=3是检索→一次QA→末检索，不是三轮QA；末检索没有后续QA。"),
    dict(id="evaluation_adapter", name="运行与评价适配", origin="共享T021适配与离线revision-v2评测",
         stage="infrastructure", inputs="原始请求/回复与物理页图像", outputs="页图对齐、wire账本、统一终答",
         symbols=[("src/t021/baselines.py", "_patch_simpledoc"), ("src/t021/response.py", "extract_final"),
                  ("src/t021_revision/response.py", "extract_final")],
         note="SD/SDP共享；在线v1与离线v2分开声明，不是SDP创新。"),
]

PRIOR = [
    dict(id="operator_coverage", name="操作需求驱动证据覆盖控制", report="research/reports/T015_report.md",
         conclusion="未确认超过通用充分性主动对照，格式门未过；不能将次要臂最高分替换主结论。"),
    dict(id="question_constraints", name="问题约束驱动补读", report="research/reports/T017_report.md",
         conclusion="相对普通补读未确认收益。"),
    dict(id="neighbor_expansion", name="邻页/续表扩展", report="research/reports/T020_report.md",
         conclusion="未确认关系扩展收益；不能把oracle补齐空间当作自动算法收益。"),
    dict(id="pre_read_applicability", name="读页前五字段适用性筛查", report="research/reports/T020_report.md",
         conclusion="本批改善均未新增页，相对同页重读未确认；不同于读后固定事实的合并实验。"),
    dict(id="fact_first_reader", name="先抽原页事实再普通合并", report="research/reports/T022_report.md",
         conclusion="未通过确认；两臂合并器相同，事实优先臂没有独有必要事实恢复，不换名重复宣称新方向。"),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(name):
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def symbol(name, identifier):
    path = resolve(name)
    tree = ast.parse(path.read_text())
    matches = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))
               and node.name == identifier]
    if not matches:
        raise AssertionError(f"Missing actual symbol: {name}:{identifier}")
    node = min(matches, key=lambda value: value.lineno)
    return dict(path=str(path), symbol=identifier, line=node.lineno, file_sha256=sha(path))


def build():
    # _args/describe are standard-library only; no agents or API clients loaded.
    from src.t026.working_variant import describe

    description = describe()
    args = description["args"]
    assert (args["max_pages"], args["max_call_retries"]) == (0, 1)
    assert description["historical_results_applicable"] is False
    active = []
    for data in MODULES:
        entry = {key: value for key, value in data.items() if key != "symbols"}
        entry.update(code=[symbol(*ref) for ref in data["symbols"]], new_algorithm=False,
                     independently_validated_sdp_gain=False)
        active.append(entry)
    source_paths = {Path(code["path"]) for item in active for code in item["code"]}
    source_paths.update(ROOT / item["report"] for item in PRIOR)
    source_paths.update(ROOT / name for name in (
        "src/t026/working_variant.py", "pipeline/run_sdp_working.py", "research/results/T026/working_variant.json",
        "research/results/T021/run_freeze.json", "research/reports/T022_SDP_provenance.md",
        "research/reports/T026_report.md", "src/t027/method_contract.py"))
    actual = {}
    for method in ("sd", "sdp"):
        path = ROOT / f"research/results/T021/revision_v2/formal/{method}/scores.jsonl"
        rr = rows(path)
        assert len(rr) == len({r["sample_id"] for r in rr}) == 1091
        actual[method] = sum(r["score"] == 1 for r in rr)
        source_paths.add(path)
    assert actual == dict(sd=628, sdp=664)
    cache_path = Path(args["query_top_pages_file"])
    source_paths.add(cache_path)
    trials = [{**item, "status": "implemented_not_confirmed", "report_sha256": sha(ROOT / item["report"])}
              for item in PRIOR]
    return dict(
        schema="SDP_method_contract_v1", display_name="基于SimpleDoc的本地实现", project_label="SDP",
        paper_short_name="SimpleDoc-local", name_is_algorithmic_novelty_claim=False,
        attribution_of_old36=dict(status="unresolved", prerequisite_for_future_research=False,
            never_transfer_to_new_module=True),
        versions=dict(
            historical=dict(id="T021-SDP-v2", kind="frozen_historical_system",
                extraction="offline revision-v2", cases=1091, correct=664, reference_sd_correct=628,
                max_pages=9, max_call_retries=3),
            working=dict(id=description["variant_id"], kind="unscored_working_backbone",
                entry="pipeline/run_sdp_working.py", max_pages=0, max_call_retries=1,
                correct=None, accuracy=None, inherits_historical_score=False,
                online_extraction="original T021 v1", comparable_future_scoring="shared offline revision-v2",
                full_old_baseline_rerun_required_to_start=False)),
        modules=active,
        resources=dict(summary_dir=args["summaries_dir"], candidate_cache=str(cache_path),
            candidate_cache_sha256=sha(cache_path), summary_provenance="T022_SDP_provenance.md",
            regenerate_preprocessing=False),
        component_enabled=dict(nine_page_cap=False, extra_agent_failure_retries=False,
            independent_plus=False, verifier=False, docmemo_memory=False, real_query_rewrite=False,
            multiple_qa_cycles=False, maxsim_score_injection=args["use_maxsim_scores"],
            force_top5=args["force_top5_maxsim"], budget_replacement=args["maxsim_budget_replace"]),
        existing_attempts=trials,
        next_candidate=dict(
            name="读后事实适用性筛选", id="post_read_fact_applicability", status="design_only",
            implemented=False, novelty_verified=False, quality_gain_verified=False,
            location="共用原页事实读取之后、共用最终合并之前",
            inputs=["原问题", "同一份原页reader实际产物（可含误读，不是已认证真实事实）", "每条事实的ID/页号/原文片段及实际可读条件"],
            proposed_difference="逐事实检查主体、时间、单位和范围是否满足问题；显式冲突与未知分开，不把未知等同不适用。",
            outputs=["每个fact_id的keep/drop/uncertain决定与来源理由", "交给共同渲染器的原始事实ID选择与未决条件"],
            difference_from_T022="T022只改变读取任务、合并器相同；本候选固定实际事实输入，研究读后使用规则。",
            shared_renderer="仅将keep/uncertain事实ID对应的原始文本送入final；不改写事实，不把各臂长理由或新答案提示送入final。",
            source_truth_boundary="fact records是实际模型阅读产物，可含误读；条件相容不等于事实真实性认证。",
            identical_final_requests="执行协议中先固定精确相同final请求的处理/复用规则，禁止看结果后决定。",
            difference_from_T020="T020五字段筛查发生在原页事实取得之前；本候选要求先有同一份真实读后事实。",
            arms=[dict(id="A", role="ordinary_processing", step1="普通相关事实选择/整理（有用的主动处理，不改写事实）"),
                  dict(id="G", role="generic_review", step1="通用相关性与充分性复核"),
                  dict(id="M", role="applicability", step1="逐事实显式适用条件复核")],
            primary_contrast="M-G", secondary_contrast="M-A",
            shared_step2="完全相同的最终合并器；3臂相同总调用、输入事实、页图暴露与输出上限",
            shared_schema="所有第一步使用相同fact_id/keep-drop-uncertain/理由/未决项结构与长度上限；覆盖同一批全部ID，遗漏按共同uncertain处理；不以空调用凑预算。",
            sample_selection_done=False, prompts_frozen=False, run_authorized_by_this_contract=False,
            interpretation="这是设计中的局部机制对照，不等于工作底座已有效，也不是全球新颖性证明。"),
        future_evidence_requirements=dict(
            fixed=["预先冻结的样本与全部失败分母", "PDF身份/物理页号/实际图像字节", "摘要与候选资源",
                   "模型服务和采样字段，记录实际wire seed", "调用/输出/页面预算", "共同终答提取与原gpt-6-luna evaluator"],
            report=["总体、可答、NA", "配对救回/改错与原正确题退化", "执行失败与模块实际触发率",
                    "必要事实恢复及适用判断的原文机制核查", "实际tokens/调用/图片暴露/耗时", "文档聚类配对区间"],
            no_full_baseline_rerun_as_gate=True, no_gt_or_oracle_as_runtime_input=True,
            no_new_accuracy_from_human_or_agent=True, new_module_gain_must_be_directly_controlled=True),
        paper_description="我们以SimpleDoc的摘要导航与多模态问答流程为基础，使用ColQwen2.5候选页检索，并复用DocMemo预处理产生的静态页摘要。上述继承组件构成实验底座；后续新增机制的贡献在相同执行条件下单独评估。",
        source_bindings={str(path): sha(path) for path in sorted(source_paths)},
        new_generation_calls=0, new_judge_calls=0, new_encoder_calls=0, gpu_calls=0)


def markdown(contract):
    lines = ["# SDP方法定义卡", "", "2026-10-22。当前规范名称：**基于SimpleDoc的本地实现（SimpleDoc-local；项目标签SDP）**。",
        "", "SDP是实验底座标签，不是已证实的创新算法名。历史净36题归因仍未决，但不再阻塞未来新增机制的研究。",
        "", "## 真实组件与来源", "", "| 模块 | 做什么 | 来源／身份 | 实际实现 |", "|---|---|---|---|"]
    for module in contract["modules"]:
        code = module["code"][0]
        location = f"{code['path']}:{code['line']}"
        lines.append(f"| {module['name']} | {module['inputs']} → {module['outputs']} | {module['origin']}；继承/基础组件 | `{location}` `{code['symbol']}` |")
    lines += ["", "上述模块均可准确命名；它们不是SDP新增有效模块的清单。DocMemo只提供静态摘要预处理产物，没有启用其记忆读写。",
        "", "```mermaid", "flowchart LR", '  Q[原问题] --> C[ColQwen候选页]', '  S[离线页摘要] --> N[SimpleDoc摘要选页]',
        '  C --> N', '  N --> P[所选PDF页图像]', '  P --> V[SimpleDoc视觉QA]', '  N -->|导航概述| V', '  V --> A[原始回复及统一终答提取]', "```",
        "", "## 版本与成绩归属", "", "| 版本 | 页帽／总尝试数 | 成绩归属 |", "|---|---|---|",
        "| 历史T021 SDP，离线v2评分 | 9页／3次 | 664/1091，原SD628；只属于这套历史实现 |",
        "| 当前工作配置 `sdp_working_uncapped_single_attempt` | 无硬页帽／1次 | **未运行、未评分**；不能贴664或+36 |",
        "", "工作入口：`python3 pipeline/run_sdp_working.py --describe`。模型、提示、摘要、候选和原控制流程沿用T021；在线原v1提取与未来统一离线v2评测分开声明。max_iter=3实际只有一次QA。",
        "", "## 论文基础系统描述", "", "> " + contract["paper_description"],
        "", "## 已经试过，不能换名当作新成功模块", "", "| 实现机制 | 已有结论 |", "|---|---|"]
    for trial in contract["existing_attempts"]:
        lines.append(f"| {trial['name']} | {trial['conclusion']} 见`{trial['report']}` |")
    lines += ["", "## 下一步候选接口", "", "**读后事实适用性筛选**：设计中的候选模块，尚未实现、未实验，也没有新颖性结论。",
        "", "输入是同一份原页reader实际产物，而非各臂重新读取的不同事实；实际阅读产物仍可包含误读，不是已认证真实事实。研究实体、时间、单位、范围是否适用于问题；冲突与未知分别记录。它接在共用事实读取之后、共用最终合并之前。",
        "", "这不同于T022的先抽事实（只变读取，合并相同），也不同于T020读页前的摘要字段筛查。它是本地未完成的读后对照条件，不能据此宣称世界首次或必然有效。",
        "", "计划3臂：A普通事实整合、G通用复核、M显式适用性复核；共同渲染器只将keep/uncertain事实ID的原始文本送给相同合并器，不改写事实，不把各臂长理由或新答案提示送入final。各臂2次调用、相同fact records、页图暴露、输出上限和第一步结构。**主比较M−G，M−A为次比较**，避免额外一次复核或调用解释收益。第一步必须是有用的处理，不能用空调用凑预算。三臂均输出同一批fact_id的keep/drop/uncertain，遗漏按共同uncertain规则处理，不默删事实。",
        "", "当前未选样、未冻结提示、未运行。执行前仍需把状态字段/适用判断规则、触发日志、预算和确认门写成单独协议；本定义卡不直接授权执行。",
        "", "## 后续推进规则", "", "1. 不再将解释旧36题作为进入下一步的门槛；历史归因保留未决。",
        "2. 新增机制使用自己的描述性模块名，逐项指明在现有流程中改了哪个输入、状态、决策或输出。",
        "3. 未来小试同时运行同批冻结样本上的共同起点/主动对照和新增机制；不先重跑旧1091基线。",
        "4. 统一离线v2终答提取与原gpt-6-luna评测，记录实际成本、失败、触发率、损伤和配对区间；原文核查不替代裁判。",
        "5. 名称代表机制身份；创新性和收益必须分别由文献核查及公平实验支持。",
        "", "机器可读合同：`research/results/T027/method_contract.json`；复算：`python3 -m src.t027.method_contract --check`。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the method contract and definition card")
    parser.add_argument("--check", action="store_true", help="verify the saved contract/card against actual code and settings")
    args = parser.parse_args()
    contract = build()
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        CARD.parent.mkdir(parents=True, exist_ok=True)
        (OUT / "method_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n")
        CARD.write_text(markdown(contract))
    if args.check:
        assert json.loads((OUT / "method_contract.json").read_text()) == contract, "contract/code mismatch"
        assert CARD.read_text() == markdown(contract), "card/contract mismatch"
        print(json.dumps(dict(passed=True, modules=len(contract["modules"]),
            bound_source_files=len(contract["source_bindings"]), cap=0, total_attempts=1,
            inherited_modules_with_novelty_claims=0, old36_blocks_future_research=False,
            working_accuracy=None, next_module_implemented=False, inference_calls=0)))
    if not args.write and not args.check:
        print(json.dumps(contract, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
