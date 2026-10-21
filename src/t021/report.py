"""Render a CPU-only Chinese progress/final report from retained T021 artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from zoneinfo import ZoneInfo

from src.t021.prepare import OUT, ROOT, read_rows, verify_freeze
from src.t021.judge import fingerprint, valid_judgment

METHODS = ("sd", "sdp", "docmemo", "doclens")
LABELS = {"sd": "SD", "sdp": "SDP", "docmemo": "DocMemo", "doclens": "DocLens"}
EXPECTED = {name: 200 if name == "doclens" else 1091 for name in METHODS}
REPORT = ROOT / "research/reports/T021_report.md"
LOCAL_TZ = ZoneInfo("Asia/Shanghai")


def load(path, fallback=None):
    path = Path(path)
    if not path.exists():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_time(value=None):
    return (datetime.now(LOCAL_TZ) if value is None else datetime.fromtimestamp(value, LOCAL_TZ)).strftime("%Y-%m-%d %H:%M:%S %Z")


def link(path, report=REPORT):
    import os
    return f"[{Path(path).name}]({os.path.relpath(Path(path), Path(report).parent)})"


def percent(value):
    return f"{100 * value:.2f}%" if isinstance(value, (int, float)) else "未完成"


def number(value, digits=2):
    if not isinstance(value, (int, float)):
        return "未知"
    return str(int(value)) if value == int(value) else f"{value:.{digits}f}"


def metric_cell(group):
    if not group or not group.get("complete"):
        return "未完成"
    return f"{int(group['correct'])}/{group['expected_count']}（{percent(group['accuracy'])}）"


def read_snapshot(output):
    names = ("metrics.json", "progress.json", "smoke_gate.json", "completion.json", "runtime_completion.json",
             "freeze.json", "run_freeze.json", "server.json", "judge_probes.json", "preflight.json",
             "transport_uninstrumented_v0/incident.json")
    values, inputs = {}, {}
    for name in names:
        path = output / name
        if path.exists():
            raw = path.read_bytes()
            values[name] = json.loads(raw)
            inputs[name] = hashlib.sha256(raw).hexdigest()
        else:
            values[name] = {}
    ledger = output / "executed_commands.jsonl"
    commands = []
    if ledger.exists():
        raw = ledger.read_bytes()
        for line in raw.splitlines():
            if line.strip():
                try:
                    commands.append(json.loads(line))
                except ValueError:
                    # A live writer may be appending one row; do not invent it.
                    break
        inputs["executed_commands.jsonl"] = hashlib.sha256(raw).hexdigest()
    return values, inputs, commands


def validate_metrics(metrics, output):
    problems = []
    if not metrics:
        return ["尚无正式metrics.json"]
    for name, source in (("cohort", "cohort.jsonl"), ("common", "common200.jsonl")):
        if metrics.get(name + "_sha256") != sha(output / source):
            problems.append(source + "与metrics摘要不一致")
    cohort = {row["sample_id"]: row for row in read_rows(output / "cohort.jsonl")}
    common = {row["sample_id"] for row in read_rows(output / "common200.jsonl")}
    for method in METHODS:
        data = metrics.get("methods", {}).get(method, {})
        group = data.get("planned", {}).get("all", {})
        if not group.get("complete") or group.get("expected_count") != EXPECTED[method]:
            problems.append(LABELS[method] + "尚未全数完成")
        if (group.get("generated_count") != EXPECTED[method]
                or group.get("resolved_score_count") != EXPECTED[method]
                or group.get("missing_result_ids") or group.get("missing_judgment_ids")
                or group.get("unresolved_judge_ids")):
            problems.append(LABELS[method] + "存在缺失或未决判分")
        for kind in ("results", "scores"):
            expected_path = output / "formal" / method / (kind + ".jsonl")
            actual_path = data.get(kind + "_file")
            if (not actual_path or Path(actual_path).resolve() != expected_path.resolve()
                    or not expected_path.exists() or data.get(kind + "_sha256") != sha(expected_path)):
                problems.append(LABELS[method] + "的" + kind + "源文件或摘要不一致")
        result_path = output / "formal" / method / "results.jsonl"
        score_path = output / "formal" / method / "scores.jsonl"
        if result_path.exists() and score_path.exists():
            try:
                result_rows, score_rows = read_rows(result_path), read_rows(score_path)
                results = {row["sample_id"]: row for row in result_rows}
                scores = {row["sample_id"]: row for row in score_rows}
                wanted = common if method == "doclens" else set(cohort)
                if set(results) != wanted or set(scores) != wanted or len(results) != len(result_rows):
                    problems.append(LABELS[method] + "原文件的样本身份不完整或重复")
                for sid in wanted & results.keys() & scores.keys():
                    row = scores[sid]
                    if (row.get("method") != method or row.get("unresolved_judge") is not False
                            or row.get("score") not in (0, 1) or not valid_judgment(row.get("raw_result"))
                            or row.get("generation_fingerprint") != fingerprint(results[sid], cohort[sid])):
                        problems.append(LABELS[method] + "原文件存在未决或不匹配的判分")
                        break
            except (KeyError, ValueError, TypeError):
                problems.append(LABELS[method] + "原文件暂不可完整解析")
    return problems


def runtime_released(snapshot):
    runtime = snapshot["runtime_completion.json"]
    if runtime.get("live") is not False:
        return False
    server = snapshot["server.json"]
    session = runtime.get("session", {})
    return bool(server and session) and all(server.get(key) == session.get(key) for key in ("pid", "start_ticks", "pgid"))


def update_status(done):
    path = ROOT / "research/STATUS.md"
    rows = path.read_text(encoding="utf-8").splitlines()
    for index, row in enumerate(rows):
        if row.startswith("| T021 |"):
            parts = row.split("|")
            parts[4] = " DONE " if done else " RUNNING "
            if done:
                parts[5] = " - "
                parts[6] = " SD/SDP/DocMemo各fresh1091、DocLens预冻结200的新生成及gpt-6-luna判分完成，全部原始判分已决，GPU1自建服务已释放；页面/图像/调用/耗时与未知试跑成本分别报告。后续诊断和方法验证尚未执行；见T021_report.md。 "
            rows[index] = "|".join(parts)
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            return
    raise ValueError("STATUS.md has no T021 row")


def render(output=OUT, report=REPORT, final=False):
    output, report = Path(output), Path(report)
    verify_freeze(output)
    snapshot, inputs, commands = read_snapshot(output)
    metrics, progress = snapshot["metrics.json"], snapshot["progress.json"]
    gate, completion = snapshot["smoke_gate.json"], snapshot["completion.json"]
    metric_problems = validate_metrics(metrics, output)
    final_problems = list(metric_problems)
    if gate.get("passed") is not True:
        final_problems.append("四方法smoke执行门尚未通过")
    if (completion.get("generation_and_grading_finished") is not True
            or completion.get("analyzer_exit_code") != 0 or completion.get("independent_failures")):
        final_problems.append("completion.json尚未确认全部新生成、判分及分析完成")
    released = runtime_released(snapshot)
    done = final and not final_problems and released
    status = "DONE" if done else "RUNNING"
    created = local_time()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "未知"
    lines = ["# T021：统一配置新基线", "", f"- 状态：{status}；报告生成：{created}。",
             f"- 仓库提交：`{commit}`；实际执行源码以 `run_freeze.json` 的摘要为准。",
             "- GPU：1；" + ("自建服务已释放，见runtime_completion.json。" if released else "尚未确认本次服务释放；不标记DONE。"), "",
             "## SUMMARY", ""]
    if not metric_problems:
        lines.append("三套1091题与DocLens固定200题的新生成及判分已完成；以下成绩来自正式逐题结果。" +
                     ("" if released else "服务释放仍待确认。"))
    else:
        lines.append("当前优先执行统一试跑与四套新基线；正式结果尚未齐全，不发布最终准确率或方法排名。")
    strata = snapshot["freeze.json"]["common_strata"]
    lines += ["Qwen3.5-9B、原生thinking关闭、输出上限16384、上下文131072；同一原提示词gpt-6-luna仅评终答。DocLens保留Te=8/Ta=8及裁决。",
              f"共同200题在新评分前仅按数据元信息冻结：NA{strata['NA']}、单页{strata['single']}、多页{strata['multi']}、可答无有效证据页标注{strata['unannotated']}。六题smoke与其无交集，正式全量重新生成。", "",
              "## RESULTS", ""]
    if progress:
        lines += [f"进度快照：{local_time(progress['unix'])}，来源 {link(output / 'progress.json', report)}。以下为快照计数。", "",
                  "| 方法 | smoke生成/6 | 正式生成/计划 | 正式已评分 |", "|---|---:|---:|---:|"]
        for method in METHODS:
            data = progress.get("methods", {}).get(method, {})
            smoke, formal = data.get("smoke", {}), data.get("formal", {})
            lines.append(f"| {LABELS[method]} | {smoke.get('generated', 0)}/6 | {formal.get('generated', 0)}/{EXPECTED[method]} | {formal.get('scored', 0)} |")
        lines.append("")
    if gate:
        lines.append(f"Smoke执行门：{'通过' if gate.get('passed') else '尚未通过'}，来源 {link(output / 'smoke_gate.json', report)}；该门检查执行完整性，不以准确率选配置。")
    else:
        lines.append("四方法smoke执行门尚无完成工件。")
    if not metric_problems:
        lines += ["", f"正式准确率来源 {link(output / 'metrics.json', report)}；可答/NA与共同200题分别比较。", "",
                  "| 方法 | 正式范围 | 正式正确数/准确率 | 可答 | NA | 共同200题 |", "|---|---|---:|---:|---:|---:|"]
        for method in METHODS:
            data = metrics["methods"][method]
            group = data["planned"]
            lines.append(f"| {LABELS[method]} | {EXPECTED[method]}题 | {metric_cell(group['all'])} | {metric_cell(group['answerable'])} | {metric_cell(group['NA'])} | {metric_cell(data['common200']['all'])} |")
        lines += ["", "| 方法 | 在线调用 | 回答源页阅读 | 图像暴露 | 逐题耗时合计秒 | usage未知调用 |", "|---|---:|---:|---:|---:|---:|"]
        for method in METHODS:
            group = metrics["methods"][method]["planned"]["all"]
            values = [number(group.get(field, {}).get("sum")) for field in ("calls", "reading_pages", "image_exposures", "elapsed_seconds")]
            result_rows = read_rows(output / "formal" / method / "results.jsonl")
            missing = sum(row["unknown_usage_calls"] for row in result_rows) if all("unknown_usage_calls" in row for row in result_rows) else "未知"
            lines.append(f"| {LABELS[method]} | " + " | ".join(values) + f" | {missing} |")
        lens = metrics["methods"]["doclens"]["planned"]["all"]
        lines += ["", "DocLens导航源页暴露/回答源页暴露/裁剪图暴露：" + "/".join(number(lens.get(field, {}).get("sum")) for field in
                  ("nav_page_exposures", "answer_page_exposures", "crop_image_exposures")) + "。单页/多页/无标注分层与逐题成本完整保留在metrics.json。"]
    else:
        lines += ["", "正式准确率：未发布。缺失/未决或校验状态：" + "；".join(dict.fromkeys(metric_problems)) + "。"]
    session = snapshot["runtime_completion.json"].get("session", {})
    if session.get("occupied_seconds") is not None:
        lines += ["", f"本次GPU服务实际占用 {number(session['occupied_seconds'])} 秒（该会话；来源runtime_completion.json），区别于并发逐题耗时合计。"]
    lines += ["", "`reading_pages`是回答阶段源页阅读次数，重复和DocLens回答采样计入；图像暴露另含裁剪图。导航OCR页、回答源页、裁剪图分列，裁剪不当作新页面。静态摘要/向量/排名/OCR资源沿用，离线预处理成本未知，不能并入本轮在线速度收益。", "",
              "## DEVIATIONS", "",
              "保留方法检索、选页、分析、重试与停止流程；修复SD/SDP物理图像与标签对齐，统一明确终答抽取。原max_round=3仍是聊天轮次，不解释为三次完整QA。", "",
              "## ANOMALIES", "",
              "首次试跑因SDK默认httpx2绕过最初记录器，已知3条完成HTTP200日志；完整请求数、实际thinking和token成本未知。已停止并归档transport_uninstrumented_v0，不评分；后续强制受记录httpx后重跑。未知成本不计为0，已知token总量只能视为下界。",
              "原始裁判结果保留；execution_failure_zero_v1仅将生成/抽取失败的报告分覆盖为0。裁判异常或无效JSON保留未决，不当作已正常判错。"]
    if snapshot["freeze.json"].get("metadata_correction"):
        lines.append("元信息v2修正：原始0144/0189/0941的证据页[0]无效，改列无有效页标注；全量该层12题、单页477题。共同200题的ID和顺序完全不变，仅0941移层；smoke文件不变。原数据/输入身份不改，v1文件及原prepare源码先归档metadata_v1；迁移前无正式行及smoke判分，原始抽样时间与修正时间、父版本摘要分开保留。")
    if completion.get("independent_failures"):
        lines.append("当前独立作业异常：`" + json.dumps(completion["independent_failures"], ensure_ascii=False).replace("`", "'") + "`。")
    lines += ["", "## OWN ANALYSIS", "",
              "T021当前任务是建立新基线。随后从新版SDP轨迹冻结60–80题，区分找页、选页、读事实、用事实；包含正确和NA对照。先在开发集验证一个对应改动，再用独立固定小样本确认，有效才跑新方法1091题及消融。T020六十题仅作已知问题回归。", "",
              "## REPRODUCIBILITY", "",
              f"实际启动命令及时间见 {link(output / 'executed_commands.jsonl', report)}；来源摘要见 {link(output / 'report_inputs.json', report)}。该清单绑定本次读取的进度/结果；运行中的账本后续会继续增长。", "",
              "```bash", "python -m src.t021.prepare --verify", "python -m src.t021.run status", "python -m src.t021.report" + (" --final" if final else ""), "```"]
    analyses = [entry["command"] for entry in commands if "src.t021.analyze" in entry.get("command", [])]
    if analyses:
        lines += ["", "本次正式指标的实际重算命令（CPU）：", "", "```bash", shlex.join(analyses[-1]), "```"]
    if not metric_problems:
        lines += ["", "| 方法 | 正式结果SHA256 | 原始评分SHA256 |", "|---|---|---|"]
        for method in METHODS:
            data = metrics["methods"][method]
            lines.append(f"| {LABELS[method]} | `{data['results_sha256']}` | `{data['scores_sha256']}` |")
    lines += ["", "## QUESTIONS", "", "无新增用户确认请求；未完成阶段保持未完成状态。", ""]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    provenance = {"created_local": created, "report": str(report), "report_sha256": sha(report),
                  "status": status, "final_requested": final, "final_validation_problems": final_problems,
                  "runtime_released": released, "input_sha256": inputs,
                  "actual_commands": commands, "renderer_sha256": sha(Path(__file__))}
    (output / "report_inputs.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if final:
        update_status(done)
        if final_problems:
            raise ValueError("Final report withheld: " + "; ".join(dict.fromkeys(final_problems)))
    return {"report": str(report), "status": status, "runtime_released": released,
            "complete_formal_metrics": not metric_problems, "input_count": len(inputs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Require all formal scores resolved; mark DONE only after runtime release")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--report-file", type=Path, default=REPORT)
    args = parser.parse_args()
    print(json.dumps(render(args.output_dir, args.report_file, args.final), ensure_ascii=False))


if __name__ == "__main__":
    main()
