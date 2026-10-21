"""Refresh a CPU-only, marked T021 GPU 2 addendum without changing frozen code."""
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t018.runtime import owned

OUT = ROOT / 'research/results/T021'
SCALING = OUT / 'scaling'
REPORT = ROOT / 'research/reports/T021_report.md'
BEGIN = '<!-- T021_GPU2_SCALING_BEGIN -->'
END = '<!-- T021_GPU2_SCALING_END -->'
METHODS = ('sd', 'sdp', 'docmemo', 'doclens')
LABELS = dict(sd='SD', sdp='SDP', docmemo='DocMemo', doclens='DocLens')


def load(path, fallback=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {} if fallback is None else fallback


def rows(path):
    try:
        content = Path(path).read_text().splitlines()
    except FileNotFoundError:
        return []
    output = []
    for line in content:
        if not line.strip():
            continue
        try:
            output.append(json.loads(line))
        except json.JSONDecodeError:
            # A concurrent append can leave the last physical row incomplete.
            continue
    return output


def number(value, digits=1):
    return f'{value:.{digits}f}' if isinstance(value, (int, float)) else '未知'


def local_time(value):
    if not isinstance(value, (int, float)):
        return '尚未记录'
    return datetime.fromtimestamp(value, ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S CST')


def key(record):
    return tuple(record.get(field) for field in ('pid', 'start_ticks', 'pgid'))


def service_info(gpu, now):
    base = OUT if gpu == 1 else SCALING
    prefix = '' if gpu == 1 else 'gpu2_'
    record = load(base / (prefix + 'server.json'))
    completion = load(base / (prefix + 'runtime_completion.json'))
    sessions = {key(row): row for row in rows(base / (prefix + 'server_sessions.jsonl'))}
    if completion.get('session'):
        sessions[key(completion['session'])] = completion['session']
    total = sum(row.get('occupied_seconds', 0.) for row in sessions.values())
    error = None
    if not record or record.get('state') == 'released':
        live = False
    else:
        try:
            live = bool(owned(record))
        except (AssertionError, OSError, KeyError) as exc:
            live, error = None, str(exc)
    if live and key(record) not in sessions:
        total += max(0., now - record['launched_unix'])
    elif not live and record.get('state') == 'released' and key(record) not in sessions:
        total += record.get('occupied_seconds', 0.)
    incomplete = bool(record and key(record) not in sessions and live is not True
                      and record.get('state') != 'released')
    return dict(live=live, seconds=total, incomplete=incomplete, identity_error=error,
                sessions=len(sessions), record=record)


def costs():
    result = {gpu: dict(started=0, ended=0, pending=0, unknown_usage=0,
                        prompt_tokens=0, completion_tokens=0, http_seconds=0.) for gpu in (1, 2)}
    for method in METHODS:
        events = rows(OUT / 'formal' / method / 'requests.jsonl')
        if method == 'docmemo':
            # Before the old active sample settles, GPU2 already writes a
            # disjoint shard. After merging, request IDs deduplicate both paths.
            events += rows(SCALING / 'fresh_docmemo_shard' / 'requests.jsonl')
        starts, ends = {}, {}
        for event in events:
            request_id = event.get('request_id')
            if request_id and event.get('event') == 'start':
                starts[request_id] = event
            elif request_id and event.get('event') == 'end':
                ends[request_id] = event
        for request_id in starts.keys() | ends.keys():
            event = ends.get(request_id, starts.get(request_id))
            try:
                port = urlsplit(event.get('url', '')).port
            except ValueError:
                continue
            if port not in (8044, 8045):
                continue
            group = result[1 if port == 8044 else 2]
            group['started'] += int(request_id in starts)
            if request_id not in ends:
                group['pending'] += 1
                continue
            group['ended'] += 1
            usage = event.get('usage') or {}
            if not all(isinstance(usage.get(field), (int, float))
                       for field in ('prompt_tokens', 'completion_tokens')):
                group['unknown_usage'] += 1
            else:
                group['prompt_tokens'] += usage['prompt_tokens']
                group['completion_tokens'] += usage['completion_tokens']
            group['http_seconds'] += event.get('elapsed_seconds') or 0.
    return result


def throughput_rows(migration):
    observed = load(SCALING / 'throughput.json')
    before = migration.get('baseline_throughput', {})
    after = (observed.get('methods') or observed.get('after_throughput')
             or observed.get('observed_throughput') or observed)
    output = []
    for method in METHODS:
        previous = before.get(method, {})
        current = after.get(method, {})
        enough = current.get('window_seconds', current.get('elapsed_seconds', 0)) >= 300
        rate = current.get('questions_per_hour') if enough else None
        count = current.get('completed', current.get('count')) if enough else None
        window = current.get('window_seconds', current.get('elapsed_seconds')) if enough else None
        output.append(f"| {LABELS[method]} | {number(previous.get('questions_per_hour'))} | "
                      f"{number(rate)} | {number(count, 0)}/{number(window, 0)} |")
    return output


def refresh():
    if not (SCALING / 'gpu2_server.json').exists():
        return None
    now = time.time()
    migration = load(SCALING / 'migration.json')
    services = {gpu: service_info(gpu, now) for gpu in (1, 2)}
    online = costs()
    lines = ['## GPU 2 并行运行补记', '', f'更新：{local_time(now)}。迁移状态：`{migration.get("state", "等待迁移记录")}`。', '',
             '2026-10-21 用户追加授权使用空闲显卡。GPU 1 / 8044 继续 SD、SDP、DocLens；GPU 2 / 8045 接续 DocMemo 未完成题。',
             '新增服务从原服务记录复制 Qwen3.5-9B 启动命令，仅改端口并指定 GPU 2；模型别名、131072 上下文、16384 输出上限、原生 thinking 关闭、方法流程、提示词、样本身份及评分契约保持原配置。',
             'GPU2先处理与原卡已完成及当前题互斥的807题；原卡当前题自然收尾后，在完整样本边界恢复普通账本，再持续归并新分片的原始完整行。原轨迹和账本保留；分区、迁移与源码摘要核验见 `scaling/remainder_partition.json`、`scaling/migration.json`、`scaling/merge_offsets.json`。正文单卡字段来自原渲染器，本节补充此次双卡资源变更。', '',
             f'切换：{local_time(migration.get("cutover_unix"))}；GPU 2 worker 启动：{local_time(migration.get("activated_unix"))}；'
             f'DocMemo 切换前已完成 {number(migration.get("initial_result_count"), 0)} 题、剩余 {number(migration.get("remaining_at_cutover"), 0)} 题。', '',
             '| 服务 | 进程状态 | 累计 GPU 服务占用秒 | 已归档会话 |', '|---|---|---:|---:|']
    for gpu, info in services.items():
        state = '运行中' if info['live'] else ('已停止' if info['live'] is False else '身份待核查')
        if info['incomplete']:
            state += '；释放账本尚未齐全'
        lines.append(f'| GPU {gpu} | {state} | {number(info["seconds"])} | {info["sessions"]} |')
    lines += ['', '两卡占用分别计算；运行中数字含截至更新时间的本会话。两卡秒数之和为 GPU 时间，不等同实验墙钟时间。缺少释放会话时不推断其完整占用。', '',
              '| 正式生成服务 | 已开始/已结束调用 | 未结束调用 | 已知输入/输出 tokens | 已结束但 usage 未知 | HTTP 耗时合计秒 |',
              '|---|---:|---:|---:|---:|---:|']
    for gpu, data in online.items():
        lines.append(f'| GPU {gpu} | {data["started"]}/{data["ended"]} | {data["pending"]} | '
                     f'{data["prompt_tokens"]}/{data["completion_tokens"]} | {data["unknown_usage"]} | {number(data["http_seconds"])} |')
    lines += ['', '调用与 tokens 合并正式请求账本及 `scaling/fresh_docmemo_shard/requests.jsonl`，按 request_id 去重后以实际 8044/8045 URL 归属；归并前也计入新卡调用。未知 usage 和未结束请求单列。HTTP 并发耗时之和不充当 GPU 占用。预检、smoke、裁判和最初传输事故成本仍按主报告原账本另列，未并入本表。', '',
              '| 方法 | 迁移前完成题/小时 | 迁移后完成题/小时 | 迁移后观察完成题/秒数 |', '|---|---:|---:|---:|']
    lines += throughput_rows(migration)
    lines += ['', '迁移后观察至少满 300 秒才显示速度。前后题目、负载与并发构成不同，以上只是实际吞吐快照；不预设加卡使速度翻倍，也不据此给出严格因果加速比。', '',
              '资源与操作依据：`scaling/gpu2_server.json`、两卡各自 `server_sessions.jsonl` / `runtime_completion.json`、`scaling/gpu2_occupancy.jsonl`、`scaling/migration.json` 和 `scaling/throughput.json`。']
    body = '\n'.join(lines) + '\n'
    SCALING.mkdir(parents=True, exist_ok=True)
    (SCALING / 'report.md').write_text('# T021 追加 GPU 的运行记录\n\n' + body)
    report = REPORT.read_text() if REPORT.exists() else '# T021：统一配置新基线\n'
    if BEGIN in report:
        before, remainder = report.split(BEGIN, 1)
        after = remainder.split(END, 1)[1] if END in remainder else ''
        report = before.rstrip() + '\n\n' + BEGIN + '\n' + body + END + after
    else:
        report = report.rstrip() + '\n\n' + BEGIN + '\n' + body + END + '\n'
    REPORT.write_text(report)
    return dict(report=str(REPORT), companion=str(SCALING / 'report.md'), unix=now)


if __name__ == '__main__':
    print(json.dumps(refresh(), ensure_ascii=False))
