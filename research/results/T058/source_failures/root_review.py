"""Serialize nine explicitly source-reviewed cases; observations are not scores."""
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ART = Path('/home/yzx/doct/artifacts/T058/source_root')
OBS = {
    'mmlb-0069': {
        'source_pages_checked': [2, 7],
        'source_observation': 'PDF物理p7 Figure4图例区分RAPTOR的橙/紫边框与DPR箭头；16、19、25节点均有橙紫双边框。裁决引用的11/15与16/17/18/19集合未忠实反映双边框。导航/QA记录含全部23页，但未对每张实际wire图重验。',
        'narrow_diagnosis': '视觉标记/图例与集合交集读取；最终裁决又选择了空交集解释。不能仅靠最终选错断言一个已完整正确候选被丢弃。',
        'limits': 'Figure4在原PDF物理p7，一些候选自报p8；不要把候选页号当真实来源索引。',
        'images': ['2401.18059v1.pdf.p7.png'],
    },
    'mmlb-0073': {
        'source_pages_checked': [2],
        'source_observation': 'p2三组可见节点标签为{3,5}、{1,4,5}、{2,3}，没有一个节点同时属于三组。模型最终回答没有共同节点；原参考为Not answerable。',
        'narrow_diagnosis': '空集合/错误前提与NA响应口径问题；不能据原0分就称模型未看清图。',
        'limits': '不更改standing分，也不将人工集合检查作为新的QA判分。',
        'images': ['2401.18059v1.pdf.p2.png'],
    },
    'mmlb-0282': {
        'source_pages_checked': [1],
        'source_observation': 'p1 question-guided figure的数值2,212和1,000呈蓝色，页内并未观察到题目要求的紫色数值。8候选在0/2/3间分歧，裁决答0；原参考为Not answerable。',
        'narrow_diagnosis': '颜色核查及不存在对象的0/NA口径；不是已证漏检某个紫色数值。',
        'limits': '只检查目标图及可见页面，不把不存在紫色与无能力确定混为一谈。',
        'images': ['2310.07609v1.pdf.p1.png'],
    },
    'mmlb-0297': {
        'source_pages_checked': [2],
        'source_observation': 'p2 Figure1有绿色表格、不同颜色的claim框、灰色数值/知识框及绿色Fact checker框；裁决把灰色数值框和closed-domain背景都描述为绿色，并扩充计数。第8候选字面给出与原参考相同的[3,1]，最终选[6,5]。',
        'narrow_diagnosis': '局部颜色/矩形计数及无源裁决误叙述；有原参考匹配候选被舍弃的轨迹证据。',
        'limits': '表格header/body和嵌套框的计数粒度仍可能歧义；本次不认证原参考是唯一合法计数，不另打准确率。',
        'images': ['2305.13186v3.pdf.p2.png'],
    },
    'mmlb-0304': {
        'source_pages_checked': [13, 14, 15, 16, 17, 22, 23, 24, 25, 26, 27],
        'source_observation': 'PDF p13开始A节，p14继续E/F/G，正文p8还明确称Appendix F/G；末尾Figure5至14的实际caption分布p15/16/17/22-27，十个编号。第4/5候选给10，裁决却称E-G为主文而只数A-D的Figure5-8，答4。记录QA页包含全部这些caption页。',
        'narrow_diagnosis': '附录边界/章节范围被裁决错误缩小；不是从候选记录看不到后六个图。',
        'limits': 'caption和章节native文字与p14原图已查；不是对37个实际图片块全做字节审计。',
        'images': ['2305.13186v3.pdf.p14.png'],
    },
    'mmlb-0852': {
        'source_pages_checked': [1],
        'source_observation': '保留trace明确HTTP400 At most256 images。既有T045诊断已重建196整页+169crop=365图，导航全空触发原生全页fallback。T022另记录dr-vorappt源身份异常，V2也列corpus_defect。',
        'narrow_diagnosis': '已知图像上限工程失败，叠加文件身份异常；没有可供评估阅读能力的成功AnswerSampler输出。',
        'limits': '本次复用既有925图检查而非重做全部wire/PDF审计；不将实际400解释为模型推理错误。',
        'images': [],
    },
    'mmlb-0892': {
        'source_pages_checked': [1],
        'source_observation': '当前mi_phone.pdf native首页为GUIDE TO FIRST-YEAR LIVING，30页均为NYU住宿材料。8候选一致指出NYU与手机按钮无关并拒答；T022先前已认证mi_phone与NYU_graduate文件相同的本地资源异常。',
        'narrow_diagnosis': '源文件身份异常；不能把没有Mi手机内容的输入归为算法未找出按钮。',
        'limits': '本次不修源/重跑/改分；来源身份需在未来实验中先解决并保留旧实验版本。',
        'images': [],
    },
    'mmlb-0923': {
        'source_pages_checked': [10],
        'source_observation': 'p10正文和图均写民主党支持率78%(2018)→82%(2021)，与问题所断言的decreases相反。8候选答False，参考却是NA；第三方V2也记录should_be_answerable。',
        'narrow_diagnosis': '反驳错误前提与基准NA之间的响应/标注语义边界；没有本例读数方向错误的来源证据。',
        'limits': '第三方修订仅是复核线索，不替代standing evaluator或原分。',
        'images': ['PP_2021.04.22_voting-access_REPORT.pdf.p10.png'],
    },
    'mmlb-0978': {
        'source_pages_checked': [3],
        'source_observation': 'p3显式写three distinct rungs并列Seeing/Doing/Imagining；p23 Figure7 caption也写three。问题断言four，7候选False/1候选No，原参考NA。',
        'narrow_diagnosis': '错误前提应反驳还是拒答的任务约定；不能称模型没有读懂three。',
        'limits': '不把来源反驳直接改成新正确分，原NA标签保留。',
        'images': ['2312.04350v3.pdf.p3.png'],
    },
}


def main():
    snapshot = json.loads((OUT / 'root_trace_snapshot.json').read_text())
    cases = []
    for raw in snapshot['cases']:
        obs = OBS[raw['sample_id']]
        cases.append({
            **{k: raw[k] for k in ('sample_id', 'question', 'doc_id', 'pdf_path',
                                  'pdf_sha256_inherited', 'selected_pages', 'prediction',
                                  'execution_status', 'trace_path', 'trace_sha256', 'standing_score')},
            **{k: v for k, v in obs.items() if k != 'images'},
            'source_images_viewed': [{'path': str(ART / f), 'sha256': hashlib.sha256((ART / f).read_bytes()).hexdigest()}
                                     for f in obs['images']],
            'new_judgment': None,
        })
    data = {'status': 'nine_case_localized_source_trace_review_no_regrading', 'cases': cases,
            'model_calls': 0, 'judge_calls': 0,
            'limits': 'Localized source observations and inherited integrity receipts; not independent full-document causal certification.'}
    (OUT / 'batch_root.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    lines = ['# T058：root补查的9个历史DocLens错例', '',
             '全部原standing分保持0；来源观察不另判分。原轨迹与候选见root_trace_snapshot.json。', '',
             '| 题目 | 来源事实 | 最窄诊断与边界 |', '|---|---|---|']
    lines += [f"| {c['sample_id']} | {c['source_observation']} | {c['narrow_diagnosis']} {c['limits']} |" for c in cases]
    (OUT / 'batch_root.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'cases': len(cases), 'new_judgments': 0}))


if __name__ == '__main__':
    main()
