"""Trace unchanged extraction, and derive a separate strict final-only column."""
import re
import json
from modules.step03_target_page_qa import postprocess_answer

def analyze(raw,thinking,finish=None):
    raw=raw or ''
    original,kind=postprocess_answer(raw) if raw else (None,'no_response')
    final_start=raw.rfind('</think>')+len('</think>') if thinking and '</think>' in raw else (None if thinking else 0)
    final=raw[final_start:] if final_start is not None else ''
    # The original prompt requests visible scratchpad analysis even with thinking off.
    # Terminal tags quoted inside that analysis do not establish a completed final answer.
    ranges=[];opened=None
    for mark in re.finditer(r'</?scratchpad>',final):
        if mark.group()=='<scratchpad>' and opened is None:opened=mark.start()
        elif mark.group()=='</scratchpad>' and opened is not None:ranges.append((opened,mark.end()));opened=None
    if opened is not None:ranges.append((opened,len(final)))
    outside=lambda m:not any(m.start()<b and m.end()>a for a,b in ranges)
    tags=list(re.finditer(r'<(answer|not_answerable)>(.*?)</\1>',final,re.S))
    tags=[m for m in tags if m.group(2).strip() and outside(m)]
    corrected=tags[-1].group(2).strip() if tags else ''
    query_closed=bool([m for m in re.finditer(r'<query_update>\s*\S.*?</query_update>',final,re.S) if outside(m)] and [m for m in re.finditer(r'<notes>.*?</notes>',final,re.S) if outside(m)])
    start=None;end=None;unclosed=False;chosen=None
    for tag in ['answer','not_answerable','visual_query','query_update']:
        try:
            a=raw.index('<'+tag+'>')+len(tag)+2
            b=raw.index('</'+tag+'>') if '</'+tag+'>' in raw else -1
            if raw[a:b].strip():start=a;end=b;unclosed=b==-1;chosen=tag;break
        except ValueError:pass
    if start is None:
        if 'answer:' in raw.lower():start=raw.lower().index('answer:')+7;chosen='answer_colon'
        else:start=0;chosen='raw_fallback'
    if chosen in ['answer','not_answerable','visual_query']:
        assert original==raw[start:end].strip()
    elif chosen=='answer_colon':assert original==raw[start:]
    elif chosen=='raw_fallback':assert original==raw or not raw
    # The historical agent serializes its tuple through JSON before evaluation.
    # Normalize here too, so actual judge text uses the same list representation.
    original=json.loads(json.dumps(original,ensure_ascii=False))
    predicted=original or ''
    text=str(predicted)
    # Span overlaps thinking, including fallback/colon, rather than guessing by text.
    from_thinking=bool(thinking and text.strip() and (final_start is None or start<final_start))
    from_scratchpad=bool(text.strip() and final_start is not None and any(final_start+a<=start<final_start+b for a,b in ranges))
    return dict(final_answer=original,response_type=kind,judge_text=text,corrected_answer=corrected,
        final_start=final_start,final_section=final,final_complete=bool(tags),response_complete=bool(tags) or query_closed,query_update_complete=query_closed,empty_answer=not text.strip(),
        thinking_unfinished=bool(thinking and final_start is None),no_final_answer=not bool(tags),
        extraction_start=start,extraction_end=end,extraction_tag=chosen,extraction_unclosed_tag=unclosed,
        extraction_from_thinking=from_thinking,extraction_from_scratchpad=from_scratchpad,extraction_from_analysis=from_thinking or from_scratchpad,extraction_has_analysis_markup=any(t in text for t in ['</think>','<think>','<scratchpad>','</scratchpad>']),
        raw_fallback=chosen=='raw_fallback',nonlength_incomplete=finish!='length' and not tags,
        length_complete=finish=='length' and bool(tags),corrected_differs=text!=corrected)

def contract_checks():
    cases=[('first_tag_in_thought','Plan <answer>draft</answer> </think><answer>final</answer>',True,'draft','final'),
      ('unclosed_answer','</think><answer>finalXYZ',True,'finalXY',''),
      ('thinking_only','Computing a partial analysis',True,'Computing a partial analysis',''),
      ('disabled_answer','<answer>final</answer>',False,'final','final'),
      ('na','</think><not_answerable>Not answerable</not_answerable>',True,'Not answerable','Not answerable'),
      ('empty','',False,None,''),
      ('colon_in_thought','Answer: draft </think><answer>final</answer>',True,'final','final'),
      ('empty_answer_then_na','<answer></answer><not_answerable>Not answerable</not_answerable>',False,'Not answerable','Not answerable'),
      ('query','<query_update>Q</query_update><notes>N</notes>',False,('Q','N'),''),
      ('tag_in_visible_analysis','<scratchpad>Plan <answer>draft</answer></scratchpad><answer>final</answer>',False,'draft','final'),
      ('unclosed_visible_analysis','<scratchpad>Plan <answer>draft</answer>',False,'draft','')]
    rows=[]
    for name,raw,thinking,expected,corrected in cases:
        r=analyze(raw,thinking);assert r['final_answer']==json.loads(json.dumps(expected)) and r['corrected_answer']==corrected,name
        rows.append(dict(name=name,raw=raw,thinking=thinking,**r))
    return rows
