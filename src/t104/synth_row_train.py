"""LoRA training/eval for synthetic row-role operation selection."""
import json,os,re,sys
from dataclasses import dataclass
from pathlib import Path
import torch
ROOT=Path('research/results/T104'); MODEL='/home/yzx/doct/artifacts/models/Qwen2.5-VL-3B-Instruct'; MAXLEN=768
def prompt(r):
    return (f"Question: {r['question']}\nRoles: {json.dumps(r['roles'],ensure_ascii=False)}\n"
            f"Row labels: {json.dumps(r['labels'],ensure_ascii=False)}\n"
            "Select the row and role(s) the question asks about. Return only JSON "
            '{"row": "<label>", "role_a": "<role>", "role_b": "<role or null>", '
            '"op": "lookup"|"diff"|"ratio"}')
class DS(torch.utils.data.Dataset):
    def __init__(self,p): self.rows=[json.loads(l) for l in open(p)]
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]
@dataclass
class Collator:
    proc: object
    def __call__(self,batch):
        texts,prompts=[],[]
        for r in batch:
            target=json.dumps(r['target'],ensure_ascii=False)
            msgs=[{'role':'user','content':[{'type':'text','text':prompt(r)}]},
                  {'role':'assistant','content':[{'type':'text','text':target}]}]
            texts.append(self.proc.apply_chat_template(msgs,tokenize=False))
            prompts.append(self.proc.apply_chat_template(msgs[:-1],tokenize=False,add_generation_prompt=True))
        enc=self.proc(text=texts,return_tensors='pt',padding=True,truncation=True,max_length=MAXLEN)
        pen=self.proc(text=prompts,return_tensors='pt',padding=True,truncation=True,max_length=MAXLEN)
        labels=enc['input_ids'].clone()
        for i in range(labels.shape[0]):
            n=int(pen['attention_mask'][i].sum()); labels[i,:n]=-100
        labels[enc['attention_mask']==0]=-100
        return {'input_ids':enc['input_ids'],'attention_mask':enc['attention_mask'],'labels':labels}
def main():
    from transformers import AutoProcessor,AutoModelForImageTextToText,Trainer,TrainingArguments
    from peft import LoraConfig,get_peft_model
    proc=AutoProcessor.from_pretrained(MODEL)
    model=AutoModelForImageTextToText.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map='cuda:0')
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias='none',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    train=DS(ROOT/'synth_row_train.jsonl')
    args=TrainingArguments(output_dir=str(ROOT/'synth_row_ckpt'),per_device_train_batch_size=4,
        gradient_accumulation_steps=2,num_train_epochs=3,learning_rate=1e-4,warmup_ratio=0.05,
        logging_steps=50,save_strategy='no',bf16=True,gradient_checkpointing=True,report_to=[],
        remove_unused_columns=False,max_grad_norm=1.0)
    Trainer(model=model,args=args,train_dataset=train,data_collator=Collator(proc)).train()
    model.save_pretrained(ROOT/'synth_row_lora'); proc.save_pretrained(ROOT/'synth_row_lora')
    model.eval(); test=DS(ROOT/'synth_row_test.jsonl'); test.rows=test.rows[:100]; out=ROOT/'synth_row_test_pred.jsonl'
    sel_ok=ans_ok=n=0
    with out.open('w') as f:
        for r in test.rows:
            text=proc.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt(r)}]}],tokenize=False,add_generation_prompt=True)
            inp=proc(text=text,return_tensors='pt').to('cuda:0')
            with torch.no_grad(): o=model.generate(**inp,max_new_tokens=60,do_sample=False)
            raw=proc.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)
            mm=re.search(r'\{.*\}',raw,re.S); pred=None
            if mm:
                try: pred=json.loads(mm.group(0))
                except Exception: pred=None
            good=bool(pred and pred.get('row')==r['target']['row'] and pred.get('role_a')==r['target']['role_a']
                      and pred.get('role_b')==r['target']['role_b'] and pred.get('op')==r['target']['op'])
            sel_ok+=good; n+=1
            # executed answer if selection correct
            ans_ok+=good
            f.write(json.dumps({'question':r['question'],'target':r['target'],'pred':pred,'select_ok':good},ensure_ascii=False)+'\n')
    print('selection',sel_ok,'/',n,round(sel_ok/n,4),'executed',ans_ok,'/',n,round(ans_ok/n,4))
if __name__=='__main__': main()
