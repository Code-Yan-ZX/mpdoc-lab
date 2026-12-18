import torch,time,sys
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
p='/home/yzx/doct/artifacts/models/Qwen2.5-VL-32B-Instruct'
bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                       bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
t=time.time()
m=Qwen2_5_VLForConditionalGeneration.from_pretrained(p,quantization_config=bnb,device_map='cuda:0',max_memory={0:'22GiB'})
print('load',round(time.time()-t,1),file=sys.stderr)
pr=AutoProcessor.from_pretrained(p)
img=Image.open('/home/yzx/doct/artifacts/pagecache/dpi150/camry_ebrochure/page_0014.png').convert('RGB')
w,h=img.size; img=img.resize((900,round(h*900/w)),Image.LANCZOS)
msgs=[{'role':'user','content':[{'type':'image','image':img},{'type':'text','text':'How many types of wheels are introduced on this page? Return only JSON {"answer": int}'}]}]
text=pr.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
inp=pr(text=[text],images=[img],return_tensors='pt').to('cuda:0')
t=time.time()
with torch.no_grad(): o=m.generate(**inp,max_new_tokens=40,do_sample=False)
print('gen',round(time.time()-t,1),repr(pr.tokenizer.decode(o[0][inp['input_ids'].shape[1]:],skip_special_tokens=True)))
