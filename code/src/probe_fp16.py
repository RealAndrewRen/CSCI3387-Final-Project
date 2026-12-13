# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
name = 'nanochat-students/nanochat-d20'
tok = AutoTokenizer.from_pretrained(name)
prompts = ['Past ratings by this user (1 to 5 stars):\n- chicken enchiladas: 5\n- cold cucumber salad: 2\nNew recipe: spicy coconut noodle soup\nWill this user rate the new recipe 4 or 5 stars? Answer:',
           'The capital of France is', 'Ingredients: flour, sugar, butter, eggs. Steps: mix and bake at 350 F for 30 minutes.']
yes, no = 10341, 2816
def run(m, ac=None):
  res = []
  for p in prompts:
    ids = tok(p, return_tensors='pt').to('cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=ac, enabled=ac is not None):
      out = m(**ids, output_hidden_states=True)
    bad = any((~torch.isfinite(h)).any().item() for h in out.hidden_states) or (~torch.isfinite(out.logits)).any().item()
    lg = out.logits[0, -1].float()
    res.append((bad, round((lg[yes] - lg[no]).item(), 4), tok.decode(lg.argmax())))
  return res
m32 = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
print('fp32               ', run(m32))
print('fp32 + autocast fp16', run(m32, torch.float16))
print('fp32 + autocast bf16', run(m32, torch.bfloat16))
del m32; torch.cuda.empty_cache()
m16 = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
print('pure fp16          ', run(m16))
