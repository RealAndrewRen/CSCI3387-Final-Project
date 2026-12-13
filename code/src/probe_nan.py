# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
name = 'nanochat-students/nanochat-d20'
tok = AutoTokenizer.from_pretrained(name)
m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
ids = tok('The capital of France is', return_tensors='pt').to('cuda')
rec = []
def hook(nm):
  def f(mod, i, o):
    o = o[0] if isinstance(o, tuple) else o
    rec.append((nm, o.dtype, o.float().abs().max().item(), (~torch.isfinite(o)).any().item()))
  return f
for li, l in enumerate(m.model.layers):
  l.self_attn.o_proj.register_forward_hook(hook(f'L{li}.attn_out'))
  l.mlp.fc1.register_forward_hook(hook(f'L{li}.fc1'))
  l.mlp.fc2.register_forward_hook(hook(f'L{li}.fc2'))
  l.register_forward_hook(hook(f'L{li}.block_out'))
for ac in [None, torch.float16]:
  rec.clear()
  with torch.no_grad(), torch.autocast('cuda', dtype=ac or torch.float32, enabled=ac is not None):
    m(**ids)
  first = next((r for r in rec if r[3]), None)
  print('autocast', ac, 'first nonfinite:', first)
  print('  largest:', sorted(rec, key=lambda r: -r[2] if r[2] == r[2] else 0)[:6])
  print('  embed max', m.model.embed_tokens(ids['input_ids']).abs().max().item())
