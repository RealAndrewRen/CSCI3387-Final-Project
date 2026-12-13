# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = 'nanochat-students/nanochat-d20'
tok = AutoTokenizer.from_pretrained(name)
print('tokenizer', type(tok).__name__, 'vocab', len(tok), 'bos', tok.bos_token, tok.bos_token_id, 'pad', tok.pad_token, tok.pad_token_id, 'eos', tok.eos_token)
for w in [' Yes', ' No', 'Yes', 'No', ' yes', ' no']:
  print(repr(w), tok.encode(w, add_special_tokens=False))
print('add_special_tokens default ->', tok.encode('hello'))
print('chat template?', tok.chat_template is not None)
if tok.chat_template:
  print(tok.apply_chat_template([{'role': 'user', 'content': 'Hi'}], tokenize=False, add_generation_prompt=True))

prompt = ('Past ratings by this user (1 to 5 stars):\n- chicken enchiladas: 5\n- cold cucumber salad: 2\n'
          '- creamy mushroom pasta: 4\nNew recipe: spicy coconut noodle soup with chicken\n'
          'Will this user rate the new recipe 4 or 5 stars? Answer:')
ids = tok(prompt, return_tensors='pt')
print('prompt tokens', ids['input_ids'].shape)
yes, no = tok.encode(' Yes', add_special_tokens=False)[0], tok.encode(' No', add_special_tokens=False)[0]
for dt in [torch.float32, torch.bfloat16, torch.float16]:
  t = time.time()
  m = AutoModelForCausalLM.from_pretrained(name, dtype=dt).cuda().eval()
  with torch.no_grad():
    out = m(**{k: v.cuda() for k, v in ids.items()}, output_hidden_states=True)
  hs = torch.stack([h.float().abs().max() for h in out.hidden_states])
  lg = out.logits[0, -1].float()
  print(dt, 'load+fwd %.1fs' % (time.time() - t), 'max|h| per layer', [round(x, 1) for x in hs.tolist()],
        'nan', any(torch.isnan(h).any().item() for h in out.hidden_states),
        'logit yes/no', round(lg[yes].item(), 3), round(lg[no].item(), 3), 'top', tok.decode(lg.argmax()))
  # largest MLP pre-activation, which relu^2 squares (fp16 overflow check)
  mx = []
  hooks = [l.mlp.fc1.register_forward_hook(lambda mod, i, o: mx.append(o.float().abs().max().item())) for l in m.model.layers]
  with torch.no_grad():
    m(**{k: v.cuda() for k, v in ids.items()})
  for h in hooks: h.remove()
  print('   max |fc1 out| over layers %.1f (relu^2 -> %.0f; fp16 max 65504)' % (max(mx), max(mx) ** 2))
  print('   params %.1fM' % (sum(p.numel() for p in m.parameters()) / 1e6))
  del m; torch.cuda.empty_cache()
