# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Export the Claude Code chats used for this project (Milestones 2 and 3) as readable Markdown, for the professor's
request: "if you used AI ... I want to know it. Include the chat log in a git repo."

What is kept: every prompt Andrew typed (pasted text included) and every text reply of the assistant, in order, with
timestamps. What is left out: tool calls and their outputs (file contents, command output), the assistant's hidden
reasoning, automatic background-job notices, and the context Claude Code adds by itself (memory notes, editor
state). When a chat grew too long, Claude Code summarized its earlier part; those summaries are marked, not copied.
Redacted: e-mail addresses, the home-folder path, and words naming Andrew's research job (not part of this course).
Also redacted: anything shaped like an API key or access token.
usage: python export_chat_log.py [OUT_DIR]      (rerun before submitting: the current chat keeps growing)"""
import json, os, re, sys

LOGS = os.path.expanduser(r'~\.claude\projects\c--Users-user-Dropbox-AndrewRen-Andrew-s-Work-Project')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'genai_chat_log')
SESSIONS = [   # (file, output name, what it was for); found by searching all chats for this project's keywords
    ('94172c00-24d8-468e-8673-4b82586deb02', '2026-11-03_milestone2_report.md', 'Milestone 2: editing the report and making the .tex file'),
    ('ed724d97-169d-4c8d-892c-c857c6af51b6', '2026-11-04_milestone2_edit_a.md', 'Milestone 2: editing the report from the cleaned data (stopped)'),
    ('9a2a8e1b-d677-4bf0-a0e3-03a83a70a30c', '2026-11-04_milestone2_edit_b.md', 'Milestone 2: editing the report from the cleaned data'),
    ('76d4db62-2ee9-4477-a9b8-2dd2399efa17', '2026-11-21_milestone3.md', 'Milestone 3: M4, the recommender, the experiments, the app, the report'),
    ('eac9bd41-f46e-487d-a021-eeeb86efdf57', '2026-12-03_milestone3_feedback_and_final.md',
     'Milestone 3 combined report, the response to the Milestone 3 feedback (new baselines and experiments), and the final submission'),
]
REDACT = [(re.compile(r'AIza[0-9A-Za-z_\-]{30,}'), '[API key removed]'),                  # Google keys
          (re.compile(r'\bAQ\.[0-9A-Za-z_\-]{20,}'), '[API key removed]'),                  # Google express-mode keys
          (re.compile(r'\b(sk-ant-|sk-|hf_|ghp_|gho_|github_pat_|xox[bp]-)[0-9A-Za-z_\-]{16,}'), '[token removed]'),
          (re.compile(r'(?i)\b(api[_ -]?key|token|password|secret)(\s*[:=]\s*)\S{12,}'), r'\1\2[removed]'),
          (re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+'), '[e-mail removed]'),
          (re.compile(r'(?i)[a-z]:[\\/]+users[\\/]+user'), '~'), (re.compile(r'~'), '~'),
          (re.compile(r'(?i)user'), 'user')]
# words naming the research job are kept in a private file next to the results, not in this script
PRIVATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'dev_work', 'private_redact_words.txt')
_words = [w.strip() for w in open(PRIVATE, encoding='utf-8') if w.strip()]     # fails loudly if the file is missing
REDACT.append((re.compile(r'(?i)\b(%s)\b' % '|'.join(_words)), '[research job]'))


def clean(t):
    t = re.sub(r'<system-reminder>.*?</system-reminder>', '', t, flags=re.S)
    t = re.sub(r'<ide_[a-z_]+>.*?</ide_[a-z_]+>', '', t, flags=re.S)
    t = re.sub(r'<pasted_content[^>]*>\s*(.*?)\s*</pasted_content[^>]*>',
               lambda m: '\n\n> *[pasted text]*\n' + '\n'.join('> ' + x for x in m.group(1).splitlines()) + '\n\n', t, flags=re.S)
    for pat, rep in REDACT:
        t = pat.sub(rep, t)
    return t.strip()


SAVED = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'genai_chat_log')


def export(sid, out_name, title):
    lines, n_user, n_asst, n_summ = [], 0, 0, 0
    path = os.path.join(LOGS, sid + '.jsonl')
    if not os.path.exists(path):
        # Claude Code deletes old sessions; reuse the export made from it earlier (already redacted)
        text = open(os.path.join(SAVED, out_name), encoding='utf-8').read()
        for pat, rep in REDACT:
            text = pat.sub(rep, text)
        open(os.path.join(OUT, out_name), 'w', encoding='utf-8').write(text)
        m = re.search(r'(\d+) prompts by Andrew, (\d+) replies', text)
        return int(m.group(1)), int(m.group(2)), text.count('summarized the earlier part')
    for raw in open(path, encoding='utf-8'):
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if d.get('type') not in ('user', 'assistant') or d.get('isMeta'):
            continue
        c = d.get('message', {}).get('content', '')
        blocks = [{'type': 'text', 'text': c}] if isinstance(c, str) else [x for x in c if isinstance(x, dict)]
        text = '\n\n'.join(x.get('text', '') for x in blocks if x.get('type') == 'text').strip()
        if not text:
            continue                                   # tool calls, tool results and hidden reasoning carry no text block
        ts = d.get('timestamp', '')[:16].replace('T', ' ')
        if d['type'] == 'user':
            if d.get('isCompactSummary') or text.startswith('This session is being continued'):
                n_summ += 1
                lines.append('\n---\n*[%s UTC: the chat had grown too long, so Claude Code summarized the earlier part '
                             'for itself here; the summary is not copied.]*\n---\n' % ts)
                continue
            if text.startswith(('<task-notification>', '<local-command', '<command-', '[Request interrupted')):
                continue
            body = clean(text)
            if body:
                n_user += 1
                lines.append('\n### Andrew (%s UTC)\n\n%s\n' % (ts, body))
        else:
            body = clean(text)
            if body:
                n_asst += 1
                lines.append('\n**Claude:**\n\n%s\n' % body)
    head = ('# %s\n\nClaude Code (Anthropic) in VS Code; session %s.\n%d prompts by Andrew, %d replies by the assistant. '
            'Tool calls and their outputs are left out (see README.md).\n' % (title, sid[:8], n_user, n_asst))
    with open(os.path.join(OUT, out_name), 'w', encoding='utf-8') as f:
        f.write(head + ''.join(lines))
    return n_user, n_asst, n_summ


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for sid, name, title in SESSIONS:
        rows.append((name, title) + export(sid, name, title))
        print('%-36s %4d prompts %5d replies %2d summaries' % ((rows[-1][0],) + rows[-1][2:]), flush=True)
    with open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8') as f:
        f.write('# Generative-AI chat log (Group B, Andrew Ren)\n\n'
                'Andrew used Claude Code (Anthropic\'s AI coding assistant, in VS Code) for Milestones 2 and 3 and the final submission. These files '
                'are the complete conversations about this project, exported by `code/src/export_chat_log.py`. The report\'s '
                'Appendix B ("Use of Generative AI") summarizes what the assistant did.\n\n'
                '| file | what it was for | prompts | replies |\n|---|---|---|---|\n' +
                ''.join('| [%s](%s) | %s | %d | %d |\n' % (n, n, t, u, a) for n, t, u, a, s in rows) +
                '\n**Kept:** every prompt Andrew typed (pasted text included) and every text reply, in order, with UTC times.\n\n'
                '**Left out:** the tool calls and their outputs (the code the assistant wrote and ran is in the notebook and '
                'in `src/`; command output is in `results/`), the assistant\'s hidden reasoning, automatic background-job '
                'notices, and context Claude Code adds by itself. Where a chat grew too long, Claude Code summarized the '
                'earlier part for itself; the files mark those places.\n\n'
                '**Redacted:** anything shaped like an API key or access token, e-mail addresses, the home-folder path, and '
                'the name of Andrew\'s research job, which is not part of this course.\n')
    print('written to genai_chat_log/')
