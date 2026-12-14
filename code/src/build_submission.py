# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Assemble the final submission in the layout the professor asked for:

  project_submission.zip
    colab_link.txt, report.pdf, presentation_video.mp4
    project_folder/  notebook.ipynb, README.md, data_links.txt, code/, data/, notes/, report_source/, app/

and a copy of the public part (notebook, code, data links, small data, report) in a git folder for GitHub, which the
Colab link points to. The GitHub user and repository name come from submission_config.json, e.g.
{"github_user": "someone", "repo": "groupb-recipe-recommender"}.

usage: python build_submission.py links      write report/generated/fb_links.tex (run before the report's build.sh)
       python build_submission.py package    build ../project_submission/, the git folder and the zip"""
import json, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                  # project_milestone3
CLASS = ROOT.parent                                         # ML_Projects
OUT = CLASS / 'project_submission'
PF = OUT / 'project_folder'
REPO = CLASS / 'groupb_final_repo'
INPUTS = CLASS / 'submission_inputs'                        # put presentation_video.mp4 here
ZIP = CLASS / 'project_submission.zip'
DRIVE = OUT / 'project_submission'                          # the team's Google Drive folder, downloaded here by hand
CFG = ROOT / 'submission_config.json'
PY = sys.executable

cfg = json.load(open(CFG)) if CFG.exists() else {}
USER, NAME = cfg.get('github_user', 'GITHUB-USER'), cfg.get('repo', 'REPO-NAME')
REPO_URL = 'https://github.com/%s/%s' % (USER, NAME)
COLAB_URL = 'https://colab.research.google.com/github/%s/%s/blob/main/notebook.ipynb' % (USER, NAME)

HEAD_ANDREW = ('AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of\n'
               'Andrew Ren, who decided what to build and test and checked the results. The chats are in\n'
               'notes/ai_chats/ of the submission (its README.md lists them).')
HEAD_B6 = ('AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the\n'
           'single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.')


def write_links():
    gen = ROOT / 'report' / 'generated' / 'fb_links.tex'
    gen.write_text('\\providecommand{\\ColabLink}{}\\renewcommand{\\ColabLink}{\\url{%s}}\n'
                   '\\providecommand{\\RepoLink}{}\\renewcommand{\\RepoLink}{\\url{%s}}\n' % (COLAB_URL, REPO_URL),
                   encoding='utf-8')
    print('wrote', gen, '->', COLAB_URL)


def local(text):
    """local folder paths in the copies: the home folder becomes ~ and the user name 'user'"""
    text = re.sub(r'(?i)[a-z]:(\\\\|\\|/)+users(\\\\|\\|/)+user', '~', text)
    return re.sub(r'(?i)user', 'user', text.replace('~', '~'))


def with_header(src, dst, header):
    """copy a .py or .sh file with the authorship note as comment lines at the top (after a #! line)"""
    text = local(Path(src).read_text(encoding='utf-8'))
    note = ''.join('# ' + l + '\n' for l in header.splitlines())
    if text.startswith('#!'):
        first, rest = text.split('\n', 1)
        text = first + '\n' + note + rest
    else:
        text = note + text
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(text, encoding='utf-8', newline='\n')


def copy(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    if Path(src).is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'catboost_info', 'empty_dir'))
    else:
        shutil.copy2(src, dst)


def first_line_doc(path):
    """the first line of a script's docstring or leading comment, for the file list"""
    t = Path(path).read_text(encoding='utf-8', errors='ignore')
    m = re.match(r'\s*(?:#![^\n]*\n)?\s*(?:"""|\'\'\')\s*(.*)', t)
    if m and m.group(1).strip():
        return m.group(1).strip().rstrip('"\'')
    for line in t.splitlines():
        line = line.strip()
        if line.startswith('#') and not line.startswith('#!') and len(line) > 3 and not line.startswith('# %%'):
            return line.lstrip('# ').strip()
        if line.startswith('# %% [markdown]'):
            continue
    return ''


def package():
    final_nb = ROOT / 'GroupB_Milestone3_final.ipynb'
    if '--draft' in sys.argv:                    # trial build before the final run has finished
        final_nb = ROOT / 'GroupB_Milestone3_merged.ipynb'
    if not final_nb.exists():
        sys.exit('GroupB_Milestone3_final.ipynb is missing: run src/run_final.py first')
    if 'GITHUB-USER' in COLAB_URL:
        print('WARNING: submission_config.json is missing, so the links are placeholders')
    for p in list(OUT.glob('*')) if OUT.exists() else []:   # keep the team's Drive copy (DRIVE), refilled at the end
        if p != DRIVE:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    PF.mkdir(parents=True)

    # zip root
    (OUT / 'colab_link.txt').write_text(COLAB_URL + '\n', encoding='utf-8')
    copy(ROOT / 'report' / 'team_report' / 'combined' / 'GroupB_Milestone3_combined.pdf', OUT / 'report.pdf')
    video = INPUTS / 'presentation_video.mp4'
    if video.exists():
        copy(video, OUT / 'presentation_video.mp4')
    else:
        print('NOTE: no video yet; put it at %s and rerun' % video)

    # notebook (the copy of the linked one)
    nb = json.loads(final_nb.read_text(encoding='utf-8'))   # same notebook, home folder shown as ~ in printed paths
    for c in nb['cells']:
        for o in c.get('outputs', []):
            if 'text' in o:
                o['text'] = [local(t) for t in o['text']] if isinstance(o['text'], list) else local(o['text'])
            if 'text/plain' in o.get('data', {}):
                d = o['data']['text/plain']
                o['data']['text/plain'] = [local(t) for t in d] if isinstance(d, list) else local(d)
            if 'traceback' in o:
                o['traceback'] = [local(t) for t in o['traceback']]
    (PF / 'notebook.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')

    # code: Andrew's scripts (all written with Claude Code), the B6 baseline (Claude Code alone), the team notebooks
    code = PF / 'code'
    files = []
    plain = {'nb_intro.md': 'markdown text of the notebook\'s first cell (how to run)',
             'slides_spec.json': 'content of the video slides and the speaking script (read by make_slides.ps1, slides_script.py)',
             'submission_readme.md': 'template of project_folder/README.md',
             'submission_data_readme.md': 'template of data/README.md',
             'submission_data_links.txt': 'template of data_links.txt'}
    for f in sorted((ROOT / 'src').iterdir()):
        if f.suffix in ('.py', '.sh', '.ps1'):
            with_header(f, code / 'src' / f.name, HEAD_ANDREW)
            files.append(('src/' + f.name, first_line_doc(f)))
        elif f.name in plain:
            copy(f, code / 'src' / f.name)
            files.append(('src/' + f.name, plain[f.name]))
    for f in ['build_notebook.py']:
        with_header(ROOT / f, code / f, HEAD_ANDREW)
        files.append((f, first_line_doc(ROOT / f)))
    for f in ['extract_results.py', 'extract_dev.py']:
        with_header(ROOT / 'report' / f, code / 'report_scripts' / f, HEAD_ANDREW)
        files.append(('report_scripts/' + f, first_line_doc(ROOT / 'report' / f)))
    b6 = CLASS / 'claude_single_prompt'
    for f in sorted(b6.iterdir()):
        if f.suffix == '.py':
            with_header(f, code / 'b6_claude_single_prompt' / f.name, HEAD_B6)
        elif f.name in ('PROMPT.md', 'method.md'):
            (code / 'b6_claude_single_prompt').mkdir(parents=True, exist_ok=True)
            (code / 'b6_claude_single_prompt' / f.name).write_text(local(f.read_text(encoding='utf-8')), encoding='utf-8')
        elif f.name in ('predictions.csv', 'predictions_no_target_rows.csv'):
            copy(f, code / 'b6_claude_single_prompt' / f.name)
    copy(ROOT / 'reference' / 'GroupB_Milestone3_team_final.ipynb', code / 'team_notebooks' / 'GroupB_Milestone3_team.ipynb')
    copy(ROOT / 'reference' / 'GroupB_Milestone2.ipynb', code / 'team_notebooks' / 'GroupB_Milestone2_team.ipynb')
    (code / 'FILES.md').write_text(
        '# Code files\n\nEvery file below except the team notebooks was written by Claude Code at Andrew Ren\'s direction '
        '(see the note at the top of each file). `src/*_cells.py` are the notebook sections, split into cells by '
        '`# %%` lines; `build_notebook.py` and `src/merge_notebook.py` assemble them with the team\'s cells into '
        '`notebook.ipynb`. The `exp_*.py` scripts are the experiments behind the report\'s tables; each writes a '
        'result file that is in `notes/experiment_results/`.\n\n| file | what it does |\n|---|---|\n' +
        ''.join('| `%s` | %s |\n' % (n, d.replace('|', '/')) for n, d in files) +
        '| `b6_claude_single_prompt/` | baseline B6: Claude Code\'s own code, its description of the method (method.md), '
        'its test predictions, and the prompt it was given (PROMPT.md) |\n'
        '| `team_notebooks/` | the team\'s Milestone 2 and Milestone 3 notebooks, written by the team members as the '
        'report\'s work division says; their own cells are in `notebook.ipynb` (the final team notebook ends with older '
        'copies of the AI-written sections, which the merge replaces with the current ones) |\n', encoding='utf-8')

    # data: the small files we made; the rest is downloaded (data_links.txt)
    data = PF / 'data'
    copy(ROOT / 'results' / 'llm_baseline', data / 'evaluator')
    copy(ROOT / 'results' / 'foodon_audit_labels.txt', data / 'foodon_audit_labels.txt')
    copy(ROOT / 'data_external' / 'reddit' / 'reddit_requests_min.b64', data / 'reddit_requests_min.b64')
    copy(ROOT / 'data_external' / 'zenodo_prices' / 'price_comparison.csv', data / 'zenodo_price_comparison.csv')
    copy(ROOT / 'src' / 'submission_data_readme.md', data / 'README.md')
    copy(ROOT / 'src' / 'submission_data_links.txt', PF / 'data_links.txt')

    # notes: experiment results and the AI chats
    for f in sorted((ROOT / 'results').glob('*.json')):
        copy(f, PF / 'notes' / 'experiment_results' / f.name)
    for f in sorted((ROOT / 'results' / 'dev_work' / 'bigllm').glob('*/result.json')):   # exp_bigllm.py runs
        copy(f, PF / 'notes' / 'experiment_results' / 'bigllm' / (f.parent.name + '.json'))
    copy(ROOT / 'src' / 'andrew_selected_prompts.md', PF / 'notes' / 'andrew_selected_prompts.md')   # linked from the report
    subprocess.run([PY, str(ROOT / 'src' / 'export_chat_log.py'), str(PF / 'notes' / 'ai_chats')], check=True)
    # the video slides (with the Colab link on the last slide) and the speaking script
    INPUTS.mkdir(exist_ok=True)
    if '--keep-slides' not in sys.argv:          # --keep-slides: reuse the deck already in submission_inputs (e.g. open in PowerPoint)
        subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(ROOT / 'src' / 'make_slides.ps1'),
                        str(ROOT / 'src' / 'slides_spec.json'), str(INPUTS / 'GroupB_final_presentation.pptx'), str(ROOT),
                        COLAB_URL], check=True)
        subprocess.run([PY, str(ROOT / 'src' / 'slides_script.py'), str(INPUTS / 'video_script.md')], check=True)
    for f in ['GroupB_final_presentation.pptx', 'GroupB_final_presentation.pdf', 'video_script.md']:
        copy(INPUTS / f, PF / 'notes' / 'presentation' / f)

    # report source: the single-file LaTeX (compiles on its own with figures/)
    comb = ROOT / 'report' / 'team_report' / 'combined'
    copy(comb / 'GroupB_Milestone3_combined.tex', PF / 'report_source' / 'report.tex')
    copy(comb / 'figures', PF / 'report_source' / 'figures')

    # the saved app, to try without running the notebook
    for f in ['bundle.joblib', 'recipe_app.py', 'README.txt']:
        copy(ROOT / 'recipe_app_bundle' / f, PF / 'app' / 'recipe_app_bundle' / f)

    readme = (ROOT / 'src' / 'submission_readme.md').read_text(encoding='utf-8')
    readme = readme.replace('{COLAB_URL}', COLAB_URL).replace('{REPO_URL}', REPO_URL)
    timing = ROOT / 'results' / 'dev_work' / 'final_run_timing.json'
    for k, v in (json.load(open(timing)) if timing.exists() else {}).items():
        readme = readme.replace('{%s}' % k, v)
    assert '--draft' in sys.argv or '{' not in re.sub(r'```.*?```', '', readme, flags=re.S), 'README placeholder left'
    (PF / 'README.md').write_text(readme, encoding='utf-8')

    # public part for GitHub: notebook, code, data and results; the report, chats and app file stay in the zip
    if REPO.exists():
        for p in REPO.iterdir():
            if p.name != '.git':
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    REPO.mkdir(exist_ok=True)
    for name in ['notebook.ipynb', 'data_links.txt', 'code', 'data']:
        copy(PF / name, REPO / name)
    copy(PF / 'notes' / 'experiment_results', REPO / 'notes' / 'experiment_results')
    copy(PF / 'notes' / 'andrew_selected_prompts.md', REPO / 'notes' / 'andrew_selected_prompts.md')
    note = ('> This repository holds the notebook behind the Colab link, the code, the data files and the experiment '
            'results. The report, the AI chats, the slides and the saved app (`report.pdf`, `report_source/`, '
            '`notes/ai_chats/`, `notes/presentation/`, `app/`) are only in the submitted zip.\n\n')
    first, rest = readme.split('\n', 1)
    (REPO / 'README.md').write_text(first + '\n\n' + note + rest.lstrip('\n'), encoding='utf-8')

    # the zip: the folder's contents at its root
    if ZIP.exists():
        ZIP.unlink()
    ours = [p for p in sorted(OUT.rglob('*')) if p.is_file() and DRIVE not in p.parents]
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in ours:
            z.write(p, p.relative_to(OUT).as_posix())
    size = sum(p.stat().st_size for p in ours) / 1e6

    # the team's shared Google Drive submission folder, if it was downloaded into OUT: the same contents as the zip
    # (the user chose the GitHub Colab link for it too, over the Drive notebook link it came with)
    if DRIVE.exists():
        for p in list(DRIVE.glob('*')):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        shutil.copytree(PF, DRIVE / 'project_folder')
        for p in OUT.glob('*'):
            if p.is_file():
                copy(p, DRIVE / p.name)
        print('filled the Drive folder %s' % DRIVE)
    print('built %s (%.0f MB unzipped, %.0f MB zipped); git folder %s' % (OUT, size, ZIP.stat().st_size / 1e6, REPO))


if __name__ == '__main__':
    {'links': write_links, 'package': package}[sys.argv[1]]()
