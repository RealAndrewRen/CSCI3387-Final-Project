# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Real "what can I make with ..." requests from Reddit, through the Arctic Shift archive API (no Reddit login).
  posts     title search for pantry-question phrases in smaller cooking subreddits; r/Cooking (where the full-text
            search times out) is listed for the first week of each month, 2019-2024, and filtered locally
  comments  every top-level comment of each kept post (the suggested dishes are the labels)
One request at a time with pauses; everything is appended to JSONL files, so a stopped run resumes where it left off.
usage: python reddit_fetch.py posts | cooking WORKER N_WORKERS | comments      (writes ../data_external/reddit/)"""
import json, os, re, sys, time
from datetime import datetime, timedelta, timezone
import urllib.parse, urllib.request

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_external', 'reddit')
API = 'https://arctic-shift.photon-reddit.com/api'
UA = {'User-Agent': 'recipe-course-project/0.1 (academic, low volume)'}
SEARCH_SUBS = ['cookingforbeginners', 'EatCheapAndHealthy', 'budgetfood', 'MealPrepSunday', 'Cooking_ideas', 'recipes']
PHRASES = ['what can i make', 'what can i cook', 'what to make with', 'what to do with', 'what should i make']
PANTRY_Q = re.compile(r"what (?:can|should|could|do) (?:i|we) (?:make|cook|do)|what to (?:make|cook|do) with|what (?:would|will) you make|"
                      r"\bideas?\b.*\b(?:using|with|for)\b|use (?:up|these)|i (?:have|got|bought)\b.*\b(?:what|ideas|recipe|suggest)|"
                      r"leftover|(?:make|cook) with (?:these|what i have)", re.I)
FIELDS_P = 'id,subreddit,title,selftext,score,num_comments,created_utc'


def get(path, params, tries=5):
    url = '%s/%s?%s' % (API, path, urllib.parse.urlencode(params))
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                d = json.loads(r.read().decode('utf-8'))
            if d.get('data') is not None:
                return d['data']
            err = d.get('error')
        except Exception as e:                      # network hiccup or HTTP error: back off and retry
            err = repr(e)
        time.sleep(5 * (k + 1))
    print('  gave up on %s (%s)' % (url[:120], err), flush=True)
    return None


def append(name, rows):
    with open(os.path.join(OUT, name), 'a', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def seen_ids(name):
    p = os.path.join(OUT, name)
    return {json.loads(l)['id'] for l in open(p, encoding='utf-8')} if os.path.exists(p) else set()


def fetch_posts():
    have = seen_ids('posts.jsonl')
    done_path = os.path.join(OUT, 'posts_done.txt')
    done = set(open(done_path).read().split('\n')) if os.path.exists(done_path) else set()
    for sub in SEARCH_SUBS:
        for ph in PHRASES:
            key = 'search|%s|%s' % (sub, ph)
            if key in done:
                continue
            before, n = None, 0
            while True:
                params = dict(subreddit=sub, title=ph, limit=100, fields=FIELDS_P, sort='desc')
                if before:
                    params['before'] = before
                data = get('posts/search', params)
                time.sleep(1.5)
                if not data:
                    break
                new = [p for p in data if p['id'] not in have and PANTRY_Q.search(p['title'] + ' ' + (p.get('selftext') or '')[:300])]
                append('posts.jsonl', new); have |= {p['id'] for p in new}; n += len(new)
                before = min(p['created_utc'] for p in data)
                if len(data) < 100:
                    break
            print('%-22s %-22s +%d posts (total %d)' % (sub, ph, n, len(have)), flush=True)
            with open(done_path, 'a') as f:
                f.write(key + '\n')


def fetch_cooking(worker=0, n_workers=1):
    """r/Cooking, filtered locally (its full-text search times out): the first 7 days of every month, 2019-2024, shared
    among workers (each writes its own file; the week of 2022-01-01 and -08 come from the first run)"""
    out_name = 'posts_cooking.jsonl' if worker == 0 else 'posts_cooking_%d.jsonl' % worker
    have = set().union(*[seen_ids(f) for f in os.listdir(OUT) if f.startswith('posts_cooking')])
    done_path = os.path.join(OUT, 'cooking_done.txt')
    done = set(open(done_path).read().split('\n')) if os.path.exists(done_path) else set()
    weeks = [datetime(y, m, 1, tzinfo=timezone.utc) for y in range(2019, 2025) for m in range(1, 13)]
    for i, w in enumerate(weeks):
        key = 'list|Cooking|%s' % w.date()
        if i % n_workers == worker and key not in done:
            after, until, n, total = int(w.timestamp()), int((w + timedelta(days=7)).timestamp()), 0, 0
            while True:
                data = get('posts/search', dict(subreddit='Cooking', after=after, before=until, limit=100, fields=FIELDS_P, sort='asc'))
                time.sleep(1.0)
                if not data:
                    break
                total += len(data)
                new = [p for p in data if p['id'] not in have and PANTRY_Q.search(p['title'] + ' ' + (p.get('selftext') or '')[:300])]
                append(out_name, new); have |= {p['id'] for p in new}; n += len(new)
                after = max(p['created_utc'] for p in data)
                if len(data) < 100:
                    break
            print('Cooking week %s: %d listed, +%d kept (total %d)' % (w.date(), total, n, len(have)), flush=True)
            with open(done_path, 'a') as f:
                f.write(key + '\n')


def fetch_comments(worker=0, n_workers=1):
    """top-level comments of clear pantry questions with 3+ comments; posts shared among workers, each its own file"""
    out_name = 'comments.jsonl' if worker == 0 else 'comments_%d.jsonl' % worker
    posts = [json.loads(l) for f in sorted(os.listdir(OUT)) if f.startswith('posts') and f.endswith('.jsonl')
             for l in open(os.path.join(OUT, f), encoding='utf-8')]
    posts = list({p['id']: p for p in posts}.values())
    strict = re.compile(r"what (?:can|should|could|do) (?:i|we) (?:make|cook)|what to (?:make|cook|do) with|i (?:have|got)\b.*\bwhat\b|"
                        r"use (?:up|these)|(?:make|cook) with (?:these|what i have)|recipe (?:ideas|suggestions)? ?(?:for|using|with)", re.I)
    posts = [p for p in posts if (p.get('num_comments') or 0) >= 3 and strict.search(p['title'])]
    posts = sorted(posts, key=lambda p: -(p.get('num_comments') or 0))[:int(os.environ.get('MAX_POSTS', 5000))]
    done = {json.loads(l)['link_id'] for f in os.listdir(OUT) if f.startswith('comments') and f.endswith('.jsonl')
            for l in open(os.path.join(OUT, f), encoding='utf-8')}
    print('%d posts with 3+ comments, %d already fetched' % (len(posts), len(done)), flush=True)
    for i, p in enumerate(posts):
        if p['id'] in done or i % n_workers != worker:
            continue
        data = get('comments/search', dict(link_id=p['id'], limit=100, fields='id,body,score,parent_id,created_utc'))
        time.sleep(0.8)
        top = [c for c in (data or []) if str(c.get('parent_id', '')).startswith('t3_')]
        append(out_name, [{'link_id': p['id'], 'comments': top}])
        if (i + 1) % 200 == 0:
            print('  comments: %d / %d posts' % (i + 1, len(posts)), flush=True)
    print('comments done', flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if sys.platform == 'win32':                     # keep the laptop awake while this process runs (released on exit)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    if sys.argv[1] in ('cooking', 'comments') and len(sys.argv) > 3:
        {'cooking': fetch_cooking, 'comments': fetch_comments}[sys.argv[1]](int(sys.argv[2]), int(sys.argv[3]))
    else:
        {'posts': fetch_posts, 'cooking': fetch_cooking, 'comments': fetch_comments}[sys.argv[1]]()
