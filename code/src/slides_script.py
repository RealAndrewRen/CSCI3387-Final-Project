# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Write the speaking script for the video (video_script.md) from slides_spec.json, with each slide's speaker, words and
time at a calm pace, so the team can check that the video stays under 10 minutes.
usage: python slides_script.py OUT.md"""
import json, os, sys
from collections import defaultdict

WPM = 140                                        # a calm speaking pace
spec = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'slides_spec.json'), encoding='utf-8'))
rows, per = [], defaultdict(float)
total = 0.0
for i, s in enumerate(spec['slides'], 1):
    words = len(s['notes'].split())
    sec = words / WPM * 60
    total += sec
    per[s['speaker']] += sec
    title = s.get('title') or ('Title slide' if i == 1 else 'Closing slide')
    rows.append('## %d. %s\n\n**%s**, about %.0f s (%d words)\n\n%s\n' % (i, title, s['speaker'], sec, words, s['notes']))
head = ('# Video script: Group B final project\n\n'
        'One slide deck (GroupB_final_presentation.pptx; each slide\'s text is also in its speaker notes). At %d words a '
        'minute the script takes about **%.1f minutes**, which leaves room for pauses and a short screen recording of the '
        'notebook or the app while staying under the 10-minute limit.\n\n'
        'Time per speaker: %s.\n\n'
        'Recording: in PowerPoint, *Record > From Beginning* lets each person record the narration for their own slides '
        '(one after another on the same file), and *File > Export > Create a Video* writes the .mp4. A Zoom recording with '
        'shared slides works too. Save the result as presentation_video.mp4.\n\n'
        % (WPM, total / 60, ', '.join('%s %.1f min' % (k, v / 60) for k, v in per.items())))
open(sys.argv[1], 'w', encoding='utf-8').write(head + '\n'.join(rows))
print('%.1f minutes in total; %s' % (total / 60, ', '.join('%s %.1f' % (k, v / 60) for k, v in per.items())))
