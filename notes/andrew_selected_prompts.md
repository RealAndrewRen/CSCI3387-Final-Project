# Andrew's chat log: selected prompts

Group B, Milestone 3 and final report.

Andrew's work with Claude Code (Anthropic's coding assistant, in VS Code) took two conversations: one that began on
November 21, 2026, for Milestone 3, and one that began on December 3, for the combined report, the response to the
Milestone 3 feedback and the final submission. These are selected prompts from them, verbatim and in order, with dates
in Eastern time. Pasted text and file paths are described in brackets, and […] marks a cut. Claude's replies are not
reproduced here. The complete conversations are in the submission's `notes/ai_chats` folder, and the resulting code is
in the project notebook and in `code/`.

## Milestone 3 (conversation of November 21)

| Date | Prompt |
|---|---|
| Nov 21 | how can we improve performance? |
| Nov 22 | how ellse can we improve performance? |
| | try idea 3 and webscrape for more data or information on recipes to make more informed predictions. […] |
| | what is the bottleneck? |
| | what if we use a dataset with more <4 ratings? |
| Nov 23 | can you save the model so it doesnt have to regenerate each time? also implement a way for users to rate recommendation so the model can learn from it |
| | first let me know what you think of these ideas: train a foundation model from scratch. also why does xgboost outperform our finetuned model? since the ratings dont directly represent taste profiles, can we use unsupervised learning to identify additional features? |
| Nov 29 | the text is not always visible. move the recommend button to the top right. also, to make everything fit on one page without having to scroll, make separate tabs for limits and [pasted text of the app's input panel] |
| | give me the option to view all, not just top 6 |
| Nov 30 | how can we improve performance? |
| | can we improve xgboost as our best model? |
| | […] also, why does more data not help? doesn't fine-tuning do demonstrably better with more data and a bigger model? |
| Dec 1 | how long would it take to use the optimal m4 with enough data to pretrain and fine tune and full parameters? |
| | ok. how else can we improve auc? |
| | since the issue is the noise, can we learn the noise? |

## Combined report, Milestone 3 feedback and final submission (conversation of December 3)

| Date | Prompt |
|---|---|
| Dec 8 | [pasted text of the professor's Milestone 3 feedback] fix this |
| Dec 12 | can you try to use some math or language from my oral exam prep notes in the report? […] |
| | can we build a bigger llm using more data? |
| | can you use the other datasets as well |
| | once everything finishes, add these findings to my report |
| Dec 13 | are you using all the datasets? if not try to do so after this run |
| | hows the run going? also can you make the presentation less ai-looking |
| | whats the 8b run? the report is due at midnight so prioritize necessities |
| | yes but before do everything you can within the allotted time |
