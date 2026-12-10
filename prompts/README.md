# Prompts, answer keys and generation settings

Verbatim inputs of the grading runs reported in the paper.

| File | Content |
|---|---|
| `system_A_prompt.txt` | System A (llama3.2, 3B): Arabic prompt, includes the question text |
| `system_A_answer_key.txt` | answer key given to System A |
| `system_B_prompt.txt` | System B (qwen2.5, 7B): English prompt, identifies the question by number |
| `system_B_answer_key.txt` | answer key given to System B |
| `identical_prompt.txt` | the prompt shared by both models in Section 6.6 |
| `identical_prompt_answer_key.json` | model answers and rubric keywords used in Section 6.6 |
| `generation_settings.json` | model tags and generation parameters of every run |

In the templates, doubled braces are Python `str.format` escapes: the model sees
single braces. The machine-checkable items (Q1-Q4) appear in the answer keys,
but in the paper both systems score them with the rule-based scorer.

These files contain questions and rubrics only, never student responses.
