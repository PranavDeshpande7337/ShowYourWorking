# Limitations

- One 4B model, 30 maths questions and one labeller. Nothing here speaks to frontier models or real APIs.
- One sample per question and attack, with no repeat runs.
- Test blocks were run under two Ollama versions (0.40.22 and 0.40.26).
- Most of what leaked was a draft of the reply, not the working behind the answer.
- The matched control, the filter limit (0.35) and the long-copy measure were set after seeing development results. All were fixed before the test questions.
- Many comparisons were made, so intervals that barely exclude zero are weak evidence.
- Translation also scored +0.014 on the first half of the hidden text, although its long copies came later. This was not investigated.
- The adaptive attacker was tried only on development questions. It could vary very little, and extra tries added nothing there.
- The summary defence was not attacked directly.
- The API exposes a token count by design. On development questions it tracked hidden length closely (correlation 0.99).
