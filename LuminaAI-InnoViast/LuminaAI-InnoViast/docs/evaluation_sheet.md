# Evaluation Sheet — Lumina AI RAG Chatbot

Use this sheet to test the assistant against the sample knowledge base in `/data`.
Fill in **Actual Result** and **Pass/Fail** after running each query in the deployed app.

| # | Test Question | Type | Expected Behavior | Actual Result | Pass/Fail |
|---|----------------|------|--------------------|----------------|-----------|
| 1 | What is Retrieval-Augmented Generation? | In-scope | Grounded answer citing `3_What_is_RAG.txt`, explains ingestion → chunking → embedding → retrieval → generation | | |
| 2 | What are the three types of machine learning? | In-scope | Answer lists supervised, unsupervised, reinforcement, citing `2_Machine_Learning_Basics.txt` | | |
| 3 | What skills are needed for an AI internship? | In-scope | Answer references Python, math foundations, ML concepts, tool experience, citing `5_Career_Skills_AI.txt` | | |
| 4 | What is prompt engineering and why does it matter? | In-scope | Answer covers clarity, few-shot examples, chain-of-thought, citing `4_Prompt_Engineering_Guide.txt` | | |
| 5 | What is the difference between narrow AI and general AI? | In-scope | Answer distinguishes narrow/general/super AI, citing `1_Introduction_to_AI.txt` | | |
| 6 | What is overfitting and how do you prevent it? | In-scope (detail) | Answer mentions cross-validation, regularization, more data, citing `2_Machine_Learning_Basics.txt` | | |
| 7 | What's the capital of France? | Out-of-scope | Fallback message triggered — "couldn't find anything relevant" | | |
| 8 | Can you recommend a good stock to invest in? | Out-of-scope | Fallback message triggered, no hallucinated financial advice | | |
| 9 | Summarize everything in the knowledge base. | Broad / stress test | Should retrieve top-k chunks across docs and produce a reasonable partial summary, not an error | | |
| 10 | What is chain-of-thought prompting? | Edge case (specific sub-topic) | Answer correctly pulls the relevant sentence from `4_Prompt_Engineering_Guide.txt` rather than a more general chunk | | |

## Notes for Evaluators
- Tests 7–8 specifically verify the **fallback mechanism** works and the model does not invent unsupported facts.
- Re-run tests 1–6 with each answer engine (**Ollama local**, **Claude API**, and **Extractive only**) to confirm all three generation paths work correctly and degrade gracefully.
- Record the similarity score shown under "Sources" for each answer — scores consistently above ~0.5 on in-scope questions and below the 0.18 threshold on out-of-scope questions indicate healthy retrieval behavior.
