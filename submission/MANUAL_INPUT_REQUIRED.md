# Manual Input Required for Submission

The following fields in the submission template **require your input** before final submission. The automated pipeline cannot fill these in.

---

## Required Fields

| Field | Required | Where to Fill | Notes |
|-------|----------|---------------|-------|
| **Full Name** | ✅ Yes | Submission template / cover page | Your full legal name |
| **Email** | ✅ Yes | Submission template / cover page | Professional email for contact |
| **Submission Date** | ✅ Yes | Submission template / cover page | Format: YYYY-MM-DD |
| **Repository Link** | ✅ Yes | Submission template / cover page | GitHub/GitLab/Bitbucket URL (or "Private - available on request") |
| **Total Time Spent** | ✅ Yes | Submission template / cover page | Format: "X hours Y minutes" or "~X hours" |
| **Vector Store Selected** | ✅ Yes | Problem 1 section | Already filled: **ChromaDB** (persistent local) |
| **Judge Model** | ✅ Yes | Problem 2 section | Currently: **mock** (deterministic heuristic). If you run with real LLM, update to model name (e.g., `gpt-3.5-turbo`, `gpt-4`, `claude-3-sonnet`). |
| **Generator Model** | ✅ Yes | Problem 1 section | Currently: **mock** (deterministic heuristic). If using real LLM, update to model name. |

---

## How to Fill

1. Open the final submission document (`submission/FINAL_SUBMISSION.docx` or `.md`)
2. Find the **Candidate Details** / **Submission Metadata** section
3. Fill in each field above
3. Save the document

---

## Optional: Real LLM Credentials (if available)

If you have access to an OpenAI-compatible API and want to run real-model experiments:

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and fill in:
   ```bash
   # RAG Generation
   RAG_LLM_PROVIDER=openai_compatible
   RAG_LLM_BASE_URL=https://api.openai.com/v1   # or your provider's endpoint
   RAG_LLM_API_KEY=sk-...                       # Your API key
   RAG_LLM_MODEL=gpt-3.5-turbo                  # or your preferred model
   
   # LLM-as-Judge
   JUDGE_PROVIDER=openai_compatible
   JUDGE_BASE_URL=https://api.openai.com/v1
   JUDGE_API_KEY=sk-...                          # Your judge API key (can be same or different)
   JUDGE_MODEL=gpt-3.5-turbo
   ```

3. Re-run experiments:
   ```bash
   python rag/evaluation/run_eval.py
   python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json --mode pointwise --out judge/results
   python judge/scripts/bias_experiments.py
   python judge/scripts/validate_judge.py
   python rag/scripts/aggregate_results.py
   ```

> **Note**: The submission is complete and valid with mock providers. Real LLM credentials are **optional** and only needed if you want to demonstrate real-model results.

---

## What NOT to Modify

| File / Field | Reason |
|--------------|--------|
| `ASSIGNMENT_PROGRESS_AUDIT.md` | Auto-generated audit report |
| `EXPERIMENT_RESULTS.md` | Auto-generated from experiment runs |
| `TEST_RESULTS.md` | Auto-generated from test runs |
| `AUDIT_REPORT.md` | Independent audit findings |
| `rag/results/*.json`, `judge/results/*.json` | Experimental evidence — do not edit |
| Git history / commit messages | Preserve commit history |

---

## Submission Checklist

Before final submission, verify:

- [ ] All manual input fields above are filled
- [ ] `FINAL_SUBMISSION.md` (or `.docx`/`.pdf`) opens correctly
- [ ] All result files in `rag/results/` and `judge/results/` are present
- [ ] `SUBMISSION_GUIDE.md` has correct commands
- [ ] `REPRODUCIBILITY.md` has exact reproduction commands
- [ ] `TEST_RESULTS.md` shows all tests passing
- [ ] No `.env` file committed (only `.env.example`)
- [ ] No API keys, passwords, or secrets in any committed file
- [ ] Git history is clean (no sensitive data in history)
- [ ] Personal reflection fields in submission template are **left blank** (for you to fill)

---

## Need Help?

If you encounter issues:
1. Run `source .venv/bin/activate && pytest rag/tests judge/tests -q` — should show 53 passed
2. Run `python rag/scripts/aggregate_results.py` to regenerate reports
3. Check `SUBMISSION_GUIDE.md` for step-by-step commands
4. Ensure `.venv` is activated (`source .venv/bin/activate`)

---

**Remember**: The personal reflection sections in the submission template **must be written by you**. Do not use AI to generate those answers — the company explicitly requires them in your own words.