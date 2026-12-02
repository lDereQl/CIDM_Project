# Owner checklist: before giving teammates access

1. **Try it yourself first.** On this Mac: calibrate, run the whole standard pack once (about 15-20 minutes),
   press Export results, and aggregate your own zip (see the end). Fix anything that annoyed you.
2. **Merge to `main`:** `git switch main && git merge feature/gaze-prototype`.
3. **Check what is in the repository:** `git ls-files` must show no `runs/`, `exports/`, `calibration.json`, `.venv`, `models/`.
   `git log --format='%an <%ae>'` shows the names and e-mails that teammates will see in the history.
4. **Create the remote** (for example a private GitHub repository), then
   `git remote add origin <url>` and `git push -u origin main`. Add the teammates as collaborators
   (GitHub: Settings > Collaborators).
5. **Fill in the remaining placeholder** in `docs/PARTICIPANT_GUIDE.md`: `<WHERE_TO_SEND>` (the clone URL `https://github.com/lDereQl/CIDM_Project.git` is already in); commit and push.
6. **Check the tests on all three systems:** on GitHub open the Actions tab. The workflow `tests` must be green on
   Windows, macOS and Linux. If a system is red, fix that before inviting people (it is the closest thing to testing on Windows).
7. **Dry run with one teammate** (ideally on Windows) following only `docs/PARTICIPANT_GUIDE.md`. Fix every place where they got stuck.
8. **Agree on the date** with the team: the deadline is not official yet (about 2026-12-14); ask for the zips a few days earlier.
9. Tell everyone **what to bring** (two bottles, book, cup, ruler) and **how long it takes** (15-20 minutes).

## Collecting the results

Put all received zip files into one folder, then:

```
uv run python -m gaze.aggregate results/*.zip --out summary.csv
```

This writes one row per completed run (participant, scenario, spacing, distance, lighting, hit rate strict and class-only,
calibration errors) and prints the mean hit rate per scenario. It lists skipped files (corrupt zip, incomplete run) so you can ask for a repeat.
Each run's `frames.csv` inside the zips has every frame for deeper analysis in the report notebook.
