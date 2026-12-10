# 0023. The model worker updates itself from a branch, fetches missing models, and changes while it runs

- Status: Accepted; amends [0013](0013-on-demand-restoration-on-the-model-worker.md) (model files and the worker)
- Date: 2026-12-10

## Context

The model worker runs on the owner's Mac and memento in a VM. Every fix to the restoration engine (the tile guard
for NAFNet REDS, for example), every new model and every changed parameter meant stopping the worker by hand,
reinstalling memento from a branch with a long command, and starting it again. Testing a pull request took several
of these rounds, and each restart also dropped the deblurred pictures kept in memory.

The owner asked for three things:

- updates "like automatic updates": when a fix or a new model is published, the worker picks it up by itself;
- new models downloaded by the worker when the release gets them, without copying files by hand;
- the CPU or CoreML chosen from the app for each restoration, because CoreML can misbehave on some models, without
  starting a second worker.

Python cannot reload its own code safely while a run is going on, and ONNX Runtime sessions live in the process. A
fresh process is the only reliable way to run new code.

## Decision

- **A supervisor.** `memento worker --follow BRANCH` starts a small supervisor process that runs the real worker as
  a child (`python -m memento worker …`) and starts it again when the child asks for it (exit code 75) or dies. A
  plain `memento worker` (no `--follow`) works as before, with no supervisor and no updates.
- **Updates from a branch.** The child looks up the head of BRANCH in memento's repository with `git ls-remote`
  every 15 minutes (`--check-every`, 0 for only on request) and when memento asks. If the head differs from the
  installed commit, it installs that exact commit into its own Python environment (`uv pip install --python <its
  python>` when uv is there, else pip), checks in a fresh interpreter that the new code imports and reports that
  commit, and then restarts once no run is in progress. Meanwhile new runs get `503 restarting` and memento waits for
  the worker (up to two minutes per request; queued runs stay queued).
- **Rollback.** The update state (followed branch, running and previous commit, failed commits, last updates) is kept
  in `worker-update.json` next to the worker token. A failed install or check puts the running commit back and does
  not restart. A child that dies within 90 s of starting a new commit makes the supervisor reinstall the previous
  commit and start again; the scheduled check never retries a commit that failed (a request from memento can).
- **What can be installed.** Only the head of a branch of the configured repository, by name. A request cannot give
  a commit hash or a URL: GitHub serves commits pushed to any fork through the parent repository's URL by hash,
  while branch heads are only those of the repository itself. The repository is memento's own;
  `MEMENTO_UPDATE_SOURCE` on the worker machine can point at a mirror. memento's Worker page can switch the followed
  branch (to try a pull request) and back.
- **Models fetched on first use.** The worker downloads a model the first time a run needs it when the file is
  missing, or when its checksum no longer matches the one in the code (a new version in a release), from the source
  recorded in `restore/models.py`, checked by SHA-256 like `memento models get`. A new model is therefore a commit
  that adds it to the list plus the file in a release: once the worker updates, the model appears in the viewer
  ("downloads N MB the first time") and is fetched when first used. `--no-download` turns this off.
- **Provider per run.** A run can ask for `cpu` or `coreml` (stored in `res_jobs.provider`, schema 11); the worker
  keeps one session per model and provider, so both can be loaded at once. Models that always run on the CPU stay
  there. Time estimates are kept apart per provider asked for.
- **Live settings.** Tile overlaps, the tile guard (on/off, limits, margin, fade) and the smallest face restored are
  read from `worker-tuning.json` at the start of every run, written through `PUT /tuning` from the Worker page. A
  model file replaced on disk is loaded again on its next use.

## Consequences

- Testing a fix is: push to a branch, press *Update now* on the Worker page (or wait for the check), run again.
- **Security.** The worker token now also allows installing code, as the worker's user, but only the head of a
  branch of memento's repository: whoever can push there already decides what the worker runs. The update is opt-in
  (`--follow`), the worker still listens only on the address the owner chose, and every request still needs the
  token. Model files are still only those listed in the code with their checksum.
- The worker needs git and network access to GitHub, and must have been installed once from the repository (an
  editable install cannot update; the Worker page says why).
- A restart drops what lives in memory: loaded sessions (CoreML's compiled models stay cached on disk) and the
  deblurred pictures kept for the next runs.
- Between installing a commit and restarting, the old process finishes its run with modules it loaded at start; the
  worker imports every module a run may need before serving, so it never mixes in the new files.
- Loading a model on both providers uses memory for each; a restart frees it.
- The check after an install also imports the updater itself, so a commit from before this decision is refused and
  the running one is put back: the worker never installs code that could not update it again. Going back that far
  means reinstalling by hand.
