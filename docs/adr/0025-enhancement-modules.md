# 0025. Enhancement modules: a restoration run is an ordered list of steps

- Status: Accepted
- Date: 2026-12-11

## Context

Restoration (ADR 0013) grew one improvement at a time: enlarging and faces first, then faces with references
(ADR 0016), then motion deblur (ADR 0018). Each one added fields to `Options`, parameters to the worker's
`/restore`, columns to `res_jobs`, a branch in the engine and a check that refuses a worker too old to know it.
More improvements are coming: replacing a sky burnt to white, colouring black-and-white photos, and others. The owner
sees each of them as a module that can be chosen for a photo in a workflow, and asked that enlarging and face
restoration be modules too, not special cases.

Each new improvement should not need a new column, a new worker parameter and a new branch in the engine. The runs
already made, the workers already installed and the viewer must keep working unchanged.

## Decision

An **enhancement module** is one improvement of a photo, declared in `memento/restore/enhance.py`:

- `id`, `label`, `version` (raised when the same parameters give a different picture), `stage` and `order`;
- `params`: each with a name, a kind (`model` of a given model kind, `int`, `bool`), a default and a label, so the
  Restore panel can draw its controls and the API can check them;
- `normalize` and `check` (parameters), `check_size` (the largest picture it takes), `models` (the model ids it
  needs), `describe_step` (a short text for logs and the queue);
- `suggest(measures)`: whether the panel should tick it for a photo, from what memento measured (ADR 0022);
- `apply(run, picture, step)`: the step itself, on the runner. `run` carries what steps share: the models and their
  caches, progress and stop, the execution provider (ADR 0023), the live settings, the references (ADR 0016), how
  much the picture was enlarged so far and the picture before enlarging.

A **run is an ordered list of steps** (a module and its parameters). Steps run by stage, then by the module's
order: rotation (memento, ADR 0014) → `fix` (at the original size: motion deblur; later colour, sky, …) →
`enlarge` → `faces`. A module appears at most once in a run. The user's order does not matter: the chain decides.

The chain memento had becomes three modules, with the same behaviour: `deblur` (model, passes), `enlarge` (model,
scale) and `faces` (references). `Options` keeps its fields, which spell these three modules as before, and holds
the steps of any other module in `extra`; `Options.steps()` and `Options.from_steps()` turn one form into the other.

- **memento.db (schema 13):** `res_jobs.steps` keeps each run's steps as JSON, with each module's version. The
  older columns are still written for the three built-in modules (speeds and the panel read them). Runs made before
  have no steps: their columns spell them.
- **API:** `POST /api/assets/<hash>/restorations` takes `steps` (`[{"id", "params"}]`) instead of the fields;
  `GET /api/restore` lists the modules (`enhancements`); a run shows its `steps`; the quality summary of a photo
  lists the modules suggested for it (`suggest`).
- **Worker:** `/restore` takes `steps` (JSON) and runs them; when it is sent it wins over the other parameters.
  memento still sends the built-in fields too, so a worker older than this ADR runs the built-in modules as before.
  Such a worker does not report steps: memento refuses its result when the run had any other module. `/health`
  lists the modules and versions the worker knows.
- **Registry:** modules live in memento's repository, in one dictionary, like the models in `restore/models.py`.
  No modules from outside packages: each one comes with its licences and model checksums reviewed.
- `enhance.py` imports no numpy or ONNX Runtime, so `memento serve` without the `[restore]` extra can list and check
  modules; only `apply` runs where the models are.

## Consequences

- A new improvement is one module class plus its models: no new column, worker parameter or engine branch. With the
  worker following a branch (ADR 0023), a new module reaches the Mac by itself.
- Modules that need no large model (a sky composed from a library, for example) can run in memento's process too.
- Runs keep exactly what was asked, with module versions, so a result can be explained and made again.
- The Restore panel still draws the three built-in modules by hand; drawing a new module's controls from its
  parameters comes with the first new module.
- Caching is still per module (motion deblur keeps its passes); a cache of the picture after each prefix of steps
  is left for when a second fix module exists.
- Two layers describe the same built-in run (the fields and the steps) until the viewer sends steps only; the
  conversion is tested both ways.
