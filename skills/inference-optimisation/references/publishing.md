# Qualifying and publishing a tuned recipe

A tuned config is only useful if someone else can rebuild it and get the same result.

## 1. Land the code

- Commit kernel and engine-plugin changes to a branch of a public repo. A published build must fetch a pinned commit, never a local patch or a dirty tree.
- Put data files the config needs (draft vocabularies, configs) in the recipe source. Copy them into the image.

## 2. Pin and build cleanly

- **Pin everything:**
  - the base image by digest;
  - the engine and kernel source by commit;
  - Python packages by version (fail the build if `pip freeze` differs);
  - weights by repository revision.
- **Build from a clean checkout of the exact recipe commit.** Keep the build log as evidence.
- **Build every library with the same flags you benchmarked.** Never load two builds of the same op library in one process.

## 3. Write the launch exactly as benchmarked

- Copy the environment and arguments from the best config, then diff them mechanically. Change nothing "while you're there".
- Make advertised numbers true. If a registry derives KV capacity as `ctx × seqs (+ margin)`, set the engine's pool to that value. Note any difference from what you soak-tested.

## 4. Acceptance gates (all required, on the clean build)

1. **Load:** the server becomes healthy, and `/v1/models` lists the model.
2. **Chat:** a short answer with a stop finish.
3. **Reasoning:** thinking separated from content, with the correct answer.
4. **Tools:** a full round trip. The model calls the tool, receives the result, and quotes a code from it.
5. **Context:** a needle in a document at about 85% of the window, answered exactly.
6. **Speed:** single-user decode over the first 30 s after the first token, with no output cap, counted with the server tokenizer, above a floor.
- Also check **vision** if the model has it, plus a **concurrent full-length soak** if the recipe advertises N users at full context.
- Gate the same config more than once if acceptance ramps up (draft methods with warm-up). Never publish a "validated" result from a single wave.
- Record peak memory: driver residency plus anon on unified memory.

## 5. Prove the published build equals the best

- Run your harness back to back on the clean build and your hill-climb best image, against interleaved controls. They should match within noise.
- If they don't, find the difference before publishing.

## 6. Publish

- **Branch from the current main.** Squash-merged repos don't contain your old branch history.
- **Keep any branch that holds a pinned build commit alive.** Deleting it breaks reproducibility, unless the commit is also reachable from main or a PR ref.
- **Evidence to commit:**
  - the gate run JSON;
  - the rendered launch and its hash;
  - build and server logs;
  - memory samples;
  - the vision response;
  - the check and test logs;
  - the experiment log (`PLAN.md`, `THEORY.md`, ledger).
- **Grep the bundle** for secrets, credential-file paths, tokens, personal emails and home-directory usernames before pushing.
- **State in the README** which numbers come from the gates and which from the hill-climb harness, and how each was measured.

## 7. Publishing to the Local AI registry

The [Local AI registry](https://github.com/sybil-solutions/local-ai-registry) is where tuned recipes are published: one recipe per card and model, each backed by a run that passed six checks on that card. Its site and plugin offer the recipe to everyone with the same hardware. The steps below are complete on their own; the registry's README ([Adding or updating a recipe](https://github.com/sybil-solutions/local-ai-registry#adding-or-updating-a-recipe)) is the authority if they ever differ.

1. **Clone the registry and branch from its current main.**
2. **Freeze the launch you benchmarked** in `registry/launches/<id>.json`: the same arguments and environment as your best config, weights as `<repo>@<full commit>`, `ctx`, `seqs` and the port.
   - A container image is pinned by digest and must come from a builder the registry admits (`lab/image_trust.py`). A pull request cannot admit its own image.
   - Anything else is a host launch (`"kind": "host"`): pin the engine by source commit, or by a release download with its sha256, and listen on `127.0.0.1`. This is the route for your own engine build.
   - Copy the shape of an existing launch for the same engine. Never write a recipe file by hand.
3. **Start the server exactly as the launch says and run the registry's lab against it:**
   ```bash
   python3 lab/lab.py try <repo>@<commit> --model <model id> --engine <launch id> --card <card id> \
       --on endpoint --endpoint http://127.0.0.1:<port> --gpu "<your GPU>"
   ```
   It runs the six gates of section 4 (speed floor: 15 tok/s, counted with the tokenizer). If all pass it writes the recipe under `registry/recipes/` and a run record under `lab/runs/`.
4. **Commit the recipe and the run record exactly as written** (`git add -f lab/runs/<file>.json`; the folder is git-ignored). The proof's `log` is a hash of the record. If you edit the record, or change the launch after the run, they no longer match and the run has to be repeated.
5. **Name the model honestly.** A fine-tune or an abliterated build gets its own entry in `registry/models.json`, not the base model's id. A new card needs a card file; copy an existing one for the same vendor.
6. **Add the evidence** under `data/sources/<name>/`: `PLAN.md`, `THEORY.md`, the ledger, and build and server logs. Then run `make` and `make check`.
7. **Open the pull request.** Say which numbers are the lab's (one streamed answer, first 30 s) and which are this harness's (medians), as in section 6.

## 8. Results card or poster (optional)

- Use medians, not best runs, and show honest `was X → now Y (+Z%)` deltas.
- Label cold vs warm and single runs vs medians.
- If you have a house template, change only the values. Render headless:
  ```bash
  chromium --headless=new --force-device-scale-factor=2 --window-size=1024,574 --screenshot=out.png file://$PWD/card.html
  ```
