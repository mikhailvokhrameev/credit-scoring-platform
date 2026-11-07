# Repository history verification

The platform branch `codex/repository-merge` joins the original MLOps dev
`63627f56a32bce48cb6484396c374656aaf08b9d` and LoanSight main
`3d6ef1093b7d3f34bcb479e8e80e27444adea81a` histories without rewriting
any source commits. Original historical paths remain unchanged.

Relocation commits:

- `286452ee8cea6b54789b9f4b6e6b633c683010fa`: Move MLOps project under mlops.
- `b022f9881875cf356c96ff2c4dff09757505835a`: Move LoanSight under apps.
- `adb3f8359a141a65b6783e1bd06fd9467622e1e9`: two-parent merge.

Both copies were cloned directly from complete all-ref backup bundles with
`--no-local`; neither has an alternates file or shared source object store.
No source working files, refs or configuration were written.

## Reproduce

Run from the platform root:

```sh
python3 scripts/migration/verify_history.py \
  --manifest docs/migration/source-manifest.json --repository .
git fsck --full
```

The verifier needs the local private backup manifest. By default it resolves
`../credit-scoring-platform-backups/2026-11-07/source-manifest.json`.
Use `--private-manifest PATH` if relocated. Missing private evidence fails
verification rather than reporting unchanged sources without proof.
The public manifest contains only commit/ref provenance, prefixes and backup
date; absolute source paths, local filenames and secret values are omitted.

## Assertions

All 203 source commits are present, with commit bytes compared to original
objects. All 20 source refs resolve to their exact original object IDs.
Both original heads are ancestors of the recorded merge, which has two parents.
The MLOps and LoanSight source root tree IDs exactly match `mlops/` and
`apps/loansight/` at the merge; this proves identical blobs, modes, symlinks and
filenames before adaptation. Full source working-file SHA-256 inventories,
symlink targets, HEADs, refs, status and stash lists match the private backup.

Source heads and remote refs are under `refs/heads/archive/<source>/heads/`
and `refs/heads/archive/<source>/remotes/`. Tags map to
`refs/tags/archive/<source>/`; no source tags existed. LoanSight stash is
`refs/heads/archive/loansight/stash` and was never applied. Other MLOps Codex
refs are under `refs/archive/mlops/`. Every mapping is explicit in the manifest.
The imported relocation branch `import/loansight-moved` is retained locally.
No remotes point to either source or any external service.

No training, holdout scoring, dependencies, database imports or application
changes were performed. Runtime adaptation and ignored assets belong to later
tasks. Original tracked LoanSight artifacts, including its existing SQL dump,
remain byte-identical to preserve provenance; no ignored .env files, user
state or untracked test model were copied into the new worktree.
