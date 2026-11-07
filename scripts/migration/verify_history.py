#!/usr/bin/env python3
"""Verify immutable source history, archival refs, relocation and local source state.

The private backup manifest is never tracked. It supplies source paths and hashes
for the local unchanged-worktree assertion; its absence fails verification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def inventory(root):
    files = {}
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d != '.git']
        for name in list(dirs):
            if (Path(base) / name).is_symlink():
                dirs.remove(name)
                names.append(name)
        for name in names:
            path = Path(base) / name
            key = str(path.relative_to(root))
            if path.is_symlink():
                files[key] = {'type': 'symlink', 'target': os.readlink(path)}
            else:
                digest = hashlib.sha256()
                with path.open('rb') as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                        digest.update(chunk)
                files[key] = {'type': 'file', 'size': path.stat().st_size,
                              'sha256': digest.hexdigest()}
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--private-manifest', type=Path)
    args = parser.parse_args()
    repo = args.repository.resolve()
    manifest = json.loads(args.manifest.read_text())
    private_path = args.private_manifest or (
        repo.parent / 'credit-scoring-platform-backups' /
        manifest['backup_date'] / 'source-manifest.json')
    private = json.loads(private_path.read_text())
    result = {'missing_source_commits': [], 'changed_source_commit_objects': [],
              'both_source_heads_are_ancestors_of_merge': True,
              'missing_archived_refs': [], 'source_worktrees_unchanged': True,
              'relocated_trees_identical': True, 'independent_object_store': True,
              'merge_has_two_parents': True}
    merge = manifest['merge_commit']
    result['merge_has_two_parents'] = len(git(repo, 'rev-list', '--parents', '-n', '1', merge).split()) == 3
    result['independent_object_store'] = not (repo / '.git/objects/info/alternates').exists()
    for name, source in manifest['sources'].items():
        baseline = private['sources'][name]
        original = Path(baseline['path'])
        for sha in source['reachable_commits']:
            try:
                raw = git(repo, 'cat-file', 'commit', sha)
            except subprocess.CalledProcessError:
                result['missing_source_commits'].append(sha)
                continue
            if raw != git(original, 'cat-file', 'commit', sha):
                result['changed_source_commit_objects'].append(sha)
        ancestor = subprocess.run(['git', '-C', str(repo), 'merge-base', '--is-ancestor', source['head'], merge]).returncode == 0
        result['both_source_heads_are_ancestors_of_merge'] &= ancestor
        for ref in source['refs']:
            actual = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--verify', ref['archive_ref']], capture_output=True, text=True)
            if actual.returncode or actual.stdout.strip() != ref['object_id']:
                result['missing_archived_refs'].append(ref['archive_ref'])
        # Exact tree IDs prove blob bytes, executable modes, symlinks and names.
        before = git(repo, 'rev-parse', source['head'] + '^{tree}').strip()
        after = git(repo, 'rev-parse', merge + ':' + source['prefix']).strip()
        result['relocated_trees_identical'] &= before == after
        state = baseline['git']
        unchanged = (git(original, 'rev-parse', 'HEAD').decode().strip() == state['head']
                     and git(original, 'for-each-ref', '--format=%(refname) %(objectname)').decode().splitlines() == state['refs']
                     and git(original, 'status', '--porcelain=v1', '--untracked-files=all').decode().strip() == state['status'].strip()
                     and git(original, 'stash', 'list', '--format=%H %gd').decode().splitlines() == state['stash']
                     and inventory(original) == baseline['files'])
        result['source_worktrees_unchanged'] &= unchanged
    print(json.dumps(result, indent=2))
    good = all(not value if isinstance(value, list) else value for value in result.values())
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main())
