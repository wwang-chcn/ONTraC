# Versioning and Tagging

This note is for maintainers who release ONTraC. It records how versions and git tags work from the `v2.2` branch on.

## What changed in v2.2

| | Before (up to 2.1.x) | From v2.2 |
|---|---|---|
| Where the version comes from | Typed by hand into `src/ONTraC/version.py` | Calculated from git tags by [setuptools-scm](https://setuptools-scm.readthedocs.io/) at build or install time |
| Dev version format | `2.1.3.dev0+analysis.20261023.1` (feature label, date, counter) | `2.2.0.dev3+g36d5f0d35` (commits since last tag, commit hash) |
| Tag format | `2.1.3` (no prefix) | `v2.2.0` (`v` prefix) |
| How to release | Edit `version.py`, commit, tag | Tag the commit, then build |

Old tags (`0.0.1` to `2.1.3`) keep their names. Don't rename them: they are on GitHub, and releases or links may point to them, and several would collide with existing branches (see [Tag naming rules](#tag-naming-rules)). setuptools-scm reads tags with and without the `v` prefix.

## Version format

Versions follow [PEP 440](https://peps.python.org/pep-0440/). setuptools-scm uses the `release-branch-semver` scheme, set in `pyproject.toml`:

```toml
[tool.setuptools_scm]
version_scheme = "release-branch-semver"
version_file = "src/ONTraC/_version.py"
```

How the version is calculated:

- **Tagged commit:** the tag's version without the `v`. Tag `v2.2.0` gives `2.2.0`.
- **Untagged commit:** `<next version>.devN+g<hash>`. `N` counts commits since the last tag, and `g<hash>` is the commit it was built from.
- **Uncommitted changes:** `.d<YYYYMMDD>` is added at the end. The date is in UTC.

The next version depends on the branch:

- On a branch whose last tag is from an older minor line, such as `v2.2` when the last tag is `2.1.3`, the minor version goes up: `2.2.0.devN`.
- After a release is tagged on that branch, the patch version goes up: after `v2.2.0`, commits become `2.2.1.devN`.

Examples, checked on a copy of this repository:

| Repository state | Version |
|---|---|
| `v2.1` tip, tagged `2.1.3` | `2.1.3` |
| `v2.1`, 1 commit after `2.1.3` | `2.1.4.dev1+g90f2c6904` |
| `v2.2`, 3 commits after `2.1.3` | `2.2.0.dev3+g36d5f0d35` |
| Same, with uncommitted changes | `2.2.0.dev3+g36d5f0d35.d20261216` |
| Feature branch off `v2.2`, 1 commit | `2.2.0.dev4+g07779fb71` |
| Tagged `v2.2.0rc1` | `2.2.0rc1` |
| 1 commit after `v2.2.0rc1` | `2.2.0rc2.dev1+g252f968d4` |
| Tagged `v2.2.0` | `2.2.0` |
| 1 commit after `v2.2.0` | `2.2.1.dev1+ga909c8ae5` |
| Tagged `v2.2.0.post1` | `2.2.0.post1` |

pip sorts these as `2.2.0.dev3 < 2.2.0rc1 < 2.2.0 < 2.2.0.post1 < 2.2.1`. It skips dev and pre-releases unless `--pre` is given or the version is named exactly.

## Tag naming rules

- Use a `v` prefix and **always three parts**: `v2.2.0`, `v2.2.1`, `v2.3.0`. Never `v2.2` or `v2.3`.
- Pre-releases: `v2.2.0rc1`, `v2.2.0b1`. Post-releases (packaging or docs fixes, no code changes): `v2.2.0.post1`.
- Bug fixes go in a new patch version (`v2.2.1`), not a `.postN`.

Why three parts: release branches use two-part names (`v2.1`, `v2.2`). A tag with the same name as a branch makes git warn `refname is ambiguous`, and many git commands then pick the tag over the branch. Three-part tags never match a branch name.

Existing name clashes to be aware of: branches `v0.0.5` to `v0.0.9` and `v1.0` would collide with the old tags `0.0.5` to `0.0.9` and `1.0` if those tags were renamed with a `v` prefix. This is the main reason old tags keep their names.

## Release steps

1. Make sure the release branch (for example `v2.2`) is committed and CI passes.
2. Move the `[Unreleased]` entry in `CHANGELOG.md` under the new version heading, with the date, and commit it.
3. Tag the commit and push the tag:

   ```bash
   git tag -a v2.2.0 -m "ONTraC 2.2.0"
   git push origin v2.2.0
   ```

4. Build from the tagged commit, with a clean working tree, and check the file names show the plain version (`2.2.0`, no `.dev` or `+`):

   ```bash
   python -m build
   ```

5. Upload to PyPI. PyPI rejects versions with a `+...` local part, so only builds of tagged commits can be uploaded.

## Notes for development and CI

- `src/ONTraC/_version.py` is generated at build or install time and ignored by git. `src/ONTraC/version.py` imports `__version__` from it.
- An editable install (`pip install -e .`) writes the version when it is installed. Reinstall it to refresh the version after new commits or tags.
- Importing the source tree without installing it gives `0.0.0+unknown`.
- Building needs the git history and tags. In GitHub Actions, `actions/checkout` uses `fetch-depth: 0`. A source distribution (sdist) carries the version inside it, so installing from it needs no git.
- With setuptools-scm, every git-tracked file goes into the sdist unless `MANIFEST.in` excludes it. `docs`, `examples`, `tutorials` and `.github` are excluded there.
- Run manifests record the ONTraC version. A later step run with a different version, including a different dev build, gives a warning, not an error.
