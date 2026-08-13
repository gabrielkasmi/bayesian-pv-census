# Releasing

From an unversioned folder to `pip install bayesian-pv-census`, with a DOI to
cite. Read step 0 before running anything.

---

## 0. What is already done, and the one decision you still have

Done in the repository as it stands:

- `LICENSE` (MIT), required by PyPI and referenced by `pyproject.toml`.
- `.gitignore` excludes the restricted reference values.
- `pyproject.toml` excludes them from both the wheel and the sdist, so a leak
  would take a deliberate edit rather than a forgotten one.
- The four tests that need them skip cleanly; 26 of 30 run without them.
- `python -m build` produces artefacts that pass `twine check`.

**On the zeroed placeholder file.** Do not ship one. Three reasons, in order of
severity. A CSV of zeros fails `UnitRecord`'s validation on an empty precision
sample, so `load_demo()` would raise rather than return anything. If you worked
around that, the regression tests would fail against it, and you would end up
disabling the tests that exist precisely to catch a broken engine. And a reader
who installs the package, runs the README example and gets nonsense concludes the
method is broken, not that the data is pending.

What is implemented instead: the reference values live in a sidecar file that is
picked up automatically when present. Your working copy has it and runs all 30
tests. The published wheel does not and runs 26, with 4 skips that say why. When
RTE clears redistribution, you drop the file back in, delete two `exclude` lines
and one `.gitignore` line, and release a patch version. Nothing else changes.

---

## 1. Check the name is free

```bash
curl -s -o /dev/null -w "%{http_code}\n" https://pypi.org/pypi/bayesian-pv-census/json
```

`404` means available, `200` means taken. Do this before anything else: the name
appears in the paper, and changing it after submission is unpleasant.

Register accounts on both indexes if you have not already, with 2FA enabled
(mandatory since 2024):

- <https://test.pypi.org/account/register/>
- <https://pypi.org/account/register/>

---

## 2. Create the repository

```bash
cd ~/Documents/DeepPVMapper/Publication/pv-audit

git init -b main
git add .
git status                    # read this before committing
```

**Check `france_2024_reported.csv` is absent from `git status`.** It should be,
via `.gitignore`. If it appears, stop and fix the ignore rule; a file committed
once stays in the history even after deletion, and scrubbing it means rewriting
history on a repository the paper cites.

```bash
git commit -m "Initial release: statistical core of the registry audit"
```

Then create an empty repository named `bayesian-pv-census` on GitHub, without a
README or licence since you have both, and push:

```bash
git remote add origin git@github.com:gabrielkasmi/bayesian-pv-census.git
git push -u origin main
```

---

## 3. Open the tracking issue

On GitHub, one issue, so the gap is documented where a user will look:

> **Title:** Ship the audited reference values once redistribution is cleared
>
> The demo dataset ships the detections and the annotation samples but not the
> `reported_value` column, which comes from the French transmission system
> operator's grid-connection registry. Redistribution is pending their
> clearance.
>
> Until then `load_demo()` returns units without a reference value,
> `has_reported_values()` returns `False`, and the four regression tests that
> reproduce the published flags are skipped. Estimation, aggregation and
> budgeting are unaffected, and the national estimate of 4,033,003 kWp is
> checked in every release.
>
> When cleared: drop `france_2024_reported.csv` into
> `src/bayesian_pv_census/data/`, remove its `.gitignore` entry and the two
> `exclude` lines in `pyproject.toml`, bump the minor version, release.

Link it from the README if you want it visible without leaving the page.

---

## 4. Dry run on TestPyPI

Never rehearse on the real index. A version number on PyPI can be yanked but
never reused, so one bad upload burns `0.1.0` permanently.

```bash
python -m pip install --upgrade build twine
rm -rf dist/
python -m build
python -m twine check dist/*
```

Inspect what you are about to publish, especially the data directory:

```bash
python - <<'PY'
import glob, zipfile
w = glob.glob('dist/*.whl')[0]
for n in sorted(zipfile.ZipFile(w).namelist()):
    print(n)
PY
```

Upload:

```bash
python -m twine upload --repository testpypi dist/*
```

It will ask for a username and password: use `__token__` as the username and a
TestPyPI API token as the password. Then install it into a throwaway environment,
pulling dependencies from the real index since TestPyPI does not mirror them:

```bash
python -m venv /tmp/tp && /tmp/tp/bin/pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  bayesian-pv-census

/tmp/tp/bin/python -c "
from bayesian_pv_census import load_demo, correct_batch, has_reported_values
u = load_demo()
print(len(u), 'units, references installed:', has_reported_values())
print('{:,.0f} kWp'.format(correct_batch(u, prior='empirical_bayes')['corrected_mean'].sum()))
"
```

You want `93 units, references installed: False` and `4,033,003 kWp`. Check the
rendered page at `https://test.pypi.org/project/bayesian-pv-census/`: the README
is your landing page and a broken table shows up here.

---

## 5. Publish, via trusted publishing

Prefer trusted publishing over an API token. It uses short-lived OIDC
credentials, so there is no long-lived secret in your account or in the repo,
and PyPI records which workflow produced which file.

On PyPI, *Your projects* → *Publishing* → add a pending publisher:

| Field | Value |
|---|---|
| PyPI project name | `bayesian-pv-census` |
| Owner | `gabrielkasmi` |
| Repository | `bayesian-pv-census` |
| Workflow | `release.yml` |
| Environment | `pypi` |

Then add `.github/workflows/release.yml`:

```yaml
name: release

on:
  release:
    types: [published]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.10", "3.12"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: pip install -e '.[dev]'
      - run: pytest -q

  publish:
    needs: test
    runs-on: ubuntu-latest
    environment: pypi
    permissions:
      id-token: write          # required for trusted publishing
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install build
      - run: python -m build
      - uses: pypa/gh-action-pypi-publish@release/v1
```

The `needs: test` is the point of the whole file: a release that fails its own
regression tests never reaches the index. Add the same workflow on `push` if you
want the suite to run on every commit, which is worth it here — the 26 tests that
run without the restricted data are exactly the ones a contributor could break.

Publish:

```bash
git tag -a v0.1.0 -m "v0.1.0"
git push origin v0.1.0
```

Then create a GitHub Release from that tag. Publishing the release fires the
workflow, which tests, builds and uploads.

---

## 6. Get the DOI

Archive on Zenodo so the paper cites something permanent rather than a branch
that can move.

1. Sign in to Zenodo with GitHub, *Settings* → *GitHub*, flip the switch on
   `bayesian-pv-census`. Do this **before** the release: Zenodo only sees
   releases published after the switch is on.
2. Publish the GitHub Release. Zenodo archives it and mints a DOI.
3. Take the **concept DOI**, not the version DOI. The concept DOI always
   resolves to the latest version; the version DOI pins `v0.1.0`. Cite the
   concept DOI in the paper so adding the reference values later does not
   invalidate the citation.
4. Add `.zenodo.json` at the repository root if you want to control the metadata
   rather than let Zenodo guess it from GitHub:

```json
{
  "title": "bayesian-pv-census: turn a detector's output into a census, then audit a register against it",
  "license": "MIT",
  "upload_type": "software",
  "creators": [
    {"name": "Kasmi, Gabriel", "affiliation": "Mines Paris-PSL"}
  ]
}
```

If you already have an ORCID, add it here; reviewers and indexers use it.

---

## 7. Update the references

Once the DOIs exist:

- `joule_main.tex`, *Data and code availability*: replace `[DOI-PKG]`. Note that
  the sentence about the package shipping the audited records is only true after
  RTE clears; until then it should read that the package ships the detections and
  annotation samples.
- `CITATION.cff`: add `doi:` and `repository-code:`, and `date-released:`.
- The bib entry `kasmi_bayesian_pv_census_2026`, which does not exist yet:

```bibtex
@software{kasmi_bayesian_pv_census_2026,
  author    = {Kasmi, Gabriel},
  title     = {{bayesian-pv-census}: turn a detector's output into a census,
               then audit a register against it},
  year      = {2026},
  publisher = {Zenodo},
  version   = {0.1.0},
  doi       = {10.5281/zenodo.XXXXXXX},
  url       = {https://github.com/gabrielkasmi/bayesian-pv-census}
}
```

- `README.md`: add the PyPI and DOI badges once both exist.

---

## 8. When RTE clears

```bash
cp <wherever>/france_2024_reported.csv src/bayesian_pv_census/data/
```

Then remove the `.gitignore` entry and the two `exclude` lines in
`pyproject.toml`, bump the version to `0.2.0` in `pyproject.toml` and
`__init__.py`, and confirm the suite goes from 26 passed / 4 skipped to 30
passed. Tag, release, and the workflow does the rest.

The `@needs_reported` marker can stay: it costs nothing and keeps the package
installable by anyone who has to strip the data again for their own licensing.

---

## Checklist

- [ ] Name free on PyPI
- [ ] Accounts on PyPI and TestPyPI, 2FA on both
- [ ] `git status` clean of `france_2024_reported.csv`
- [ ] Repository pushed, tracking issue open
- [ ] `twine check` passes, no `reported` file in either artefact
- [ ] TestPyPI install returns 93 units and 4,033,003 kWp
- [ ] Trusted publisher configured on PyPI
- [ ] Zenodo switch on **before** the release
- [ ] Tag pushed, release published, workflow green
- [ ] Concept DOI in the paper, `CITATION.cff` and the bib entry
