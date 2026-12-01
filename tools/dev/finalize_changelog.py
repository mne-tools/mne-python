"""Turn the towncrier fragments into the release changelog.

Run from the project root once the contributor credit action's PR is merged (it
is what gives new contributors the ``:newcontrib:`` entries this relies on):

    python tools/dev/finalize_changelog.py 1.13.0

This writes doc/changes/vX.Y.rst with the authors list appended and points the
what's new toctree at it. Anything it flags is a .mailmap gap: fix it, then
``git checkout doc/changes`` and run again. It also drafts announcement.md, for
the forum and the GitHub release, from the entries of the PRs labeled
``release-highlight``, which needs ``pygithub`` and ``pandoc``. See the release
checklist in the wiki for the steps around it.
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import github

repo_root = Path(__file__).parents[2]
pr_url = "https://github.com/mne-tools/mne-python/pull/"
changes_dir = repo_root / "doc" / "changes"
sections = {  # changelog entry type -> heading, in the order to announce them
    "notable": "Notable changes",
    "newfeature": "New features",
    "apichange": "API changes",
    "bugfix": "Bug fixes",
    "other": "Other changes",
    "dependency": "Dependency updates",
}
sys.path.insert(0, str(repo_root / "doc" / "sphinxext"))
from credit_tools import BOTS  # noqa: E402, the credit page ignores the same ones


def _git(*args):
    """Run a git command in the repo and return its output."""
    return subprocess.check_output(("git",) + args, cwd=repo_root, text=True).strip()


def _mailmap_suggestion(email, linked):
    """Find the credited name for a commit address, if the credit data has one."""
    for fname in (repo_root / "doc" / "sphinxext" / "prs").glob("*.json"):
        for author in json.loads(fname.read_text("utf-8"))["authors"]:
            if author.get("e") == email and (author.get("n") or "").lower() in linked:
                return author["n"]
    return None


def _bullet(text, number):
    """Make an rst bullet from a changelog entry, linked to its PR."""
    text = textwrap.indent(text.strip(), "  ").lstrip()
    return f"- {text} (`#{number} <{pr_url}{number}>`__)\n\n"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("version", help="version being released, e.g. 1.13.0")
parser.add_argument(
    "--force", action="store_true", help="build even if names need fixing"
)
parser.add_argument(
    "--pr", type=int, help="also highlight this PR, to preview one not yet merged"
)
args = parser.parse_args()
assert re.fullmatch(r"\d+\.\d+\.\d+", args.version), args.version
out_fname = changes_dir / f"v{'.'.join(args.version.split('.')[:2])}.rst"
if shutil.which("pandoc") is None:
    raise SystemExit(
        "pandoc must be on the PATH to draft the release announcement (nothing "
        "has been written yet)"
    )

# Everyone with a commit in the release, first-timers (who have a :newcontrib:
# entry, thanks to the credit action) marked with a trailing +
previous = _git("tag", "--list", "v*", "--sort=-v:refname").splitlines()[0]
authors = dict(  # name -> commit address
    line.split("\t", maxsplit=1)[1].rstrip(">").split(" <", maxsplit=1)
    for line in _git(
        "shortlog",
        "-se",
        "--group=author",
        "--group=trailer:co-authored-by",
        f"{previous}..HEAD",
    ).splitlines()
)
authors = {
    name: email
    for name, email in authors.items()
    if not any(bot in name or bot in email for bot in BOTS)
}
fragments = "\n".join(
    path.read_text("utf-8") for path in sorted((changes_dir / "dev").glob("*.rst"))
)
newcontribs = set(re.findall(r":newcontrib:`([^`]+)`", fragments))

# The changelog links every name through names.inc, so one that is missing is
# a .mailmap gap: git knows the commit identity, the credit page the GitHub one
linked = {
    name.lower()
    for name in re.findall(
        r"^\.\. _(.+?):", (changes_dir / "names.inc").read_text("utf-8"), re.M
    )
}
problems = 0
for name in sorted(set(authors) | newcontribs):
    if name.lower() in linked:
        continue
    problems += 1
    if name in newcontribs:
        print(f"{name!r} has a :newcontrib: entry but no commit under that name")
        continue
    proper = _mailmap_suggestion(authors[name], linked)
    print(f"{name!r} has no names.inc link, add to .mailmap:")
    print(f"    {proper or 'Their Name'} <{authors[name]}>")
if problems and not args.force:
    raise SystemExit(
        f"{problems} name(s) need fixing before the changelog is worth building; "
        "fix them (nothing has been written yet) or pass --force"
    )

# Draft the announcement now, towncrier deletes the entries. Highlights are the
# entries of the labeled PRs in this release, dependency changes all go in
token = os.environ.get("GITHUB_TOKEN")  # optional, raises the rate limit
auth = github.Auth.Token(token) if token else None
with github.Github(auth=auth, retry=None) as gh:  # error at the limit, not wait
    repo = gh.get_repo("mne-tools/mne-python")
    labeled = [
        issue.as_pull_request()
        for issue in repo.get_issues(state="closed", labels=["release-highlight"])
        if issue.pull_request
    ]
    labeled += [repo.get_pull(args.pr)] if args.pr else []
in_release = set(_git("rev-list", f"{previous}..HEAD").splitlines())
entries, titles = {}, []  # changelog entry -> PR number, and PRs without one
for pr in labeled:
    if pr.merge_commit_sha not in in_release and pr.number != args.pr:
        continue
    paths = list((changes_dir / "dev").glob(f"{pr.number}.*.rst"))
    entries.update(dict.fromkeys(paths, pr.number))
    if not paths:
        print(f"Highlighted PR #{pr.number} has no changelog entry, using title")
        title = re.sub(r"([`*_|\\])", r"\\\1", pr.title)  # a title is not rst
        titles.append(_bullet(title, pr.number))
for path in (changes_dir / "dev").glob("*.dependency.rst"):
    entries[path] = path.name.split(".")[0]
body = ""
for kind, heading in sections.items():
    bullets = [
        _bullet(path.read_text("utf-8"), number)
        for path, number in sorted(entries.items())
        if path.name.split(".")[1] == kind
    ]
    bullets += titles if kind == "other" else []
    if bullets:
        body += f"{heading}\n{'-' * len(heading)}\n\n{''.join(bullets)}"
title = f"MNE-Python {args.version}"
stable = f"https://mne.tools/stable/changes/{out_fname.stem}.html"
firsts = ", ".join(f"`{name}`_" for name in sorted(newcontribs))
bold = "".join(f".. |{name}| replace:: **{name}**\n" for name in sorted(newcontribs))
rst = f"""\
{title}
{"=" * len(title)}

{title} is out! Available now on `PyPI <https://pypi.org/project/mne/>`__,
`conda-forge <https://anaconda.org/conda-forge/mne>`__, and through our
`standalone installers <https://mne.tools/stable/install/installers.html>`__.
Here are the highlights, see the `full changelog <{stable}>`__ for everything
else.

{body}
Thank you
---------

Thanks to the {len(authors)} contributors to this release, including the
{len(newcontribs)} first-time contributors {firsts}!

{(changes_dir / "names.inc").read_text("utf-8")}
{bold}"""
# pandoc renders unknown roles as inline code of their raw text, so make
# :newcontrib: a bold names.inc link (rst can only nest those through a
# substitution) and show API roles' text as Sphinx does
rst = re.sub(r":newcontrib:`([^`]+)`", r"|\1|_", rst)
# The three alternatives, of which one group matches, are:
#   :role:`title <target>` -> ``title``
#   :role:`~mne.io.Raw`    -> ``Raw`` (the part after the last dot)
#   :role:`mne.io.Raw`     -> ``mne.io.Raw``
rst = re.sub(
    r":\w+:`(?:([^`<]+?) <[^`]+>|~(?:[^`]*\.)?([^`.]+)|([^`]+))`", r"``\1\2\3``", rst
)
announcement = subprocess.check_output(
    ["pandoc", "-f", "rst", "-t", "gfm", "--wrap=none"], input=rst, text=True
)
(repo_root / "announcement.md").write_text(announcement, "utf-8")

subprocess.run(
    ["towncrier", "build", "--yes", "--version", args.version],
    cwd=repo_root,
    check=True,
)

# towncrier prepends the release to dev.rst, so its scaffolding (everything the
# template has above the names.inc include) is left behind below the entries
dev_fname = changes_dir / "dev.rst"
text = dev_fname.read_text("utf-8")
scaffolding = (changes_dir / "dev.rst.template").read_text("utf-8")
scaffolding = scaffolding.split(".. include::")[0]
assert scaffolding in text, "dev.rst does not look like it came from the template"
lines = [f"- {name}{'+' if name in newcontribs else ''}" for name in sorted(authors)]
head, sep, tail = text.replace(scaffolding, "").rpartition(".. include::")
text = f"{head}Authors\n-------\n\n" + "\n".join(lines) + f"\n\n{sep}{tail}"
dev_fname.write_text(text, "utf-8")

_git("mv", str(dev_fname), str(out_fname))
whats_new = repo_root / "doc" / "development" / "whats_new.rst"
text = whats_new.read_text("utf-8")
text = text.replace("   ../changes/dev.rst\n", f"   ../changes/{out_fname.name}\n")
whats_new.write_text(text, "utf-8")
print(
    f"Wrote {out_fname.relative_to(repo_root)} with {len(authors)} authors "
    f"({len(newcontribs)} new) since {previous}, and the draft announcement.md "
    f"from {len(entries) + len(titles)} entries ({len(labeled)} labeled PRs found)"
)
