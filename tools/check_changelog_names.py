"""Check that changelog entries link to names defined in names.inc.

Changelog fragments in doc/changes/dev/ credit people with reStructuredText
link references, either the plain form used for existing contributors or the
:newcontrib: role used for first-time ones. Both only resolve if
doc/changes/names.inc defines a matching link target; a missing target
otherwise fails the (much slower) documentation build, so check it here.

With ``--pr``, also check that the people GitHub will credit when that pull
request is squash-merged have a link, which the release changelog's author list
needs. This uses the GitHub API, with ``GITHUB_TOKEN`` if it is set. With
``--fix`` as well, add the ``.mailmap`` line for an opener who is in names.inc
under a full name other than the one in their GitHub profile.
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

changes_dir = Path(__file__).parents[1] / "doc" / "changes"
sys.path.insert(0, str(changes_dir.parent / "sphinxext"))
from credit_tools import (  # noqa: E402
    _good_name,
    _load_mailmap,
    _names_inc_logins,
    _reference_key,
)

names_inc = changes_dir / "names.inc"

# ".. _Jane Doe: https://github.com/janedoe"
anchor_re = re.compile(r"^\.\. _(.+?):\s+(\S+)\s*$", re.MULTILINE)
# "`Jane Doe`_" but not the inline-link form "`text <https://...>`_"
reference_re = re.compile(r"`([^`<>]+?)`_")
# ":newcontrib:`Jane Doe`"
newcontrib_re = re.compile(r":newcontrib:`([^`]+)`")
# stand-in names used to show the changelog syntax, not real credits
PLACEHOLDERS = {"firstname lastname", "new contributor"}
FULL_NAME = "a full name (first and last, with normal capitalization)"
SORTED = "(sorted alphabetically, ignoring case)"


def _get(path):
    """Fetch JSON from the GitHub API."""
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = urllib.request.Request(f"https://api.github.com/{path}", headers=headers)
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def _squash_identities(number):
    """Map who a squash merge of a PR will credit to the names their commits use.

    GitHub authors the squash commit as the name in the profile of whoever
    opened the PR, or their username if the profile has none, with the address
    of their account, which is usually the one on their commits and otherwise
    their GitHub noreply one. Everyone else is a co-author, exactly as in their
    commits. The second value returned is the opener's name, noreply address,
    and username.
    """
    repo = "repos/mne-tools/mne-python"
    opener = _get(f"{repo}/pulls/{number}")["user"]
    squash_name = _get(f"users/{opener['login']}")["name"] or opener["login"]
    identities = defaultdict(set)
    for commit in _get(f"{repo}/pulls/{number}/commits?per_page=100"):
        author, account = commit["commit"]["author"], commit["author"] or {}
        if account.get("type") == "Bot":
            continue
        mine = account.get("login") == opener["login"]
        name = squash_name if mine else author["name"]
        identities[(name, author["email"])].add(author["name"])
    noreply = f"{opener['id']}+{opener['login']}@users.noreply.github.com"
    identities = {k: own for k, own in identities.items() if "[bot]" not in k[0]}
    return identities, (squash_name, noreply, opener["login"])


def _credited(name, email):
    """Get the name .mailmap gives a commit identity."""
    return subprocess.check_output(
        ["git", "check-mailmap", f"{name} <{email}>"], text=True
    ).split(" <")[0]


def main():
    """Check changelog fragments against names.inc."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, help="pull request to check the authors of")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="add the .mailmap lines that need no decision, and always succeed",
    )
    args = parser.parse_args()
    problems = []

    # Link targets that repeat a name must agree on the URL, otherwise docutils
    # emits a warning and the documentation build (run with -W) fails
    urls = defaultdict(set)
    display = dict()
    for name, url in anchor_re.findall(names_inc.read_text("utf-8")):
        urls[_reference_key(name)].add(url)
        display.setdefault(_reference_key(name), name)
    for key, these_urls in sorted(urls.items()):
        if len(these_urls) > 1:
            problems.append(
                f"{names_inc.name} defines {display[key]!r} more than once with "
                f"different links ({', '.join(sorted(these_urls))}). Keep one "
                "link target per person, or point every spelling of the name at "
                "the same link."
            )

    # Every name credited in a changelog needs a link target. Released
    # changelogs are checked too: renaming or removing a target breaks them
    # just as easily, and only the (much slower) documentation build would say
    # so otherwise.
    # Changelogs also link to projects and tools, whose targets live in
    # doc/links.inc or in the file itself rather than in names.inc
    known = set(urls)
    links_inc = changes_dir.parent / "links.inc"
    if links_inc.is_file():
        known |= {
            _reference_key(name)
            for name, _ in anchor_re.findall(links_inc.read_text("utf-8"))
        }
    missing = defaultdict(list)
    for fname in sorted(changes_dir.rglob("*.rst")):
        text = fname.read_text("utf-8")
        here = known | {_reference_key(name) for name, _ in anchor_re.findall(text)}
        for match in list(reference_re.finditer(text)) + list(
            newcontrib_re.finditer(text)
        ):
            name = match.group(1)
            if _reference_key(name) not in here | PLACEHOLDERS:
                missing[name].append(str(fname.relative_to(changes_dir.parent.parent)))
    for name, fnames in sorted(missing.items()):
        where = ", ".join(sorted(set(fnames)))
        problems.append(
            f"{where} credits {name!r}, but doc/changes/names.inc has no link "
            f"target for that name. Add one (the file is sorted alphabetically, "
            f"ignoring case):\n\n    .. _{name}: https://github.com/<username>"
        )

    # The documentation build only credits full names, so .mailmap can only map
    # to those, unless a line is marked as an exception
    mailmap = _load_mailmap()
    problems.extend(mailmap.problems)

    # Git knows people by the name on their commits, so the release changelog's
    # author list needs that name (or the one .mailmap gives it) to have a link
    identities, opener = _squash_identities(args.pr) if args.pr else ({}, None)
    opener_emails, opener_names = [], set()
    for (name, email), own in identities.items():
        credited = _credited(name, email)
        mine = name == opener[0]
        # either of the addresses GitHub might use for the opener will do
        maybe = [credited] + ([_credited(*opener[:2])] if mine else [])
        if any(
            _reference_key(this) in urls and _good_name(this, name_ok=mailmap.name_ok)
            for this in maybe
        ):
            continue
        if not mine:
            linked = [name for name in sorted(own) if _reference_key(name) in urls]
            linked = linked[0] if linked else "Firstname Lastname"
            problems.append(
                f"Merging this will credit {credited!r} <{email}> as a co-author, "
                "as in their commits, but doc/changes/names.inc needs a link "
                f"target for that name, and it needs to be {FULL_NAME}. If they "
                "are in names.inc under another name, add this line to .mailmap "
                f"{SORTED}:\n\n    {linked} <{email}>"
            )
            continue
        opener_emails.append(email)
        opener_names |= own
    if opener_emails:
        credited = _credited(opener[0], opener_emails[0])
        # what names.inc calls them already, going by the link to their profile
        # and the names on their commits
        linked = _names_inc_logins()[opener[2].lower()] | {
            name for name in opener_names if _reference_key(name) in urls
        }
        full = [
            name for name in sorted(linked) if _good_name(name, name_ok=mailmap.name_ok)
        ]
        problem = (
            f"Merging this will credit {credited!r}, because GitHub authors the "
            "merge commit with the name in the PR opener's GitHub profile, or "
            "their username if it has none. "
        )
        if not full:
            full = [opener[0] if _good_name(opener[0]) else "Firstname Lastname"]
            problem += (
                f"doc/changes/names.inc links you as {sorted(linked)[0]!r}, which "
                f"is not {FULL_NAME}. Change that line, and the name in your changelog "
                "entry, to use"
                if linked
                else "doc/changes/names.inc does not seem to link you yet. Add this "
                f"line {SORTED}, and use the same name in your changelog entry"
            ) + f":\n\n    .. _{full[0]}: https://github.com/{opener[2]}\n\n"
        elif args.fix and full[0] != opener[0]:  # nothing to decide here
            lines = [
                f"{full[0]} <{email}>\n"
                for email in opener_emails
                if email not in mailmap.names
            ]
            with open(
                changes_dir.parents[1] / ".mailmap", "a", encoding="utf-8"
            ) as fid:
                fid.writelines(lines)
            print("Added to .mailmap (to be sorted):\n" + "".join(lines))
            return 0
        else:
            problem += f"doc/changes/names.inc links you as {full[0]!r}. "
        if full[0] != opener[0]:
            problem += ("Then set" if problem.endswith("\n") else "Set") + (
                " the name in your GitHub profile (Settings > Public profile > "
                f"Name) to {full[0]!r} and re-run this check. If you would rather "
                f"not, add to .mailmap {SORTED}, with the address "
                "GitHub will use, which is usually the one on your commits:"
                "\n\n" + "\n".join(f"    {full[0]} <{e}>" for e in opener_emails)
            )
        problems.append(problem.rstrip())

    if args.fix:
        return 0
    if problems:
        print(
            f"Found {len(problems)} changelog name problem(s):\n\n"
            + "\n\n".join(problems),
            file=sys.stderr,
        )
        return 1
    print("All changelog entries link to names defined in names.inc")
    return 0


if __name__ == "__main__":
    sys.exit(main())
