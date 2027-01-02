"""Create code credit RST file.

Run ./tools/dev/update_credit_json.py first to get the latest PR JSON files.

Contributor names are resolved from the PR JSON files in this order:

1. ``.mailmap`` (authoritative): the author email is looked up and the mailmap
   name wins. Entries whose name intentionally fails our heuristics (single
   word, abbreviation, ALL-CAPS) carry a trailing ``# credit: name-ok``
   comment (valid mailmap syntax, and robust to the line-sorting pre-commit
   hook).
2. doc/changes/names.inc: the name that links to the author's GitHub profile
   there, since that is the name their changelog entries already use.
3. GitHub-derived names stored in the JSON files, when they look like real
   two-part names.

Anything else is reported as a ready-to-paste ``.mailmap`` suggestion, or
appended to ``.mailmap`` automatically when running with ``--fix-mailmap``
(what the monthly credit GitHub Action does). In that mode, the name from the
PR's changelog ``:newcontrib:`` entry is preferred when one exists, since new
contributors pick that name themselves.

Every credited name is shown as a link to that person, so it also needs an
entry in doc/changes/names.inc (the same links changelogs use). ``--fix-mailmap``
adds one pointing at the contributor's GitHub profile where we know it;
anything left over is an error, since the badge would have nowhere to point (or,
when it is an existing contributor under another spelling, a sign that .mailmap
should map that address to the name we already credit).

Errors are reported rather than raised when running with ``--report`` (again,
the monthly action), so that its PR still opens with them in the body for a
maintainer to fix there; the doc build then fails on them until they are.

New contributors whose PR merged without a changelog fragment are credited on
the credit page but nowhere in the changelog, so ``--fix-mailmap`` also leaves
a stub fragment naming them for a maintainer to reword.

Two names that look like the same person are also an error: it usually means an
address is missing from .mailmap, so someone is credited twice under slightly
different spellings. Genuinely distinct people go in DISTINCT_NAMES below.
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import argparse
import contextlib
import dataclasses
import difflib
import fnmatch
import json
import logging
import os
import re
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

# Heavier imports (NumPy, MNE) are nested so that tools/check_changelog_names.py
# can use the name helpers with nothing installed. This is what
# sphinx.util.logging.getLogger("mne") wraps
sphinx_logger = logging.getLogger("sphinx.mne")

repo_root = Path(__file__).parents[2]
doc_root = repo_root / "doc"
data_dir = doc_root / "sphinxext"

PR_URL = "https://github.com/mne-tools/mne-python/pull/{pr}"
NAME_OK_MARKER = "# credit: name-ok"
# Substrings (in name or email) identifying non-human authors we never credit
BOTS = (
    "[bot]",
    "mne-bot@users.noreply",
    "pre-commit-ci@users.noreply",
    "copilot@github.com",
    "noreply@anthropic.com",
    "Lumberbot",
    "Deleted user",
)
# Pairs of similar-looking names that really are different contributors, so the
# duplicate check below leaves them alone. Keep them sorted within each pair.
DISTINCT_NAMES = set()


def _reference_key(name):
    """Normalize a name the way docutils normalizes reST reference names."""
    return re.sub(r"\s+", " ", name).strip().lower()


def _fold(name):
    """Strip accents and case so "Victor Férat" and "Victor Ferat" compare equal."""
    decomposed = unicodedata.normalize("NFKD", _reference_key(name))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _similar_names(names):
    """Find pairs of credited names that look like the same person.

    One person credited under two spellings means an email is missing from
    .mailmap: whoever it is should be routed to a single preferred name there.
    Genuinely distinct people whose names happen to look alike go in
    DISTINCT_NAMES.
    """
    problems = []
    names = sorted(names)
    for ii, one in enumerate(names):
        for other in names[ii + 1 :]:
            if tuple(sorted((one, other))) in DISTINCT_NAMES:
                continue
            first, second = _fold(one).split(), _fold(other).split()
            why = None
            if first == second:  # differ only by accents or case
                why = "differ only in accents or capitalization"
            elif set(first) <= set(second) or set(second) <= set(first):
                why = "one is the other plus a middle name, initial, or suffix"
            elif first[-1] == second[-1] and (  # same surname, shortened first name
                first[0].startswith(second[0]) or second[0].startswith(first[0])
            ):
                why = "one first name is a shortening of the other"
            if why is None:  # catch-all for typos and spelling variants
                ratio = difflib.SequenceMatcher(None, _fold(one), _fold(other)).ratio()
                if ratio > 0.9:
                    why = "the names are nearly identical"
            if why is not None:
                problems.append(
                    f"{one!r} and {other!r} may be the same person ({why}). If so, "
                    "add the missing address to .mailmap so both map to one name; "
                    "if not, add the pair to DISTINCT_NAMES in credit_tools.py"
                )
    return problems


def _github_login(author):
    """Get an author's GitHub login, from the JSON or their noreply address."""
    if author.get("l"):
        return author["l"]
    # e.g. "12345678+octocat@users.noreply.github.com"
    match = re.match(r"^\d+\+(.+)@users\.noreply\.github\.com$", author.get("e") or "")
    return match.group(1) if match else None


def _is_bot(name, email):
    return any(bot in (name or "") or bot in (email or "") for bot in BOTS)


def _good_name(name, *, name_ok=frozenset()):
    """Heuristically decide if a name looks like a real, full human name."""
    if name is None or not name.strip() or name != name.strip():
        return False
    if name in name_ok:
        return True
    if " " not in name:  # at least two parts
        return False
    first, last = name.split()[0], name.split()[-1]
    if "." in first or "." in last:  # abbreviations like "T. Wang"
        return False
    if first == first.upper() or last == last.upper():  # KING instead of King
        return False
    return True


def _normalize_name(name):
    """Fix simple fixable problems (whitespace, first/last name capitalization).

    Only single-case first/last names are touched, so mixed case like "McCloy"
    and particles like the "van" in "Mats van Es" are left alone. A contributor
    who prefers e.g. an all-lowercase name can always be pinned in .mailmap,
    which wins over anything derived here.
    """
    parts = name.strip().split()
    if len(parts) >= 2:
        for idx in (0, -1):  # e.g., KING or king instead of King
            part = parts[idx]
            if len(part) > 1 and part in (part.upper(), part.lower()):
                parts[idx] = part.capitalize()
    return " ".join(parts)


@dataclasses.dataclass
class _Mailmap:
    """Parsed .mailmap: email→name mapping plus name-ok annotations."""

    names: dict  # email (canonical or alias) -> canonical name
    name_ok: set  # names exempt from _good_name heuristics
    problems: list  # malformed/inconsistent lines (fatal)


def _load_mailmap():
    names, name_ok, problems = dict(), set(), list()
    for number, line in enumerate(
        (repo_root / ".mailmap").read_text("utf-8").splitlines(), 1
    ):
        entry, _, comment = line.strip().partition("#")
        entry = entry.strip()
        if not entry:
            continue
        match = re.match("^([^<]+) <([^<>]+)>", entry)
        if match is None:
            problems.append(f".mailmap:{number}: cannot parse {entry!r}")
            continue
        name = match.group(1).strip()
        if comment.strip().startswith(NAME_OK_MARKER.lstrip("# ")):
            name_ok.add(name)
        elif not _good_name(name):
            problems.append(
                f".mailmap:{number}: {name!r} is not a full name (first and last, "
                "with normal capitalization); use one there and anywhere else the "
                "name appears (doc/changes/names.inc, changelog entries). A "
                f"maintainer can instead end the line with {NAME_OK_MARKER!r}"
            )
        for email in re.findall("<([^<>]+)>", entry):
            if names.setdefault(email, name) != name:
                problems.append(
                    f".mailmap:{number}: {email} maps to both "
                    f"{names[email]!r} and {name!r}"
                )
    return _Mailmap(names=names, name_ok=name_ok, problems=problems)


@dataclasses.dataclass
class _Unresolved:
    """An author we could not resolve to a good name."""

    pr: str
    name: str | None
    email: str | None
    login: str | None
    sha: str | None = None  # merge commit, for fetching the changelog fragment
    changelog_files: tuple = ()  # this PR's doc/changes/dev(el)/*.rst fragments

    @property
    def best_name(self):
        return _normalize_name(self.name or "") or self.login or "FIXME"

    @property
    def mailmap_entry(self):
        """Ready-to-paste .mailmap line.

        Annotated when the name fails our heuristics: per our policy the GitHub
        profile name is acceptable as-is, and the annotation just records where
        it came from. Names taken from a changelog ``:newcontrib:`` entry
        usually pass the heuristics and so get a plain entry.
        """
        assert self.email is not None
        entry = f"{self.best_name} <{self.email}>"
        if not _good_name(self.best_name):
            entry += f" {NAME_OK_MARKER} (auto-added, see {PR_URL.format(pr=self.pr)})"
        return entry


def _resolve_name(
    author, pr, data, mailmap, names_inc_logins, fallback_names, unresolved, logins
):
    """Resolve one PR JSON author dict to a display name (or None to skip)."""
    name, email, login = author.get("n"), author.get("e"), author.get("l")
    if _is_bot(name, email):
        return None
    resolved = mailmap.names.get(email)
    if resolved is not None:
        logins.setdefault(resolved, _github_login(author))
        return resolved
    login = _github_login(author)
    linked = names_inc_logins.get((login or "").lower(), ())
    if len(linked) == 1:  # ambiguous links are reported in generate_credit_rst
        (resolved,) = linked
        logins.setdefault(resolved, login)
        return resolved
    # GitHub-derived fallback; first good name seen for an email wins so that
    # later profile-name tweaks don't split one person into two entries
    if email in fallback_names:
        return fallback_names[email]
    candidate = _normalize_name(name) if name else None
    if candidate is not None and _good_name(candidate):
        if email is not None:
            fallback_names[email] = candidate
        logins.setdefault(candidate, _github_login(author))
        return candidate
    key = email or f"{name} #{pr}"
    if key not in unresolved:
        unresolved[key] = _Unresolved(
            pr=pr,
            name=name,
            email=email,
            login=login,
            sha=data.get("merge_commit_sha"),
            changelog_files=tuple(
                file
                for file in data["changes"]
                if re.match(r"doc/changes/dev(el)?/\d+\.[a-z]+\.rst$", file)
            ),
        )
    return None


def _load_pr_ignores():
    """PR numbers whose (huge, automated) diffs we don't credit."""
    ignores = [
        int(ignore.split("#", maxsplit=1)[1].strip().split()[0][:-1])
        for ignore in (repo_root / ".git-blame-ignore-revs")
        .read_text("utf-8")
        .splitlines()
        if not ignore.strip().startswith("#") and ignore.strip()
    ]
    return {str(ig): [] for ig in ignores}


def _load_pr_stats(mailmap):
    """Aggregate per-file line-change stats for every author of every PR."""
    ignores = _load_pr_ignores()
    names_inc_logins = _names_inc_logins()
    fallback_names = dict()  # email -> good GitHub-derived name
    unresolved = dict()  # email (or name#pr) -> _Unresolved
    logins = dict()  # credited name -> GitHub login (None if unknown)
    emails = defaultdict(set)  # credited name -> author addresses seen
    # (name, pr) -> total change count, used for logging the biggest PRs
    commits = defaultdict(int)
    import numpy as np

    # filename -> name -> [additions, deletions]
    stats = defaultdict(lambda: defaultdict(lambda: np.zeros(2, int)))

    for fname in sorted((data_dir / "prs").glob("*.json"), key=lambda p: int(p.stem)):
        pr = fname.stem
        data = json.loads(fname.read_text("utf-8"))
        assert data != {}, fname
        names = [
            _resolve_name(
                author,
                pr,
                data,
                mailmap,
                names_inc_logins,
                fallback_names,
                unresolved,
                logins,
            )
            for author in data["authors"]
        ]
        for author, name in zip(data["authors"], names):
            if name is not None and author.get("e"):
                emails[name].add(author["e"])
        # dedup, keeping author order (so ties in the output sort stay stable)
        names = [name for name in dict.fromkeys(names) if name is not None]
        for file, counts in data["changes"].items():
            if pr in ignores:
                ignores[pr].append(file)
                continue
            p, m = counts["a"], counts["d"]
            # treat moves and permission changes like a single-line change
            if p == m == 0:
                p = 1
            for name in names:
                commits[(name, pr)] += p + m
                stats[file][name] += [p, m]
    return stats, commits, ignores, unresolved, logins, emails


def _read_names_inc():
    """Read the (name, URL) pairs of the doc/changes/names.inc links."""
    return re.findall(
        r"^\.\. _(.+?):\s+(\S+)\s*$",
        (doc_root / "changes" / "names.inc").read_text("utf-8"),
        re.M,
    )


def _load_names_inc():
    """Map contributor names to their doc/changes/names.inc link.

    Keys are normalized the way docutils normalizes reST reference names, i.e.
    case-insensitively and with collapsed whitespace.
    """
    return {_reference_key(name): url for name, url in _read_names_inc()}


def _names_inc_logins():
    """Map each GitHub login linked from names.inc to the names linking to it."""
    linked = defaultdict(set)
    for name, url in _read_names_inc():
        match = re.fullmatch(r"https?://(?:www\.)?github\.com/([^/]+)/?", url)
        if match:
            linked[match.group(1).lower()].add(name)
    return linked


def _check_names_inc(names, urls):
    """List credited names that have no doc/changes/names.inc link."""
    return sorted(name for name in names if _reference_key(name) not in urls)


def _append_names_inc_anchors(anchors):
    """Insert anchors into names.inc, sorted the way our pre-commit hook sorts."""
    path = doc_root / "changes" / "names.inc"
    lines = path.read_text("utf-8").splitlines() + list(anchors)
    lines.sort(key=_fold)
    path.write_text("\n".join(lines) + "\n", "utf-8")


def _append_commit_mailmap_entries(emails, logins, urls):
    """Point commit addresses at the names we credit, so git agrees with us.

    The PR JSON knows a contributor by their GitHub profile, git by whatever
    their commits carry, so without a .mailmap line ``git shortlog`` credits
    e.g. "kalomak" where the credit page says "Kalle Mäkelä". Someone who
    committed from several addresses is likewise listed once per address until
    they all map to one, so those get routed to the address with the most
    commits. Only addresses we can tie to a credited name (the same address, the
    login in a GitHub noreply address, already the same name, or the author of
    the squash commit of a PR they opened) are matched; the rest need a human.
    """
    by_email = {email: name for name, these in emails.items() for email in these}
    by_login = dict()
    for name, login in logins.items():
        if login is None:  # names.inc links are the other place we keep a login
            url = urls.get(_reference_key(name), "")
            login = url.rsplit("/", maxsplit=1)[1] if "github.com/" in url else None
        if login:
            by_login.setdefault(login.lower(), name)
    entries = []
    try:
        shortlog = subprocess.check_output(
            ["git", "shortlog", "-se", "HEAD"], cwd=repo_root, text=True
        )
        # Since the last release, the same people as the changelog's author
        # list (see tools/dev/finalize_changelog.py), which has to link them all
        unreleased = subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0", "--match=v*"],
            cwd=repo_root,
            text=True,
        )
        unreleased = f"{unreleased.strip()}..HEAD"
        shortlog += subprocess.check_output(
            ["git", "shortlog", "-se", "--group=trailer:co-authored-by", unreleased],
            cwd=repo_root,
            text=True,
        )
        log = subprocess.check_output(
            ["git", "log", "--format=%H%x09%aE%x09%s", unreleased],
            cwd=repo_root,
            text=True,
        )
    except Exception:
        return entries  # best-effort, e.g. a shallow checkout with no history
    # GitHub authors a squash commit, whose subject ends with the PR number, as
    # whoever opened the PR, so it ties their commit address to their name
    squashed = dict()  # sha -> (author address, subject)
    # not splitlines, some subjects have other line breaks, and there can be none
    for line in filter(None, log.split("\n")):
        sha, email, subject = line.split("\t", maxsplit=2)
        squashed[sha] = (email, subject)
    opened = defaultdict(set)  # commit address -> credited names
    for fname in (data_dir / "prs").glob("*.json"):
        data = json.loads(fname.read_text("utf-8"))
        email, subject = squashed.get(data.get("merge_commit_sha"), ("", ""))
        opener = data["authors"][0].get("e") if data["authors"] else None
        credited = by_email.get(opener)
        if credited and subject.endswith(f"(#{fname.stem})"):
            opened[email].add(credited)
    for email, names in opened.items():
        if len(names) == 1:
            by_email.setdefault(email, *names)
    rows = defaultdict(list)  # credited name -> [(count, git name, email), ...]
    for line in shortlog.splitlines():
        count, identity = line.split("\t", maxsplit=1)
        name, email = identity.rstrip(">").split(" <", 1)
        if _is_bot(name, email):
            continue
        credited = by_email.get(email)
        if credited is None:
            login = _github_login(dict(e=email))
            credited = by_login.get(login.lower()) if login else None
        if credited is None and name in logins:
            credited = name
        if credited is not None:
            rows[credited].append((int(count), name, email))
    for credited, these in rows.items():
        canonical = max(these)[2]
        for _, name, email in these:
            if (name, email) != (credited, canonical):
                alias = f" <{email}>" if email != canonical else ""
                # every line is checked on its own, so the marker is needed even
                # when another line already exempts the name
                marker = "" if _good_name(credited) else NAME_OK_MARKER
                entries.append(f"{credited} <{canonical}>{alias} {marker}".rstrip())
    if entries:
        _append_mailmap_entries(entries)
        sphinx_logger.info(f"Added {len(entries)} commit .mailmap entries")
    return entries


def _append_mailmap_entries(entries):
    """Insert entries into .mailmap, sorted the way our pre-commit hook sorts."""
    path = repo_root / ".mailmap"
    lines = path.read_text("utf-8").splitlines() + list(entries)
    lines.sort(key=_fold)
    path.write_text("\n".join(lines) + "\n", "utf-8")


def _report_problems(mailmap, unresolved):
    """Turn all collected problems into a single actionable error message."""
    parts = []
    if mailmap.problems:
        parts.append("Problems in .mailmap:\n" + "\n".join(mailmap.problems))
    no_email = [un for un in unresolved.values() if un.email is None]
    if no_email:
        parts.append(
            "Authors with no usable name and no email; fix the JSON by hand or "
            "remove it:\n"
            + "\n".join(f"{un.name!r} in prs/{un.pr}.json" for un in no_email)
        )
    fixable = [un for un in unresolved.values() if un.email is not None]
    if fixable:
        parts.append(
            "Unresolved contributor names. Add the entries below to .mailmap\n"
            "(fixing the names if you can figure them out from the PRs), or run\n"
            "`python doc/sphinxext/credit_tools.py --fix-mailmap` to do it for "
            "you:\n\n" + "\n".join(un.mailmap_entry for un in fixable)
        )
    return "\n\n".join(parts)


def generate_credit_rst(
    app=None, *, fix_mailmap=False, report_file=None, verbose=False
):
    """Get the credit RST."""
    from mne.utils import use_log_level

    with use_log_level(verbose):
        _generate_credit_rst(fix_mailmap=fix_mailmap, report_file=report_file)


def _generate_credit_rst(*, fix_mailmap, report_file):
    from mne.utils import logger

    sphinx_logger.info("Creating code credit RST inclusion file")
    mailmap = _load_mailmap()
    stats, commits, ignores, unresolved, logins, emails = _load_pr_stats(mailmap)
    added = [un for un in unresolved.values() if un.email is not None]
    if fix_mailmap and added and not mailmap.problems:
        _apply_newcontrib_names(added)
        _append_mailmap_entries(un.mailmap_entry for un in added)
        sphinx_logger.info(f"Added {len(added)} entries to .mailmap")
        mailmap = _load_mailmap()  # second pass with the appended entries
        stats, commits, ignores, unresolved, logins, emails = _load_pr_stats(mailmap)
    else:
        added = []
    stubs = _write_newcontrib_stubs(commits) if fix_mailmap else []
    errors = []
    problems = _report_problems(mailmap, unresolved)
    if problems:
        errors.append(problems)

    all_names = {name for these in stats.values() for name in these}
    duplicates = _similar_names(all_names)
    duplicates += [
        f"doc/changes/names.inc links github.com/{login} as "
        + " and ".join(map(repr, sorted(names)))
        + "; keep only the name changelogs should use"
        for login, names in sorted(_names_inc_logins().items())
        if len({_fold(name) for name in names}) > 1  # accent variants are fine
    ]
    if duplicates:
        errors.append(
            f"{len(duplicates)} possible duplicate contributor(s):\n"
            + "\n".join(duplicates)
        )

    # Every credited name is shown as a link on the credit page, so it needs an
    # entry in names.inc. In --fix-mailmap mode add the ones we can derive from
    # the contributor's GitHub login, so the monthly update stays green.
    urls = _load_names_inc()
    missing_anchors = _check_names_inc(all_names, urls)
    anchors_added = []
    if fix_mailmap and missing_anchors:
        anchors_added = [
            f".. _{name}: https://github.com/{logins[name]}"
            for name in missing_anchors
            if logins.get(name)
        ]
        if anchors_added:
            _append_names_inc_anchors(anchors_added)
            sphinx_logger.info(f"Added {len(anchors_added)} entries to names.inc")
            urls = _load_names_inc()
            missing_anchors = _check_names_inc(all_names, urls)
    if fix_mailmap:
        _append_commit_mailmap_entries(emails, logins, urls)
    if missing_anchors:
        suggestions = []
        for name in missing_anchors:
            suggestions.append(f".. _{name}: https://...")
            suggestions += [
                f"    ...or in .mailmap: Their Name <{email}>"
                for email in sorted(emails[name])
            ]
        errors.append(
            f"{len(missing_anchors)} credited name(s) have no link in "
            "doc/changes/names.inc, which the code credit page needs to link "
            "their badge. Add a line for each of them (the file is sorted "
            "alphabetically, ignoring case), or run\n"
            "`python doc/sphinxext/credit_tools.py --fix-mailmap` to fill in "
            "the ones whose GitHub profile we know. A name that is really an "
            "existing contributor spelled differently should instead get a "
            ".mailmap entry pointing their address at the name we already "
            "credit:\n" + "\n".join(suggestions)
        )
    if report_file is not None:
        _write_report(report_file, added, anchors_added, stubs, errors)
    if errors:
        # --report means the credit action is running: let it open its PR with
        # the problems in the body and leave the failure to the doc build
        for error in errors:
            sphinx_logger.warning(error)
        if report_file is None:
            raise RuntimeError("\n\n".join(errors))
        return

    logger.info("Biggest included commits/PRs:")
    biggest = sorted(commits, key=lambda key: commits[key], reverse=True)
    for name, pr in biggest[:10]:
        logger.info(f"{pr.ljust(5)} @ {commits[(name, pr)]:5d} by {name}")

    logger.info("\nIgnored commits:")
    # should have found one of each, except PRs whose JSON isn't fetched yet
    last_pr = max(int(pr) for _, pr in commits)
    for pr, files in ignores.items():
        logger.info(f"ignored {len(files):3d} files for {pr}")
        assert len(files) >= 1 or int(pr) > last_pr, (pr, files)

    mod_stats, link_overrides, mod_file_map = _aggregate_module_stats(stats)
    _write_credit_rst(mod_stats, link_overrides, mod_file_map, urls)


@contextlib.contextmanager
def _github_client():
    """Open a GitHub client, authenticated when we have a token."""
    import github  # not a doc dependency, only needed in the modes below

    token = os.environ.get("GITHUB_TOKEN")
    auth = github.Auth.Token(token) if token else None
    with github.Github(auth=auth) as gh:
        yield gh


def _write_newcontrib_stubs(commits):
    """Leave a changelog stub for new contributors whose PR added none.

    New contributors credit themselves with a ``:newcontrib:`` fragment, so
    when a PR merges without one they end up on the credit page but never in
    the changelog. Write a stub naming them (the credit PR is where a
    maintainer rewords it, picks a better type, or deletes it).
    """
    changes = doc_root / "changes"
    released = sorted(
        changes.glob("v*.rst"), key=lambda p: [int(v) for v in p.stem[1:].split(".")]
    )
    # anyone older than this belongs to a changelog that already shipped
    cutoff = max(
        int(pr) for pr in re.findall(r"/pull/(\d+)", released[-1].read_text("utf-8"))
    )
    first_pr = dict()  # credited name -> the number of their first PR
    for name, pr in commits:
        first_pr[name] = min(int(pr), first_pr.get(name, int(pr)))
    # one entry per contributor per release is enough, so skip anyone a
    # fragment already credits, and any PR that already has a fragment (which
    # may spell their name differently), including a stub an earlier run left
    credited, with_fragment = set(), set()
    for path in (changes / "dev").glob("*.rst"):
        with_fragment.add(int(path.name.split(".")[0]))
        text = path.read_text("utf-8")
        credited |= {
            _fold(name)  # accents are spelled inconsistently across changelogs
            for name in re.findall(r":newcontrib:`([^`]+)`", text)
            + re.findall(r"`([^`<>]+?)`_", text)
        }
    todo = defaultdict(list)  # PR number -> new contributors it never credited
    for name, pr in first_pr.items():
        if pr > cutoff and pr not in with_fragment and _fold(name) not in credited:
            todo[pr].append(name)
    stubs = []
    try:
        with _github_client() as gh:
            repo = gh.get_repo("mne-tools/mne-python")
            for pr, names in sorted(todo.items()):
                credit = " and ".join(f":newcontrib:`{name}`" for name in sorted(names))
                stub = changes / "dev" / f"{pr}.other.rst"
                stub.write_text(f"{repo.get_pull(pr).title} by {credit}.\n", "utf-8")
                stubs.append(stub.name)
    except Exception:
        pass  # best-effort only, the credit page is still correct without it
    if stubs:
        sphinx_logger.info(f"Added {len(stubs)} changelog stub(s)")
    return stubs


def _apply_newcontrib_names(unresolved):
    """Take unresolved contributors' names from their changelog fragments.

    New contributors typically add a towncrier fragment crediting themselves
    with a ``:newcontrib:`` role (see the contributing guide); that name is
    deliberately chosen, so prefer it over the GitHub profile name. Only
    applied when the PR has exactly one unresolved author and its fragment
    names exactly one new contributor, to avoid misattribution.
    """
    by_pr = defaultdict(list)
    for un in unresolved:
        by_pr[un.pr].append(un)
    todo = [
        uns[0]
        for uns in by_pr.values()
        if len(uns) == 1 and uns[0].sha and uns[0].changelog_files
    ]
    if not todo:
        return
    try:
        with _github_client() as gh:
            repo = gh.get_repo("mne-tools/mne-python")
            for un in todo:
                for path in un.changelog_files:
                    try:
                        text = repo.get_contents(path, ref=un.sha).decoded_content
                    except Exception:
                        continue
                    names = re.findall(r":newcontrib:`([^`]+)`", text.decode())
                    if len(set(names)) == 1:
                        un.name = names[0]
                        break
    except Exception:
        pass  # best-effort only; the GitHub profile name is still used


def _github_website(login):
    """Best-effort fetch of a GitHub profile's website URL (for the PR body)."""
    if login is None:
        return None
    try:
        with _github_client() as gh:
            website = (gh.get_user(login).blog or "").strip()
    except Exception:
        return None
    if website and not website.startswith("http"):
        website = f"https://{website}"
    return website or None


def _write_report(report_file, added, anchors_added, stubs, errors):
    """Write a Markdown summary for the credit GitHub Action's PR body."""
    lines = ["## Contributor name resolution", ""]
    if errors:
        # every line needs the "> " prefix or it falls out of the alert
        alert = [
            "[!IMPORTANT]",
            "The doc build will fail until these are fixed in this PR:",
            "",
            "```",
            *"\n\n".join(errors).splitlines(),
            "```",
        ]
        lines += [f"> {line}".rstrip() for line in alert] + [""]
    if added:
        lines += [
            f"{len(added)} new contributor(s) were added to `.mailmap`, named "
            "from their changelog `:newcontrib:` entry where available and "
            "otherwise from their GitHub profile as-is. To improve a name, "
            "check the links below and edit `.mailmap`:",
            "",
        ]
        for un in added:
            links = [f"[#{un.pr}]({PR_URL.format(pr=un.pr)})"]
            if un.login is not None:
                links.append(f"[profile](https://github.com/{un.login})")
            website = _github_website(un.login)
            if website is not None:
                links.append(f"[website]({website})")
            lines.append(f"- `{un.mailmap_entry}` — {', '.join(links)}")
    elif not errors:
        lines += ["All contributor names resolved cleanly."]
    if stubs:
        lines += [
            "",
            f"{len(stubs)} changelog stub(s) were added for new contributors "
            "whose PR merged without one. The text is just the PR title, so "
            "reword it, give it a better type than `other`, or delete it:",
            "",
        ]
        for stub in stubs:
            pr = stub.split(".")[0]
            lines.append(
                f"- `doc/changes/dev/{stub}` — [#{pr}]({PR_URL.format(pr=pr)})"
            )
    if anchors_added:
        lines += [
            "",
            f"{len(anchors_added)} link(s) were added to `doc/changes/names.inc` "
            "from the contributor's GitHub profile. Changelogs link to these, "
            "as do the badges on the code credit page, so adjust any that "
            "should point somewhere else:",
            "",
            "```",
            *anchors_added,
            "```",
        ]
    Path(report_file).write_text("\n".join(lines) + "\n", "utf-8")


# Changed files matching these globs get no credit (moves, autogenerated, etc.)
_NULL_GLOBS = """
    *.qrc *.png *.svg *.ico *.elc *.sfp *.lout *.lay *.csd *.txt
    mne/_version.py mne/externals/* */__init__.py* */resources.py paper.bib
    mne/html/*.css mne/html/*.js mne/io/bti/tests/data/* */SHA1SUMS *__init__py
    AUTHORS.rst CITATION.cff CONTRIBUTING.rst codemeta.json mne/tests/*.* jr-tools
    */whats_new.rst */latest.inc */dev.rst */changelog.rst */manual/* doc/*.json
    logo/LICENSE doc/credit.rst
"""
# Aliases for old/moved file locations and misc remaps, applied after the scan
# of the current mne/ layout (assigning to the same glob overrides the scan).
# The "doc" entry must precede "maintenance" so doc/*.yml etc. count as doc.
_ALIAS_GLOBS = {
    "mne.preprocessing": "mne/artifacts/*.py mne/csp.py",
    "mne.io": "mne/pick.py mne/constants.py mne/info.py mne/fiff/*.* mne/_fiff/*.* mne/raw.py mne/testing.py mne/_hdf5.py mne/compensator.py",  # noqa: E501
    "mne.transforms": "mne/transforms/*.py mne/_freesurfer.py",
    "mne.inverse_sparse": "mne/mixed_norm/*.py mne/sparse_learning/*.py",
    "mne.commands": "mne/__main__.py bin/*",
    "mne.surface": "mne/morph_map.py",
    "mne.epochs": "mne/baseline.py",
    "mne.utils": "mne/parallel.py mne/rank.py mne/misc.py mne/data/*.* mne/defaults.py mne/fixes.py mne/icons/*.* mne/icons.* mne/**_numba.py",  # noqa: E501
    "mne.filter": "mne/_ola.py mne/cuda.py",
    "mne.channels": "mne/*digitization/*.py mne/layouts/*.py mne/montages/*.py mne/selection.py",  # noqa: E501
    "mne.bem": "mne/bem_surfaces.py",
    "mne.coreg": "mne/coreg/*.py",
    "mne.minimum_norm": "mne/inverse.py",
    "mne.source_estimate": "mne/stc.py",
    "mne.viz": "mne/surfer.py",
    "mne.time_frequency": "mne/tfr.py",
    "mne.report": "mne/html_templates/*.*",
    "mne-connectivity (moved)": "mne/connectivity/*.py",
    "mne-realtime (moved)": "mne/realtime/*.py",
    "doc": "doc/* doc/*.py doc/*.rst",
    "examples": "examples/*.py examples/*.rst",
    "tutorials": "tutorials/*.py tutorials/*.rst",
    "maintenance": ".circleci/* tools/* *.yml *.md setup.* MANIFEST.in Makefile README.rst flow_diagram.py *.toml debian/* logo/*.py *.git* .pre-commit-config.yaml .mailmap .coveragerc make/* .extended_metadata.yaml",  # noqa: E501
}
_LINK_OVERRIDES = {  # website links that aren't just module paths in this repo
    "mne-connectivity (moved)": "mne-tools/mne-connectivity",
    "mne-realtime (moved)": "mne-tools/mne-realtime",
    "maintenance": "mne-tools/mne-python",
}


def _build_globs():
    """Map changed-filename globs to module names shown on the website.

    The first fnmatch wins, so order is: uncredited ("null") patterns, then the
    scan of the current mne/ layout, then _ALIAS_GLOBS.
    """
    globs = {key: "null" for key in _NULL_GLOBS.split()}
    # These must beat the mne/ scan patterns below
    globs["mne/io/edf/_open.py"] = globs["mne/_edf/open.py"] = "mne.io"
    root_path = repo_root / "mne"
    mod_file_map = dict()
    for file in root_path.iterdir():
        rel = file.relative_to(root_path).with_suffix("")
        mod = f"mne.{rel}"
        if file.is_dir():
            globs[f"mne/{rel}/*.*"] = mod
            globs[f"mne/{rel}.*"] = mod
        elif file.is_file() and file.suffix == ".py" and not file.stem.startswith("_"):
            key = f"mne/{rel}.py"
            if file.stem == "conftest":
                globs[key] = "maintenance"
                globs["conftest.py"] = "maintenance"
            else:
                globs[key] = mod
                mod_file_map[mod] = key
    for mod, patterns in _ALIAS_GLOBS.items():
        for pattern in patterns.split():
            globs[pattern] = mod
    return globs, _LINK_OVERRIDES, mod_file_map


def _aggregate_module_stats(stats):
    """Roll per-file stats up to per-module stats using the glob mapping."""
    import numpy as np

    from mne.utils import logger

    globs, link_overrides, mod_file_map = _build_globs()
    mod_stats = defaultdict(lambda: defaultdict(lambda: np.zeros(2, int)))
    other_files = set()
    private_mods = set()
    total_lines = np.zeros(2, int)
    for fname, counts in stats.items():
        for pattern, mod in globs.items():
            if fnmatch.fnmatch(fname, pattern):
                break
        else:
            other_files.add(fname)
            mod = "other"
        # A private (_-prefixed) submodule needs a remap to a public module
        if mod.startswith("mne.") and mod.split(".")[-1].startswith("_"):
            private_mods.add(f"{mod} (from {fname})")
            continue
        # sanity check a bit
        if mod != "null" and (".png" in fname or "/manual/" in fname):
            raise RuntimeError(f"Unexpected {mod} {fname}")
        for name, pm in counts.items():
            mod_stats[mod][name] += pm
            mod_stats["mne"][name] += pm
            total_lines += pm
    mod_stats.pop("null")  # stuff we shouldn't give credit for
    problems = []
    if private_mods:
        problems.append(
            "Private submodule(s) found in credit page; update _build_globs() in "
            "credit_tools.py to remap them to a public module:\n"
            + "\n".join(sorted(private_mods))
        )
    if other_files:
        problems.append(
            f"{len(other_files)} file(s) not matched by any glob; update "
            "_build_globs() in credit_tools.py:\n" + "\n".join(sorted(other_files))
        )
    if problems:
        raise RuntimeError("\n\n".join(problems))
    mod_stats = {
        mod: mod_stats[mod]
        for mod in sorted(
            mod_stats,
            key=lambda x: (
                not x.startswith("mne"),
                x == "maintenance",
                x.replace("-", "."),
            ),
        )
    }  # sort modules alphabetically
    logger.info(f"\nTotal line change count: {list(map(int, total_lines))}")
    return mod_stats, link_overrides, mod_file_map


def _abbreviate_count(count):
    """Format a count as a max-3-char abbreviation like 123, 1.2k, 123k, 12m."""
    # Round to two digits, e.g. 12340 -> 12000, 12560 -> 13000
    rounded = int(float(f"{count:.2g}"))
    assert rounded > 0, f"Got zero lines changed ({count})"
    for prefix in ("", "k", "m", "g"):
        if rounded >= 1000:
            rounded = rounded / 1000
        else:
            if rounded >= 10 or prefix == "":  # keep single digit as 1 not 1.0
                out = f"{int(round(rounded))}"
            else:
                out = f"{rounded:.1f}"
            return out + prefix
    raise RuntimeError(f"Too many digits in {count}")


def _write_credit_rst(mod_stats, link_overrides, mod_file_map, urls):
    # sphinx-design badges that we use for contributors; the linked variants
    # point at each contributor's doc/changes/names.inc link
    BADGE_KINDS = ["bdg-info-line", "bdg"]
    LINK_BADGE_KINDS = ["bdg-link-info-line", "bdg-link"]
    content = f"""\
.. THIS FILE IS AUTO-GENERATED BY {Path(__file__).stem} AND WILL BE OVERWRITTEN

.. raw:: html

   <style>
   /* Make it occupy more page width */
   .bd-main .bd-content .bd-article-container {{
       max-width: 90vw;
   }}
   /* Limit max card height */
   div.sd-card-body {{
     max-height: 15em;
   }}
   /* Each card is itself a link, laid over its body by an absolutely
      positioned ::after; lift the contributor badges above it so they keep
      linking to the contributor rather than to the card target */
   div.sd-card-body a.sd-badge {{
     position: relative;
     z-index: 2;
   }}
   </style>

.. _code_credit:

Code credit
===========

Below are lists of code contributors to MNE-Python. The numbers in parentheses are the
number of lines changed in our code history.

- :{BADGE_KINDS[0]}:`This badge` is used for the top 10% of contributors.
- :{BADGE_KINDS[1]}:`This badge` is used for the remaining 90% of contributors.

Entire codebase
---------------

"""
    for mi, (mod, counts) in enumerate(mod_stats.items()):
        if mi == 0:
            assert mod == "mne", mod
            indent = " " * 3
        elif mi == 1:
            indent = " " * 6
            content += """

By submodule
------------

Contributors often have domain-specific expertise, so we've broken down the
contributions by submodule as well below.

.. grid:: 1 2 3 3
   :gutter: 1

"""
        these_stats = {name: pm.sum() for name, pm in counts.items()}
        these_stats = dict(
            sorted(these_stats.items(), key=lambda kv: kv[1], reverse=True)
        )
        if mi == 0:
            link = "https://github.com/mne-tools/mne-python/graphs/contributors"
        elif mod in link_overrides:
            link = f"https://github.com/{link_overrides[mod]}"
        else:
            kind = "blame" if mod in mod_file_map else "tree"
            link_mod = mod_file_map.get(mod, mod.replace(".", "/"))
            link = f"https://github.com/mne-tools/mne-python/{kind}/main/{link_mod}"
        assert "moved" not in link, (mod, link)
        # Use badges because they flow nicely, inside a grid to make it more compact
        stat_lines = []
        for ki, (name, count) in enumerate(these_stats.items()):
            # if there are 10 this is 100, if there are 100 this is 100
            idx = 0 if ki < (len(these_stats) - 1) // 10 + 1 else 1
            url = urls[_reference_key(name)]
            stat_lines.append(
                f":{LINK_BADGE_KINDS[idx]}:"
                f"`{name} ({_abbreviate_count(count)}) <{url}>`"
            )
        stat_lines = f"\n{indent}".join(stat_lines)
        directive = ".. card::" if mi == 0 else "   .. grid-item-card::"
        content += f"""

{directive} {mod}
{indent}:class-card: overflow-auto
{indent}:link: {link}

{indent}{stat_lines}

"""
    out_fname = doc_root / "credits" / "code_credit.inc.new"
    out_fname.write_text(content, encoding="utf-8")
    from mne.utils import _replace_md5

    _replace_md5(str(out_fname))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fix-mailmap",
        action="store_true",
        help="append .mailmap entries for unresolved contributors instead of failing",
    )
    parser.add_argument(
        "--report",
        type=Path,
        metavar="FILE",
        help="write a Markdown summary suitable for a PR body",
    )
    args = parser.parse_args()
    generate_credit_rst(
        fix_mailmap=args.fix_mailmap, report_file=args.report, verbose=True
    )
