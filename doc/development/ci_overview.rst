.. _ci-overview:

Continuous Integration (CI) services
====================================

Overview of CI jobs
-------------------

Any jobs which run on pushes to pull requests are required to pass for the pull request
to be merged.

For developers, the information in this table is pulled from information in the workflow
files. That information should be kept up to date with the behaviour of the workflows,
and new workflows must have this information added if they should be included in this
table.

.. ci-overview::

.. _ci-overrides:

Overriding CI behaviour
-----------------------

CI behaviour for commits can be modified through tags in commit messages and pull
request labels.

Commit message tags
~~~~~~~~~~~~~~~~~~~

The following tags can be included in commit messages to override the default CI
behaviour. The tags only modify the behaviour for the commit whose message they are
included in.

**Skipping jobs**

Many CI jobs can be skipped for a commit. The main purpose of skipping jobs is to limit
the number of unnecessary jobs that run, reducing the resource demand of our CI
pipeline. *Jobs should not be skipped simply because they are failing*.

- ``[skip actions]``, ``[actions skip]``: Skip GitHub Actions jobs.
- ``[skip circle]``, ``[circle skip]``: Skip CircleCI jobs.
- ``[skip azp]``, ``[azp skip]``: Skip Azure Pipelines jobs.
- ``[skip ci]``, ``[ci skip]``: Skip GitHub Actions, CircleCI, and Azure Pipelines jobs.

For instance, a small change that modifies a website page may only need to run the
CircleCI documentation build, so a commit message including ``[skip actions][skip azp]``
could be used to skip the unnecessary GitHub Actions and Azure Pipelines jobs.

Note that skipping jobs does not remove them as requirements for merging a pull request.
Pull requests without all jobs passing can only be merged at the discretion of project
admins.

**Altering jobs**

The CircleCI jobs can be altered for a commit.

- ``[circle full]``: Build the documentation, running all examples and tutorials in the
  documentation, testing code snippets in the documentation, and building the
  JupyterLite site.
- ``[circle front]``: Build the documentation, running the examples and tutorials
  referenced on the front page, testing code snippets in the documentation, and building
  the JupyterLite site.
- ``[circle lite]``: Build the documentation, building also the JupyterLite site.
- ``[circle linkcheck]``: Run the linkcheck job without skipping it.
- ``[circle deploy]``: On a commit to ``main`` or ``maint/*`` branches, immediately
  build and deploy the documentation rather than waiting for the daily build.

Pull request labels
~~~~~~~~~~~~~~~~~~~

Maintainers can apply labels to pull requests to modify CI behaviour for all commits.

- ``skip-changelog-checks``: Skip all checks for the towncrier changelog, including that
  a changelog fragment is present for the pull request, and that the changelog fragments
  of other pull requests have not been modified.
- ``no-changelog-entry-needed``: Skip the check that a changelog fragment is present for
  the pull request.
