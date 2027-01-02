:html_theme.sidebar_primary.remove:
:html_theme.sidebar_secondary.remove:

.. title:: MNE

.. The page title must be in rST for it to show in next/prev page buttons.
   Therefore we add a special style rule to only this page that hides h1 tags

.. raw:: html

    <style type="text/css">h1 {display:none;}</style>

MNE-Python Homepage
===================

.. rst-class:: h4 text-center font-weight-light my-4

   Open-source Python package for exploring, visualizing, and analyzing
   human neurophysiological data: MEG, EEG, sEEG, ECoG, NIRS, and more.

.. frontpage gallery is added by a conditional in _templates/layout.html

.. Entries after the first 4 go into the navbar's "More" dropdown
   (see header_links_before_dropdown in conf.py).

.. toctree::
   :hidden:

   Install <install/index>
   User Guide <documentation/index>
   API Reference <api/python_reference>
   Get Help <help/index>
   Contribute <development/index>
   Changelog <development/whats_new>
   How to Cite <documentation/cite>
   Credits <credits/index>
