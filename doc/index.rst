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

.. Entries after the first 5 go into the navbar's "More" dropdown.

.. toctree::
   :hidden:

   Install <install/index>
   Documentation <documentation/index>
   Tutorials <auto_tutorials/index>
   API Reference <api/python_reference>
   What's new <development/whats_new>
   Get Help <help/index>
   Cite <documentation/cite>
   Development <development/index>
   Credits <credits/index>
