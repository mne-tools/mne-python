"""
.. _ex-subcortical-source-space-inverse:

==========================================================
Source estimation with subcortical surface source spaces
==========================================================

Model deep structures (here the hippocampus, amygdala and thalamus) as closed
surfaces next to the cortex, estimate their activity with an MNE inverse, and
morph the result to ``fsaverage``. Unlike the voxel grids of
:ref:`ex-mixed-source-space-inverse`, each structure is a mesh whose vertices
are the sources, with orientations normal to its surface.
"""
# Author: Payam Sadeghi-Shabestari
#
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

# %%

import matplotlib.pyplot as plt

import mne
from mne.minimum_norm import apply_inverse, make_inverse_operator

data_path = mne.datasets.sample.data_path()
subjects_dir = data_path / "subjects"
meg_dir = data_path / "MEG" / "sample"
fname_evoked = meg_dir / "sample_audvis-ave.fif"
fname_cov = meg_dir / "sample_audvis-shrunk-cov.fif"
fname_bem = subjects_dir / "sample" / "bem" / "sample-5120-bem-sol.fif"
trans = mne.read_trans(meg_dir / "sample_audvis_raw-trans.fif")

# %%
# Set up the source space
# -----------------------
# Each structure is extracted from the FreeSurfer segmentation (``aseg``) and
# turned into a surface. ``spacing=5`` keeps a source about every 5 mm, which
# is enough here and keeps the forward computation fast. The cortical source
# spaces must come first, so the subcortical ones are added after them.

structures = [
    "Left-Hippocampus",
    "Right-Hippocampus",
    "Left-Amygdala",
    "Right-Amygdala",
    "Left-Thalamus-Proper",
    "Right-Thalamus-Proper",
]
src = mne.read_source_spaces(subjects_dir / "sample" / "bem" / "sample-oct-6-src.fif")
src += mne.setup_subcortical_source_space(
    "sample", label=structures, spacing=5, subjects_dir=subjects_dir
)
print(src)

# %%
# Check the source orientations
# -----------------------------
# Each source points along the outward normal of its structure's surface, here
# shown as arrows for the left hippocampus. Checking these is worthwhile, e.g.,
# before using ``mode="mean_flip"`` below on long, narrow structures.

hippocampus = src[2]
pos = hippocampus["rr"][hippocampus["vertno"]] * 1000  # mm
ori = hippocampus["nn"][hippocampus["vertno"]]
renderer = mne.viz.backends.renderer.create_3d_figure(
    size=(600, 400), bgcolor="k", scene=False
)
renderer.mesh(
    *(hippocampus["rr"] * 1000).T,
    triangles=hippocampus["tris"],
    color=(0.85, 0.85, 0.85),
    opacity=0.35,
)
renderer.quiver3d(*pos.T, *ori.T, color="#ffd23f", scale=3.5, mode="arrow")
mne.viz.set_3d_view(
    renderer.figure, azimuth=180, elevation=90, distance=90, focalpoint=pos.mean(0)
)
renderer.show()

# %%
# Forward and inverse
# -------------------
# Subcortical surface sources are treated like cortical ones. Their orientations
# follow the surface normals, and ``loose`` applies to them too.

evoked = mne.read_evokeds(fname_evoked, condition="Left Auditory", baseline=(None, 0))
evoked.pick("meg")
fwd = mne.make_forward_solution(evoked.info, trans, src, fname_bem, mindist=5.0)
noise_cov = mne.read_cov(fname_cov)
inverse_operator = make_inverse_operator(evoked.info, fwd, noise_cov)
stc = apply_inverse(evoked, inverse_operator, lambda2=1.0 / 9.0, method="dSPM")
print(stc)

# %%
# Plot the estimate
# -----------------
# The source space of the inverse is in head coordinates, so ``trans`` is
# needed to place the structures in the MRI. Making the cortex transparent
# shows the deep structures. In an interactive window, clicking a structure
# shows the time course of the clicked vertex.

brain = stc.plot(
    src=inverse_operator["src"],
    trans=trans,
    subjects_dir=subjects_dir,
    hemi="lh",
    surface="white",
    views="medial",
    initial_time=0.09,
    clim=dict(kind="value", lims=[3, 5, 8]),
    brain_kwargs=dict(alpha=0.2),
)

# %%
# Time courses per structure
# --------------------------
# For the cortex we pass labels from a parcellation. After applying
# :func:`mne.extract_label_time_course`, each subcortical structure gives one
# time course, after the cortical label time courses. With
# ``mode="mean_flip"``, a dominant orientation is determined for each
# structure, and the signs of sources whose orientation differs from it by more
# than 90 degrees are flipped, to prevent signal cancellation between vertices
# on opposite sides of the structure. The peak in the right hippocampus
# coincides with the auditory response. Deep structures lie close to the
# temporal cortex and pick up some of its activity, so such time courses need
# careful interpretation.

labels = mne.read_labels_from_annot("sample", parc="aparc", subjects_dir=subjects_dir)
label_tc = mne.extract_label_time_course(
    stc, labels, inverse_operator["src"], mode="mean_flip"
)
fig, ax = plt.subplots(layout="constrained")
for s, tc in zip(inverse_operator["src"][2:], label_tc[len(labels) :]):
    ax.plot(1e3 * stc.times, tc, label=s["seg_name"])
ax.set(xlabel="Time (ms)", ylabel="dSPM value")
ax.legend()

# %%
# Morph to fsaverage
# ------------------
# To morph, build the same structures on ``fsaverage`` and pass them to
# :func:`mne.compute_source_morph` with ``src_to``. The cortex is morphed on
# the sphere as usual. Each subcortical structure is warped with a volume
# registration of the two MRIs and matched to the nearest ``fsaverage``
# vertex. This uses the positions of the sources, so the source space of the
# inverse is first brought back from head to MRI coordinates.

src_from = inverse_operator["src"].copy()
for s in src_from:
    mne.transform_surface_to(s, "mri", trans)
src_to = mne.read_source_spaces(
    subjects_dir / "fsaverage" / "bem" / "fsaverage-ico-5-src.fif"
)
src_to += mne.setup_subcortical_source_space(
    "fsaverage",
    label=structures,
    spacing=5,
    subjects_dir=subjects_dir,
)
morph = mne.compute_source_morph(
    src_from,
    subject_from="sample",
    subject_to="fsaverage",
    src_to=src_to,
    subjects_dir=subjects_dir,
)
stc_fsaverage = morph.apply(stc)
brain = stc_fsaverage.plot(
    src=src_to,
    subjects_dir=subjects_dir,
    hemi="lh",
    surface="white",
    views="medial",
    initial_time=0.09,
    clim=dict(kind="value", lims=[3, 5, 8]),
    brain_kwargs=dict(alpha=0.2),
)
