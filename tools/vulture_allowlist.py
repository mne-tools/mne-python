"""Vulture allowlist.

Python names that we want Vulture to ignore need to be added to this file, see:

https://github.com/jendrikseipp/vulture/blob/main/README.md#whitelists
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

fail_if_times_materialized
numba_conditional
options_3d
invisible_fig
brain_gc
windows_like_datetime
garbage_collect
renderer_notebook
renderer_lite
renderer_offscreen
qt_windows_closed
download_is_error
exitstatus
startdir
pg_backend
mpl_backend
recwarn
pytestmark
_is_vtk
nbexec
disabled_event_channels
ch_subset_adjacency
few_surfaces
want_orig_dist
eeglab_montage
invisible_fig
captions_new
comments_new
items_new
f4
set_channel_types_eyetrack
_use_test_3d_backend
verbose_debug
metadata_routing
Plotter
customEvent

# Decoding
_.multi_class
_.preserves_dtype
_.one_d_labels
_.two_d_labels
_.two_d_array
_.three_d_array
_.requires_fit
_.regressor_tags
_.__signature__

# report
_.grab_frame
_.finish
_.setup

deep

# not yet referenced elsewhere in the package
setup_subcortical_source_space

# Module-level __getattr__ (PEP 562), used by mne/surface.py and
# mne/transforms.py to re-export their numba helpers lazily
__getattr__

# Backward compat or rarely used
RawFIF
select_source_in_label
estimate_head_mri_t
plot_epochs_psd_topomap
plot_epochs_psd
plot_psd_topomap
plot_raw_psd_topo
plot_psd_topo
read_ctf_comp
read_bad_channels
set_cache_dir
spatial_dist_adjacency
set_cuda_device
eegbci.standardize
_.plot_topo_image
_._get_tags
_.mahalanobis
exc_type
exc_value
_.name_html

# Unused but for compat or CIs
fit_params_  # search_light
format_epilog  # false alarm for opt parser
_._fit_transform  # in getattr
_.plot_3d  # not tested for all classes
_.error_norm  # cov
_download_all_example_data  # CIs
_cleanup_agg
_notebook_vtk_works
_.drop_inds_
_.required

# mne/io/ant/tests/test_ant.py
andy_101
na_271

# mne/io/snirf/tests/test_snirf.py
_.dataTimeSeries
_.sourceIndex
_.detectorIndex
_.wavelengthIndex
_.dataType
_.dataTypeIndex
_.dataTypeLabel
_.dataTypeLabel
_.SubjectID
_.MeasurementDate
_.MeasurementTime
_.LengthUnit
_.TimeUnit
_.FrequencyUnit
_.wavelengths
_.sourcePos3D
_.detectorPos3D

# numerics.py
_.noise_variance_
_.n_features_

# Brain, Coreg, PyVista
_._Iren
_.active_scalars_name
_.active_vectors_name
_._plotter
_.set_fmax
_.set_fmid
_.set_fmin
_._set_trace_visible
_._set_trace_highlight
_._trace_display_label
_.EnterEvent
_.MouseMoveEvent
_.LeaveEvent
_.SetEventInformation
_.CharEvent
_.KeyPressEvent
_.KeyReleaseEvent
_PyVistaRenderer
_TimeInteraction
set_3d_options
_._has_lpa_data
_._has_nasion_data
_._has_rpa_data
_._nearest_transformed_high_res_mri_idx_rpa
_._nearest_transformed_high_res_mri_idx_nasion
_._nearest_transformed_high_res_mri_idx_lpa
_.prop.culling
_.prop.lighting

# Figures (prevent GC for example)
_.decim_data
_.button_help
_.button_proj
_.mne_animation
_.RS
_.showNormal
_.showFullScreen
_.isFullScreen
_._span_selector
ypress
scroll
keypress
azim
_loc
eventson
_.argtypes
_.restype
_.labelpad
_.fake_keypress

# Called through the ipywidgets GUI mixin in the ignored _notebook.py
_._display_default_tool_bar
_._viewer_widget
_._window_get_size
_._ensure_minimum_sizes
_.iframe_style  # set on trame's layout

# Used in ignored files
_qt_raise_window
_qt_disable_paint
_qt_get_stylesheet
_show_help_fig

# Called by Qt, or only from a subprocess (mne/viz/backends/tests/test_utils.py)
eventFilter
_sigint_impl

# Read by numpydoc's ClassDoc (also set in doc/conf.py)
_.extra_public_methods

# Accessed through an attribute-path string by the _qt_safe_window decorator
_._init_renderer

# Called by Matplotlib on the _NoOpAxes a ContourSet attaches itself to
_.update_datalim

# Called by the setup cell the docs prepend to the JupyterLite notebooks; the
# attributes are read by the browser, requests and tqdm
setup_notebook
_.responseType
_.status_code
_.monitor_interval
