"""
Event API for inter-figure communication.

The event API allows figures to communicate with each other, such that a change
in one figure can trigger a change in another figure. For example, moving the
time cursor in one plot can update the current time in another plot. Another
scenario is two drawing routines drawing into the same window, using events to
stay in-sync.

Authors: Marijn van Vliet <w.m.vanvliet@gmail.com>
"""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import contextlib
import re
import weakref
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from ..utils import (
    _validate_type,
    fill_doc_static,
    logger,
    verbose_static,
    warn,
)

if TYPE_CHECKING:
    # matplotlib is ~40 ms to import and this module is on the import path of
    # mne.viz.utils (see mne/tests/test_import_nesting.py)
    from matplotlib.colors import Colormap

# Global dict {fig: channel} containing all currently active event channels.
_event_channels = weakref.WeakKeyDictionary()

# The event channels of figures can be linked together. This dict keeps track
# of these links. Links are bi-directional, so if {fig1: fig2} exists, then so
# must {fig2: fig1}.
_event_channel_links = weakref.WeakKeyDictionary()

# Event channels that are temporarily disabled by the disable_ui_events context
# manager.
_disabled_event_channels = weakref.WeakSet()

# Regex pattern used when converting CamelCase to snake_case.
# Detects all capital letters that are not at the beginning of a word.
_camel_to_snake = re.compile(r"(?<!^)(?=[A-Z])")


# List of events
@fill_doc_static("ui_event_name_source")
class UIEvent:
    """Abstract base class for all events.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    """

    source = None

    @property
    def name(self):
        """The name of the event, which is the class name in snake case."""
        return _camel_to_snake.sub("_", self.__class__.__name__).lower()


@fill_doc_static("ui_event_name_source")
class FigureClosing(UIEvent):
    """Indicates that the user has requested to close a figure.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    """

    pass


@dataclass
@fill_doc_static("ui_event_name_source")
class TimeChange(UIEvent):
    """Indicates that the user has selected a time.

    Parameters
    ----------
    time : float
        The new time in seconds.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    time : float
        The new time in seconds.

    Notes
    -----
    The time is relative to the ``.times`` of the plotted object. For the
    :meth:`~mne.io.Raw.plot` browser it is thus in seconds since the first sample
    (``first_samp`` is not included, regardless of ``show_first_samp``), and for the
    :meth:`~mne.Epochs.plot` browser it is the latency within each epoch.
    """

    time: float


@dataclass
@fill_doc_static("ui_event_name_source")
class TimeBrowse(UIEvent):
    """Indicates that the user has browsed to a new time range.

    Parameters
    ----------
    time_start : float
        The new start time in seconds.
    time_end : float
        The new end time in seconds.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    time_start : float
        The new start time in seconds.
    time_end : float
        The new end time in seconds.

    Notes
    -----
    Times are in seconds since the start of the acquisition, i.e., including
    ``first_samp`` (like event sample numbers divided by the sampling frequency).
    This lets the :meth:`~mne.io.Raw.plot` and :meth:`~mne.Epochs.plot` browsers of
    the same recording follow each other, the latter showing whole epochs only.

    .. versionadded:: 1.14
    """

    time_start: float
    time_end: float


@dataclass
@fill_doc_static("ui_event_name_source")
class PlaybackSpeed(UIEvent):
    """Indicates that the user has selected a different playback speed for videos.

    Parameters
    ----------
    speed : float
        The new speed in seconds per frame.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    speed : float
        The new speed in seconds per frame.
    """

    speed: float


@dataclass
@fill_doc_static("fmin_fmid_fmax", "alpha", "ui_event_name_source")
class ColormapRange(UIEvent):
    """Indicates that the user has updated the bounds of the colormap.

    Parameters
    ----------
    kind : str
        Kind of colormap being updated. The Notes section of the drawing
        routine publishing this event should mention the possible kinds.
    ch_type : str
       Type of sensor the data originates from.
    fmin : float
        Minimum value in colormap (uses real fmin if None).
    fmid : float
        Intermediate value in colormap (fmid between fmin and
        fmax if None).
    fmax : float
        Maximum value in colormap (uses real max if None).
    alpha : float in [0, 1]
        Alpha level to control opacity.
    cmap : str
        The colormap to use. Either string or matplotlib.colors.Colormap
        instance.

    Attributes
    ----------
    kind : str
        Kind of colormap being updated. The Notes section of the drawing
        routine publishing this event should mention the possible kinds.
    ch_type : str
        Type of sensor the data originates from.
    unit : str
        The unit of the values.
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    fmin : float
        Minimum value in colormap (uses real fmin if None).
    fmid : float
        Intermediate value in colormap (fmid between fmin and
        fmax if None).
    fmax : float
        Maximum value in colormap (uses real max if None).
    alpha : float in [0, 1]
        Alpha level to control opacity.
    cmap : str
        The colormap to use. Either string or matplotlib.colors.Colormap
        instance.
    """

    kind: str
    ch_type: str | None = None
    fmin: float | None = None
    fmid: float | None = None
    fmax: float | None = None
    alpha: bool | None = None
    cmap: "Colormap | str | None" = None


@dataclass
@fill_doc_static("ui_event_name_source")
class VertexSelect(UIEvent):
    """Indicates that the user has selected a vertex.

    Parameters
    ----------
    hemi : str
        The hemisphere the vertex was selected on.
        Can be ``"lh"``, ``"rh"``, or ``"vol"``.
    vertex_id : int
        The vertex number (in the high resolution mesh) that was selected.
    source_id : int | None
        The index number of the closest source point to the vertex.
        Only set if the publishing figure contains a source estimate.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    hemi : str
        The hemisphere the vertex was selected on.
        Can be ``"lh"``, ``"rh"``, or ``"vol"``.
    vertex_id : int
        The vertex number (in the high resolution mesh) that was selected.
    source_id : int | None
        The index number of the closest source point to the vertex.
        Only set if the publishing figure contains a source estimate.
    """

    hemi: str
    vertex_id: int
    source_id: int = None


@dataclass
@fill_doc_static("ui_event_name_source")
class Contours(UIEvent):
    """Indicates that the user has changed the contour lines.

    Parameters
    ----------
    kind : str
        The kind of contours lines being changed. The Notes section of the
        drawing routine publishing this event should mention the possible
        kinds.
    contours : list of float
        The new values at which contour lines need to be drawn.
    line_width : float | None
        The line_width with which to draw the contour lines. Can be ``None`` to
        indicate to keep using the current line_width.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    kind : str
        The kind of contours lines being changed. The Notes section of the
        drawing routine publishing this event should mention the possible
        kinds.
    contours : list of float
        The new values at which contour lines need to be drawn.
    line_width : float | None
        The line_width with which to draw the contour lines. Can be ``None`` to
        indicate to keep using the current line_width.
    """

    kind: str
    contours: list[str]
    line_width: float | None = None


@dataclass
@fill_doc_static("ui_event_name_source")
class ChannelsSelect(UIEvent):
    """Indicates that the user has selected one or more channels.

    Parameters
    ----------
    ch_names : list of str
        The names of the channels that were selected.

    Attributes
    ----------
    name : str
        The name of the event (same as its class name but in snake_case).
    source : matplotlib.figure.Figure | Figure3D
        The figure that published the event.
    ch_names : list of str
        The names of the channels that were selected.

    Notes
    -----
    The :meth:`~mne.io.Raw.plot` and :meth:`~mne.Epochs.plot` browsers publish the
    channels they show, and on receipt scroll to show the span of the given channels.
    They ignore the event if they do not show all of the given channels, or if in
    butterfly mode or grouping channels by selection or position.
    """

    ch_names: list[str]


class _TimeUpdated(UIEvent):
    """Brain has moved to a new time point (event name ``"__time_updated"``)."""


class _ColormapRangeUpdated(UIEvent):
    """Brain has applied new colormap limits (``"__colormap_range_updated"``)."""


@dataclass
class _SurfaceUpdated(UIEvent):
    """Brain has switched to another surface (``"__surface_updated"``)."""

    flat_change: bool  # whether it switched between a flat map and a 3D surface


class _OverlayAdded(UIEvent):
    """Brain has added an overlay and made it the active one (``"__overlay_added"``)."""


def _delete_event_channel(event=None, *, weakfig):
    """Delete the event channel (callback function)."""
    fig = weakfig()
    if fig is None or fig not in _event_channels:  # already deleted
        return
    publish(fig, event=FigureClosing())  # Notify subscribers of imminent close
    logger.debug(f"unlink(({fig})")
    unlink(fig)  # Remove channel from the _event_channel_links dict
    if fig in _event_channels:
        logger.debug(f"  del _event_channels[{fig}]")
        del _event_channels[fig]
    if fig in _disabled_event_channels:
        logger.debug(f"  _disabled_event_channels.remove({fig})")
        _disabled_event_channels.remove(fig)


def _get_event_channel(fig):
    """Get the event channel associated with a figure.

    If the event channel doesn't exist yet, it gets created and added to the
    global ``_event_channels`` dict.

    Parameters
    ----------
    fig : matplotlib.figure.Figure | Figure3D
        The figure to get the event channel for.

    Returns
    -------
    channel : dict[event -> dict]
        The event channel. An event channel is a dict mapping string event
        names to a dict of callbacks (used as an ordered set) representing all
        subscribers to the channel, in the order in which they subscribed.
    """
    import matplotlib.figure

    from ._brain import Brain
    from ._figure import BrowserBase
    from .evoked_field import EvokedField

    # Create the event channel if it doesn't exist yet
    if fig not in _event_channels:
        # The channel itself is a dict mapping string event names to a list of
        # subscribers. No subscribers yet for this new event channel.
        _event_channels[fig] = dict()

        weakfig = weakref.ref(fig)

        # When the figure is closed, its associated event channel should be
        # deleted. This is a good time to set this up.

        # Hook up the above callback function to the close event of the figure
        # window. How this is done exactly depends on the various figure types
        # MNE-Python has. (On Agg, plt.close does not trigger this: see _cleanup_agg.)
        _validate_type(
            fig, (matplotlib.figure.FigureBase, Brain, EvokedField, BrowserBase), "fig"
        )
        this_delete_event_channel = partial(_delete_event_channel, weakfig=weakfig)
        if isinstance(fig, matplotlib.figure.FigureBase):  # includes mpl browser
            fig.canvas.mpl_connect("close_event", this_delete_event_channel)
        elif isinstance(fig, BrowserBase):
            pass  # other browser backends call it in BrowserBase._close
        else:
            assert hasattr(fig, "_renderer")  # figures like Brain, EvokedField, etc.
            fig._renderer._window_close_connect(this_delete_event_channel, after=False)

    # Now the event channel exists for sure.
    return _event_channels[fig]


@verbose_static()
def publish(fig, event, *, verbose=None):
    """Publish an event to all subscribers of the figure's channel.

    The figure's event channel and all linked event channels are searched for
    subscribers to the given event. Each subscriber had provided a callback
    function when subscribing, so we call that.

    Parameters
    ----------
    fig : matplotlib.figure.Figure | Figure3D
        The figure that publishes the event.
    event : UIEvent
        Event to publish.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.
    """
    if fig in _disabled_event_channels:
        return

    # Compile a list of all event channels that the event should be published
    # on.
    channels = [_get_event_channel(fig)]
    links = _event_channel_links.get(fig, None)
    if links is not None:
        for linked_fig, (include_events, exclude_events) in links.items():
            if (include_events is None or event.name in include_events) and (
                exclude_events is None or event.name not in exclude_events
            ):
                channels.append(_get_event_channel(linked_fig))

    # Publish the event by calling the registered callback functions.
    event.source = fig
    logger.debug(f"Publishing {event} on channel {fig}")
    for channel in channels:
        if event.name not in channel:
            channel[event.name] = dict()
        for callback in channel[event.name]:
            if isinstance(callback, weakref.WeakMethod):
                callback = callback()
                if callback is None:  # figure is gone
                    continue
            callback(event=event)


@verbose_static()
def subscribe(fig, event_name, callback, *, verbose=None):
    """Subscribe to an event on a figure's event channel.

    Parameters
    ----------
    fig : matplotlib.figure.Figure | Figure3D
        The figure of which event channel to subscribe.
    event_name : str
        The name of the event to listen for.
    callback : callable
        The function that should be called whenever the event is published.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.

    Notes
    -----
    Subscribers are called in the order in which they subscribed when the event
    is published.
    """
    channel = _get_event_channel(fig)
    logger.debug(f"Subscribing to channel {channel}")
    if event_name not in channel:
        channel[event_name] = dict()
    # use a dict as an ordered set: subscribers are called in subscription order
    channel[event_name][_weak_callback(fig, callback)] = None


def _weak_callback(fig, callback):
    # A figure's own methods are stored weakly, so that subscribing to its own event
    # channel does not keep it alive (on Agg, plt.close does not delete the channel).
    if getattr(callback, "__self__", None) is fig:
        callback = weakref.WeakMethod(callback)
    return callback


@verbose_static()
def unsubscribe(fig, event_names, callback=None, *, verbose=None):
    """Unsubscribe from an event on a figure's event channel.

    Parameters
    ----------
    fig : matplotlib.figure.Figure | Figure3D
        The figure of which event channel to unsubscribe from.
    event_names : str | list of str
        Select which events to stop subscribing to. Can be a single string
        event name, a list of event names or ``"all"`` which will unsubscribe
        from all events.
    callback : callable | None
        The callback function that should be unsubscribed, leaving all other
        callback functions that may be subscribed untouched. By default
        (``None``) all callback functions are unsubscribed from the event.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.
    """
    channel = _get_event_channel(fig)

    callback = _weak_callback(fig, callback)
    # Determine which events to unsubscribe for.
    if event_names == "all":
        if callback is None:
            event_names = list(channel.keys())
        else:
            event_names = list(k for k, v in channel.items() if callback in v)
    elif isinstance(event_names, str):
        event_names = [event_names]

    for event_name in event_names:
        if event_name not in channel:
            warn(
                f'Cannot unsubscribe from event "{event_name}" as we have never '
                "subscribed to it."
            )
            continue

        if callback is None:
            del channel[event_name]
        else:
            # Unsubscribe specific callback function.
            subscribers = channel[event_name]
            if callback in subscribers:
                del subscribers[callback]
            else:
                warn(
                    f'Cannot unsubscribe {callback} from event "{event_name}" '
                    "as it was never subscribed to it."
                )
            if len(subscribers) == 0:
                del channel[event_name]  # keep things tidy


@verbose_static()
def link(
    *figs, include_events=None, exclude_events=None, recursive=False, verbose=None
):
    """Link the event channels of two figures together.

    When event channels are linked, any events that are published on one
    channel are simultaneously published on the other channel. Links are
    bi-directional.

    Parameters
    ----------
    *figs : tuple of matplotlib.figure.Figure | tuple of Figure3D
        The figures whose event channel will be linked.
    include_events : list of str | None
        Select which events to publish across figures. By default (``None``),
        both figures will receive all of each other's events. Passing a list of
        event names will restrict the events being shared across the figures to
        only the given ones.
    exclude_events : list of str | None
        Select which events not to publish across figures. By default (``None``),
        no events are excluded.
    recursive : bool
        If ``True``, also link the existing link-groups that figs already belong
        to, so all members are mutually linked.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.
    """
    # TODO: Linking does not synchronize the figures, they only start following each
    # other at the next interaction. We could add a ``sync=False`` parameter that makes
    # the first figure publish its current state (via a private per-figure hook) for
    # the events being linked. This needs to be supported by all linkable figure types
    # (browsers, Brain, topomaps, ...), not just some of them.
    if include_events is not None:
        include_events = set(include_events)
    if exclude_events is not None:
        exclude_events = set(exclude_events)

    # Make sure the event channels of the figures are setup properly.
    for fig in figs:
        _get_event_channel(fig)
        if fig not in _event_channel_links:
            _event_channel_links[fig] = weakref.WeakKeyDictionary()

    if recursive:
        # Also link to anything that is linked to any of the figures in `figs`.
        figs_set = weakref.WeakSet()
        for fig in figs:
            figs_set.add(fig)
            for linked_fig in _event_channel_links[fig].keys():
                figs_set.add(linked_fig)
        # Deliberately let current include and exclude events dominate over past ones.
        figs = figs_set

    # Do the actual linking.
    for fig1 in figs:
        for fig2 in figs:
            if fig1 is not fig2:
                _event_channel_links[fig1][fig2] = (include_events, exclude_events)


@verbose_static()
def unlink(fig, *, verbose=None):
    """Remove all links involving the event channel of the given figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure | Figure3D
        The figure whose event channel should be unlinked from all other event
        channels.
    verbose : bool | str | int | None
        Control verbosity of the logging output. If ``None``, use the default
        verbosity level. See the :ref:`logging documentation <tut-logging>` and
        :func:`mne.verbose` for details. Should only be passed as a keyword
        argument.
    """
    linked_figs = _event_channel_links.get(fig)
    if linked_figs is not None:
        for linked_fig in linked_figs.keys():
            del _event_channel_links[linked_fig][fig]
            if len(_event_channel_links[linked_fig]) == 0:
                del _event_channel_links[linked_fig]
    if fig in _event_channel_links:  # need to check again because of weak refs
        del _event_channel_links[fig]


@contextlib.contextmanager
def disable_ui_events(fig):  # numpydoc ignore=YD01
    """Temporarily disable generation of UI events. Use as context manager.

    Parameters
    ----------
    fig : matplotlib.figure.Figure | Figure3D
        The figure whose UI event generation should be temporarily disabled.
    """
    _disabled_event_channels.add(fig)
    try:
        yield
    finally:
        _disabled_event_channels.remove(fig)


def _cleanup_agg(fig=None):
    """Delete the event channels of closed matplotlib figures on the Agg backend.

    ``plt.close`` does not trigger ``close_event`` on Agg, so there the event channel
    (and anything its subscribers reference) outlives the figure. Call this after
    ``plt.close(fig)``; it does nothing if the event channel is already gone. Unlike
    ``mne.fixes._close_event``, other ``close_event`` callbacks are not called.

    Parameters
    ----------
    fig : matplotlib.figure.Figure | None
        The closed figure. If None, clean up all matplotlib figures.
    """
    import matplotlib.figure

    for key in list(_event_channels):  # we might remove keys as we go
        if isinstance(key, matplotlib.figure.FigureBase):
            if fig is not None and key.canvas is not fig.canvas:
                continue
            if key not in _event_channels:  # shared a canvas with an earlier key
                continue
            for cb in key.canvas.callbacks.callbacks["close_event"].values():
                cb = cb()  # get the true ref
                if isinstance(cb, partial) and cb.func is _delete_event_channel:
                    cb()
