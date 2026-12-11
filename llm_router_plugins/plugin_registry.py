"""
The registry and the resolution that the three plugin layers share.

Maskers, guardrails and utilities are three layers with three kinds of plugin
and one shape of discovery: a name in a configuration file, a factory class in a
mapping the package fills at import time, and one instance built on first use and
kept for the rest of the session.  Each layer had that shape written out for
itself — a ``registry.py`` holding three mappings, a ``plugin_registrator.py``
holding a class with ``register`` / ``get`` / ``list_plugins``, and a
``pipeline.py`` resolving the names it was given through them — roughly 780 lines
across nine files, and the copies had drifted in the places a copy always drifts.

The sharpest was ``MaskerRegistry.register``.  Its ``logger`` parameter was typed
``Optional[logging.Logger]`` and given no default, then called unguarded two lines
later, so ``MaskerRegistry.register("fast_masker")`` raised ``TypeError`` for a
missing argument and passing ``logger=None`` — the value its own annotation
promised was allowed — raised ``AttributeError: 'NoneType' object has no
attribute 'info'``.  Its two siblings both defaulted the parameter and both
guarded the call, so the layer that could not be registered without a logger was
the one a deployment registers a plugin of its own through.

``PluginRegistry`` is a base class rather than a factory function because the call
syntax is part of the contract: a deployment registers a masker it wrote itself
through ``MaskerRegistry.register(name=…, logger=…)`` without constructing
anything first.  The methods are class methods, which that call reads exactly as
a static method reads and which let each subclass name its own two mappings.

``PluginPipeline`` is the half a pipeline has in common: a pipeline is an ordered
list of names, resolved once at construction, and what the layers differ in is
only what ``apply`` does with them — a masker accumulates the mappings it undoes,
a guardrail stops at the first refusal, a utility hands the payload along.

The three ``registry.py`` modules keep their ``*_HOSTS_DEFINITION`` mapping.  It
says whether a plugin is a module of this process or a service reached over HTTP,
which the application reads by import; it is per-layer data with no behaviour, so
the base class does not reach for it.
"""

import logging
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Type


class PluginRegistry:
    """
    One instance per plugin name, built on first use and kept for the session.

    A subclass supplies the two mappings and the word its messages use:

    * ``_factories`` — name → factory class, filled at import time and never
      mutated afterwards;
    * ``_session`` — name → instance, filled on first use and shared with the
      ``registry.py`` module that declares it, so a deployment reading that
      mapping sees what was built;
    * ``_noun`` — "masker", "guardrail" or "utility plugin", the word every
      message and every error names the plugin by;
    * ``_log_tag`` — the short bracket a log line opens with.  It is separate
      from ``_noun`` because the utilities layer is called ``utils`` in a line
      and "utility plugin" in a sentence.
    """

    _noun: ClassVar[str] = "plugin"
    _log_tag: ClassVar[str] = "plugin"
    _factories: ClassVar[Mapping[str, Any]] = {}
    _session: ClassVar[Dict[str, Any]] = {}

    @classmethod
    def register(cls, name: str, logger: Optional[logging.Logger] = None) -> None:
        """
        Instantiate *name* if the session does not hold it yet.

        A second call for the same name is a no-op rather than a second
        instance: two maskers in one pipeline would each build their own rule
        cache and their own mapping, and the pipeline would report the mappings
        of whichever ran last.

        Parameters
        ----------
        name : str
            Identifier of the plugin, which must be a key of ``_factories``.
        logger : logging.Logger, optional
            Logger handed to the plugin's constructor and used for the one line
            this registration writes.  ``None`` is safe: the plugin may ignore
            it, and only the line is skipped.

        Raises
        ------
        KeyError
            If *name* is not a key of ``_factories``, naming the keys the layer
            does know.
        """
        if name not in cls._factories:
            raise KeyError(
                f"{cls._noun} '{name}' not found in registry: "
                f"{sorted(cls._factories)}"
            )

        if name in cls._session:
            return

        instance = cls._factories[name](logger=logger)
        cls._session[name] = instance

        if logger:
            logger.info(
                "[%s] Registered %s '%s' as instance '%s'",
                cls._log_tag,
                cls._noun,
                name,
                type(instance).__name__,
            )

    @classmethod
    def get(cls, name: str) -> Any:
        """
        Return the instance registered under *name*.

        Parameters
        ----------
        name : str
            Identifier of the plugin.

        Returns
        -------
        Any
            The instance ``register`` built for *name*.

        Raises
        ------
        KeyError
            If *name* was never registered, naming what has been.  The message
            lists the session rather than the factories, because the usual cause
            is a plugin the deployment has not asked for yet, and the second
            usual cause is a name spelled the other way.
        """
        try:
            return cls._session[name]
        except KeyError as exc:
            raise KeyError(
                f"{cls._noun.capitalize()} '{name}' not found in registry. "
                f"Available plugins: {cls.list_plugins()}"
            ) from exc

    @classmethod
    def list_plugins(cls) -> List[str]:
        """
        Return the names this session has registered.

        Returns
        -------
        list of str
            The keys of ``_session``, in the order they were registered.
        """
        return list(cls._session)


class PluginPipeline:
    """
    Resolve an ordered list of plugin names into instances, once.

    A subclass names the registry it resolves through and implements ``apply``.
    Resolution happens here rather than per call because a plugin is expensive to
    build — the fast masker compiles its rules, a guardrail opens its session —
    and a pipeline is asked for its payload on every request.
    """

    _registry: ClassVar[Type[PluginRegistry]] = PluginRegistry

    def __init__(self, plugin_names: List[str], logger: logging.Logger):
        """
        Resolve *plugin_names* against the subclass's registry.

        Parameters
        ----------
        plugin_names : list of str
            The plugins to run, in the order they run.
        logger : logging.Logger
            Logger handed to every plugin that is not registered yet.

        Raises
        ------
        KeyError
            If a name is not one the layer knows, or cannot be resolved.
        """
        self._logger = logger
        for name in plugin_names:
            self._registry.register(name=name, logger=logger)
        self._instances = [self._registry.get(name) for name in plugin_names]
