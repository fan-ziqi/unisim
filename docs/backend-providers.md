# Third-party backend providers

The built-in manifest is not an extension registry.  An external package
registers a backend through the versioned ``unisim.backends`` Python entry
point group.  The entry-point name is the requested backend name and its
callable returns ``unisim.BackendRegistration``.  The registration declares a
factory, the coarse contract capabilities it requires, and
``PLUGIN_API_VERSION``.  ``create_backend(name, ...)`` loads only the matching
entry point, passes the original scene, vectorization and backend keywords to
that factory, then verifies that the returned object is a ``SimBackend`` whose
identity and capabilities match the declaration.  Multiple providers for one
name, ABI-version mismatches, invalid factories, and false capability claims
are errors; no engine fallback is attempted.

``unisim.discover_backends()`` is the explicit cold-path API for enumerating
all installed providers.  Merely importing ``unisim`` never imports those
packages or their native runtimes.

All asset and model metadata resolution is a cold-path concern. Hot-path
`step`/`reset` code receives validated arrays and cached identifiers; adapters
must not probe private engine attributes dynamically.

Interval domain randomization is declarative: UniLab's manager builds
`IntervalRandomizationPlan.ops` from `IntervalTermOp` descriptors defined in
`unisim.dr.interval` (term name, NumPy payload, optional body ids; stdlib +
NumPy only so plans stay pickle-safe across spawn-based collector processes).
Each backend owns its capability declaration (`supported_interval_terms`) and
a cold-path-built `_interval_term_handlers()` table; the generic
`SimBackend.apply_interval_randomization` dispatch validates each op against
the builtin term specs, routes it to the matching handler, and fails closed
with `NotImplementedError` for any term a backend does not declare. Custom
terms are free-form strings owned by the registering backend and validated
only against its capability set.
