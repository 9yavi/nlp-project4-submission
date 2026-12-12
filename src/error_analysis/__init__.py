"""Tools for traceable route comparison and fact-preservation analysis."""

__all__ = [
    "analyze_record",
    "analyze_records",
    "build_facts_graph",
    "extract_facts",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import analyze

    return getattr(analyze, name)
