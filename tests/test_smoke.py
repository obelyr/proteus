import importlib

def test_proteus_imports():
    import proteus
    assert proteus.__version__

def test_subpackages_import():
    for m in ["signals","service_handler","trace","verify","meta","router",
              "supervisor","context","memory","subagents","skills","llm","config","ui",
              "primitives","primitives.tools","primitives.connectors","primitives.memory",
              "primitives.planning","primitives.eval","primitives.cua"]:
        importlib.import_module("proteus." + m)
