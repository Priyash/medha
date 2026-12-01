"""The five-layer architecture: every module is reachable, statuses are honest, and the system wires."""

import pytest

from medha.architecture import LAYERS, MedhaSystem, describe, layer_of


def test_every_component_imports_and_statuses_are_known():
    for layer in LAYERS.values():
        errors = {k: v for k, v in layer.check().items() if v}
        assert not errors, f"{layer.key}: {errors}"
        for c in layer.components:
            assert c.status in {"tested", "survived", "falsified", "designed"}
    assert "L4" in layer_of("medha.compounding.search_channel")
    assert "survived" in describe() and "falsified" in describe()
    assert LAYERS["L5"].trains_weights and not LAYERS["L1"].trains_weights


def test_system_enforces_layer_order_and_runs_a_governed_cycle(model, world):
    from medha.consolidation import Item
    from medha.hippocampus.episode import Episode
    from medha.safety import SealedEvaluator, Sentinel

    system = MedhaSystem(model)
    with pytest.raises(RuntimeError):
        system.build_evolution(feed=lambda c: [])          # L3 before L2 and governance
    system.build_memory(world.background_closed())
    system.sentinel = Sentinel([SealedEvaluator("constant", lambda m, d: 1.0, [0])])
    x, y = world.new_fact()
    q = world.item(x, y).queries[0]
    eps = [Episode(Item(f"{world.item(x, y).context} outlet{i} said so on day{i} in edition{i}", [q, q]),
                   source="tool", uid=i, meta={"publisher": f"p{i}", "claim": y}) for i in range(2)]
    system.build_evolution(feed=lambda cell: eps, reader=lambda ep: ep.meta["claim"])
    system.loop.start()
    out = system.step()
    assert out["accepted"] and system.ledger.verify()
    with pytest.raises(RuntimeError):
        system.growth(encode=lambda s: [1])                 # L5 is off unless enabled
