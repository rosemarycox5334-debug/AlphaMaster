from model_core.config import ModelConfig
from model_core.engine import AlphaEngine


def test_patience_and_resume(monkeypatch):
    monkeypatch.setattr(ModelConfig, 'EARLY_STOP_PATIENCE', 3)
    engine = AlphaEngine.__new__(AlphaEngine)
    engine.data_manager = object()
    engine.best_formula = [1]
    engine._best_update_step = 4
    assert not engine._should_stop(7)
    assert engine._should_stop(8)
    engine.train(start_step=8)  # 已早停的检查点不应再次进入训练循环
    engine._best_update_step = 7
    assert not engine._should_stop(8)


def test_disabled_or_no_formula(monkeypatch):
    engine = AlphaEngine.__new__(AlphaEngine)
    engine._best_update_step = 0
    engine.best_formula = None
    monkeypatch.setattr(ModelConfig, 'EARLY_STOP_PATIENCE', 3)
    assert not engine._should_stop(100)
    engine.best_formula = [1]
    monkeypatch.setattr(ModelConfig, 'EARLY_STOP_PATIENCE', 0)
    assert not engine._should_stop(100)
