from eval import matched, team_scores
from scheduler import ClassItem


def item(day, start, end):
    return ClassItem(day=day, start=start, end=end)


def test_matching_is_one_to_one_with_tolerance():
    truth = [item("월", "09:00", "10:15"), item("월", "11:00", "12:00")]
    assert matched(truth, [item("월", "09:05", "10:15"), item("월", "09:00", "10:15")]) == 1
    assert matched(truth, [item("월", "09:10", "10:15")]) == 0


def test_team_scores():
    row = {"team": 1, "image": "a", "_truth": [item("월", "09:00", "10:00")], "_got": [item("월", "09:00", "10:00")]}
    assert team_scores([row]) == (1, 1, 1.0)
    exact, _, cells = team_scores([{**row, "_got": []}])
    assert exact == 0 and cells < 1


def test_evaluation_stops_asking_after_daily_limit(monkeypatch):
    import eval as evaluation
    from llm import DAY_LIMIT, LLM, LLMError
    asked = []

    def blocked(self, *args, **kwargs):
        if not self.down:
            asked.append(1)
            self.down = DAY_LIMIT
        raise LLMError(self.down)
    monkeypatch.setattr(LLM, "structured", blocked)
    paths, stop = sorted((evaluation.ROOT / "data" / "golden").glob("g*.png"))[:3], []
    rows = [evaluation.evaluate(p, "low", stop) for p in paths]
    assert len(asked) == 1 and all(DAY_LIMIT in r["error"] for r in rows)
