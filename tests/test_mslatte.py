import json

import pytest

from smart_tag.data.mslatte import list_tags, load_mslatte, location_tags, time_tags


def _j(known="yes", **kw):
    return {"Known": known, **kw}


def test_list_tags():
    assert list_tags("default list") == []
    assert list_tags("Thursday") == []
    assert list_tags("homework") == ["school"]
    assert list_tags("home work") == ["school"]
    assert list_tags("house work") == ["chores"]
    assert list_tags("work packing list") == ["packing", "work"]
    assert list_tags("networking") == []
    assert list_tags("skills") == ["learning"] and list_tags("skin") == ["health"]
    assert list_tags("ski trip") == ["camping", "travel"]
    assert list_tags("packages") == ["shopping"] and list_tags("marketing") == ["work"]
    assert list_tags("camping packing list") == ["packing", "camping"]
    assert list_tags("home depot") == ["home-improvement"]
    assert list_tags("some unknown list") == []


def test_location_majority_single_winner():
    j = [_j(Locations="home"), _j(Locations="home,public", PublicLocations="grocery"),
         _j(Locations="public", PublicLocations="grocery,bank")]
    locs, places = location_tags(j)
    assert locs == [] and places == ["grocery"]  # home and public tie at 2/3 -> no location
    assert location_tags([_j(Locations="work")] * 2 + [_j("no")])[0] == ["at-work"]
    assert location_tags([_j("no")]) == ([], [])


def test_time_tags_only_distinctive():
    weekend_morning = [_j(Times="WE-morning")] * 4 + [_j(Times="WD-evening")]
    assert time_tags(weekend_morning) == ["weekend", "morning"]
    both = [_j(Times="WD-evening,WE-evening")] * 5
    assert time_tags(both) == ["evening"]  # weekday & weekend both pass -> neither


def test_load(tmp_path):
    rows = [
        {"ID": "1", "TaskTitle": "psych quiz 7", "ListTitle": "homework",
         "LocJudgements": [_j(Locations="home")] * 3,
         "TimeJudgements": [_j(Times="WD-evening")] * 5},
        {"ID": "2", "TaskTitle": "x", "ListTitle": "default list",
         "LocJudgements": [_j("no")] * 3, "TimeJudgements": [_j("no")] * 5},
    ]
    p = tmp_path / "m.json"
    p.write_text(json.dumps(rows))
    items = load_mslatte(p)
    assert len(items) == 1  # untagged dropped
    assert items[0].tags == ("school", "at-home", "weekday", "evening")
    assert load_mslatte(p, ["list"])[0].tags == ("school",)
    assert len(load_mslatte(p, keep_untagged=True)) == 2
    with pytest.raises(ValueError):
        load_mslatte(p, ["nope"])
