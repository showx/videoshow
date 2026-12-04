from videoshow.analyzer import TrackAggregator


def make_aggregator(min_hits=3):
    return TrackAggregator(names={0: "scratch", 1: "damage", 2: "missing_part"}, min_hits=min_hits)


def hit(track_id, cls_id, frame_idx, conf=0.9):
    return (track_id, cls_id, conf, [10.0, 10.0, 50.0, 50.0])


def test_track_below_min_hits_is_ignored():
    aggregator = make_aggregator()
    aggregator.update(0, [hit(1, 0, 0)])
    aggregator.update(1, [hit(1, 0, 1)])
    assert aggregator.confirmed() == []


def test_track_reaching_min_hits_is_confirmed():
    aggregator = make_aggregator()
    for frame_idx in range(3):
        aggregator.update(frame_idx, [hit(1, 0, frame_idx, conf=0.6)])

    (defect,) = aggregator.confirmed()
    assert (defect.track_id, defect.cls_name) == (1, "scratch")
    assert (defect.hits, defect.first_frame, defect.last_frame) == (3, 0, 2)
    assert defect.confidence == 0.6
    assert defect.box == [10.0, 10.0, 50.0, 50.0]


def test_class_is_majority_vote_within_track():
    aggregator = make_aggregator()
    aggregator.update(0, [hit(1, 1, 0)])
    aggregator.update(1, [hit(1, 0, 1)])
    aggregator.update(2, [hit(1, 0, 2)])
    aggregator.update(3, [hit(1, 0, 3)])

    assert aggregator.confirmed()[0].cls_name == "scratch"


def test_defects_are_sorted_by_first_frame():
    aggregator = make_aggregator(min_hits=1)
    aggregator.update(5, [hit(2, 1, 5)])
    aggregator.update(1, [hit(1, 0, 1)])

    assert [d.track_id for d in aggregator.confirmed()] == [1, 2]
