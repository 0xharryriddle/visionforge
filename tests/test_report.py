"""core.report: one HTML page from a run's output folder. No model, no video decoding."""

from __future__ import annotations

import datetime as dt
import json
import os

import pytest

from core import report
from core.report import Table


def make_run(folder, stem="sample", *, video=b"not really a video", rows=40):
    """A small output folder like the ones the projects write."""
    folder.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "sample.mp4",
        "video": {"width": 1280, "height": 720, "fps": 30.0},
        "frames_processed": 600,
        "processing_fps": 23.56,
        "model": {"backend": "yolo-seg", "weights": "yolo26n-seg.pt", "device": "cpu"},
        "total": {"in": 13, "out": 8},
        "per_class": {"car": {"in": 12, "out": 7}, "truck": {"in": 1, "out": 1}},
        "events": [{"time_s": 0.5, "class": "car"}, {"time_s": 1.5, "class": "truck"}],
        "note": "<script>alert(1)</script>",
        "served_times_s": [0.25, 1.25, 2.5],
    }
    (folder / f"{stem}_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / f"{stem}_summary.csv").write_text("class,in,out\ncar,12,7\ntruck,1,1\n",
                                                encoding="utf-8")
    lines = ["frame,time_s,in_lane,label,flat"]
    lines += [f"{i},{i / 10},{i % 7},<b>x</b>,3" for i in range(rows)]
    (folder / f"{stem}_frames.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / f"{stem}_chart.png").write_bytes(b"\x89PNG fake")
    if video is not None:
        (folder / f"{stem}_annotated.mp4").write_bytes(video)
    return folder


# -- finding runs -------------------------------------------------------------------------

def test_find_runs_collects_the_files_of_a_run(tmp_path):
    make_run(tmp_path / "out")
    (tmp_path / "out" / "notes.txt").write_text("unrelated", encoding="utf-8")
    [run] = report.find_runs(tmp_path / "out")
    assert run.stem == "sample"
    assert run.summary.name == "sample_summary.json"
    assert run.video.name == "sample_annotated.mp4"
    # The summary table comes first: it is the one the project prints.
    assert [path.name for path in run.tables] == ["sample_summary.csv", "sample_frames.csv"]
    assert [path.name for path in run.images] == ["sample_chart.png"]
    assert "notes.txt" not in {path.name for path in run.files}


def test_find_runs_newest_first_and_keeps_similar_stems_apart(tmp_path):
    folder = tmp_path / "out"
    make_run(folder, "sample")
    make_run(folder, "sample_2")
    old = (folder / "sample_summary.json").stat().st_mtime
    for path in folder.glob("sample_2_*"):
        os.utime(path, (old + 100, old + 100))
    runs = report.find_runs(folder)
    assert [run.stem for run in runs] == ["sample_2", "sample"]
    first = {path.name for path in runs[1].files}
    assert not any(name.startswith("sample_2_") for name in first)
    assert "sample_frames.csv" in first


def test_find_runs_without_results(tmp_path):
    assert report.find_runs(tmp_path) == []
    with pytest.raises(FileNotFoundError):
        report.find_runs(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="Run the project first"):
        report.write_report(tmp_path)


def test_a_run_with_only_a_video(tmp_path):
    (tmp_path / "clip_annotated.mp4").write_bytes(b"x")
    [run] = report.find_runs(tmp_path)
    assert run.summary is None and run.tables == ()
    assert "<video" in report.build_report(run)


# -- tables and series --------------------------------------------------------------------

def test_to_number():
    assert report.to_number("3.5") == 3.5
    assert report.to_number(" 7 ") == 7.0
    assert report.to_number(4) == 4.0
    for bad in ("", "car", "nan", "inf", True, None):
        assert report.to_number(bad) is None


def test_time_column_prefers_seconds_over_frames():
    table = Table(("frame", "time_s", "value"), (("0", "0.0", "1"), ("1", "0.1", "2")))
    assert report.time_column(table) == "time_s"
    frames_only = Table(("frame", "value"), (("0", "1"), ("1", "2")))
    assert report.time_column(frames_only) == "frame"


def test_no_time_column_when_moments_repeat_or_nothing_is_a_time():
    # One row per person and frame: the time repeats, so it is not one series.
    repeated = Table(("time_s", "person", "angle"), (("0.1", "1", "5"), ("0.1", "2", "9")))
    assert report.time_column(repeated) is None
    assert report.time_column(Table(("class", "in"), (("car", "12"), ("truck", "1")))) is None
    assert report.time_column(Table(("time_s", "v"), (("a", "1"), ("b", "2")))) is None


def test_chart_columns_keep_measures_and_drop_ids_constants_and_words():
    rows = tuple((str(i), str(i / 10), str(i % 5), "car", "3", str(i), "") for i in range(20))
    table = Table(("frame", "time_s", "in_lane", "label", "flat", "tracker_id", "empty"), rows)
    assert report.chart_columns(table, "time_s") == ["in_lane"]


def test_chart_columns_allow_gaps_but_not_mostly_empty_columns():
    rows = tuple((str(i), str(i) if i % 4 else "", str(i) if i > 17 else "") for i in range(20))
    table = Table(("time_s", "wait_s", "rare"), rows)
    assert report.chart_columns(table, "time_s") == ["wait_s"]


def test_thin_keeps_the_extremes():
    points = [(float(i), 0.0) for i in range(5000)]
    points[1234] = (1234.0, 99.0)
    points[4321] = (4321.0, -50.0)
    thinned = report.thin(points, 600)
    assert len(thinned) <= 700
    assert (1234.0, 99.0) in thinned and (4321.0, -50.0) in thinned
    assert thinned == sorted(thinned)
    assert report.thin(points[:10], 600) == points[:10]


@pytest.mark.parametrize(("low", "high"), [(0, 11), (4, 12), (0.02, 0.09), (-5, 5), (3, 3),
                                           (0, 0), (1200, 98000)])
def test_nice_ticks_cover_the_range_with_round_steps(low, high):
    ticks = report.nice_ticks(low, high)
    assert ticks[0] <= low and ticks[-1] >= high
    assert 2 <= len(ticks) <= 8
    steps = {round(b - a, 9) for a, b in zip(ticks, ticks[1:], strict=False)}
    assert len(steps) == 1


def test_words_turn_names_into_labels_with_units():
    assert report.words("queue_mean") == "Queue mean"
    assert report.words("time_s") == "Time (s)"
    assert report.words("speed_kmh") == "Speed (km/h)"
    assert report.words("closest_pct") == "Closest (%)"
    assert report.words("s") == "S"
    assert report.words("") == ""


def test_format_number():
    assert report.format_number(1200.0) == "1,200"
    assert report.format_number(8.30) == "8.3"
    assert report.format_number(0.0125) == "0.013"
    assert report.format_number(32.63) == "32.63"
    assert report.format_number(123.46) == "123.5"


# -- summary rendering --------------------------------------------------------------------

def test_run_facts():
    facts = dict(report.run_facts({
        "source": "sample.mp4", "video": {"width": 1280, "height": 720, "fps": 30.0},
        "frames_processed": 600, "processing_fps": 23.56,
        "model": {"weights": "yolo26n-seg.pt", "device": "cuda:0"}}))
    assert facts == {"Source": "sample.mp4", "Video": "1280 × 720 at 30 fps",
                     "Frames processed": "600 (20 s)", "Processing speed": "23.6 fps",
                     "Model": "yolo26n-seg.pt on cuda:0"}
    assert report.run_facts({}) == []
    assert report.run_facts({"video": "odd", "model": None, "frames_processed": "n/a"}) == []


def test_summary_shapes_become_the_fitting_tables():
    page = report.summary_html({
        "source": "left out: it is a fact of the run",
        "duration_s": 20.0,
        "total": {"in": 13, "out": 8},
        "per_class": {"car": {"in": 12, "out": 7}, "truck": {"in": 1}},
        "events": [{"time_s": 0.5, "class": "car"}, {"time_s": 1.5, "class": "truck"}],
        "lane": [[100.0, 365.0], [780.1, 400.0]],
        "nothing": {},
    })
    assert "left out" not in page
    assert "<th>Duration (s)</th><td>20</td>" in page
    # A mapping of plain values: label and value side by side.
    assert "<h3>Total</h3>" in page and "<th>In</th><td>13</td>" in page
    # A mapping of records: one row per record, a missing field left empty.
    assert "<td>truck</td><td class=num>1</td><td class=num></td>" in page
    # A list of records: one row each.
    assert "<th class=num>time_s</th><th>class</th>" in page
    assert "[[100.0, 365.0], [780.1, 400.0]]" in page
    assert "Nothing" not in page


def test_long_lists_and_long_tables_are_cut_with_a_note():
    values = list(range(100))
    assert report.cell_text(values).endswith("... (60 more)")
    rows = [[str(i)] for i in range(500)]
    page = report.html_table(["n"], rows[:200], total=500, source="x.csv")
    assert page.count("<tr>") == 201
    assert "The first 200 of 500 rows. The file x.csv has them all." in page


def test_everything_from_the_files_is_escaped(tmp_path):
    run = report.find_runs(make_run(tmp_path / "out"))[0]
    page = report.build_report(run, title="<i>t</i>")
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<b>x</b>" not in page and "&lt;b&gt;x&lt;/b&gt;" in page
    assert "<i>t</i>" not in page


# -- charts and the page ------------------------------------------------------------------

def test_line_chart_carries_its_points_and_an_accessible_name():
    points = [(i / 10, float(i % 7)) for i in range(40)]
    svg = report.line_chart_svg(points, title="In lane", x_label="Time (s)")
    assert svg.count("<polyline") == 1
    assert 'role="img"' in svg and 'tabindex="0"' in svg
    assert "In lane over Time (s): from 0 to 4, lowest 0, highest 6" in svg
    assert "<figcaption>In lane</figcaption>" in svg
    data = svg.split('data-series="')[1].split('"')[0].replace("&quot;", '"')
    series = json.loads(data)
    assert len(series["x"]) == len(series["y"]) == 40
    assert series["yl"] <= 0 and series["yh"] >= 6
    assert report.line_chart_svg(points[:1], title="x", x_label="t") == ""


def test_one_chart_per_measure_and_only_for_tables_over_time(tmp_path):
    run = report.find_runs(make_run(tmp_path / "out"))[0]
    frames = report.read_table(run.tables[1])
    charts = report.charts_html(frames)
    assert charts.count("<svg") == 1 and "<figcaption>In lane</figcaption>" in charts
    assert report.charts_html(report.read_table(run.tables[0])) == ""
    short = Table(frames.columns, frames.rows[:5])
    assert report.charts_html(short) == ""


def test_report_page_is_self_contained(tmp_path):
    folder = make_run(tmp_path / "vehicle-counting")
    target = report.write_report(folder)
    assert target == folder / "sample_report.html"
    page = target.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>Vehicle counting - results</title>" in page
    assert "http://" not in page and "https://" not in page   # nothing loaded from the network
    assert 'src="data:video/mp4;base64,' in page
    assert 'src="data:image/png;base64,' in page
    assert "<h2>Summary</h2>" in page and "<h2>Summary table</h2>" in page
    assert "<h2>Frames</h2>" in page and "The numbers (40 rows)" in page
    assert "<script>" in page
    assert 'href="sample_frames.csv"' in page
    assert b"\r\n" not in target.read_bytes()


def test_video_modes(tmp_path, monkeypatch):
    folder = make_run(tmp_path / "out")
    run = report.find_runs(folder)[0]
    assert "<video" not in report.build_report(run, video="none")
    linked = report.build_report(run, video="link")
    assert 'src="sample_annotated.mp4"' in linked and "is not inside this page" in linked
    # auto: embedded while small, linked beyond the limit.
    assert "data:video/mp4" in report.build_report(run, video="auto")
    monkeypatch.setattr(report, "EMBED_VIDEO_BYTES", 4)
    assert "data:video/mp4" not in report.build_report(run, video="auto")
    assert "data:video/mp4" in report.build_report(run, video="embed")
    with pytest.raises(ValueError):
        report.build_report(run, video="maybe")


def test_links_are_relative_to_where_the_page_is_saved(tmp_path):
    folder = make_run(tmp_path / "outputs" / "my run")
    target = report.write_report(folder, tmp_path / "share" / "page.html", video="link")
    page = target.read_text(encoding="utf-8")
    assert 'src="../outputs/my%20run/sample_annotated.mp4"' in page
    assert 'href="../outputs/my%20run/sample_summary.json"' in page


def test_write_report_picks_a_run_by_stem(tmp_path):
    folder = make_run(tmp_path / "out", "sample")
    make_run(folder, "other")
    assert report.write_report(folder, stem="sample").name == "sample_report.html"
    with pytest.raises(FileNotFoundError, match="found: "):
        report.write_report(folder, stem="nope")


def test_page_without_series_has_no_script(tmp_path):
    folder = make_run(tmp_path / "out", rows=3)
    page = report.build_report(report.find_runs(folder)[0],
                               generated=dt.datetime(2026, 1, 2, 3, 4))
    assert "<script>" not in page and "<svg" not in page
    assert "report made on 2026-01-02 03:04" in page


def test_command_line(tmp_path, capsys):
    folder = make_run(tmp_path / "out")
    report.main([str(folder), "--video", "none", "--title", "Demo"])
    assert "sample_report.html" in capsys.readouterr().out
    assert "<h1>Demo</h1>" in (folder / "sample_report.html").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        report.main([])
    with pytest.raises(SystemExit):
        report.main([str(folder), "--project", "vehicle-counting"])
    with pytest.raises(SystemExit) as stop:
        report.main([str(tmp_path / "empty-nothing")])
    assert stop.value.code == 1


def test_project_output_dir_follows_the_project_config():
    from core.projects import list_projects

    for project in list_projects()[:3]:
        folder = report.project_output_dir(project)
        assert folder.is_absolute() and folder.parent.name == "outputs"


def test_run_facts_live_run_counts_skipped_frames():
    facts = dict(report.run_facts({"video": {"width": 640, "height": 360, "fps": 30},
                                   "frames_processed": 60, "frames_skipped": 58,
                                   "realtime": True}))
    assert facts["Frames processed"] == "60 of 118 (3.9 s)"


def test_link_falls_back_to_an_absolute_uri(tmp_path, monkeypatch):
    def other_drive(path, start):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")

    monkeypatch.setattr(report.os.path, "relpath", other_drive)
    target = tmp_path / "clip annotated.mp4"
    assert report._link(target, tmp_path) == target.resolve().as_uri()
