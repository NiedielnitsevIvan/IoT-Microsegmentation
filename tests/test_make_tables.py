"""
Functional tests for src/make_tables.py: half-up rounding, the mark for cells
whose last digit the four-decimal CSV does not determine, the exact
count-based rates (FB / |E_GT|, E_policy / E_total) and the printed tables.

Run: python -m pytest tests/test_make_tables.py
"""

import numpy as np
import pandas as pd
import pytest

import make_tables as mt

GT = 287   # ground-truth flows of the hand-made "medium" topologies below


@pytest.fixture(autouse=True)
def no_marks(monkeypatch):
    monkeypatch.setattr(mt, "AMBIGUOUS", [])


def test_fmt_rounds_half_up_once():
    assert mt.fmt(0.1545) == ".155" and mt.fmt(0.15449999) == ".154"
    assert mt.fmt(0.0005) == ".001" and mt.fmt(0.00049) == ".000" and mt.fmt(0.0) == ".000"
    assert mt.fmt(0.2485) == ".249"                       # round() would give .248 (binary float below the tie)
    assert mt.fmt(-0.0354) == "-.035" and mt.fmt(-0.0355) == "-.036"
    assert mt.fmt(1.0) == "1.000" and mt.fmt(12.25, 1) == "12.3" and mt.fmt(7.0, 1) == "7.0"
    assert mt.fmt(0.75, 1) == ".8" and mt.fmt(208.5, 0) == "209"
    assert mt.fmt(np.float64(0.8075333333)) == ".808"


def test_fmt_pp_rounds_half_up_with_a_sign():
    assert mt.fmt_pp(1.15) == "+1.2" and mt.fmt_pp(-1.15) == "-1.2" and mt.fmt_pp(39.0) == "+39.0"
    assert mt.fmt_pp(-0.04) == "0.0" and mt.fmt_pp(0.04) == "0.0" and mt.fmt_pp(-0.05) == "-0.1"
    assert mt.fmt_pp(0.85, signed=False) == "0.9" and mt.fmt_pp(12.0, signed=False) == "12.0"
    assert mt.fmt_pp(2.345, nd=2) == "+2.35"


def test_cell_marks_values_the_stored_precision_cannot_round():
    assert mt.cell(0.1234, "a") == ".123" and mt.AMBIGUOUS == []
    assert mt.cell(0.8075333, "b") == ".808~"             # within 5e-5 of the tie .8075
    assert mt.cell(0.1135, "c") == ".114~" and mt.cell(0.11344, "d") == ".113"
    assert mt.cell(0.11356, "e") == ".114"                # 6e-5 away: determined
    assert [line.split(":")[0] for line in mt.AMBIGUOUS] == ["b", "c"]
    assert mt.AMBIGUOUS[0] == "b: stored mean 0.807533"
    assert mt.cell(0.1135, "f", exact=True) == ".114" and len(mt.AMBIGUOUS) == 2
    assert mt.cell(8.26, "g", nd=1) == "8.3" and len(mt.AMBIGUOUS) == 2
    assert mt.cell(8.25, "h", nd=1) == "8.3~" and mt.AMBIGUOUS[-1] == "h: stored mean 8.250000"


def result_rows(scale="medium", seed=100, noise=2.0, variant="leiden", fb=29, e_policy=300, e_total=400, **extra):
    row = {"scale": scale, "seed": seed, "noise": noise, "variant": variant, "n_clusters": 8,
           "FB": fb, "FBR": round(fb / GT, 4), "E_policy": e_policy, "E_total": e_total,
           "PCR": round(e_policy / e_total, 4), "wLMI_reduction": 0.5, "wASR": 0.2,
           "ARI": 0.3, "NMI": 0.4, "ARI_core": 0.1, "FBR_gt7": round(fb / GT, 4) + 0.01}
    row.update(extra)
    return row


def test_add_exact_rates_recovers_the_ground_truth_size():
    df = pd.DataFrame([result_rows(fb=65), result_rows(noise=3.0, fb=3, e_policy=1, e_total=3),
                       result_rows(noise=0.0, fb=0), result_rows(seed=200, fb=1)])
    # seed 200 has a single false block: 1 / 0.0035 = 285.7 -> 286, which contradicts nothing it stores
    out = mt.add_exact_rates(df)
    assert out.GT.tolist() == [GT, GT, GT, 286]
    assert out.FBR_x.tolist() == [65 / GT, 3 / GT, 0.0, 1 / 286]
    assert out.PCR_x.tolist() == [0.75, 1 / 3, 0.75, 0.75]
    assert list(df.columns) == [c for c in out.columns if c not in ("GT", "FBR_x", "PCR_x")]   # input untouched


def test_add_exact_rates_rejects_inconsistent_or_blockless_results():
    bad = pd.DataFrame([result_rows(fb=65), result_rows(noise=3.0, fb=3, FBR=0.02)])
    with pytest.raises(SystemExit, match="inconsistent with the stored FBR"):
        mt.add_exact_rates(bad)
    with pytest.raises(SystemExit, match="no false block in any row"):
        mt.add_exact_rates(pd.DataFrame([result_rows(fb=0), result_rows(noise=3.0, fb=0)]))


def leiden_like_grid():
    """Six operating-range rows whose stored FBR values average to .12948 while the
    exact rate is 223 / 1722 = .12950 - the case that put .129 and .130 into one draft."""
    counts = {(100, 2.0): 29, (200, 2.0): 36, (300, 2.0): 25, (100, 3.0): 46, (200, 3.0): 58, (300, 3.0): 29}
    rows = [result_rows(seed=seed, noise=noise, fb=fb) for (seed, noise), fb in counts.items()]
    rows += [result_rows(seed=seed, noise=noise, variant="hybrid_eigengap", fb=2, wLMI_reduction=0.3,
                         e_policy=350) for (seed, noise) in counts]
    rows += [result_rows(seed=seed, noise=noise, variant="hybrid", fb=5, wLMI_reduction=0.4,
                         n_clusters=4) for (seed, noise) in counts]
    return pd.DataFrame(rows)


def test_tables_use_exact_counts(capsys):
    df = mt.add_exact_rates(leiden_like_grid())
    leiden = df[df.variant == "leiden"]
    assert mt.fmt(leiden.FBR.mean()) == ".129" and mt.fmt(leiden.FBR_x.mean()) == ".130"
    mt.table5(df)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "" and lines[1].startswith("Table 5.")
    row = next(line for line in lines if line.startswith("medium  Leiden"))
    assert row.split() == ["medium", "Leiden", ".300", ".400", ".100", ".130"]
    assert not any(line.startswith("large") for line in lines)

    mt.table4(df)
    lines = capsys.readouterr().out.splitlines()
    cells = {" ".join(line.split()[:-5]): line.split()[-5:] for line in lines[2:]}
    assert list(cells) == [f"medium, {s} {v}" for s in (2, 3)
                           for v in ("spectral (oracle k)", "spectral (eigengap k)", "Leiden")]
    assert cells["medium, 2 Leiden"] == ["8.0", ".500", ".105", ".750", ".200"]                  # 90 / 861
    assert cells["medium, 3 Leiden"] == ["8.0", ".500", ".154", ".750", ".200"]                  # 133 / 861
    assert cells["medium, 2 spectral (oracle k)"] == ["4.0", ".400", ".017", ".750", ".200"]     # 5 / 287
    assert cells["medium, 3 spectral (eigengap k)"] == ["8.0", ".300", ".007", ".875", ".200"]   # 2 / 287, 350 / 400
    assert mt.AMBIGUOUS == []


def test_headline_counts_wins_per_topology(capsys):
    df = mt.add_exact_rates(leiden_like_grid())
    mt.headline(df)
    out = capsys.readouterr().out
    assert "automatic spectral .007-.007, modularity baselines .105-.154" in out
    assert "medium: reduction below the best modularity baseline by 20.0-20.0 pp" in out
    assert "automatic vs oracle k, medium: reduction -10.00 pp over sigma>=1, -10.00 pp at the operating range" in out
    assert ("automatic vs oracle k, medium: FBR .007 vs .017; lower on 6, equal on 0, higher on 0 of 6 "
            "(differences -1.0 to -1.0 pp)") in out
    assert "Leiden vs Louvain" not in out and "large" not in out     # nothing to compare in this grid
    assert "GT5: automatic spectral below every modularity baseline on 6 of 6 operating-range topologies; 6 of 6 at sigma>=2" in out
    assert "GT7: automatic spectral below every modularity baseline on 6 of 6 operating-range topologies" in out


def test_table_a1_from_the_ablation_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mt, "OUT_DIR", tmp_path)
    df = mt.add_exact_rates(leiden_like_grid())
    mt.table_a1(df)
    assert "ablation_kmax.csv not found" in capsys.readouterr().out
    rows = []
    for mode, k, fb in (("sqrt", 7, 3), ("2sqrt", 14, 65), ("unbounded", 208, 228)):
        for seed in (100, 200, 300):
            for noise in (0.0, 1.0, 2.0):
                rows.append({"scale": "medium", "seed": seed, "noise": noise, "mode": mode, "k_auto": k + (seed == 300),
                             "FB": fb if noise else 0, "FBR": round(fb / GT, 4) if noise else 0.0,
                             "wLMI_reduction": 0.4, "PCR": 0.7})
    pd.DataFrame(rows).to_csv(tmp_path / "ablation_kmax.csv", index=False)
    mt.table_a1(df)
    lines = [line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("medium")]
    # sigma = 0 is excluded; FBR and its maximum come from the counts (65 / 287 = .2265 -> .226)
    assert lines == [["medium", "sqrt(n)", "7.3", ".400", ".010", ".010", ".700"],
                     ["medium", "2", "sqrt(n)", "14.3", ".400", ".226", ".226", ".700"],
                     ["medium", "unbounded", "208.3", ".400", ".794", ".794", ".700"]]


def test_table8_rule_scope_from_both_tables(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mt, "OUT_DIR", tmp_path)
    mt.table8()
    out = capsys.readouterr().out
    assert "rule_scope.csv not found - run python src/rule_scope.py\n" in out
    assert "rule_scope_fresh.csv not found - run python src/rule_scope.py --fresh" in out
    rows = []
    for seed, base in ((100, 0.30), (200, 0.40)):
        for noise in (1.0, 2.0, 3.0):
            for variant, gain, gain_wide, fbr in (("pruning_only", 0.0, 0.0, 0.0), ("hybrid_eigengap", 0.39, 0.0115, 0.04),
                                                  ("louvain", 0.41, 0.037, 0.14)):
                rows.append({"scale": "large", "seed": seed, "noise": noise, "variant": variant, "FB": 7, "FB_r1all": 7,
                             "FBR": fbr, "wLMI_reduction": base + gain + (0.5 if noise == 1.0 else 0),
                             "wLMI_reduction_r1all": base + 0.38 + gain_wide})
    pd.DataFrame(rows).to_csv(tmp_path / "rule_scope.csv", index=False)
    mt.table8()
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == ("Table 8. Rule scope, operating range, the grid "
                        "(R1 at all levels removed a ground-truth flow on 0 of 18 rows)")
    body = [line.split() for line in lines if line.startswith("large")]
    # sigma = 1 is outside the operating range; margins are paired differences in pp
    assert body == [["large", "pruning-only", ".350", ".730", "—", "—", ".000"],
                    ["large", "spectral", "(eigengap", "k)", ".740", ".742", "+39.0", "+1.2", ".040"],
                    ["large", "Louvain", ".760", ".767", "+41.0", "+3.7", ".140"]]
    assert not any(line.startswith("medium") for line in lines)
    assert mt.rule_scope_rows(pd.DataFrame(rows), "medium") == []


def test_table9_fresh_seed_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mt, "OUT_DIR", tmp_path)
    mt.table9()
    assert "fresh_seeds_summary.csv not found" in capsys.readouterr().out
    rows = []
    level = {"pruning_only": (0.316, 0.027, 0.0, 0.0, 0.0, 0.0), "hybrid": (0.726, 0.016, 0.032, 0.0034, 12.0, 0.0),
             "hybrid_eigengap": (0.712, 0.015, 0.0345, 0.006, 20.2, 1.3), "louvain": (0.733, 0.014, 0.134, 0.007, 15.2, 0.4)}
    for v, (red, red_ci, fbr, fbr_ci, seg, seg_ci) in level.items():
        rows += [("level", f"wLMI_reduction {v}", red, red_ci), ("level", f"FBR {v}", fbr, fbr_ci),
                 ("level", f"segments {v}", seg, seg_ci)]
    for v, (d_red, d_fbr) in {"hybrid": (-1.4, 0.2), "louvain": (-2.06, -10.0), "pruning_only": (39.5, 3.4)}.items():
        rows += [("paired", f"wLMI_reduction hybrid_eigengap - {v}", d_red, 0.8), ("paired", f"FBR hybrid_eigengap - {v}", d_fbr, 0.6)]
    rows.append(("ordering", "eigengap FBR < all modularity baselines (count)", 60, 0.0))
    summary = pd.DataFrame([{"section": s, "scale": "large", "item": i, "mean": m, "ci95": c, "n": 60, "unit": "-"}
                            for s, i, m, c in rows])
    summary.to_csv(tmp_path / "fresh_seeds_summary.csv", index=False)
    assert mt.fresh_rows(summary, "large") == [
        ("hybrid", "12.0", ".726 ± .016", ".032 ± .003", "-1.4 ± 0.8", "+0.2 ± 0.6"),
        ("hybrid_eigengap", "20.2 ± 1.3", ".712 ± .015", ".035 ± .006", "—", "—"),      # .0345 rounds half-up
        ("louvain", "15.2 ± 0.4", ".733 ± .014", ".134 ± .007", "-2.1 ± 0.8", "-10.0 ± 0.6"),
        ("pruning_only", "—", ".316 ± .027", ".000", "+39.5 ± 0.8", "+3.4 ± 0.6")]
    mt.table9()
    out = capsys.readouterr().out
    assert "Table 9. Operating range on fresh seeds" in out
    assert "automatic spectral FBR below every modularity baseline on 60 of 60 topologies" in out
    assert "medium" not in out
