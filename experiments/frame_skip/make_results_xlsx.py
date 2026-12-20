#!/usr/bin/env python3
# Brief: Excel report of the frame-gap study from runs/results.csv (written by
#        `run_frame_skip.py --collect`). Re-run any time; cells of unfinished runs stay empty.
#
#   python experiments/frame_skip/make_results_xlsx.py   # -> experiments/frame_skip/results_grid.xlsx
#
# Sheets: Plan (experiments and what they answer), Results 150ep (main grids), Results 30ep
# (pilot), Data (every score, the only hardcoded numbers; the grids look them up with formulas).

import csv
import os
import sys

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("FRAME_SKIP_RUNS", os.path.join(HERE, "runs"))
OUT = os.path.join(HERE, "results_grid.xlsx")

TEST_GAPS = ["0", "1", "2", "4", "8", "16", "random1-16"]
TEST_NAMES = ["0 (no motion)", "1", "2", "4", "8", "16", "random 1-16"]
# (id, run folder, label, training gap as a test-gap label, epochs, cost, question)
MAIN = [
  ("E0", "reference_authors_model", "Authors' released model", "1", 150, "0 h (released)",
   "Baseline: the paper's model, unchanged. Does it still work when scans are further apart?"),
  ("E0b", "gap1_n1_e150", "Retrained, fixed gap 1 (Alliance)", "1", 150, "~24 h (Nibi)",
   "Same as E0 but trained with this study's code: reproduces the paper and is the like-for-like baseline."),
  ("E1", "gap8_n1_e150", "Retrained, fixed gap 8 (0.8 s)", "8", 150, "~50 h",
   "Can the method learn from moderately sparse data when trained for it?"),
  ("E2", "gaprandom1-16_n1_e150", "Retrained, random gap 1-16 per scan", "random1-16", 150, "~50 h",
   "Can one model handle sparsity that changes over time?"),
  ("E3", "gap16_n1_e150", "Retrained, fixed gap 16 (1.6 s)", "16", 150, "~50 h",
   "Where does the motion cue stop working?"),
]
PILOT = [("P%d" % g, "gap%d_n1_e30" % g, "Retrained, fixed gap %d" % g, str(g), 30, "~10 h", "")
         for g in (1, 2, 4, 8, 16)]
METRICS = [("iou_moving", "IoU (moving)"), ("precision_moving", "Precision (moving)"),
           ("recall_moving", "Recall (moving)"), ("f1_moving", "F1 (moving)")]

FONT = "Arial"
BOLD = Font(name=FONT, bold=True)
TITLE = Font(name=FONT, bold=True, size=14)
NOTE = Font(name=FONT, italic=True, color="666666", size=9)
BLUE = Font(name=FONT, color="0000FF")
HEAD_FILL = PatternFill("solid", fgColor="D9E1F2")
DIAG_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def plain(ws):
  for row in ws.iter_rows():
    for c in row:
      if c.font is None or c.font.name != FONT:
        c.font = Font(name=FONT, bold=c.font.bold, italic=c.font.italic, color=c.font.color, size=c.font.size)


def data_sheet(wb, rows):
  ws = wb.create_sheet("Data")
  head = ["key", "run", "train gap", "test gap", "epochs", "iou_moving", "precision_moving",
          "recall_moving", "f1_moving"]
  ws.append(head)
  for c in ws[1]:
    c.font, c.fill = BOLD, HEAD_FILL
  for r in rows:
    if not r.get("iou_moving"):
      continue
    ws.append(["%s|%s" % (r["run"], r["eval_gap"]), r["run"], str(r["gap"]), str(r["eval_gap"]), int(r["epochs"])] +
              [float(r[k]) for k, _ in METRICS])
  for row in ws.iter_rows(min_row=2):
    for c in row:
      c.font = BLUE
    for c in row[5:]:
      c.number_format = "0.000"
  ws["K1"] = "Source: experiments/frame_skip/runs/<run>/eval/scores.txt and <run>/evalgap<J>/eval/scores.txt"
  ws["K2"] = "(sequence 08, point-wise, collected by run_frame_skip.py --collect). Blue = measured values."
  ws["K1"].font = ws["K2"].font = NOTE
  for col, w in zip("ABCDEFGHI", (34, 26, 12, 12, 8, 12, 16, 14, 11)):
    ws.column_dimensions[col].width = w
  ws.freeze_panes = "A2"
  return ws.max_row


def grid_sheet(wb, name, title, experiments, last_data_row, note):
  ws = wb.create_sheet(name)
  ws["A1"] = title
  ws["A1"].font = TITLE
  ws["A2"] = note
  ws["A2"].font = NOTE
  ws["A3"] = ("Rows = how the model was trained, columns = gap of the test data (sequence 08). "
              "Yellow = tested on its own training gap. Empty = not run yet.")
  ws["A3"].font = NOTE
  n = len(TEST_GAPS)
  row = 5
  key_rng = "Data!$A$2:$A$%d" % last_data_row
  for m_i, (metric, metric_name) in enumerate(METRICS):
    col_val = "Data!$%s$2:$%s$%d" % ("FGHI"[m_i], "FGHI"[m_i], last_data_row)
    ws.cell(row, 1, metric_name).font = BOLD
    row += 1
    hdr = row
    for j, h in enumerate(["ID", "Model", "run folder"] + TEST_NAMES):
      c = ws.cell(hdr, 1 + j, h)
      c.font, c.fill, c.border = BOLD, HEAD_FILL, BOX
      c.alignment = Alignment(horizontal="center", wrap_text=True)
    # test-gap keys used by the lookups (hidden helper row)
    for j, g in enumerate(TEST_GAPS):
      ws.cell(hdr + 1, 4 + j, g).font = NOTE
    ws.row_dimensions[hdr + 1].hidden = True
    first = hdr + 2
    for i, (eid, run, label, train_gap, *_rest) in enumerate(experiments):
      r = first + i
      ws.cell(r, 1, eid).font = BOLD
      ws.cell(r, 2, label)
      ws.cell(r, 3, run).font = NOTE
      for j in range(n):
        col = get_column_letter(4 + j)
        c = ws.cell(r, 4 + j, '=IFERROR(INDEX(%s,MATCH($C%d&"|"&%s$%d,%s,0)),"")'
                    % (col_val, r, col, hdr + 1, key_rng))
        c.number_format = "0.000"
        c.border = BOX
        c.alignment = Alignment(horizontal="center")
        if TEST_GAPS[j] == train_gap:
          c.fill = DIAG_FILL
      for j in range(3):
        ws.cell(r, 1 + j).border = BOX
    last = first + len(experiments) - 1
    rng = "D%d:%s%d" % (first, get_column_letter(3 + n), last)
    ws.conditional_formatting.add(rng, ColorScaleRule(start_type="num", start_value=0.2, start_color="F8696B",
                                                      mid_type="num", mid_value=0.45, mid_color="FFEB84",
                                                      end_type="num", end_value=0.65, end_color="63BE7B"))
    row = last + 2
    if metric == "iou_moving":
      # change against the baseline: first row tested on gap 1
      base = "$E$%d" % first
      ws.cell(row, 1, "IoU change vs. %s at test gap 1 (baseline)" % experiments[0][0]).font = BOLD
      row += 1
      for j, h in enumerate(["ID", "Model", "run folder"] + TEST_NAMES):
        c = ws.cell(row, 1 + j, h)
        c.font, c.fill, c.border = BOLD, HEAD_FILL, BOX
        c.alignment = Alignment(horizontal="center", wrap_text=True)
      row += 1
      for i, (eid, run, label, *_rest) in enumerate(experiments):
        r = row + i
        ws.cell(r, 1, eid).font = BOLD
        ws.cell(r, 2, label)
        ws.cell(r, 3, run).font = NOTE
        for j in range(n):
          src = "%s%d" % (get_column_letter(4 + j), first + i)
          c = ws.cell(r, 4 + j, '=IF(OR(%s="",%s=""),"",%s-%s)' % (src, base, src, base))
          c.number_format = "+0.000;-0.000;0.000"
          c.border = BOX
          c.alignment = Alignment(horizontal="center")
        for j in range(3):
          ws.cell(r, 1 + j).border = BOX
      row += len(experiments) + 1
  for col, w in zip("ABC", (6, 36, 24)):
    ws.column_dimensions[col].width = w
  for j in range(n):
    ws.column_dimensions[get_column_letter(4 + j)].width = 13
  ws.freeze_panes = "D5"


def plan_sheet(wb):
  ws = wb.active
  ws.title = "Plan"
  ws["A1"] = "Frame-gap study: LiDAR-MOS (SalsaNext, 1 residual image)"
  ws["A1"].font = TITLE
  ws["A2"] = ("Gap g = the residual image compares scan t with scan t - g (10 Hz: gap 8 = 0.8 s). "
              "Train sequences 00-07, 09, 10; test sequence 08.")
  ws["A2"].font = NOTE
  head = ["ID", "Model", "Training gap", "Epochs", "Training cost (local GPU)", "Question it answers"]
  for j, h in enumerate(head):
    c = ws.cell(4, 1 + j, h)
    c.font, c.fill, c.border = BOLD, HEAD_FILL, BOX
  for i, (eid, run, label, gap, epochs, cost, question) in enumerate(MAIN):
    for j, v in enumerate([eid, label, gap, epochs, cost, question]):
      c = ws.cell(5 + i, 1 + j, v)
      c.border = BOX
      c.alignment = Alignment(wrap_text=True, vertical="top")
  r = 5 + len(MAIN) + 1
  ws.cell(r, 1, "How to read the result grids").font = BOLD
  notes = [
    ("Row E0", "Does the paper's model work on data sparser than it was trained on? (inference only)"),
    ("Diagonal (yellow)", "Best accuracy reachable at a sparsity when the model is trained for it."),
    ("Column 0 (no motion)", "Residual image set to zero: how much a model relies on motion vs. shape."),
    ("Column random 1-16", "Gap changes from scan to scan (one fixed draw per scan, same for all models)."),
    ("Row E2 vs. others", "Does training on random gaps give one robust model, and what does it cost at fixed gaps?"),
    ("Noise", "Single training run per row: treat differences below ~0.02-0.03 IoU as noise."),
  ]
  for i, (k, v) in enumerate(notes):
    ws.cell(r + 1 + i, 1, k).font = BOLD
    ws.cell(r + 1 + i, 2, v)
    ws.merge_cells(start_row=r + 1 + i, start_column=2, end_row=r + 1 + i, end_column=6)
  for col, w in zip("ABCDEF", (22, 36, 13, 8, 22, 70)):
    ws.column_dimensions[col].width = w


def main():
  path = os.path.join(RUNS, "results.csv")
  if not os.path.exists(path):
    sys.exit("%s not found: run `run_frame_skip.py --collect` first" % path)
  rows = list(csv.DictReader(open(path)))
  wb = Workbook()
  plan_sheet(wb)
  last = data_sheet(wb, rows)
  grid_sheet(wb, "Results 150ep", "Main study: 150 epochs (paper schedule)", MAIN, last,
             "E0 = authors' released model; E1-E3 trained here with the paper's settings.")
  grid_sheet(wb, "Results 30ep", "Pilot: 30 epochs, paper learning-rate schedule cut short", PILOT, last,
             "Training had not settled after 30 epochs (precision still swinging): use for trends only.")
  wb.move_sheet("Data", offset=3)
  for ws in wb.worksheets:
    plain(ws)
  wb.calculation.fullCalcOnLoad = True  # openpyxl stores no formula results; Excel computes them on open
  wb.save(OUT)
  print("written to %s" % OUT)


if __name__ == "__main__":
  main()
