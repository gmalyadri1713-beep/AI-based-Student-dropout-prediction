"""PDF reports with ReportLab."""
import io
import json
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import CondPageBreak, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import Config

BLUE, NAVY, GREY, LINE = (colors.HexColor(c) for c in ("#257de0", "#12305c", "#5b6778", "#dce3ec"))
RISK = {"Low": colors.HexColor("#0a7d1b"), "Medium": colors.HexColor("#9a6500"), "High": colors.HexColor("#c02b2c")}
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=13, textColor=colors.HexColor("#1b2430"))
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5, textColor=GREY)
HEAD = ParagraphStyle("head", parent=BODY, fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=NAVY,
                      spaceBefore=11, spaceAfter=5)
CELL_HEAD = ParagraphStyle("cellhead", parent=BODY, fontName="Helvetica-Bold", fontSize=8.4, leading=11, textColor=NAVY)
WIDTH = A4[0] - 36 * mm


def _p(value, style=BODY):
    text = "-" if value is None or value == "" else (f"{value:g}" if isinstance(value, float) else str(value))
    # the built-in PDF fonts hold Latin-1 characters only
    text = text.replace("₹", "Rs. ").replace("–", "-").replace("’", "'").encode("latin-1", "replace").decode("latin-1")
    return Paragraph(escape(text), style)


def _prob(value):
    return ">99.9%" if 0.9995 <= value < 1 else f"{100 * value:.1f}%"


def _date(value, pattern="%d %b %Y"):
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").strftime(pattern)
    except ValueError:
        return str(value or "-")


def _table(header, rows, widths):
    table = Table([[_p(h, CELL_HEAD) for h in header]] + [[c if hasattr(c, "wrap") else _p(c) for c in r] for r in rows],
                  colWidths=[w * WIDTH for w in widths], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2fc")), ("LINEBELOW", (0, 0), (-1, -1), .4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
    return table


def _pairs(items):
    cells = [[_p(k, SMALL), _p(v)] for k, v in items]
    if len(cells) % 2:
        cells.append([_p(" ", SMALL), _p(" ")])
    table = Table([cells[i] + cells[i + 1] for i in range(0, len(cells), 2)], colWidths=[WIDTH * w for w in (.18, .32, .18, .32)])
    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), .4, LINE),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                               ("LEFTPADDING", (0, 0), (-1, -1), 5)]))
    return table


def _risk_banner(probability, level, model):
    drawing = Drawing(WIDTH, 56)
    drawing.add(Rect(0, 0, WIDTH, 56, fillColor=colors.HexColor("#f4f8fd"), strokeColor=LINE, strokeWidth=.6, rx=5, ry=5))
    drawing.add(String(12, 36, "Predicted dropout risk", fontName="Helvetica", fontSize=8.5, fillColor=GREY))
    drawing.add(String(12, 14, f"{level} Risk", fontName="Helvetica-Bold", fontSize=18, fillColor=RISK[level]))
    drawing.add(String(168, 36, "Estimated probability", fontName="Helvetica", fontSize=8.5, fillColor=GREY))
    drawing.add(String(168, 14, _prob(probability), fontName="Helvetica-Bold", fontSize=18, fillColor=NAVY))
    left, width = 290, WIDTH - 304
    drawing.add(String(left, 36, model, fontName="Helvetica", fontSize=8.5, fillColor=GREY))
    drawing.add(Rect(left, 17, width, 8, fillColor=colors.HexColor("#dfe7f1"), strokeColor=None, rx=4, ry=4))
    drawing.add(Rect(left, 17, max(8, width * probability), 8, fillColor=RISK[level], strokeColor=None, rx=4, ry=4))
    return drawing


def _line(title, labels, values, top=100):
    drawing = Drawing(WIDTH / 2 - 6, 118)
    drawing.add(String(4, 106, title, fontName="Helvetica-Bold", fontSize=8.5, fillColor=NAVY))
    plot = LinePlot()
    plot.x, plot.y, plot.width, plot.height = 28, 20, WIDTH / 2 - 52, 76
    plot.data = [list(enumerate(values))]
    plot.lines[0].strokeColor, plot.lines[0].strokeWidth = BLUE, 1.8
    plot.xValueAxis.valueMin, plot.xValueAxis.valueMax = 0, max(len(values) - 1, 1)
    plot.xValueAxis.valueSteps = list(range(len(values)))
    plot.xValueAxis.labelTextFormat = lambda v: labels[int(v)] if int(v) < len(labels) else ""
    plot.yValueAxis.valueMin, plot.yValueAxis.valueMax, plot.yValueAxis.valueStep = 0, top, 25
    plot.yValueAxis.visibleGrid, plot.yValueAxis.gridStrokeColor, plot.yValueAxis.gridStrokeWidth = 1, LINE, .4
    for axis in (plot.xValueAxis, plot.yValueAxis):
        axis.labels.fontSize, axis.labels.fillColor, axis.strokeColor = 7, GREY, LINE
    drawing.add(plot)
    return drawing


def _build(title, story):
    def frame(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, A4[1] - 20 * mm, A4[0], 20 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 13)
        canvas.drawString(18 * mm, A4[1] - 10 * mm, title)
        canvas.setFont("Helvetica", 8.5)
        canvas.drawString(18 * mm, A4[1] - 15.2 * mm, Config.INSTITUTION)
        canvas.drawRightString(A4[0] - 18 * mm, A4[1] - 10 * mm, datetime.now().strftime("%d %b %Y, %H:%M"))
        canvas.setFillColor(GREY)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(18 * mm, 10 * mm, Config.APP_NAME)
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()
    flow = []
    for part in story:   # a heading needs room for a few table rows below it
        if isinstance(part, Paragraph) and part.style is HEAD:
            flow.append(CondPageBreak(38 * mm))
        flow.append(part)
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=26 * mm,
                      bottomMargin=17 * mm, title=title, author=Config.APP_NAME).build(flow, onFirstPage=frame, onLaterPages=frame)
    return buffer.getvalue()


def student_report(s, h):
    story = []
    prediction = h["predictions"][-1] if h["predictions"] else None
    if prediction:
        story += [_risk_banner(prediction["probability"], prediction["risk_level"], prediction["model_name"]), Spacer(1, 4),
                  _p(f"Prediction date: {_date(prediction['created_at'])}", SMALL)]
    else:
        story.append(_p("This student has not been assessed yet."))
    story += [Paragraph("Student details", HEAD), _pairs([
        ("Name", s["full_name"]), ("Student ID", s["student_no"]), ("Department", s["department_name"]),
        ("Course", s["course_name"]), ("Year of study", s["year_of_study"]), ("Academic year", s["academic_year"]),
        ("Age", s["age"]), ("Gender", s["gender"]), ("Mentor", s["mentor_name"]), ("Email", s["email"])])]
    if h["academic"]:
        story += [Paragraph("Academic performance", HEAD), _table(
            ["Semester", "Internal", "Practical", "Semester marks", "Assignments", "Arrears"],
            [[r["semester"], r["internal_marks"], r["practical_marks"], r["semester_marks"], r["assignment_pct"], r["arrears"]]
             for r in h["academic"]], [.14, .16, .16, .2, .18, .16])]
    if h["attendance"]:
        story += [Paragraph("Attendance", HEAD), _table(
            ["Month", "Working days", "Present", "Absent", "Attendance", "Longest absence"],
            [[_date(r["month"] + "-01", "%b %Y"), r["working_days"], r["present_days"], r["absent_days"],
              f"{100 * r['present_days'] / r['working_days']:.1f}%", f"{r['max_consecutive_absence']} days"]
             for r in h["attendance"][-6:]], [.17, .17, .15, .15, .17, .19])]
        charts = [_line("Attendance by month (%)", [_date(r["month"] + "-01", "%b") for r in h["attendance"][-8:]],
                        [100 * r["present_days"] / r["working_days"] for r in h["attendance"][-8:]])]
        if len(h["predictions"]) > 1:
            last = h["predictions"][-8:]
            charts.append(_line("Dropout probability by assessment (%)", [_date(p["created_at"], "%b") for p in last],
                                [100 * p["probability"] for p in last]))
        if len(h["attendance"]) > 1:
            story += [Spacer(1, 8), Table([charts + [""] * (2 - len(charts))], colWidths=[WIDTH / 2] * 2)]
    if h["fees"]:
        fee = h["fees"][-1]
        story.append(KeepTogether([Paragraph("Fees", HEAD), _pairs([
            ("Semester", fee["semester"]), ("Total fee", f"Rs. {fee['total_fee']:,.0f}"),
            ("Paid", f"Rs. {fee['paid_amount']:,.0f}"), ("Pending", f"Rs. {fee['pending']:,.0f}"),
            ("Scholarship", "Yes" if fee["scholarship"] else "No"),
            ("Financial assistance", "Yes" if fee["financial_assistance"] else "No")])]))
    if prediction:
        factors = json.loads(prediction["factors_json"])
        story += [Paragraph("Important contributing factors (SHAP)", HEAD), _table(
            ["Factor", "Student value", "Effect on risk", "SHAP value"],
            [[f["label"], f["value"], "Raises" if f["impact"] > 0 else "Lowers", f"{f['impact']:+.3f}"] for f in factors],
            [.4, .2, .2, .2])]
    shown = [r for r in h["recommendations"] if r["status"] != "Dismissed"]
    if shown:
        story += [Paragraph("Recommended interventions", HEAD), _table(
            ["Action", "Reason", "Priority", "Status"],
            [[Paragraph(f"<b>{escape(r['title'])}</b><br/>{escape(r['detail'])}", BODY), r["evidence"], r["priority"], r["status"]]
             for r in shown], [.44, .30, .11, .15])]
    remarks = [[_date(c["session_date"]), c["remarks"], c["status"], c["counsellor"]] for c in h["counselling"]]
    remarks += [[_date(r["reviewed_at"]), f"{r['category']}: {r['teacher_note']}", r["status"], r["reviewer"]]
                for r in h["recommendations"] if r["teacher_note"]]
    story.append(Paragraph("Teacher remarks", HEAD))
    story.append(_table(["Date", "Remark", "Status", "Teacher"], remarks, [.14, .5, .16, .2]) if remarks
                 else _p("No remarks recorded."))
    return _build("Student Risk and Intervention Report", story)


def summary_report(totals, departments, years, factors, high, interventions):
    story = [_pairs([("Total students", totals["total"]), ("High risk", totals["high"]), ("Medium risk", totals["medium"]),
                     ("Low risk", totals["low"]), ("Average attendance", f"{totals['attendance']}%"),
                     ("Average marks", f"{totals['marks']}%")])]
    for title, name, rows in (("Department-wise risk", "Department", departments), ("Year-wise risk", "Year", years)):
        story += [Paragraph(title, HEAD), _table([name, "Assessed", "Low", "Medium", "High", "Average probability"],
                  [[r["name"], r["total"], r["low"], r["medium"], r["high"], f"{r['average']}%"] for r in rows],
                  [.22, .15, .13, .15, .13, .22])]
    story += [Paragraph("Most common risk factors (Medium and High risk students)", HEAD),
              _table(["Factor", "Students"], [[f["label"], f["value"]] for f in factors], [.7, .3]),
              Paragraph("Interventions", HEAD), _pairs(list(interventions.items())),
              Paragraph("High risk students", HEAD),
              _table(["Student ID", "Name", "Dept", "Year", "Attendance", "Marks", "Probability"],
                     [[r["student_no"], r["full_name"], r["department_code"], r["year_of_study"], f"{r['attendance_pct']}%",
                       r["current_marks"], _prob(r["probability"])] for r in high], [.17, .25, .1, .08, .14, .11, .15])]
    return _build("College Risk Summary", story)
