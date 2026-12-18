# this is the "web_app/routes/risk_routes.py" file...
# Developed with help from Claude (Anthropic)

from flask import Blueprint, request, render_template, flash

from app.report import parse_holdings, build_report, plain_english_summary

risk_routes = Blueprint("risk_routes", __name__)


@risk_routes.route("/risk/form")
def risk_form():
    print("RISK FORM...")
    return render_template("risk_form.html")


@risk_routes.route("/risk/dashboard", methods=["POST"])
def risk_dashboard():
    print("RISK DASHBOARD...")
    # the holdings are never printed or saved, so a user's portfolio stays private
    holdings_text = request.form.get("holdings", "")

    try:
        shares = parse_holdings(holdings_text)
        report = build_report(shares)
    except ValueError as err:
        # problems we expect and can explain, like a typo or an unknown ticker:
        # show the form again with the message and the user's original text, so they can fix it
        flash(str(err), "danger")
        return render_template("risk_form.html", holdings_text=holdings_text)
    except Exception as err:
        # anything unexpected, like the data service being down (log the error type only)
        print("UNEXPECTED ERROR:", type(err).__name__)
        flash("Something went wrong fetching market data. Please try again in a minute.", "danger")
        return render_template("risk_form.html", holdings_text=holdings_text)

    for warning in report["warnings"]:
        flash(warning, "warning")

    return render_template(
        "risk_dashboard.html",
        report=report,
        summary=plain_english_summary(report),
    )
