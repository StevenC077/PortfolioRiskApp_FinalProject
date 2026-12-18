# this is the "web_app/__init__.py" file...
# it is the entry point for the web app: flask looks here first to create and run the app
# Developed with help from Claude (Anthropic)

import os

from dotenv import load_dotenv
from flask import Flask

from web_app.routes.home_routes import home_routes
from web_app.routes.risk_routes import risk_routes

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY", default="super secret")
# set this to something else in production!


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = SECRET_KEY

    app.register_blueprint(home_routes)
    app.register_blueprint(risk_routes)
    return app


if __name__ == "__main__":
    my_app = create_app()
    my_app.run(debug=True)
